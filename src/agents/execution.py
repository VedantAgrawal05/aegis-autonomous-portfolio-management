"""Execution Agent with independent DB compliance verification and atomic batch settlement."""

from __future__ import annotations

import logging
import math
from datetime import date

from src.core.config import COMMISSION_BPS, SLIPPAGE_BPS
from src.data.database import DatabaseManager
from src.models.assets import ComplianceStatus, TradeSide, TradeStatus
from src.models.domain import (
    AllocationProposal,
    ClientProfile,
    ComplianceDecision,
    ExecutionResult,
    TradeOrder,
    compute_proposal_fingerprint,
    compute_trade_fingerprint,
)

log = logging.getLogger(__name__)


class ExecutionRejectedError(ValueError):
    """Raised when trade execution is unauthorized, stale, inconsistent, or unsafe."""


class ExecutionAgent:
    """Executes only compliance-approved trades atomically in SQLite."""

    def _record_rejected_attempts(
        self,
        db: DatabaseManager,
        trades: list[TradeOrder],
        reason: str,
    ) -> list[TradeOrder]:
        """Persist REJECTED trade attempt rows when not already present in `transactions`."""
        rejected: list[TradeOrder] = []
        for order in trades:
            rej_order = order.model_copy(
                update={
                    "status": TradeStatus.REJECTED,
                    "compliance_token": None,
                    "reason": reason[:500],
                }
            )
            rejected.append(rej_order)
            if not db.has_transaction(rej_order.trade_id):
                try:
                    db.record_transaction(rej_order)
                except Exception as exc:  # pragma: no cover - defensive log
                    log.warning("Could not record rejected trade %s: %s", rej_order.trade_id, exc)
        return rejected

    def execute(
        self,
        *,
        db: DatabaseManager,
        client: ClientProfile,
        proposal: AllocationProposal,
        compliance_decision: ComplianceDecision,
        as_of_date: date,
        prices: dict[str, float],
    ) -> ExecutionResult:
        """Independently verify DB authorization, cash, and holdings, then commit atomically."""
        trades = list(proposal.proposed_trades)

        try:
            # 1. Verify compliance decision object & metadata
            if (
                not compliance_decision.approved
                or compliance_decision.status != ComplianceStatus.APPROVED
                or not compliance_decision.approval_token
                or not compliance_decision.approval_token.strip()
            ):
                raise ExecutionRejectedError(
                    "Execution blocked: compliance decision is not APPROVED with a valid token."
                )

            token = compliance_decision.approval_token

            if (
                compliance_decision.client_id != client.client_id
                or proposal.client_id != client.client_id
            ):
                raise ExecutionRejectedError(
                    f"Client ID mismatch across client={client.client_id}, "
                    f"proposal={proposal.client_id}, compliance={compliance_decision.client_id}."
                )

            if compliance_decision.run_id != proposal.run_id:
                raise ExecutionRejectedError(
                    f"Run ID mismatch: proposal={proposal.run_id} vs "
                    f"compliance={compliance_decision.run_id}."
                )

            if (
                compliance_decision.as_of_date != as_of_date
                or proposal.as_of_date != as_of_date
            ):
                raise ExecutionRejectedError(
                    f"Stale authorization rejected: compliance date {compliance_decision.as_of_date} "
                    f"or proposal date {proposal.as_of_date} != execution date {as_of_date}."
                )

            # 2. Independently verify against actual database compliance_logs & token reuse
            db_record = db.get_compliance_log_by_token(token)
            if db_record is None:
                raise ExecutionRejectedError(
                    f"Authorization token '{token}' does not exist in database compliance_logs."
                )
            if not db_record.approved or db_record.status != ComplianceStatus.APPROVED:
                raise ExecutionRejectedError(
                    f"Database compliance log for token '{token}' is not APPROVED."
                )
            if db_record.client_id != client.client_id or db_record.run_id != proposal.run_id:
                raise ExecutionRejectedError(
                    "Database compliance log client_id or run_id does not match execution request."
                )
            if db_record.as_of_date != as_of_date:
                raise ExecutionRejectedError(
                    f"Database compliance log date {db_record.as_of_date} is stale for {as_of_date}."
                )
            if db.is_compliance_token_used(token):
                raise ExecutionRejectedError(
                    f"Compliance token '{token}' has already been used."
                )

            # 2b. Verify canonical SHA-256 proposal fingerprint binding
            if not compliance_decision.proposal_fingerprint or not db_record.proposal_fingerprint:
                raise ExecutionRejectedError(
                    "Compliance authorization missing cryptographic proposal_fingerprint."
                )
            recomputed_fp = compute_proposal_fingerprint(proposal)
            if (
                recomputed_fp != compliance_decision.proposal_fingerprint
                or recomputed_fp != db_record.proposal_fingerprint
            ):
                raise ExecutionRejectedError(
                    "Proposal contents altered after compliance approval: "
                    "proposal_fingerprint mismatch."
                )

            if not trades and not db_record.proposed_trade_ids:
                portfolio = db.get_portfolio_state(client.client_id, as_of_date, prices)
                return ExecutionResult(
                    run_id=proposal.run_id,
                    client_id=client.client_id,
                    as_of_date=as_of_date,
                    status="NO_TRADES",
                    compliance_token=token,
                    executed_trades=[],
                    rejected_trades=[],
                    updated_portfolio=portfolio,
                )

            # 3. Validate every trade in the batch before touching balances
            seen_ids: set[str] = set()
            for order in trades:
                if order.trade_id in seen_ids:
                    raise ExecutionRejectedError(
                        f"Duplicate trade_id '{order.trade_id}' within batch."
                    )
                seen_ids.add(order.trade_id)

                if order.trade_id not in db_record.proposed_trade_ids:
                    raise ExecutionRejectedError(
                        f"Trade '{order.trade_id}' is not authorized in compliance log '{db_record.log_id}'."
                    )
                expected_trade_fp = db_record.trade_fingerprints.get(order.trade_id)
                if not expected_trade_fp or compute_trade_fingerprint(order) != expected_trade_fp:
                    raise ExecutionRejectedError(
                        f"Trade '{order.trade_id}' contents do not match approved trade fingerprint."
                    )

            if len(trades) != len(db_record.proposed_trade_ids) or {
                t.trade_id for t in trades
            } != set(db_record.proposed_trade_ids):
                raise ExecutionRejectedError(
                    "Proposed trades do not match the exact approved trade set "
                    "(omitted or extra trade detected)."
                )

            for order in trades:
                if order.client_id != client.client_id or order.run_id != proposal.run_id:
                    raise ExecutionRejectedError(
                        f"Trade '{order.trade_id}' client_id/run_id mismatch."
                    )
                if order.trade_date != as_of_date:
                    raise ExecutionRejectedError(
                        f"Trade '{order.trade_id}' date {order.trade_date} != {as_of_date}."
                    )
                if db.has_transaction(order.trade_id):
                    raise ExecutionRejectedError(
                        f"Duplicate execution blocked: trade_id '{order.trade_id}' already exists."
                    )
                if not (
                    math.isfinite(order.quantity)
                    and math.isfinite(order.unit_price)
                    and math.isfinite(order.notional)
                    and math.isfinite(order.fee_usd)
                    and math.isfinite(order.slippage_usd)
                ):
                    raise ExecutionRejectedError(
                        f"Non-finite values in trade '{order.trade_id}'."
                    )

            # 4. Recheck live DB cash and holdings immediately before execution (SELLs before BUYs)
            ordered_trades = sorted(
                trades, key=lambda o: (0 if o.side == TradeSide.SELL else 1, o.symbol)
            )
            running_cash = db.get_cash_balance(client.client_id)
            live_holdings = db.get_holdings(client.client_id)
            running_qty = {sym: h.quantity for sym, h in live_holdings.items()}
            running_cost = {sym: h.avg_cost_basis for sym, h in live_holdings.items()}

            execution_items: list[tuple[TradeOrder, float, float, float]] = []
            executed_orders: list[TradeOrder] = []

            for order in ordered_trades:
                # Verify 5 bps commission + 5 bps slippage and preserve exact approved costs
                expected_fee = round(order.notional * (COMMISSION_BPS / 10_000.0), 4)
                expected_slip = round(order.notional * (SLIPPAGE_BPS / 10_000.0), 4)
                fee = order.fee_usd
                slip = order.slippage_usd

                if not math.isclose(fee, expected_fee, rel_tol=1e-4, abs_tol=0.01):
                    raise ExecutionRejectedError(
                        f"Commission mismatch on {order.trade_id}: expected {expected_fee}, got {fee}."
                    )
                if not math.isclose(slip, expected_slip, rel_tol=1e-4, abs_tol=0.01):
                    raise ExecutionRejectedError(
                        f"Slippage mismatch on {order.trade_id}: expected {expected_slip}, got {slip}."
                    )

                exec_order = order.model_copy(
                    update={
                        "status": TradeStatus.EXECUTED,
                        "compliance_token": token,
                    }
                )

                cur_q = float(running_qty.get(exec_order.symbol, 0.0))
                cur_c = float(running_cost.get(exec_order.symbol, 0.0))

                if exec_order.side == TradeSide.SELL:
                    if exec_order.quantity > cur_q + 1e-9:
                        raise ExecutionRejectedError(
                            f"Insufficient holdings for SELL {exec_order.symbol}: "
                            f"held {cur_q:.4f}, requested {exec_order.quantity:.4f}."
                        )
                    new_q = max(0.0, cur_q - exec_order.quantity)
                    new_c = 0.0 if new_q <= 1e-9 else cur_c
                    new_cash = running_cash + exec_order.cash_impact
                else:
                    new_cash = running_cash + exec_order.cash_impact
                    if new_cash < -1e-9:
                        raise ExecutionRejectedError(
                            f"Insufficient cash ({running_cash:.2f}) for BUY {exec_order.symbol} "
                            f"requiring {-exec_order.cash_impact:.2f}."
                        )
                    new_cash = max(0.0, new_cash)
                    new_q = cur_q + exec_order.quantity
                    new_c = (
                        (cur_q * cur_c) + (exec_order.quantity * exec_order.unit_price)
                    ) / new_q

                running_cash = new_cash
                running_qty[exec_order.symbol] = new_q
                running_cost[exec_order.symbol] = new_c

                execution_items.append((exec_order, new_cash, new_q, new_c))
                executed_orders.append(exec_order)

            # 5. Atomic all-or-nothing SQLite batch commit with full proposal verification
            db.execute_trades_batch_atomically(
                execution_items,
                expected_as_of_date=as_of_date,
                proposal=proposal,
            )

            updated_portfolio = db.get_portfolio_state(client.client_id, as_of_date, prices)
            return ExecutionResult(
                run_id=proposal.run_id,
                client_id=client.client_id,
                as_of_date=as_of_date,
                status="EXECUTED",
                compliance_token=token,
                executed_trades=executed_orders,
                rejected_trades=[],
                updated_portfolio=updated_portfolio,
                total_fees_usd=round(sum(t.fee_usd for t in executed_orders), 4),
                total_slippage_usd=round(sum(t.slippage_usd for t in executed_orders), 4),
            )

        except Exception as exc:
            self._record_rejected_attempts(db, trades, str(exc))
            if isinstance(exc, ExecutionRejectedError):
                raise
            raise ExecutionRejectedError(str(exc)) from exc
