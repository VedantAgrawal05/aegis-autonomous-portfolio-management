"""Deterministic Compliance Agent enforcing mandate suitability, limits, and trade integrity."""

from __future__ import annotations

import logging
import math
import uuid
from datetime import date
from typing import Optional

from src.core.config import ASSET_CATALOG, RISK_TIER_LIMITS, RISKY_ASSET_CLASSES, WEIGHT_TOLERANCE
from src.data.database import DatabaseManager
from src.models.assets import ComplianceStatus, TradeSide
from src.models.domain import (
    AllocationProposal,
    ClientProfile,
    ComplianceDecision,
    PortfolioState,
    RiskAssessment,
    TradeOrder,
    compute_proposal_fingerprint,
    compute_trade_fingerprint,
)

log = logging.getLogger(__name__)


class ComplianceAgent:
    """Hard deterministic gate that approves or rejects allocation proposals and trades."""

    def evaluate(
        self,
        *,
        client: ClientProfile,
        proposal: AllocationProposal,
        current_portfolio: PortfolioState,
        db: DatabaseManager,
        as_of_date: date,
        risk_assessment: Optional[RiskAssessment] = None,
    ) -> ComplianceDecision:
        """Independently validate suitability, exposure, cash/holdings, duplicates, and consistency.

        Always persists an immutable ComplianceDecision record in `compliance_logs`.
        """
        checks_passed: list[str] = []
        checks_failed: list[str] = []
        reason_codes: list[str] = []
        reasons: list[str] = []

        def fail(check_name: str, code: str, message: str) -> None:
            if check_name not in checks_failed:
                checks_failed.append(check_name)
            if code not in reason_codes:
                reason_codes.append(code)
            reasons.append(message)

        # 1. Client, run, and date consistency
        if (
            proposal.client_id != client.client_id
            or current_portfolio.client_id != client.client_id
            or proposal.as_of_date != as_of_date
            or current_portfolio.as_of_date != as_of_date
        ):
            fail(
                "CLIENT_AND_DATE_MATCH",
                "ERR_CLIENT_OR_DATE_MISMATCH",
                f"Mismatch across client_id or as_of_date={as_of_date}.",
            )
        else:
            checks_passed.append("CLIENT_AND_DATE_MATCH")

        # 2. Mandatory Risk gate prerequisite
        if risk_assessment is None:
            fail(
                "RISK_GATE_PREREQUISITE",
                "ERR_MISSING_RISK_ASSESSMENT",
                "Mandatory RiskAssessment is missing; compliance requires prior risk approval.",
            )
        elif risk_assessment.client_id != client.client_id or risk_assessment.as_of_date != as_of_date:
            fail(
                "RISK_GATE_PREREQUISITE",
                "ERR_RISK_METADATA_MISMATCH",
                "RiskAssessment client_id or as_of_date mismatch.",
            )
        elif not risk_assessment.approved or risk_assessment.breaches:
            fail(
                "RISK_GATE_PREREQUISITE",
                "ERR_RISK_NOT_APPROVED",
                f"Risk gate rejected proposal: {'; '.join(risk_assessment.breaches)}",
            )
        else:
            checks_passed.append("RISK_GATE_PREREQUISITE")

        # 3. Target allocation weights, suitability, permissions, exposure, and min cash
        weights = proposal.target_weights
        if "CASH" not in weights or abs(sum(weights.values()) - 1.0) > WEIGHT_TOLERANCE:
            fail(
                "WEIGHT_INVARIANT",
                "ERR_WEIGHT_SUM_INVARIANT",
                "Target weights must include CASH and sum to 1.0.",
            )
        else:
            checks_passed.append("WEIGHT_INVARIANT")

        suitability_ok = True
        for sym, w in weights.items():
            if not math.isfinite(w) or w < -1e-9 or w > 1.0 + 1e-9:
                suitability_ok = False
                fail("SUITABILITY_AND_PERMISSIONS", "ERR_INVALID_WEIGHT", f"Invalid weight for {sym}: {w}")
                continue
            if sym not in ASSET_CATALOG:
                suitability_ok = False
                fail("SUITABILITY_AND_PERMISSIONS", "ERR_UNKNOWN_ASSET", f"Unknown asset '{sym}'.")
                continue
            if sym != "CASH" and w > 0.0:
                if sym in client.restricted_assets:
                    suitability_ok = False
                    fail(
                        "SUITABILITY_AND_PERMISSIONS",
                        "ERR_RESTRICTED_ASSET",
                        f"Allocated asset '{sym}' is restricted for client '{client.client_id}'.",
                    )
                elif sym not in client.permitted_assets:
                    suitability_ok = False
                    fail(
                        "SUITABILITY_AND_PERMISSIONS",
                        "ERR_UNPERMITTED_ASSET",
                        f"Allocated asset '{sym}' is not permitted for client '{client.client_id}'.",
                    )
                elif client.risk_tolerance not in ASSET_CATALOG[sym].allowed_tolerances:
                    suitability_ok = False
                    fail(
                        "SUITABILITY_AND_PERMISSIONS",
                        "ERR_UNSUITABLE_ASSET",
                        f"Asset '{sym}' is unsuitable for {client.risk_tolerance.value} tolerance.",
                    )

        for order in proposal.proposed_trades:
            sym = order.symbol
            if sym not in ASSET_CATALOG or sym == "CASH":
                suitability_ok = False
                fail("SUITABILITY_AND_PERMISSIONS", "ERR_INVALID_TRADE_ASSET", f"Invalid trade symbol '{sym}'.")
            elif sym in client.restricted_assets:
                suitability_ok = False
                fail(
                    "SUITABILITY_AND_PERMISSIONS",
                    "ERR_RESTRICTED_ASSET",
                    f"Trade symbol '{sym}' is restricted for client '{client.client_id}'.",
                )
            elif sym not in client.permitted_assets:
                suitability_ok = False
                fail(
                    "SUITABILITY_AND_PERMISSIONS",
                    "ERR_UNPERMITTED_ASSET",
                    f"Trade symbol '{sym}' is not permitted for client '{client.client_id}'.",
                )
            elif client.risk_tolerance not in ASSET_CATALOG[sym].allowed_tolerances:
                suitability_ok = False
                fail(
                    "SUITABILITY_AND_PERMISSIONS",
                    "ERR_UNSUITABLE_ASSET",
                    f"Trade symbol '{sym}' is unsuitable for {client.risk_tolerance.value} tolerance.",
                )

        if suitability_ok:
            checks_passed.append("SUITABILITY_AND_PERMISSIONS")

        tier_limits = RISK_TIER_LIMITS[client.risk_tolerance]
        max_risky_limit = min(client.max_risky_exposure, tier_limits["max_risky_exposure"])
        max_single_tgt = max((w for s, w in weights.items() if s != "CASH"), default=0.0)
        risky_tgt = sum(
            w
            for s, w in weights.items()
            if s != "CASH" and s in ASSET_CATALOG and ASSET_CATALOG[s].asset_class in RISKY_ASSET_CLASSES
        )
        cash_tgt = float(weights.get("CASH", 0.0))

        exposure_ok = True
        if max_single_tgt > client.max_asset_exposure + 1e-6:
            exposure_ok = False
            fail(
                "EXPOSURE_LIMITS",
                "ERR_MAX_SINGLE_EXPOSURE",
                f"Target single-asset exposure {max_single_tgt:.2%} exceeds {client.max_asset_exposure:.2%}.",
            )
        if risky_tgt > max_risky_limit + 1e-6:
            exposure_ok = False
            fail(
                "EXPOSURE_LIMITS",
                "ERR_MAX_RISKY_EXPOSURE",
                f"Target risky exposure {risky_tgt:.2%} exceeds {max_risky_limit:.2%}.",
            )
        if cash_tgt < client.min_cash_reserve - 1e-6:
            exposure_ok = False
            fail(
                "EXPOSURE_LIMITS",
                "ERR_MIN_CASH_RESERVE",
                f"Target cash {cash_tgt:.2%} is below min reserve {client.min_cash_reserve:.2%}.",
            )
        if exposure_ok:
            checks_passed.append("EXPOSURE_LIMITS")

        # 4. Trade validity, finite checks, metadata, and duplicate trade_id checks
        seen_trade_ids: set[str] = set()
        trades_valid = True
        for order in proposal.proposed_trades:
            if not (
                math.isfinite(order.quantity)
                and math.isfinite(order.unit_price)
                and math.isfinite(order.notional)
                and math.isfinite(order.fee_usd)
                and math.isfinite(order.slippage_usd)
            ) or order.quantity <= 0.0 or order.unit_price <= 0.0 or order.notional <= 0.0:
                trades_valid = False
                fail(
                    "TRADE_VALIDITY_AND_DUPLICATES",
                    "ERR_INVALID_TRADE_VALUES",
                    f"Trade '{order.trade_id}' has invalid or non-finite numeric fields.",
                )
            if (
                order.client_id != client.client_id
                or order.run_id != proposal.run_id
                or order.trade_date != as_of_date
            ):
                trades_valid = False
                fail(
                    "TRADE_VALIDITY_AND_DUPLICATES",
                    "ERR_TRADE_METADATA_MISMATCH",
                    f"Trade '{order.trade_id}' client/run/date does not match workflow.",
                )
            if order.trade_id in seen_trade_ids or db.has_transaction(order.trade_id):
                trades_valid = False
                fail(
                    "TRADE_VALIDITY_AND_DUPLICATES",
                    "ERR_DUPLICATE_TRADE_ID",
                    f"Duplicate trade_id '{order.trade_id}' detected.",
                )
            seen_trade_ids.add(order.trade_id)

        if trades_valid:
            checks_passed.append("TRADE_VALIDITY_AND_DUPLICATES")

        # 5. Available holdings for SELLs, available cash for BUYs, and post-trade weight consistency
        sim_holdings = dict(current_portfolio.holdings)
        sim_cash = float(current_portfolio.cash_balance)
        current_weights = current_portfolio.weights()

        sells = [t for t in proposal.proposed_trades if t.side == TradeSide.SELL]
        buys = [t for t in proposal.proposed_trades if t.side == TradeSide.BUY]

        holdings_ok = True
        for order in sells:
            held_qty = float(sim_holdings.get(order.symbol, 0.0))
            if order.quantity > held_qty + 1e-9:
                holdings_ok = False
                fail(
                    "AVAILABLE_HOLDINGS",
                    "ERR_INSUFFICIENT_HOLDINGS",
                    f"SELL {order.symbol} qty {order.quantity:.4f} exceeds held {held_qty:.4f}.",
                )
            else:
                sim_holdings[order.symbol] = max(0.0, held_qty - order.quantity)
                sim_cash += order.cash_impact

        if holdings_ok:
            checks_passed.append("AVAILABLE_HOLDINGS")

        cash_ok = True
        for order in buys:
            if sim_cash + order.cash_impact < -1e-6:
                cash_ok = False
                fail(
                    "AVAILABLE_CASH",
                    "ERR_INSUFFICIENT_CASH",
                    f"Insufficient cash ({sim_cash:.2f}) for BUY {order.symbol} "
                    f"requiring {-order.cash_impact:.2f}.",
                )
            else:
                sim_cash += order.cash_impact
                sim_holdings[order.symbol] = float(sim_holdings.get(order.symbol, 0.0)) + order.quantity

        if cash_ok:
            checks_passed.append("AVAILABLE_CASH")

        # Consistency between proposed trades and approved target weights + post-trade bounds
        consistency_ok = True
        for order in proposal.proposed_trades:
            tgt_w = float(weights.get(order.symbol, 0.0))
            cur_w = float(current_weights.get(order.symbol, 0.0))
            if order.side == TradeSide.BUY and (tgt_w <= 0.0 or tgt_w < cur_w - 1e-4):
                consistency_ok = False
                fail(
                    "TRADE_WEIGHT_CONSISTENCY",
                    "ERR_TRADE_DIRECTION_MISMATCH",
                    f"BUY {order.symbol} contradicts target weight {tgt_w:.2%} vs current {cur_w:.2%}.",
                )
            elif order.side == TradeSide.SELL and tgt_w > cur_w + 1e-4:
                consistency_ok = False
                fail(
                    "TRADE_WEIGHT_CONSISTENCY",
                    "ERR_TRADE_DIRECTION_MISMATCH",
                    f"SELL {order.symbol} contradicts target weight {tgt_w:.2%} vs current {cur_w:.2%}.",
                )

        if proposal.proposed_trades and holdings_ok and cash_ok:
            prices = current_portfolio.prices
            post_holdings_val = sum(
                qty * float(prices.get(sym, 0.0))
                for sym, qty in sim_holdings.items()
                if qty > 0.0
            )
            post_nav = max(0.0, sim_cash) + post_holdings_val
            if post_nav > 0.0:
                post_max_single = max(
                    (
                        (qty * float(prices.get(sym, 0.0))) / post_nav
                        for sym, qty in sim_holdings.items()
                        if qty > 0.0
                    ),
                    default=0.0,
                )
                post_risky = sum(
                    (qty * float(prices.get(sym, 0.0))) / post_nav
                    for sym, qty in sim_holdings.items()
                    if qty > 0.0
                    and sym in ASSET_CATALOG
                    and ASSET_CATALOG[sym].asset_class in RISKY_ASSET_CLASSES
                )
                post_cash_w = sim_cash / post_nav
                if post_max_single > client.max_asset_exposure + 1e-4:
                    consistency_ok = False
                    fail(
                        "TRADE_WEIGHT_CONSISTENCY",
                        "ERR_POST_TRADE_EXPOSURE_BREACH",
                        f"Post-trade single-asset weight {post_max_single:.2%} exceeds limit {client.max_asset_exposure:.2%}.",
                    )
                if post_risky > max_risky_limit + 1e-4:
                    consistency_ok = False
                    fail(
                        "TRADE_WEIGHT_CONSISTENCY",
                        "ERR_POST_TRADE_RISKY_BREACH",
                        f"Post-trade risky weight {post_risky:.2%} exceeds limit {max_risky_limit:.2%}.",
                    )
                if post_cash_w < client.min_cash_reserve - 5e-4:
                    consistency_ok = False
                    fail(
                        "TRADE_WEIGHT_CONSISTENCY",
                        "ERR_POST_TRADE_MIN_CASH_BREACH",
                        f"Post-trade cash weight {post_cash_w:.2%} below min reserve {client.min_cash_reserve:.2%}.",
                    )

        if consistency_ok:
            checks_passed.append("TRADE_WEIGHT_CONSISTENCY")

        approved = len(checks_failed) == 0
        approval_token = f"CMP-{uuid.uuid4().hex[:16].upper()}" if approved else None
        status = ComplianceStatus.APPROVED if approved else ComplianceStatus.REJECTED
        log_id = f"LOG-{uuid.uuid4().hex[:16].upper()}"
        details = (
            f"Compliance APPROVED for {client.client_id} on {as_of_date} "
            f"({len(proposal.proposed_trades)} proposed trades)."
            if approved
            else f"Compliance REJECTED for {client.client_id} on {as_of_date}: {'; '.join(reasons)}"
        )

        proposal_fingerprint = compute_proposal_fingerprint(proposal)
        trade_fingerprints = {
            t.trade_id: compute_trade_fingerprint(t) for t in proposal.proposed_trades
        }

        decision = ComplianceDecision(
            log_id=log_id,
            run_id=proposal.run_id,
            client_id=client.client_id,
            as_of_date=as_of_date,
            status=status,
            approved=approved,
            approval_token=approval_token,
            proposal_fingerprint=proposal_fingerprint,
            trade_fingerprints=trade_fingerprints,
            checks_passed=checks_passed,
            checks_failed=checks_failed,
            reason_codes=reason_codes,
            details=details,
            proposed_trade_ids=[t.trade_id for t in proposal.proposed_trades],
        )
        db.record_compliance_log(decision)
        return decision
