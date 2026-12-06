"""Portfolio Allocation Agent using Strategic Asset Allocation and deterministic regime tilts."""

from __future__ import annotations

import logging
import math
from typing import Optional

from src.core.allocation_constraints import project_weights_to_constraints
from src.core.config import (
    ASSET_CATALOG,
    COMMISSION_BPS,
    MIN_TRADE_NOTIONAL_USD,
    MIN_WEIGHT_DRIFT_TO_TRADE,
    QUANTITY_PRECISION,
    RISK_TIER_LIMITS,
    RISKY_ASSET_CLASSES,
    SLIPPAGE_BPS,
    TOTAL_COST_RATE,
)
from src.models.assets import MarketRegime, RiskTolerance, TradeSide, TradeStatus
from src.models.domain import (
    AllocationProposal,
    ClientProfile,
    MarketInsight,
    PortfolioState,
    TradeOrder,
)

log = logging.getLogger(__name__)

# Strategic Asset Allocation (SAA) baselines per risk tolerance (all sum to 1.00)
SAA_BASELINES: dict[RiskTolerance, dict[str, float]] = {
    RiskTolerance.CONSERVATIVE: {
        "SHY": 0.20,
        "IEF": 0.20,
        "TLT": 0.18,
        "SPY": 0.16,
        "EFA": 0.10,
        "GLD": 0.06,
        "CASH": 0.10,
    },
    RiskTolerance.MODERATE: {
        "SHY": 0.10,
        "IEF": 0.18,
        "TLT": 0.10,
        "SPY": 0.22,
        "EFA": 0.12,
        "QQQ": 0.12,
        "IWM": 0.05,
        "GLD": 0.04,
        "DBC": 0.02,
        "CASH": 0.05,
    },
    RiskTolerance.AGGRESSIVE: {
        "SHY": 0.04,
        "IEF": 0.08,
        "TLT": 0.04,
        "SPY": 0.26,
        "EFA": 0.14,
        "QQQ": 0.22,
        "IWM": 0.10,
        "GLD": 0.04,
        "DBC": 0.02,
        "BTC_PROXY": 0.04,
        "CASH": 0.02,
    },
}

# Deterministic multiplier applied to the risky-asset sleeve per market regime
REGIME_RISKY_MULTIPLIERS: dict[MarketRegime, float] = {
    MarketRegime.CALM_BULL: 1.08,
    MarketRegime.NORMAL: 1.00,
    MarketRegime.ELEVATED_VOL: 0.80,
    MarketRegime.HIGH_VOL_STRESS: 0.55,
}


class PortfolioAllocationAgent:
    """Computes regime-tilted, constraint-projected allocations and rebalance trades."""

    def __init__(
        self,
        min_trade_notional: float = MIN_TRADE_NOTIONAL_USD,
        min_weight_drift: float = MIN_WEIGHT_DRIFT_TO_TRADE,
        enable_regime_tilts: bool = True,
    ) -> None:
        self.min_trade_notional = float(min_trade_notional)
        self.min_weight_drift = float(min_weight_drift)
        self.enable_regime_tilts = bool(enable_regime_tilts)

    def _apply_regime_tilt(
        self,
        baseline: dict[str, float],
        regime: MarketRegime,
        client: ClientProfile,
    ) -> dict[str, float]:
        """Deterministically tilt baseline SAA weights according to market regime."""
        multiplier = REGIME_RISKY_MULTIPLIERS[regime]
        tilted = dict(baseline)

        risky_keys = [
            sym
            for sym in tilted
            if sym != "CASH"
            and sym in client.permitted_assets
            and sym not in client.restricted_assets
            and ASSET_CATALOG[sym].asset_class in RISKY_ASSET_CLASSES
        ]
        if not risky_keys:
            return tilted

        risky_before = sum(tilted[k] for k in risky_keys)
        if risky_before <= 1e-12:
            return tilted

        if multiplier < 1.0:
            # Defensive trim: shift trimmed risky weight into SHY, IEF, and CASH
            for k in risky_keys:
                tilted[k] = tilted[k] * multiplier
            freed = risky_before - sum(tilted[k] for k in risky_keys)
            tilted["SHY"] = tilted.get("SHY", 0.0) + 0.50 * freed
            tilted["IEF"] = tilted.get("IEF", 0.0) + 0.20 * freed
            tilted["CASH"] = tilted.get("CASH", 0.0) + 0.30 * freed
        elif multiplier > 1.0:
            # Modest expansion: increase risky sleeve up to client.max_risky_exposure
            target_risky = min(client.max_risky_exposure, risky_before * multiplier)
            needed = max(0.0, target_risky - risky_before)
            available_shy = max(0.0, tilted.get("SHY", 0.0) - 0.02)
            available_cash = max(0.0, tilted.get("CASH", 0.0) - client.min_cash_reserve)
            funded = min(needed, available_shy + available_cash)
            if funded > 1e-9:
                shy_take = min(available_shy, funded * 0.75)
                cash_take = min(available_cash, funded - shy_take)
                actual_funded = shy_take + cash_take
                tilted["SHY"] = tilted.get("SHY", 0.0) - shy_take
                tilted["CASH"] = tilted.get("CASH", 0.0) - cash_take
                scale = (risky_before + actual_funded) / risky_before
                for k in risky_keys:
                    tilted[k] = tilted[k] * scale

        return tilted

    def compute_target_weights(
        self,
        client: ClientProfile,
        market_insight: MarketInsight,
    ) -> dict[str, float]:
        """Compute feasible target weights summing to 1.0 (including CASH)."""
        baseline = dict(SAA_BASELINES[client.risk_tolerance])

        # Ensure every permitted non-restricted asset has a non-zero seed weight
        # in case a client restricts many baseline symbols.
        permitted_investable = [
            sym
            for sym in client.permitted_assets
            if sym != "CASH" and sym not in client.restricted_assets
        ]
        for sym in permitted_investable:
            baseline.setdefault(sym, 0.02)

        target_input = (
            self._apply_regime_tilt(baseline, market_insight.regime_id, client)
            if self.enable_regime_tilts
            else baseline
        )
        return project_weights_to_constraints(target_input, client)

    def _build_rebalance_trades(
        self,
        *,
        run_id: str,
        rebalance_id: str,
        client: ClientProfile,
        current_portfolio: PortfolioState,
        target_weights: dict[str, float],
    ) -> list[TradeOrder]:
        """Convert target weights into cash-safe SELL-then-BUY TradeOrders."""
        nav = current_portfolio.total_nav()
        if nav <= 0.0:
            return []

        current_weights = current_portfolio.weights()
        prices = current_portfolio.prices
        all_symbols = sorted(
            (set(target_weights.keys()) | set(current_portfolio.holdings.keys())) - {"CASH"}
        )

        tier_limits = RISK_TIER_LIMITS[client.risk_tolerance]
        max_risky_limit = min(client.max_risky_exposure, float(tier_limits["max_risky_exposure"]))
        current_risky_w = sum(
            float(current_weights.get(s, 0.0))
            for s in all_symbols
            if ASSET_CATALOG[s].asset_class in RISKY_ASSET_CLASSES
        )
        risky_over_cap = current_risky_w > max_risky_limit - 5e-4
        cash_under_reserve = float(current_weights.get("CASH", 0.0)) < client.min_cash_reserve + 5e-4

        sells: list[TradeOrder] = []
        raw_buys: list[tuple[str, float, float]] = []  # (symbol, target_notional, price)

        qty_factor = 10 ** QUANTITY_PRECISION
        for sym in all_symbols:
            price = prices.get(sym)
            if price is None or price <= 0.0:
                raise KeyError(f"Missing positive market price for '{sym}' during rebalance.")

            cur_qty = float(current_portfolio.holdings.get(sym, 0.0))
            cur_val = cur_qty * price
            tgt_w = float(target_weights.get(sym, 0.0))
            cur_w = float(current_weights.get(sym, 0.0))
            tgt_val = nav * tgt_w
            delta_val = tgt_val - cur_val

            # Force full liquidation on exit, and always trim holdings that drifted above limits
            is_exit = tgt_w == 0.0 and cur_qty > 0.0
            must_trim_cap = (
                cur_w > client.max_asset_exposure - 1e-4
                or (risky_over_cap and ASSET_CATALOG[sym].asset_class in RISKY_ASSET_CLASSES)
                or cash_under_reserve
            ) and delta_val < -1.0

            if not is_exit and not must_trim_cap and (
                abs(delta_val) < self.min_trade_notional
                or abs(tgt_w - cur_w) < self.min_weight_drift
            ):
                continue

            if delta_val < 0.0:
                raw_sell_qty = abs(delta_val) / price
                if must_trim_cap:
                    qty = min(cur_qty, math.ceil(raw_sell_qty * qty_factor) / qty_factor)
                else:
                    qty = min(cur_qty, round(raw_sell_qty, QUANTITY_PRECISION))
                if qty <= 0.0:
                    continue
                notional = round(qty * price, 4)
                if notional < self.min_trade_notional and not is_exit and not must_trim_cap:
                    continue
                fee = round(notional * (COMMISSION_BPS / 10_000.0), 4)
                slip = round(notional * (SLIPPAGE_BPS / 10_000.0), 4)
                sells.append(
                    TradeOrder(
                        trade_id=f"{run_id}_{rebalance_id}_{client.client_id}_{sym}_SELL",
                        run_id=run_id,
                        client_id=client.client_id,
                        trade_date=current_portfolio.as_of_date,
                        symbol=sym,
                        side=TradeSide.SELL,
                        quantity=qty,
                        unit_price=price,
                        notional=notional,
                        fee_usd=fee,
                        slippage_usd=slip,
                        status=TradeStatus.PROPOSED,
                        reason=f"Rebalance SELL toward target weight {tgt_w:.2%}",
                    )
                )
            elif delta_val > 0.0:
                raw_buys.append((sym, delta_val, price))

        # Compute cash available after SELLs and verify min_cash_reserve budget
        projected_cash = current_portfolio.cash_balance + sum(s.cash_impact for s in sells)
        spendable_cash = max(0.0, projected_cash - (nav * client.min_cash_reserve))

        desired_buy_gross = sum(val * (1.0 + TOTAL_COST_RATE) for _, val, _ in raw_buys)
        buy_scale = 1.0
        if desired_buy_gross > spendable_cash and desired_buy_gross > 1e-9:
            buy_scale = max(0.0, (spendable_cash * 0.999) / desired_buy_gross)

        buys: list[TradeOrder] = []
        qty_factor = 10 ** QUANTITY_PRECISION
        for sym, delta_val, price in raw_buys:
            # Trim slightly by TOTAL_COST_RATE and floor quantity so fee drag on NAV
            # never pushes post-trade weight above max_asset_exposure.
            scaled_val = delta_val * buy_scale * (1.0 - TOTAL_COST_RATE)
            if scaled_val < self.min_trade_notional:
                continue
            qty = math.floor((scaled_val / price) * qty_factor) / qty_factor
            if qty <= 0.0:
                continue
            notional = round(qty * price, 4)
            fee = round(notional * (COMMISSION_BPS / 10_000.0), 4)
            slip = round(notional * (SLIPPAGE_BPS / 10_000.0), 4)
            if notional + fee + slip > spendable_cash + 1e-6:
                continue
            spendable_cash -= notional + fee + slip
            tgt_w = float(target_weights.get(sym, 0.0))
            buys.append(
                TradeOrder(
                    trade_id=f"{run_id}_{rebalance_id}_{client.client_id}_{sym}_BUY",
                    run_id=run_id,
                    client_id=client.client_id,
                    trade_date=current_portfolio.as_of_date,
                    symbol=sym,
                    side=TradeSide.BUY,
                    quantity=qty,
                    unit_price=price,
                    notional=notional,
                    fee_usd=fee,
                    slippage_usd=slip,
                    status=TradeStatus.PROPOSED,
                    reason=f"Rebalance BUY toward target weight {tgt_w:.2%}",
                )
            )

        return self._reconcile_post_trade_limits(
            run_id=run_id,
            rebalance_id=rebalance_id,
            client=client,
            current_portfolio=current_portfolio,
            target_weights=target_weights,
            sells=sells,
            buys=buys,
            max_risky_limit=max_risky_limit,
        )

    def _reconcile_post_trade_limits(
        self,
        *,
        run_id: str,
        rebalance_id: str,
        client: ClientProfile,
        current_portfolio: PortfolioState,
        target_weights: dict[str, float],
        sells: list[TradeOrder],
        buys: list[TradeOrder],
        max_risky_limit: float,
    ) -> list[TradeOrder]:
        """Ensure post-trade portfolio after rounding/costs satisfies risky and cash caps."""
        prices = current_portfolio.prices
        sim_holdings = dict(current_portfolio.holdings)
        sim_cash = float(current_portfolio.cash_balance)
        current_weights = current_portfolio.weights()

        active_sells = list(sells)
        active_buys = list(buys)

        def _compute_post_state() -> tuple[float, float, float, float]:
            holdings = dict(current_portfolio.holdings)
            cash = float(current_portfolio.cash_balance)
            for s in active_sells:
                holdings[s.symbol] = max(0.0, float(holdings.get(s.symbol, 0.0)) - s.quantity)
                cash += s.cash_impact
            for b in active_buys:
                holdings[b.symbol] = float(holdings.get(b.symbol, 0.0)) + b.quantity
                cash += b.cash_impact
            hold_val = sum(q * float(prices.get(sym, 0.0)) for sym, q in holdings.items() if q > 0.0)
            post_nav = max(0.0, cash) + hold_val
            if post_nav <= 0.0:
                return 0.0, 0.0, 0.0, 0.0
            risky_w = sum(
                (q * float(prices.get(sym, 0.0))) / post_nav
                for sym, q in holdings.items()
                if q > 0.0 and ASSET_CATALOG[sym].asset_class in RISKY_ASSET_CLASSES
            )
            max_single = max(
                ((q * float(prices.get(sym, 0.0))) / post_nav for sym, q in holdings.items() if q > 0.0),
                default=0.0,
            )
            cash_w = cash / post_nav
            return post_nav, risky_w, max_single, cash_w

        # Step 1: Drop BUYs (most discretionary first) if post-trade risky, single-asset, or cash limits fail
        while active_buys:
            _, post_risky, post_single, post_cash_w = _compute_post_state()
            if (
                post_risky <= max_risky_limit + 1e-5
                and post_single <= client.max_asset_exposure + 1e-5
                and post_cash_w >= client.min_cash_reserve - 1e-5
            ):
                break
            # Prefer dropping a risky BUY when risky exposure is slightly over cap
            drop_idx = len(active_buys) - 1
            if post_risky > max_risky_limit + 1e-5:
                risky_buy_idxs = [
                    i
                    for i, b in enumerate(active_buys)
                    if ASSET_CATALOG[b.symbol].asset_class in RISKY_ASSET_CLASSES
                ]
                if risky_buy_idxs:
                    drop_idx = risky_buy_idxs[-1]
            active_buys.pop(drop_idx)

        # Step 2: If post-trade risky/cash limit is STILL slightly tight due to skipped small SELLs,
        #         issue a trim SELL on held overweight asset(s) where tgt_w <= cur_w.
        post_nav, post_risky, _, post_cash_w = _compute_post_state()
        if post_nav > 0.0 and (
            post_risky > max_risky_limit + 1e-5 or post_cash_w < client.min_cash_reserve - 1e-5
        ):
            qty_factor = 10 ** QUANTITY_PRECISION
            sold_symbols = {s.symbol for s in active_sells}
            bought_symbols = {b.symbol for b in active_buys}
            for sym in sorted(current_portfolio.holdings.keys()):
                if sym == "CASH" or sym in sold_symbols or sym in bought_symbols:
                    continue
                cur_qty = float(current_portfolio.holdings.get(sym, 0.0))
                if cur_qty <= 0.0:
                    continue
                price = float(prices[sym])
                tgt_w = float(target_weights.get(sym, 0.0))
                cur_w = float(current_weights.get(sym, 0.0))
                if tgt_w > cur_w + 1e-4:
                    continue

                excess_usd = 0.0
                if (
                    post_risky > max_risky_limit + 1e-5
                    and ASSET_CATALOG[sym].asset_class in RISKY_ASSET_CLASSES
                ):
                    excess_usd = max(excess_usd, (post_risky - max_risky_limit + 2e-4) * post_nav)
                if post_cash_w < client.min_cash_reserve - 1e-5:
                    excess_usd = max(
                        excess_usd, (client.min_cash_reserve - post_cash_w + 2e-4) * post_nav
                    )
                if excess_usd <= 1.0:
                    continue

                sell_qty = min(cur_qty, math.ceil((excess_usd / price) * qty_factor) / qty_factor)
                if sell_qty <= 0.0:
                    continue
                notional = round(sell_qty * price, 4)
                if notional <= 0.0:
                    continue
                fee = round(notional * (COMMISSION_BPS / 10_000.0), 4)
                slip = round(notional * (SLIPPAGE_BPS / 10_000.0), 4)
                active_sells.append(
                    TradeOrder(
                        trade_id=f"{run_id}_{rebalance_id}_{client.client_id}_{sym}_SELL",
                        run_id=run_id,
                        client_id=client.client_id,
                        trade_date=current_portfolio.as_of_date,
                        symbol=sym,
                        side=TradeSide.SELL,
                        quantity=sell_qty,
                        unit_price=price,
                        notional=notional,
                        fee_usd=fee,
                        slippage_usd=slip,
                        status=TradeStatus.PROPOSED,
                        reason=f"Compliance limit trim SELL toward {tgt_w:.2%}",
                    )
                )
                post_nav, post_risky, _, post_cash_w = _compute_post_state()
                if (
                    post_risky <= max_risky_limit + 1e-5
                    and post_cash_w >= client.min_cash_reserve - 1e-5
                ):
                    break

        return active_sells + active_buys

    def propose(
        self,
        *,
        run_id: str,
        rebalance_id: str,
        client: ClientProfile,
        market_insight: MarketInsight,
        current_portfolio: Optional[PortfolioState] = None,
    ) -> AllocationProposal:
        """Generate a validated AllocationProposal for a client."""
        target_weights = self.compute_target_weights(client, market_insight)

        trades: list[TradeOrder] = []
        if current_portfolio is not None:
            if current_portfolio.client_id != client.client_id:
                raise ValueError(
                    f"Portfolio client_id '{current_portfolio.client_id}' does not match "
                    f"client '{client.client_id}'."
                )
            trades = self._build_rebalance_trades(
                run_id=run_id,
                rebalance_id=rebalance_id,
                client=client,
                current_portfolio=current_portfolio,
                target_weights=target_weights,
            )

        if self.enable_regime_tilts:
            rationale = (
                f"{client.risk_tolerance.value} SAA tilted for regime "
                f"'{market_insight.regime_label}' (conf={market_insight.confidence:.2f})."
            )
        else:
            rationale = (
                f"{client.risk_tolerance.value} Static SAA baseline (no regime tilt; "
                f"observed '{market_insight.regime_label}')."
            )
        log.debug("Client %s allocation rationale: %s", client.client_id, rationale)

        return AllocationProposal(
            run_id=run_id,
            rebalance_id=rebalance_id,
            client_id=client.client_id,
            as_of_date=market_insight.as_of_date,
            target_weights=target_weights,
            proposed_trades=trades,
            rationale=rationale,
        )
