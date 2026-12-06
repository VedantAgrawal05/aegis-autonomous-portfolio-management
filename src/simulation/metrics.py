"""Quantitative performance, risk, drift, and invariant metrics for AEGIS simulations."""

from __future__ import annotations

import math
from datetime import date
from typing import Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field

from src.core.config import ASSET_CATALOG, RISK_TIER_LIMITS, TRADING_DAYS_PER_YEAR
from src.models.assets import RiskTolerance, TradeStatus
from src.models.domain import (
    ClientProfile,
    ComplianceDecision,
    PortfolioSnapshot,
    TradeOrder,
    WorkflowAuditRecord,
)
from src.utils.finance_math import compute_exposure_and_concentration

# Explicit annual risk-free rate assumption used in Sharpe ratio calculations.
RISK_FREE_RATE_ANNUAL = 0.0

# Numerical tolerance for monitoring passive market-driven exposure drift between
# 21-trading-day scheduled rebalances: 0.1 percentage point = 0.001 portfolio weight.
EXPOSURE_DRIFT_TOLERANCE = 0.001


class ClientExposureDriftSummary(BaseModel):
    """Daily market-driven exposure drift statistics for one client across snapshots.

    Post-rebalance allocations are enforced independently by Allocation, Risk, and
    Compliance agents. Between scheduled 21-trading-day rebalances, market price movements
    can push realized asset weights above single-asset or risky ceilings or dilute cash
    below `min_cash_reserve`; this summary records those excursions without reclassifying
    passive market drift as a trade-time compliance breach or unauthorized trade.
    """

    client_id: str
    risk_tolerance: RiskTolerance
    snapshots_evaluated: int
    single_asset_drift_count: int = 0
    risky_exposure_drift_count: int = 0
    min_cash_drift_count: int = 0
    total_drift_snapshots: int = 0
    max_single_asset_excess: float = 0.0
    max_single_asset_excess_date: Optional[date] = None
    max_risky_excess: float = 0.0
    max_risky_excess_date: Optional[date] = None
    max_cash_shortfall: float = 0.0
    max_cash_shortfall_date: Optional[date] = None


class TierExposureDriftSummary(BaseModel):
    """Risk-tier breakdown of passive between-rebalance market-driven exposure drift."""

    risk_tolerance: RiskTolerance
    num_clients: int
    clients_with_drift: int
    single_asset_drift_count: int
    risky_exposure_drift_count: int
    min_cash_drift_count: int
    total_drift_snapshots: int
    max_single_asset_excess: float
    max_single_asset_excess_date: Optional[date] = None
    max_single_asset_excess_client_id: Optional[str] = None
    max_risky_excess: float
    max_risky_excess_date: Optional[date] = None
    max_risky_excess_client_id: Optional[str] = None
    max_cash_shortfall: float
    max_cash_shortfall_date: Optional[date] = None
    max_cash_shortfall_client_id: Optional[str] = None


class ExposureDriftSummary(BaseModel):
    """Aggregate cohort statistics for daily market-driven exposure drift across snapshots."""

    tolerance: float = EXPOSURE_DRIFT_TOLERANCE
    total_snapshots_evaluated: int
    single_asset_drift_count: int
    risky_exposure_drift_count: int
    min_cash_drift_count: int
    total_drift_snapshots: int
    max_single_asset_excess: float
    max_single_asset_excess_date: Optional[date] = None
    max_single_asset_excess_client_id: Optional[str] = None
    max_risky_excess: float
    max_risky_excess_date: Optional[date] = None
    max_risky_excess_client_id: Optional[str] = None
    max_cash_shortfall: float
    max_cash_shortfall_date: Optional[date] = None
    max_cash_shortfall_client_id: Optional[str] = None
    tier_breakdown: dict[str, TierExposureDriftSummary] = Field(default_factory=dict)
    methodology_note: str = (
        "Exposure constraints are strictly enforced on proposed and executed post-rebalance "
        "portfolios by Allocation, Risk Management, and Compliance agents. Between scheduled "
        "21-trading-day rebalances, market price appreciation/depreciation can cause passive "
        "weight drift; this monitor tracks every daily snapshot against client-specific limits "
        "using a 0.1 percentage point (0.001) numerical tolerance without triggering daily "
        "rebalances or conflating market drift with trade-time compliance breaches."
    )


class ClientPerformanceMetrics(BaseModel):
    """Per-client performance, trading, drift, and governance summary over a simulation run."""

    client_id: str
    risk_tolerance: RiskTolerance
    strategy: str
    run_id: str
    initial_capital: float
    ending_nav: float
    total_return: float
    annualized_return: float
    annualized_volatility: float  # Realized full-horizon annualized sample vol (distinct from RiskAgent 60d cov vol)
    sharpe_ratio: float
    max_drawdown: float
    turnover: float
    annualized_turnover: float
    total_traded_notional_usd: float
    total_transaction_costs: float
    executed_trades_count: int
    rejected_trades_count: int
    compliance_breaches_count: int
    risk_rejections_count: int
    drawdown_breaches_count: int
    unsuitable_trades_executed: int
    rebalances_attempted: int
    rebalances_executed: int
    snapshot_count: int
    exposure_drift: Optional[ClientExposureDriftSummary] = None


class TierPerformanceSummary(BaseModel):
    """Tier-level equal-weighted summary statistics."""

    risk_tolerance: RiskTolerance
    num_clients: int
    mean_total_return: float
    mean_annualized_return: float
    mean_annualized_volatility: float
    mean_sharpe_ratio: float
    mean_max_drawdown: float
    worst_max_drawdown: float
    mean_turnover: float
    total_transaction_costs: float
    total_executed_trades: int
    total_risk_rejections: int
    total_drawdown_breaches: int


class AggregatePerformanceMetrics(BaseModel):
    """Aggregate 50-client portfolio, drift, and compliance performance summary."""

    run_id: str
    strategy: str
    num_clients: int
    num_trading_days: int
    start_date: date
    end_date: date
    risk_free_rate: float = RISK_FREE_RATE_ANNUAL
    total_initial_aum: float
    total_ending_aum: float
    aum_weighted_total_return: float
    aum_weighted_annualized_return: float
    mean_total_return: float
    median_total_return: float
    mean_annualized_return: float
    mean_annualized_volatility: float
    mean_sharpe_ratio: float
    median_sharpe_ratio: float
    worst_max_drawdown: float
    mean_max_drawdown: float
    mean_turnover: float
    total_traded_notional_usd: float
    total_transaction_costs: float
    total_executed_trades: int
    total_rejected_trades: int
    total_compliance_breaches: int
    total_risk_rejections: int
    total_drawdown_breaches: int
    total_unsuitable_trades_executed: int
    invariant_violations: int = 0
    tier_breakdown: dict[str, TierPerformanceSummary] = Field(default_factory=dict)
    exposure_drift: Optional[ExposureDriftSummary] = None
    volatility_methodology_note: str = (
        "Volatility metrics are kept strictly distinct: (1) PortfolioSnapshot.rolling_volatility "
        "is the 20-trading-day trailing realized sample volatility of portfolio daily returns; "
        "(2) RiskAssessment.estimated_portfolio_vol is the forward-looking 60-trading-day causal "
        "asset-covariance volatility evaluated on rebalance dates by RiskManagementAgent; "
        "(3) AggregatePerformanceMetrics.mean_annualized_volatility is the full-horizon "
        "realized daily-return volatility. Their counters are never combined."
    )


class BenchmarkComparisonSummary(BaseModel):
    """Structured side-by-side comparison between AEGIS and a baseline strategy."""

    aegis_run_id: str
    baseline_run_id: str
    aegis_metrics: AggregatePerformanceMetrics
    baseline_metrics: AggregatePerformanceMetrics
    delta_mean_total_return: float
    delta_aum_total_return: float
    delta_mean_annualized_return: float
    delta_mean_volatility: float
    delta_mean_sharpe_ratio: float
    delta_mean_max_drawdown: float
    delta_worst_max_drawdown: float
    delta_mean_turnover: float
    delta_total_transaction_costs: float
    notes: str = (
        "Evaluated under identical synthetic market data, 50 client mandates, "
        "21-day rebalance schedule, and identical linear transaction cost assumptions: "
        "5 bps commission + 5 bps slippage = 10 bps combined per one-way executed trade "
        "(approximately 20 bps for a full buy/sell round trip across both legs). "
        "Results apply only to synthetic data."
    )


def _is_unsuitable_trade(client: ClientProfile, order: TradeOrder) -> bool:
    asset = ASSET_CATALOG.get(order.symbol)
    if asset is None or order.symbol == "CASH":
        return True
    if order.symbol in client.restricted_assets:
        return True
    if order.symbol not in client.permitted_assets:
        return True
    if client.risk_tolerance not in asset.allowed_tolerances:
        return True
    return False


def compute_client_exposure_drift(
    client: ClientProfile,
    snapshots: Sequence[PortfolioSnapshot],
    *,
    drift_tolerance: float = EXPOSURE_DRIFT_TOLERANCE,
) -> ClientExposureDriftSummary:
    """Monitor daily snapshots for market-driven drift past client limits without mutating state."""
    tier_limits = RISK_TIER_LIMITS[client.risk_tolerance]
    effective_max_risky = min(
        float(client.max_risky_exposure), float(tier_limits["max_risky_exposure"])
    )
    single_limit = float(client.max_asset_exposure)
    min_cash = float(client.min_cash_reserve)

    single_count = 0
    risky_count = 0
    cash_count = 0
    total_drift_snaps = 0

    max_single_excess = 0.0
    max_single_date: Optional[date] = None
    max_risky_excess = 0.0
    max_risky_date: Optional[date] = None
    max_cash_shortfall = 0.0
    max_cash_date: Optional[date] = None

    ordered = sorted(snapshots, key=lambda s: s.snapshot_date)
    for snap in ordered:
        exp = compute_exposure_and_concentration(snap.weights)
        single_excess = exp["max_single_weight"] - single_limit
        risky_excess = exp["risky_exposure"] - effective_max_risky
        cash_shortfall = min_cash - exp["cash_weight"]

        snap_drifted = False
        if single_excess > drift_tolerance:
            single_count += 1
            snap_drifted = True
            if single_excess > max_single_excess:
                max_single_excess = float(single_excess)
                max_single_date = snap.snapshot_date

        if risky_excess > drift_tolerance:
            risky_count += 1
            snap_drifted = True
            if risky_excess > max_risky_excess:
                max_risky_excess = float(risky_excess)
                max_risky_date = snap.snapshot_date

        if cash_shortfall > drift_tolerance:
            cash_count += 1
            snap_drifted = True
            if cash_shortfall > max_cash_shortfall:
                max_cash_shortfall = float(cash_shortfall)
                max_cash_date = snap.snapshot_date

        if snap_drifted:
            total_drift_snaps += 1

    return ClientExposureDriftSummary(
        client_id=client.client_id,
        risk_tolerance=client.risk_tolerance,
        snapshots_evaluated=len(ordered),
        single_asset_drift_count=single_count,
        risky_exposure_drift_count=risky_count,
        min_cash_drift_count=cash_count,
        total_drift_snapshots=total_drift_snaps,
        max_single_asset_excess=max_single_excess,
        max_single_asset_excess_date=max_single_date,
        max_risky_excess=max_risky_excess,
        max_risky_excess_date=max_risky_date,
        max_cash_shortfall=max_cash_shortfall,
        max_cash_shortfall_date=max_cash_date,
    )


def aggregate_exposure_drift(
    client_drifts: Sequence[ClientExposureDriftSummary],
    *,
    drift_tolerance: float = EXPOSURE_DRIFT_TOLERANCE,
) -> ExposureDriftSummary:
    """Aggregate per-client exposure drift summaries into cohort and tier totals."""
    total_snaps = sum(d.snapshots_evaluated for d in client_drifts)
    single_total = sum(d.single_asset_drift_count for d in client_drifts)
    risky_total = sum(d.risky_exposure_drift_count for d in client_drifts)
    cash_total = sum(d.min_cash_drift_count for d in client_drifts)
    drift_snaps_total = sum(d.total_drift_snapshots for d in client_drifts)

    def _max_excursion(
        items: Sequence[ClientExposureDriftSummary], val_attr: str, date_attr: str
    ) -> tuple[float, Optional[date], Optional[str]]:
        best_val = 0.0
        best_date: Optional[date] = None
        best_cid: Optional[str] = None
        for item in items:
            val = float(getattr(item, val_attr))
            dt = getattr(item, date_attr)
            if val > best_val and dt is not None:
                best_val = val
                best_date = dt
                best_cid = item.client_id
        return best_val, best_date, best_cid

    max_s_val, max_s_date, max_s_cid = _max_excursion(
        client_drifts, "max_single_asset_excess", "max_single_asset_excess_date"
    )
    max_r_val, max_r_date, max_r_cid = _max_excursion(
        client_drifts, "max_risky_excess", "max_risky_excess_date"
    )
    max_c_val, max_c_date, max_c_cid = _max_excursion(
        client_drifts, "max_cash_shortfall", "max_cash_shortfall_date"
    )

    tier_breakdown: dict[str, TierExposureDriftSummary] = {}
    for tier in RiskTolerance:
        subset = [d for d in client_drifts if d.risk_tolerance == tier]
        if not subset:
            continue
        ts_val, ts_date, ts_cid = _max_excursion(
            subset, "max_single_asset_excess", "max_single_asset_excess_date"
        )
        tr_val, tr_date, tr_cid = _max_excursion(
            subset, "max_risky_excess", "max_risky_excess_date"
        )
        tc_val, tc_date, tc_cid = _max_excursion(
            subset, "max_cash_shortfall", "max_cash_shortfall_date"
        )
        tier_breakdown[tier.value] = TierExposureDriftSummary(
            risk_tolerance=tier,
            num_clients=len(subset),
            clients_with_drift=sum(1 for d in subset if d.total_drift_snapshots > 0),
            single_asset_drift_count=sum(d.single_asset_drift_count for d in subset),
            risky_exposure_drift_count=sum(d.risky_exposure_drift_count for d in subset),
            min_cash_drift_count=sum(d.min_cash_drift_count for d in subset),
            total_drift_snapshots=sum(d.total_drift_snapshots for d in subset),
            max_single_asset_excess=ts_val,
            max_single_asset_excess_date=ts_date,
            max_single_asset_excess_client_id=ts_cid,
            max_risky_excess=tr_val,
            max_risky_excess_date=tr_date,
            max_risky_excess_client_id=tr_cid,
            max_cash_shortfall=tc_val,
            max_cash_shortfall_date=tc_date,
            max_cash_shortfall_client_id=tc_cid,
        )

    return ExposureDriftSummary(
        tolerance=drift_tolerance,
        total_snapshots_evaluated=total_snaps,
        single_asset_drift_count=single_total,
        risky_exposure_drift_count=risky_total,
        min_cash_drift_count=cash_total,
        total_drift_snapshots=drift_snaps_total,
        max_single_asset_excess=max_s_val,
        max_single_asset_excess_date=max_s_date,
        max_single_asset_excess_client_id=max_s_cid,
        max_risky_excess=max_r_val,
        max_risky_excess_date=max_r_date,
        max_risky_excess_client_id=max_r_cid,
        max_cash_shortfall=max_c_val,
        max_cash_shortfall_date=max_c_date,
        max_cash_shortfall_client_id=max_c_cid,
        tier_breakdown=tier_breakdown,
    )


def compute_exposure_drift_summary(
    clients_by_id: dict[str, ClientProfile],
    snapshots: Sequence[PortfolioSnapshot],
    *,
    drift_tolerance: float = EXPOSURE_DRIFT_TOLERANCE,
) -> tuple[ExposureDriftSummary, dict[str, ClientExposureDriftSummary]]:
    """Evaluate daily exposure drift across all snapshots without altering portfolios or trades."""
    snaps_by_client: dict[str, list[PortfolioSnapshot]] = {cid: [] for cid in clients_by_id}
    for snap in snapshots:
        if snap.client_id in snaps_by_client:
            snaps_by_client[snap.client_id].append(snap)

    per_client: dict[str, ClientExposureDriftSummary] = {}
    for cid, client in clients_by_id.items():
        per_client[cid] = compute_client_exposure_drift(
            client,
            snaps_by_client[cid],
            drift_tolerance=drift_tolerance,
        )

    agg_summary = aggregate_exposure_drift(
        list(per_client.values()),
        drift_tolerance=drift_tolerance,
    )
    return agg_summary, per_client


def compute_client_metrics(
    *,
    client: ClientProfile,
    strategy: str,
    run_id: str,
    snapshots: Sequence[PortfolioSnapshot],
    transactions: Sequence[TradeOrder],
    compliance_logs: Sequence[ComplianceDecision],
    workflow_audits: Sequence[WorkflowAuditRecord],
    annual_risk_free_rate: float = RISK_FREE_RATE_ANNUAL,
    drift_tolerance: float = EXPOSURE_DRIFT_TOLERANCE,
    precomputed_drift: Optional[ClientExposureDriftSummary] = None,
) -> ClientPerformanceMetrics:
    """Compute complete performance, cost, turnover, drift, and governance metrics for one client."""
    ordered_snaps = sorted(snapshots, key=lambda s: s.snapshot_date)
    initial_cap = float(client.initial_capital)
    n_days = len(ordered_snaps)

    if n_days == 0 or initial_cap <= 0.0:
        ending_nav = initial_cap
        total_ret = 0.0
        ann_ret = 0.0
        ann_vol = 0.0
        sharpe = 0.0
        max_dd = 0.0
        avg_nav = initial_cap
    else:
        ending_nav = float(ordered_snaps[-1].total_nav)
        total_ret = (ending_nav - initial_cap) / initial_cap
        if ending_nav <= 0.0:
            ann_ret = -1.0
        else:
            ann_ret = (ending_nav / initial_cap) ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0

        daily_rets = [
            float(s.daily_return)
            for s in ordered_snaps
            if math.isfinite(float(s.daily_return))
        ]
        if len(daily_rets) >= 2:
            ann_vol = float(np.std(daily_rets, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        else:
            ann_vol = 0.0

        if len(daily_rets) >= 2 and ann_vol > 1e-12:
            daily_rf = (1.0 + annual_risk_free_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
            ann_excess = (float(np.mean(daily_rets)) - daily_rf) * TRADING_DAYS_PER_YEAR
            sharpe = float(ann_excess / ann_vol)
        else:
            sharpe = 0.0

        max_dd = min((float(s.drawdown) for s in ordered_snaps), default=0.0)
        avg_nav = float(np.mean([float(s.total_nav) for s in ordered_snaps]))

    executed = [t for t in transactions if t.status == TradeStatus.EXECUTED]
    executed_ids = {t.trade_id for t in executed}
    rejected_tx_ids = {t.trade_id for t in transactions if t.status == TradeStatus.REJECTED}

    unexecuted_proposed_ids: set[str] = set()
    for audit in workflow_audits:
        if audit.execution_status not in {"EXECUTED", "NO_TRADES"}:
            for tid in audit.proposed_trade_ids:
                if tid not in executed_ids:
                    unexecuted_proposed_ids.add(tid)

    total_notional = sum(float(t.notional) for t in executed)
    total_costs = sum(float(t.total_transaction_cost) for t in executed)
    turnover = (total_notional / avg_nav) if avg_nav > 1e-12 else 0.0
    ann_turnover = (
        turnover * (TRADING_DAYS_PER_YEAR / n_days)
        if n_days > 0 and math.isfinite(turnover)
        else 0.0
    )

    compliance_breaches = sum(1 for c in compliance_logs if not c.approved)
    risk_rejections = sum(1 for a in workflow_audits if a.risk_approved is False)
    drawdown_breaches = sum(
        1
        for a in workflow_audits
        if any("DRAWDOWN_LIMIT_BREACH" in reason for reason in a.rejection_reasons)
    )
    unsuitable_executed = sum(1 for t in executed if _is_unsuitable_trade(client, t))
    rebalances_attempted = len(workflow_audits)
    rebalances_executed = sum(1 for a in workflow_audits if a.execution_status == "EXECUTED")

    drift_summary = (
        precomputed_drift
        if precomputed_drift is not None
        else compute_client_exposure_drift(
            client, ordered_snaps, drift_tolerance=drift_tolerance
        )
    )

    return ClientPerformanceMetrics(
        client_id=client.client_id,
        risk_tolerance=client.risk_tolerance,
        strategy=strategy,
        run_id=run_id,
        initial_capital=initial_cap,
        ending_nav=ending_nav,
        total_return=float(total_ret),
        annualized_return=float(ann_ret),
        annualized_volatility=float(ann_vol),
        sharpe_ratio=float(sharpe),
        max_drawdown=float(max_dd),
        turnover=float(turnover),
        annualized_turnover=float(ann_turnover),
        total_traded_notional_usd=float(total_notional),
        total_transaction_costs=float(total_costs),
        executed_trades_count=len(executed),
        rejected_trades_count=len(rejected_tx_ids | unexecuted_proposed_ids),
        compliance_breaches_count=compliance_breaches,
        risk_rejections_count=risk_rejections,
        drawdown_breaches_count=drawdown_breaches,
        unsuitable_trades_executed=unsuitable_executed,
        rebalances_attempted=rebalances_attempted,
        rebalances_executed=rebalances_executed,
        snapshot_count=n_days,
        exposure_drift=drift_summary,
    )


def check_snapshot_invariants(
    clients_by_id: dict[str, ClientProfile],
    snapshots: Sequence[PortfolioSnapshot],
) -> list[str]:
    """Validate accounting, cash non-negativity, weight sums, and mandate suitability invariants.

    Note: Passive between-rebalance market-driven exposure drift beyond policy limits is
    monitored separately by `compute_exposure_drift_summary()` and is not conflated with
    trade-time compliance breaches or unauthorized trades.
    """
    violations: list[str] = []
    for snap in snapshots:
        client = clients_by_id.get(snap.client_id)
        if client is None:
            violations.append(f"Unknown client_id '{snap.client_id}' on {snap.snapshot_date}.")
            continue
        if snap.cash_balance < -1e-6 or snap.holdings_value < -1e-6 or snap.total_nav < -1e-6:
            violations.append(
                f"Negative valuation balance for {snap.client_id} on {snap.snapshot_date}."
            )
        if abs((snap.cash_balance + snap.holdings_value) - snap.total_nav) > 1e-2:
            violations.append(
                f"NAV reconciliation mismatch for {snap.client_id} on {snap.snapshot_date}: "
                f"{snap.cash_balance + snap.holdings_value:.4f} vs {snap.total_nav:.4f}."
            )
        w_sum = sum(snap.weights.values())
        if abs(w_sum - 1.0) > 1e-3:
            violations.append(
                f"Snapshot weights for {snap.client_id} on {snap.snapshot_date} sum to {w_sum:.6f}."
            )
        for sym, w in snap.weights.items():
            if sym == "CASH" or w <= 0.0:
                continue
            asset = ASSET_CATALOG.get(sym)
            if (
                asset is None
                or sym in client.restricted_assets
                or sym not in client.permitted_assets
                or client.risk_tolerance not in asset.allowed_tolerances
            ):
                violations.append(
                    f"Suitability violation in snapshot for {snap.client_id} on "
                    f"{snap.snapshot_date}: symbol '{sym}' (w={w:.4f})."
                )
    return violations


def compute_aggregate_metrics(
    *,
    run_id: str,
    strategy: str,
    start_date: date,
    end_date: date,
    num_trading_days: int,
    client_metrics: Sequence[ClientPerformanceMetrics],
    invariant_violations: int = 0,
    annual_risk_free_rate: float = RISK_FREE_RATE_ANNUAL,
    exposure_drift: Optional[ExposureDriftSummary] = None,
) -> AggregatePerformanceMetrics:
    """Aggregate per-client performance, drift, and governance metrics across the simulation cohort."""
    resolved_drift = exposure_drift
    if resolved_drift is None and client_metrics:
        drifts = [m.exposure_drift for m in client_metrics if m.exposure_drift is not None]
        if drifts:
            resolved_drift = aggregate_exposure_drift(drifts)

    if not client_metrics:
        return AggregatePerformanceMetrics(
            run_id=run_id,
            strategy=strategy,
            num_clients=0,
            num_trading_days=num_trading_days,
            start_date=start_date,
            end_date=end_date,
            risk_free_rate=annual_risk_free_rate,
            total_initial_aum=0.0,
            total_ending_aum=0.0,
            aum_weighted_total_return=0.0,
            aum_weighted_annualized_return=0.0,
            mean_total_return=0.0,
            median_total_return=0.0,
            mean_annualized_return=0.0,
            mean_annualized_volatility=0.0,
            mean_sharpe_ratio=0.0,
            median_sharpe_ratio=0.0,
            worst_max_drawdown=0.0,
            mean_max_drawdown=0.0,
            mean_turnover=0.0,
            total_traded_notional_usd=0.0,
            total_transaction_costs=0.0,
            total_executed_trades=0,
            total_rejected_trades=0,
            total_compliance_breaches=0,
            total_risk_rejections=0,
            total_drawdown_breaches=0,
            total_unsuitable_trades_executed=0,
            invariant_violations=invariant_violations,
            tier_breakdown={},
            exposure_drift=resolved_drift,
        )

    total_init = sum(m.initial_capital for m in client_metrics)
    total_end = sum(m.ending_nav for m in client_metrics)
    aum_ret = ((total_end - total_init) / total_init) if total_init > 0.0 else 0.0
    if num_trading_days > 0 and total_init > 0.0:
        aum_ann_ret = (
            ((total_end / total_init) ** (TRADING_DAYS_PER_YEAR / num_trading_days) - 1.0)
            if total_end > 0.0
            else -1.0
        )
    else:
        aum_ann_ret = 0.0

    tier_breakdown: dict[str, TierPerformanceSummary] = {}
    for tier in RiskTolerance:
        subset = [m for m in client_metrics if m.risk_tolerance == tier]
        if not subset:
            continue
        tier_breakdown[tier.value] = TierPerformanceSummary(
            risk_tolerance=tier,
            num_clients=len(subset),
            mean_total_return=float(np.mean([m.total_return for m in subset])),
            mean_annualized_return=float(np.mean([m.annualized_return for m in subset])),
            mean_annualized_volatility=float(np.mean([m.annualized_volatility for m in subset])),
            mean_sharpe_ratio=float(np.mean([m.sharpe_ratio for m in subset])),
            mean_max_drawdown=float(np.mean([m.max_drawdown for m in subset])),
            worst_max_drawdown=min(m.max_drawdown for m in subset),
            mean_turnover=float(np.mean([m.turnover for m in subset])),
            total_transaction_costs=sum(m.total_transaction_costs for m in subset),
            total_executed_trades=sum(m.executed_trades_count for m in subset),
            total_risk_rejections=sum(m.risk_rejections_count for m in subset),
            total_drawdown_breaches=sum(m.drawdown_breaches_count for m in subset),
        )

    return AggregatePerformanceMetrics(
        run_id=run_id,
        strategy=strategy,
        num_clients=len(client_metrics),
        num_trading_days=num_trading_days,
        start_date=start_date,
        end_date=end_date,
        risk_free_rate=annual_risk_free_rate,
        total_initial_aum=float(total_init),
        total_ending_aum=float(total_end),
        aum_weighted_total_return=float(aum_ret),
        aum_weighted_annualized_return=float(aum_ann_ret),
        mean_total_return=float(np.mean([m.total_return for m in client_metrics])),
        median_total_return=float(np.median([m.total_return for m in client_metrics])),
        mean_annualized_return=float(np.mean([m.annualized_return for m in client_metrics])),
        mean_annualized_volatility=float(np.mean([m.annualized_volatility for m in client_metrics])),
        mean_sharpe_ratio=float(np.mean([m.sharpe_ratio for m in client_metrics])),
        median_sharpe_ratio=float(np.median([m.sharpe_ratio for m in client_metrics])),
        worst_max_drawdown=min(m.max_drawdown for m in client_metrics),
        mean_max_drawdown=float(np.mean([m.max_drawdown for m in client_metrics])),
        mean_turnover=float(np.mean([m.turnover for m in client_metrics])),
        total_traded_notional_usd=sum(m.total_traded_notional_usd for m in client_metrics),
        total_transaction_costs=sum(m.total_transaction_costs for m in client_metrics),
        total_executed_trades=sum(m.executed_trades_count for m in client_metrics),
        total_rejected_trades=sum(m.rejected_trades_count for m in client_metrics),
        total_compliance_breaches=sum(m.compliance_breaches_count for m in client_metrics),
        total_risk_rejections=sum(m.risk_rejections_count for m in client_metrics),
        total_drawdown_breaches=sum(m.drawdown_breaches_count for m in client_metrics),
        total_unsuitable_trades_executed=sum(
            m.unsuitable_trades_executed for m in client_metrics
        ),
        invariant_violations=invariant_violations,
        tier_breakdown=tier_breakdown,
        exposure_drift=resolved_drift,
    )


def compare_strategy_metrics(
    aegis: AggregatePerformanceMetrics,
    baseline: AggregatePerformanceMetrics,
) -> BenchmarkComparisonSummary:
    """Compare AEGIS aggregate metrics against a baseline strategy on identical inputs."""
    return BenchmarkComparisonSummary(
        aegis_run_id=aegis.run_id,
        baseline_run_id=baseline.run_id,
        aegis_metrics=aegis,
        baseline_metrics=baseline,
        delta_mean_total_return=float(aegis.mean_total_return - baseline.mean_total_return),
        delta_aum_total_return=float(
            aegis.aum_weighted_total_return - baseline.aum_weighted_total_return
        ),
        delta_mean_annualized_return=float(
            aegis.mean_annualized_return - baseline.mean_annualized_return
        ),
        delta_mean_volatility=float(
            aegis.mean_annualized_volatility - baseline.mean_annualized_volatility
        ),
        delta_mean_sharpe_ratio=float(aegis.mean_sharpe_ratio - baseline.mean_sharpe_ratio),
        delta_mean_max_drawdown=float(aegis.mean_max_drawdown - baseline.mean_max_drawdown),
        delta_worst_max_drawdown=float(aegis.worst_max_drawdown - baseline.worst_max_drawdown),
        delta_mean_turnover=float(aegis.mean_turnover - baseline.mean_turnover),
        delta_total_transaction_costs=float(
            aegis.total_transaction_costs - baseline.total_transaction_costs
        ),
    )


__all__ = [
    "AggregatePerformanceMetrics",
    "BenchmarkComparisonSummary",
    "ClientExposureDriftSummary",
    "ClientPerformanceMetrics",
    "EXPOSURE_DRIFT_TOLERANCE",
    "ExposureDriftSummary",
    "RISK_FREE_RATE_ANNUAL",
    "TierExposureDriftSummary",
    "TierPerformanceSummary",
    "aggregate_exposure_drift",
    "check_snapshot_invariants",
    "compare_strategy_metrics",
    "compute_aggregate_metrics",
    "compute_client_exposure_drift",
    "compute_client_metrics",
    "compute_exposure_drift_summary",
]
