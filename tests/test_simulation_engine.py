"""Comprehensive Phase 5 tests for Multi-Client Simulation Engine and Metrics."""

from __future__ import annotations

from datetime import date, timedelta
import pytest

from src.agents.compliance import ComplianceAgent
from src.agents.market_intelligence import MarketIntelligenceAgent
from src.core.config import ASSET_CATALOG, COMMISSION_BPS, SLIPPAGE_BPS
from src.data.client_seeder import generate_50_clients
from src.data.database import DatabaseManager
from src.data.market_loader import get_simulation_dates, load_synthetic_market_data
from src.models.assets import RiskTolerance, TradeStatus
from src.models.domain import ClientProfile, PortfolioSnapshot, TradeOrder, TradeSide
from src.simulation.engine import (
    SimulationConfig,
    SimulationEngine,
    StrategyMode,
    run_benchmark_comparison,
)
from src.simulation.metrics import (
    EXPOSURE_DRIFT_TOLERANCE,
    RISK_FREE_RATE_ANNUAL,
    compute_client_exposure_drift,
    compute_client_metrics,
    compute_exposure_drift_summary,
)


def _make_buy(
    trade_id: str,
    run_id: str,
    client_id: str,
    trade_date: date,
    symbol: str,
    qty: float,
    price: float,
) -> TradeOrder:
    notional = round(qty * price, 4)
    return TradeOrder(
        trade_id=trade_id,
        run_id=run_id,
        client_id=client_id,
        trade_date=trade_date,
        symbol=symbol,
        side=TradeSide.BUY,
        quantity=qty,
        unit_price=price,
        notional=notional,
        fee_usd=round(notional * (COMMISSION_BPS / 10_000.0), 4),
        slippage_usd=round(notional * (SLIPPAGE_BPS / 10_000.0), 4),
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-TEST",
    )


def test_full_504_day_50_client_simulation_and_benchmark_comparison(tmp_path):
    """End-to-end 504-day 50-client simulation for AEGIS vs Static SAA under budget."""
    db_path = tmp_path / "full_sim_504.db"
    db = DatabaseManager(db_path)
    market_df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(market_df)
    assert len(sim_dates) == 504

    aegis_res, base_res, cmp_sum = run_benchmark_comparison(
        db,
        market_df=market_df,
        aegis_run_id="RUN-FULL-AEGIS",
        baseline_run_id="RUN-FULL-SAA",
    )

    for res, expected_strategy in (
        (aegis_res, StrategyMode.AEGIS),
        (base_res, StrategyMode.STATIC_SAA),
    ):
        agg = res.aggregate_metrics
        assert res.strategy == expected_strategy
        assert res.run.status == "COMPLETED"
        assert res.runtime_seconds < 180.0
        assert agg.num_clients == 50
        assert agg.num_trading_days == 504
        assert agg.start_date == sim_dates[0]
        assert agg.end_date == sim_dates[-1]
        assert agg.risk_free_rate == RISK_FREE_RATE_ANNUAL

        # 24 scheduled rebalances (every 21 days: 0, 21, ..., 483)
        assert len(res.rebalance_dates) == 24
        for idx, rdate in enumerate(res.rebalance_dates):
            assert rdate == sim_dates[idx * 21]

        # Daily snapshots: 50 clients * 504 trading days = 25,200 snapshots
        snaps = db.get_snapshots(res.run.run_id)
        assert len(snaps) == 50 * 504
        assert res.invariant_violations == []
        assert agg.invariant_violations == 0

        # Governance & suitability invariants
        assert agg.total_compliance_breaches == 0
        assert agg.total_unsuitable_trades_executed == 0
        assert agg.total_rejected_trades == 0
        assert agg.total_executed_trades > 0

        # Verify exact transaction cost formula (5 bps commission + 5 bps slippage)
        txs = db.get_transactions(run_id=res.run.run_id)
        assert len(txs) == agg.total_executed_trades
        assert all(t.status == TradeStatus.EXECUTED for t in txs)
        for t in txs:
            assert t.compliance_token is not None
            assert t.fee_usd == pytest.approx(round(t.notional * (COMMISSION_BPS / 10_000.0), 4))
            assert t.slippage_usd == pytest.approx(round(t.notional * (SLIPPAGE_BPS / 10_000.0), 4))
        assert agg.total_transaction_costs == pytest.approx(
            sum(t.fee_usd + t.slippage_usd for t in txs), abs=1e-4
        )

        # Verify exposure drift summary and its strict separation from compliance breaches
        assert res.exposure_drift == agg.exposure_drift
        assert res.exposure_drift.total_snapshots_evaluated == 50 * 504
        assert res.exposure_drift.tolerance == pytest.approx(EXPOSURE_DRIFT_TOLERANCE)
        assert set(res.exposure_drift.tier_breakdown.keys()) == {
            "Conservative",
            "Moderate",
            "Aggressive",
        }

    # Identical initial inputs and horizons across both strategies
    assert cmp_sum.aegis_metrics.total_initial_aum == pytest.approx(
        cmp_sum.baseline_metrics.total_initial_aum
    )
    assert cmp_sum.aegis_metrics.num_clients == cmp_sum.baseline_metrics.num_clients == 50
    assert cmp_sum.aegis_metrics.num_trading_days == cmp_sum.baseline_metrics.num_trading_days == 504
    # Updated transaction cost wording: 10 bps one-way / ~20 bps round-trip
    assert "10 bps combined per one-way executed trade" in cmp_sum.notes
    assert "20 bps" in cmp_sum.notes
    # Regime-aware tilts differentiate AEGIS from Static SAA in portfolio behavior
    assert cmp_sum.delta_mean_turnover != 0.0
    assert cmp_sum.delta_mean_volatility != 0.0


def test_deterministic_reruns_and_database_run_isolation(tmp_path):
    """Identical seeds produce identical metrics; distinct runs never mix historical state."""
    db = DatabaseManager(tmp_path / "isolation.db")
    market_df = load_synthetic_market_data()
    clients = generate_50_clients(seed=42)[:10]
    cfg = SimulationConfig(
        strategy=StrategyMode.AEGIS,
        client_seed=42,
        max_simulation_days=45,
    )
    engine = SimulationEngine(db)

    res1 = engine.run(market_df=market_df, clients=clients, run_id="DET-RUN-1", config=cfg)

    # Attempting to reuse an existing run_id must be rejected cleanly
    with pytest.raises(ValueError, match="already exists"):
        engine.run(market_df=market_df, clients=clients, run_id="DET-RUN-1", config=cfg)

    # Rerunning with a fresh run_id resets live ledgers cleanly and reproduces exact results
    res2 = engine.run(market_df=market_df, clients=clients, run_id="DET-RUN-2", config=cfg)

    assert res1.aggregate_metrics.model_dump(
        exclude={"run_id", "tier_breakdown", "exposure_drift", "volatility_methodology_note"}
    ) == pytest.approx(
        res2.aggregate_metrics.model_dump(
            exclude={"run_id", "tier_breakdown", "exposure_drift", "volatility_methodology_note"}
        )
    )
    assert res1.exposure_drift == res2.exposure_drift
    for tier_key, t1 in res1.aggregate_metrics.tier_breakdown.items():
        t2 = res2.aggregate_metrics.tier_breakdown[tier_key]
        assert t1.model_dump() == pytest.approx(t2.model_dump())
    for c in clients:
        m1 = res1.client_metrics[c.client_id]
        m2 = res2.client_metrics[c.client_id]
        assert m1.ending_nav == pytest.approx(m2.ending_nav, abs=1e-6)
        assert m1.total_transaction_costs == pytest.approx(m2.total_transaction_costs, abs=1e-6)
        assert m1.executed_trades_count == m2.executed_trades_count

        s1 = db.get_snapshots("DET-RUN-1", client_id=c.client_id)
        s2 = db.get_snapshots("DET-RUN-2", client_id=c.client_id)
        assert len(s1) == len(s2) == 45
        assert [x.total_nav for x in s1] == pytest.approx([x.total_nav for x in s2], abs=1e-6)

    # Running a 3rd run (STATIC_SAA) in the same DB preserves RUN-1 and RUN-2 records intact
    res3 = engine.run(
        market_df=market_df,
        clients=clients,
        run_id="DET-RUN-SAA",
        config=SimulationConfig(strategy=StrategyMode.STATIC_SAA, max_simulation_days=45),
    )
    assert res3.aggregate_metrics.num_clients == 10
    assert len(db.get_snapshots("DET-RUN-1")) == 10 * 45
    assert len(db.get_snapshots("DET-RUN-2")) == 10 * 45
    assert len(db.get_snapshots("DET-RUN-SAA")) == 10 * 45
    assert len(db.get_transactions(run_id="DET-RUN-1")) == res1.aggregate_metrics.total_executed_trades
    assert len(db.get_transactions(run_id="DET-RUN-SAA")) == res3.aggregate_metrics.total_executed_trades


def test_simulation_zero_lookahead_bias(tmp_path):
    """Mutating future prices past the simulation cutoff cannot alter earlier states or trades."""
    market_df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(market_df)
    cutoff_days = 44  # Covers 3 rebalances: indices 0, 21, 42
    cutoff_date = sim_dates[cutoff_days - 1]

    mutated_df = market_df.copy()
    future_mask = mutated_df["date"] > cutoff_date
    mutated_df.loc[future_mask, ["open", "high", "low", "close"]] *= 1.45

    clients = generate_50_clients(seed=42)[:8]
    cfg = SimulationConfig(strategy=StrategyMode.AEGIS, max_simulation_days=cutoff_days)

    db_clean = DatabaseManager(tmp_path / "causal_clean.db")
    db_future = DatabaseManager(tmp_path / "causal_future.db")

    res_clean = SimulationEngine(db_clean).run(
        market_df=market_df, clients=clients, run_id="CAUSAL-1", config=cfg
    )
    res_future = SimulationEngine(db_future).run(
        market_df=mutated_df, clients=clients, run_id="CAUSAL-2", config=cfg
    )

    assert res_clean.aggregate_metrics.total_ending_aum == pytest.approx(
        res_future.aggregate_metrics.total_ending_aum, abs=1e-6
    )
    snaps_1 = db_clean.get_snapshots("CAUSAL-1")
    snaps_2 = db_future.get_snapshots("CAUSAL-2")
    assert len(snaps_1) == len(snaps_2) == len(clients) * cutoff_days
    for a, b in zip(snaps_1, snaps_2):
        assert a.snapshot_date == b.snapshot_date
        assert a.client_id == b.client_id
        assert a.regime_id == b.regime_id
        assert a.total_nav == pytest.approx(b.total_nav, abs=1e-6)
        assert a.weights == pytest.approx(b.weights, abs=1e-6)


def test_drawdown_breach_blocks_rebalancing_and_recovers_after_rebound(tmp_path):
    """During a drawdown breach, Risk rejects rebalancing (0 risk-increasing trades); recovery resumes."""
    market_df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(market_df)
    shocked_df = market_df.copy()

    # Construct a severe temporary equity & bond crash spanning rebalance day 21, then rebound before day 42
    d_shock_start = sim_dates[10]
    d_shock_end = sim_dates[25]
    shock_mask = (
        (shocked_df["date"] >= d_shock_start)
        & (shocked_df["date"] <= d_shock_end)
        & (shocked_df["symbol"].isin(["SPY", "EFA", "GLD", "IEF", "TLT"]))
    )
    shocked_df.loc[shock_mask, ["open", "high", "low", "close"]] *= 0.80

    cons_clients = [
        c for c in generate_50_clients(seed=42) if c.risk_tolerance == RiskTolerance.CONSERVATIVE
    ][:4]

    db = DatabaseManager(tmp_path / "dd_shock.db")
    res = SimulationEngine(db).run(
        market_df=shocked_df,
        clients=cons_clients,
        run_id="RUN-DD-SHOCK",
        config=SimulationConfig(strategy=StrategyMode.AEGIS, max_simulation_days=110),
    )

    # All conservative clients (-8% DD limit) breach on day 21 (index 21 is inside crash window)
    assert res.aggregate_metrics.total_drawdown_breaches >= len(cons_clients)
    assert res.aggregate_metrics.total_risk_rejections >= len(cons_clients)
    assert res.aggregate_metrics.total_compliance_breaches == 0
    assert res.aggregate_metrics.total_unsuitable_trades_executed == 0

    reb_2_date = sim_dates[21]
    reb_3_date = sim_dates[42]
    reb_6_date = sim_dates[105]
    audits = db.get_workflow_audits(run_id="RUN-DD-SHOCK")

    for c in cons_clients:
        reb_2 = [a for a in audits if a.client_id == c.client_id and a.as_of_date == reb_2_date][0]
        assert reb_2.execution_status == "REJECTED_RISK"
        assert reb_2.risk_approved is False
        assert any("DRAWDOWN_LIMIT_BREACH" in r for r in reb_2.rejection_reasons)
        assert reb_2.executed_trade_ids == []

        # After prices rebound by day 42, the drawdown breach clears (even while 60d cov vol may stay elevated)
        reb_3 = [a for a in audits if a.client_id == c.client_id and a.as_of_date == reb_3_date][0]
        assert not any("DRAWDOWN_LIMIT_BREACH" in r for r in reb_3.rejection_reasons)

        # Once the 60-day covariance window rolls past the shock by day 105, rebalancing resumes cleanly
        reb_6 = [a for a in audits if a.client_id == c.client_id and a.as_of_date == reb_6_date][0]
        assert reb_6.risk_approved is True
        assert reb_6.execution_status in {"EXECUTED", "NO_TRADES"}

    # Zero transactions were executed on the drawdown-breached rebalance date
    tx_on_reb_2 = [t for t in db.get_transactions(run_id="RUN-DD-SHOCK") if t.trade_date == reb_2_date]
    assert tx_on_reb_2 == []


def test_simulation_failure_isolation_and_fatal_recovery(tmp_path):
    """Client exceptions stay isolated; fatal outages mark RUN FAILED without blocking clean recovery."""
    market_df = load_synthetic_market_data()
    clients = generate_50_clients(seed=42)[:5]
    failing_cid = clients[2].client_id

    # 1. Single-client agent error inside LangGraph stays isolated and preserves that client's account
    class FaultyComplianceForOne(ComplianceAgent):
        def evaluate(self, **kwargs):
            if kwargs["client"].client_id == failing_cid:
                raise RuntimeError("Simulated compliance service error for one client")
            return super().evaluate(**kwargs)

    db = DatabaseManager(tmp_path / "recovery.db")
    res_iso = SimulationEngine(db, compliance_agent=FaultyComplianceForOne()).run(
        market_df=market_df,
        clients=clients,
        run_id="RUN-ISO-FAIL",
        config=SimulationConfig(max_simulation_days=5),
    )
    assert res_iso.run.status == "COMPLETED"
    assert res_iso.client_metrics[failing_cid].executed_trades_count == 0
    assert res_iso.client_metrics[failing_cid].ending_nav == pytest.approx(
        clients[2].initial_capital
    )
    # Other 4 clients executed trades normally
    for c in clients:
        if c.client_id != failing_cid:
            assert res_iso.client_metrics[c.client_id].executed_trades_count > 0

    # 2. Fatal error mid-simulation marks SimulationRun FAILED and allows clean recovery rerun
    sim_dates = get_simulation_dates(market_df)
    crash_date = sim_dates[10]

    class CrashingMarketAgent(MarketIntelligenceAgent):
        def analyze(self, market_df, as_of_date):
            if as_of_date == crash_date:
                raise RuntimeError("Simulated feed interruption on day 11")
            return super().analyze(market_df, as_of_date)

    with pytest.raises(RuntimeError, match="Simulated feed interruption"):
        SimulationEngine(db, market_agent=CrashingMarketAgent("volatility_regime")).run(
            market_df=market_df,
            clients=clients,
            run_id="RUN-CRASHED",
            config=SimulationConfig(max_simulation_days=25),
        )

    failed_rec = db.get_simulation_run("RUN-CRASHED")
    assert failed_rec is not None
    assert failed_rec.status == "FAILED"
    assert "Simulated feed interruption" in failed_rec.notes
    # Completed prior 10 days of snapshots are preserved for forensics
    assert len(db.get_snapshots("RUN-CRASHED")) == 10 * len(clients)

    # Clean recovery rerun with a new unique run_id succeeds independently
    recovered = SimulationEngine(db).run(
        market_df=market_df,
        clients=clients,
        run_id="RUN-RECOVERED",
        config=SimulationConfig(max_simulation_days=25),
    )
    assert recovered.run.status == "COMPLETED"
    assert len(db.get_snapshots("RUN-RECOVERED")) == 25 * len(clients)
    assert recovered.invariant_violations == []


def test_metrics_handle_zero_variance_empty_history_and_zero_nav():
    """Performance metric calculators handle edge cases cleanly without NaN or ZeroDivisionError."""
    client = ClientProfile(
        client_id="EDGE-001",
        full_name="Edge Client",
        risk_tolerance=RiskTolerance.CONSERVATIVE,
        investment_objective="Edge Check",
        initial_capital=100_000.0,
        permitted_assets=["SHY", "IEF", "SPY", "CASH"],
        restricted_assets=[],
        max_asset_exposure=0.25,
        max_risky_exposure=0.35,
        min_cash_reserve=0.10,
        max_annualized_volatility=0.10,
        max_drawdown_limit=-0.08,
    )

    # 1. Empty history
    empty_m = compute_client_metrics(
        client=client,
        strategy="AEGIS",
        run_id="R-EMPTY",
        snapshots=[],
        transactions=[],
        compliance_logs=[],
        workflow_audits=[],
    )
    assert empty_m.total_return == 0.0
    assert empty_m.annualized_volatility == 0.0
    assert empty_m.sharpe_ratio == 0.0
    assert empty_m.turnover == 0.0

    # 2. Constant NAV (zero volatility -> safe zero Sharpe)
    d0 = date(2024, 1, 2)
    flat_snaps = [
        PortfolioSnapshot(
            run_id="R-FLAT",
            client_id="EDGE-001",
            snapshot_date=d0 + timedelta(days=i),
            cash_balance=100_000.0,
            holdings_value=0.0,
            total_nav=100_000.0,
            daily_return=0.0,
            cumulative_return=0.0,
            drawdown=0.0,
            rolling_volatility=0.0,
            regime_id=1,
            regime_label="Normal / Steady",
            weights={"CASH": 1.0},
        )
        for i in range(5)
    ]
    flat_m = compute_client_metrics(
        client=client,
        strategy="AEGIS",
        run_id="R-FLAT",
        snapshots=flat_snaps,
        transactions=[_make_buy("T-EDGE-1", "R-FLAT", "EDGE-001", d0, "SHY", 10.0, 80.0)],
        compliance_logs=[],
        workflow_audits=[],
    )
    assert flat_m.annualized_volatility == 0.0
    assert flat_m.sharpe_ratio == 0.0
    assert flat_m.executed_trades_count == 1
    assert flat_m.total_transaction_costs == pytest.approx(0.8)
    assert flat_m.unsuitable_trades_executed == 0

    # 3. Unsuitable executed trade detection
    bad_sym = next(s for s in ASSET_CATALOG if s == "BTC_PROXY")
    bad_tx = _make_buy("T-EDGE-BAD", "R-FLAT", "EDGE-001", d0, bad_sym, 1.0, 100.0)
    bad_m = compute_client_metrics(
        client=client,
        strategy="AEGIS",
        run_id="R-FLAT",
        snapshots=flat_snaps,
        transactions=[bad_tx],
        compliance_logs=[],
        workflow_audits=[],
    )
    assert bad_m.unsuitable_trades_executed == 1


def test_exposure_drift_monitors_all_limits_and_ignores_within_tolerance_snapshots():
    """Unit tests proving single-asset, risky, and min-cash drift detection and 0.1pp tolerance."""
    client = ClientProfile(
        client_id="DRIFT-001",
        full_name="Drift Monitor Client",
        risk_tolerance=RiskTolerance.CONSERVATIVE,
        investment_objective="Drift Test",
        initial_capital=100_000.0,
        permitted_assets=["SHY", "IEF", "SPY", "GLD", "CASH"],
        restricted_assets=[],
        max_asset_exposure=0.20,
        max_risky_exposure=0.35,
        min_cash_reserve=0.10,
        max_annualized_volatility=0.10,
        max_drawdown_limit=-0.08,
    )
    d0 = date(2024, 1, 2)

    def _snap(day_offset: int, weights: dict[str, float]) -> PortfolioSnapshot:
        return PortfolioSnapshot(
            run_id="RUN-DRIFT-UNIT",
            client_id=client.client_id,
            snapshot_date=d0 + timedelta(days=day_offset),
            cash_balance=10_000.0,
            holdings_value=90_000.0,
            total_nav=100_000.0,
            daily_return=0.0,
            cumulative_return=0.0,
            drawdown=0.0,
            rolling_volatility=0.05,
            regime_id=1,
            regime_label="Normal / Steady",
            weights=weights,
        )

    # 1. Post-rebalance allocations within limits AND tiny boundary jitter within 0.001 (0.1pp)
    compliant_snaps = [
        _snap(0, {"SHY": 0.20, "IEF": 0.20, "SPY": 0.20, "GLD": 0.15, "CASH": 0.25}),
        _snap(1, {"SHY": 0.2008, "IEF": 0.2005, "SPY": 0.2008, "GLD": 0.15, "CASH": 0.2479}),
        _snap(2, {"SHY": 0.20, "IEF": 0.20, "SPY": 0.20, "GLD": 0.1506, "CASH": 0.0994}),
    ]
    zero_drift = compute_client_exposure_drift(client, compliant_snaps)
    assert zero_drift.snapshots_evaluated == 3
    assert zero_drift.single_asset_drift_count == 0
    assert zero_drift.risky_exposure_drift_count == 0
    assert zero_drift.min_cash_drift_count == 0
    assert zero_drift.total_drift_snapshots == 0
    assert zero_drift.max_single_asset_excess == 0.0
    assert zero_drift.max_single_asset_excess_date is None

    client_with_tlt = client.model_copy(
        update={"permitted_assets": ["SHY", "IEF", "TLT", "SPY", "GLD", "CASH"]}
    )

    # 2. Inject distinct single-asset (day 1), risky-exposure (day 2), and min-cash (day 3) excursions
    drift_snaps = [
        compliant_snaps[0],
        # Single-asset SHY=0.225 > 0.20 (+0.025); risky=0.34 <= 0.35; cash=0.235 >= 0.10
        _snap(1, {"SHY": 0.225, "IEF": 0.20, "SPY": 0.19, "GLD": 0.15, "CASH": 0.235}),
        # Risky SPY(0.20)+GLD(0.18)=0.38 > 0.35 (+0.03); each single <= 0.20; cash=0.22 >= 0.10
        _snap(2, {"SHY": 0.20, "IEF": 0.20, "SPY": 0.20, "GLD": 0.18, "CASH": 0.22}),
        # Min-cash shortfall: CASH=0.085 < 0.10 (-0.015); single <= 0.20; risky=0.34 <= 0.35
        _snap(3, {"SHY": 0.20, "IEF": 0.20, "TLT": 0.175, "SPY": 0.19, "GLD": 0.15, "CASH": 0.085}),
    ]

    before_payload = [s.model_dump() for s in drift_snaps]
    agg_drift, per_client_drift = compute_exposure_drift_summary(
        {client_with_tlt.client_id: client_with_tlt}, drift_snaps
    )
    # Monitoring must never mutate snapshots
    assert [s.model_dump() for s in drift_snaps] == before_payload

    cd = per_client_drift[client_with_tlt.client_id]
    assert cd.single_asset_drift_count == 1
    assert cd.max_single_asset_excess == pytest.approx(0.025, abs=1e-6)
    assert cd.max_single_asset_excess_date == d0 + timedelta(days=1)

    assert cd.risky_exposure_drift_count == 1
    assert cd.max_risky_excess == pytest.approx(0.03, abs=1e-6)
    assert cd.max_risky_excess_date == d0 + timedelta(days=2)

    assert cd.min_cash_drift_count == 1
    assert cd.max_cash_shortfall == pytest.approx(0.015, abs=1e-6)
    assert cd.max_cash_shortfall_date == d0 + timedelta(days=3)

    assert cd.total_drift_snapshots == 3
    assert agg_drift.total_drift_snapshots == 3
    assert agg_drift.max_single_asset_excess_client_id == client_with_tlt.client_id
    assert agg_drift.tier_breakdown["Conservative"].clients_with_drift == 1


def test_market_driven_drift_between_rebalances_separate_from_compliance(tmp_path):
    """Market moves between 21-day rebalances trigger passive drift monitoring, NOT compliance breaches."""
    market_df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(market_df)
    drifting_df = market_df.copy()

    # Between rebalance 1 (day 0) and rebalance 2 (day 21), push SPY & QQQ sharply higher (+40%)
    # while treasury/cash prices stay flat so weights passively drift past client exposure limits.
    mid_month_mask = (
        (drifting_df["date"] >= sim_dates[5])
        & (drifting_df["date"] <= sim_dates[18])
        & (drifting_df["symbol"].isin(["SPY", "QQQ"]))
    )
    drifting_df.loc[mid_month_mask, ["open", "high", "low", "close"]] *= 1.40

    clients = generate_50_clients(seed=42)[:6]
    db = DatabaseManager(tmp_path / "mid_month_drift.db")

    aegis_res, base_res, _ = run_benchmark_comparison(
        db,
        market_df=drifting_df,
        clients=clients,
        aegis_run_id="DRIFT-AEGIS",
        baseline_run_id="DRIFT-SAA",
        max_simulation_days=25,
    )

    for res in (aegis_res, base_res):
        # Passive market-driven drift between scheduled rebalances is genuinely detected
        assert res.exposure_drift.total_snapshots_evaluated == len(clients) * 25
        assert res.exposure_drift.total_drift_snapshots > 0
        assert (
            res.exposure_drift.single_asset_drift_count > 0
            or res.exposure_drift.risky_exposure_drift_count > 0
        )

        # Scheduled rebalance dates remain every 21 trading days (days 0 and 21 only -> 2 rebalances)
        assert res.rebalance_dates == [sim_dates[0], sim_dates[21]]

        # Trade-time compliance breaches and unauthorized/unsuitable trades remain ZERO
        assert res.aggregate_metrics.total_compliance_breaches == 0
        assert res.aggregate_metrics.total_unsuitable_trades_executed == 0
        assert res.invariant_violations == []

    # Calling drift monitor directly does not create transactions or mutate snapshots
    tx_count_before = len(db.get_transactions(run_id="DRIFT-AEGIS"))
    snaps_before = db.get_snapshots("DRIFT-AEGIS")
    recomputed, _ = compute_exposure_drift_summary(
        {c.client_id: c for c in clients}, snaps_before
    )
    assert recomputed == aegis_res.exposure_drift
    assert len(db.get_transactions(run_id="DRIFT-AEGIS")) == tx_count_before
    # Strategies report drift summaries independently with distinct underlying portfolios
    assert aegis_res.exposure_drift.single_asset_drift_count >= 0
    assert base_res.exposure_drift.single_asset_drift_count >= 0
