"""Comprehensive Phase 3 tests for Allocation, Constraint Engine, Risk Math, and Risk Agent."""

import copy
from datetime import date
import math
import numpy as np
import pandas as pd
import pytest

from src.agents.market_intelligence import MarketIntelligenceAgent
from src.agents.portfolio_allocation import PortfolioAllocationAgent
from src.agents.risk_management import RiskManagementAgent
from src.core.allocation_constraints import (
    InfeasibleAllocationError,
    project_weights_to_constraints,
)
from src.core.config import ASSET_CATALOG, RISKY_ASSET_CLASSES
from src.data.client_seeder import generate_50_clients
from src.data.market_loader import get_prices_on_date, get_simulation_dates, load_synthetic_market_data
from src.models.assets import MarketRegime, REGIME_LABELS, RiskTolerance, TradeSide
from src.models.domain import AllocationProposal, ClientProfile, MarketInsight, PortfolioState
from src.utils.finance_math import (
    CausalCovarianceMatrix,
    build_causal_covariance,
    compute_annualized_covariance,
    compute_exposure_and_concentration,
    compute_portfolio_drawdown,
    compute_portfolio_volatility_and_risk_contributions,
)


def _make_client(
    tier: RiskTolerance = RiskTolerance.MODERATE,
    *,
    permitted: list[str] | None = None,
    restricted: list[str] | None = None,
    max_asset: float | None = None,
    max_risky: float | None = None,
    min_cash: float | None = None,
    max_vol: float | None = None,
    max_dd: float | None = None,
) -> ClientProfile:
    defaults = {
        RiskTolerance.CONSERVATIVE: (
            ["SHY", "IEF", "TLT", "SPY", "EFA", "GLD", "CASH"],
            0.20,
            0.35,
            0.10,
            0.10,
            -0.08,
        ),
        RiskTolerance.MODERATE: (
            ["SHY", "IEF", "TLT", "SPY", "EFA", "QQQ", "IWM", "GLD", "DBC", "CASH"],
            0.25,
            0.65,
            0.05,
            0.16,
            -0.15,
        ),
        RiskTolerance.AGGRESSIVE: (
            ["SHY", "IEF", "TLT", "SPY", "EFA", "QQQ", "IWM", "GLD", "DBC", "BTC_PROXY", "CASH"],
            0.30,
            0.90,
            0.02,
            0.26,
            -0.25,
        ),
    }[tier]
    return ClientProfile(
        client_id=f"TEST-{tier.value.upper()}",
        full_name=f"Test {tier.value}",
        risk_tolerance=tier,
        investment_objective="Testing",
        initial_capital=250_000.0,
        permitted_assets=permitted if permitted is not None else defaults[0],
        restricted_assets=restricted if restricted is not None else [],
        max_asset_exposure=max_asset if max_asset is not None else defaults[1],
        max_risky_exposure=max_risky if max_risky is not None else defaults[2],
        min_cash_reserve=min_cash if min_cash is not None else defaults[3],
        max_annualized_volatility=max_vol if max_vol is not None else defaults[4],
        max_drawdown_limit=max_dd if max_dd is not None else defaults[5],
    )


def _make_insight(regime: MarketRegime, as_of: date = date(2024, 6, 3)) -> MarketInsight:
    probs = {str(r.value): 0.05 for r in MarketRegime}
    probs[str(regime.value)] = 0.85
    return MarketInsight(
        as_of_date=as_of,
        regime_id=regime,
        regime_label=REGIME_LABELS[regime],
        regime_probabilities=probs,
        confidence=0.85,
        market_volatility_20d=0.14 if regime != MarketRegime.HIGH_VOL_STRESS else 0.34,
        market_trend_20d=0.02 if regime == MarketRegime.CALM_BULL else -0.05,
        market_drawdown_60d=-0.01 if regime == MarketRegime.CALM_BULL else -0.11,
        detector_method="volatility_regime",
    )


def test_allocation_across_all_50_clients_and_4_regimes():
    clients = generate_50_clients(seed=42)
    allocator = PortfolioAllocationAgent()

    for regime in MarketRegime:
        insight = _make_insight(regime)
        for client in clients:
            proposal = allocator.propose(
                run_id="RUN-P3",
                rebalance_id=f"REB-{regime.value}",
                client=client,
                market_insight=insight,
            )
            weights = proposal.target_weights
            assert "CASH" in weights
            assert sum(weights.values()) == pytest.approx(1.0, abs=1e-4)
            assert weights["CASH"] >= client.min_cash_reserve - 1e-6

            for sym, w in weights.items():
                assert 0.0 <= w <= 1.0
                assert sym in client.permitted_assets
                assert sym not in client.restricted_assets
                if sym != "CASH":
                    assert w <= client.max_asset_exposure + 1e-6

            risky = sum(
                w
                for s, w in weights.items()
                if s != "CASH" and ASSET_CATALOG[s].asset_class in RISKY_ASSET_CLASSES
            )
            assert risky <= client.max_risky_exposure + 1e-6


def test_regime_tilt_reduces_risky_exposure_monotonically_under_stress():
    allocator = PortfolioAllocationAgent()
    for tier in RiskTolerance:
        client = _make_client(tier)
        risky_by_regime = {}
        for regime in MarketRegime:
            weights = allocator.compute_target_weights(client, _make_insight(regime))
            risky_by_regime[regime] = compute_exposure_and_concentration(weights)["risky_exposure"]

        assert risky_by_regime[MarketRegime.CALM_BULL] >= risky_by_regime[MarketRegime.NORMAL] - 1e-6
        assert risky_by_regime[MarketRegime.NORMAL] > risky_by_regime[MarketRegime.ELEVATED_VOL]
        assert risky_by_regime[MarketRegime.ELEVATED_VOL] > risky_by_regime[MarketRegime.HIGH_VOL_STRESS]


def test_restricted_and_narrow_permitted_universe_respected():
    client = _make_client(
        RiskTolerance.CONSERVATIVE,
        permitted=["SHY", "SPY", "CASH"],
        restricted=["TLT", "EFA", "BTC_PROXY"],
        max_asset=0.20,
        max_risky=0.35,
        min_cash=0.10,
    )
    allocator = PortfolioAllocationAgent()
    proposal = allocator.propose(
        run_id="RUN-RES",
        rebalance_id="REB-1",
        client=client,
        market_insight=_make_insight(MarketRegime.NORMAL),
    )
    weights = proposal.target_weights
    assert set(weights.keys()).issubset({"SHY", "SPY", "CASH"})
    assert weights.get("SHY", 0.0) <= 0.20 + 1e-6
    assert weights.get("SPY", 0.0) <= 0.20 + 1e-6
    # Excess unabsorbable capacity flows safely into CASH >= 0.10
    assert weights["CASH"] >= 0.60 - 1e-6
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)


def test_constraint_projection_enforces_caps_and_rejects_infeasible_inputs():
    client = _make_client(RiskTolerance.CONSERVATIVE)

    # Raw weights violate max_single (0.70 > 0.20), max_risky (0.75 > 0.35), and min_cash (0.0 < 0.10)
    raw = {"SPY": 0.70, "EFA": 0.05, "SHY": 0.15, "IEF": 0.10, "CASH": 0.0}
    projected = project_weights_to_constraints(raw, client)
    assert sum(projected.values()) == pytest.approx(1.0, abs=1e-6)
    assert projected["CASH"] >= 0.10 - 1e-6
    assert max(v for k, v in projected.items() if k != "CASH") <= 0.20 + 1e-6
    risky = compute_exposure_and_concentration(projected)["risky_exposure"]
    assert risky <= 0.35 + 1e-6

    # Strict allow_excess_cash=False catches capacity shortfall when client permits too few assets
    narrow = _make_client(
        RiskTolerance.CONSERVATIVE,
        permitted=["SHY", "SPY", "CASH"],
        max_asset=0.20,
        min_cash=0.10,
    )
    with pytest.raises(InfeasibleAllocationError, match="cannot absorb target non-cash"):
        project_weights_to_constraints(
            {"SHY": 0.45, "SPY": 0.45, "CASH": 0.10},
            narrow,
            allow_excess_cash=False,
        )

    # Empty, negative, unknown, non-finite inputs raise InfeasibleAllocationError
    with pytest.raises(InfeasibleAllocationError):
        project_weights_to_constraints({}, client)
    with pytest.raises(InfeasibleAllocationError):
        project_weights_to_constraints({"SPY": -0.1, "CASH": 1.1}, client)
    with pytest.raises(InfeasibleAllocationError):
        project_weights_to_constraints({"FAKE_SYM": 0.5, "CASH": 0.5}, client)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(InfeasibleAllocationError):
            project_weights_to_constraints({"SPY": bad, "CASH": 0.5}, client)


def test_covariance_volatility_and_risk_contributions_math_and_edge_cases():
    # Analytical 2-asset covariance verification
    dates = pd.bdate_range(start=date(2024, 1, 2), periods=40).date
    rng = np.random.default_rng(10)
    r1 = rng.normal(0.0005, 0.01, size=40)
    r2 = 0.5 * r1 + rng.normal(0.0002, 0.005, size=40)
    p1 = 100.0 * np.exp(np.cumsum(r1))
    p2 = 50.0 * np.exp(np.cumsum(r2))
    df = pd.DataFrame(
        {
            "date": list(dates) * 2,
            "symbol": ["SPY"] * 40 + ["IEF"] * 40,
            "close": np.concatenate([p1, p2]),
        }
    )

    cov = compute_annualized_covariance(df, ["SPY", "IEF"], as_of_date=dates[-1], window=60)
    weights = {"SPY": 0.60, "IEF": 0.30, "CASH": 0.10}
    vol, rc = compute_portfolio_volatility_and_risk_contributions(weights, cov)

    expected_var = (
        0.60 ** 2 * cov.loc["SPY", "SPY"]
        + 0.30 ** 2 * cov.loc["IEF", "IEF"]
        + 2 * 0.60 * 0.30 * cov.loc["SPY", "IEF"]
    )
    assert vol == pytest.approx(math.sqrt(expected_var), rel=1e-10)
    assert sum(rc.values()) == pytest.approx(1.0, abs=1e-5)

    # Zero-variance constant asset edge case (no NaN or division-by-zero)
    const_df = pd.DataFrame(
        {
            "date": dates,
            "symbol": ["SHY"] * 40,
            "close": np.full(40, 82.0),
        }
    )
    const_cov = compute_annualized_covariance(const_df, ["SHY"], as_of_date=dates[-1])
    c_vol, c_rc = compute_portfolio_volatility_and_risk_contributions(
        {"SHY": 0.50, "CASH": 0.50}, const_cov
    )
    assert c_vol == 0.0
    assert c_rc == {"SHY": 0.0}

    # 100% cash portfolio
    cash_vol, cash_rc = compute_portfolio_volatility_and_risk_contributions({"CASH": 1.0}, cov)
    assert cash_vol == 0.0
    assert cash_rc == {}

    # Insufficient rows (< 2 return obs -> < 3 prices)
    tiny_df = df[df["date"] <= dates[1]].copy()
    with pytest.raises(ValueError, match="at least 2 daily return"):
        compute_annualized_covariance(tiny_df, ["SPY", "IEF"])

    # Drawdown calculation & validation
    assert compute_portfolio_drawdown(92_000.0, 100_000.0) == pytest.approx(-0.08)
    assert compute_portfolio_drawdown(105_000.0, 100_000.0) == pytest.approx(0.0)


def test_risk_management_agent_approves_compliant_and_rejects_all_breach_types():
    market_df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(market_df)
    target_date = sim_dates[150]

    intel_agent = MarketIntelligenceAgent("volatility_regime")
    allocator = PortfolioAllocationAgent()
    risk_agent = RiskManagementAgent(cov_window=60)
    insight = intel_agent.analyze(market_df, target_date)

    # All 3 tiers pass when produced by PortfolioAllocationAgent
    for tier in RiskTolerance:
        client = _make_client(tier)
        proposal = allocator.propose(
            run_id="RUN-R",
            rebalance_id="REB-1",
            client=client,
            market_insight=insight,
        )
        assessment = risk_agent.evaluate(
            client=client,
            proposal=proposal,
            market_df=market_df,
            as_of_date=target_date,
        )
        assert assessment.approved is True
        assert assessment.requires_adjustment is False
        assert assessment.breaches == []

    # 1. Conservative client: breach single-asset, risky exposure, min cash, AND volatility
    cons = _make_client(RiskTolerance.CONSERVATIVE)
    bad_prop = AllocationProposal(
        run_id="RUN-BAD",
        rebalance_id="REB-BAD",
        client_id=cons.client_id,
        as_of_date=target_date,
        target_weights={"SPY": 0.50, "QQQ": 0.45, "CASH": 0.05},
    )
    bad_assess = risk_agent.evaluate(
        client=cons,
        proposal=bad_prop,
        market_df=market_df,
        as_of_date=target_date,
    )
    assert bad_assess.approved is False
    assert bad_assess.requires_adjustment is True
    breach_text = " ".join(bad_assess.breaches)
    assert "MAX_SINGLE_ASSET_BREACH" in breach_text
    assert "MAX_RISKY_EXPOSURE_BREACH" in breach_text
    assert "MIN_CASH_BREACH" in breach_text
    assert "MAX_VOLATILITY_BREACH" in breach_text

    # 2. Drawdown breach detection across tiers
    mod = _make_client(RiskTolerance.MODERATE)
    mod_prop = allocator.propose(
        run_id="RUN-DD",
        rebalance_id="REB-DD",
        client=mod,
        market_insight=insight,
    )
    dd_assess = risk_agent.evaluate(
        client=mod,
        proposal=mod_prop,
        market_df=market_df,
        as_of_date=target_date,
        current_nav=80_000.0,
        peak_nav=100_000.0,  # -20% drawdown breaches Moderate -15% limit
    )
    assert dd_assess.approved is False
    assert dd_assess.current_drawdown == pytest.approx(-0.20)
    assert any("DRAWDOWN_LIMIT_BREACH" in b for b in dd_assess.breaches)


def test_determinism_causality_and_no_input_mutation():
    market_df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(market_df)
    target_date = sim_dates[100]
    prices = get_prices_on_date(market_df, target_date)

    client = _make_client(RiskTolerance.MODERATE)
    portfolio = PortfolioState(
        client_id=client.client_id,
        as_of_date=target_date,
        cash_balance=client.initial_capital,
        holdings={},
        prices=prices,
    )
    insight = MarketIntelligenceAgent("volatility_regime").analyze(market_df, target_date)

    client_snap = copy.deepcopy(client)
    portfolio_snap = copy.deepcopy(portfolio)
    insight_snap = copy.deepcopy(insight)
    market_snap = market_df.copy(deep=True)

    allocator = PortfolioAllocationAgent()
    risk_agent = RiskManagementAgent()

    prop_1 = allocator.propose(
        run_id="RUN-DET",
        rebalance_id="REB-01",
        client=client,
        market_insight=insight,
        current_portfolio=portfolio,
    )
    prop_2 = allocator.propose(
        run_id="RUN-DET",
        rebalance_id="REB-01",
        client=client,
        market_insight=insight,
        current_portfolio=portfolio,
    )
    assert prop_1.model_dump() == prop_2.model_dump()
    assert len(prop_1.proposed_trades) > 0
    assert all(t.side == TradeSide.BUY for t in prop_1.proposed_trades)

    # Verify causal risk evaluation is immune to future shocks
    shocked = market_df.copy()
    future_mask = shocked["date"] > target_date
    for col in ("open", "high", "low", "close"):
        shocked.loc[future_mask, col] *= 0.25

    assess_clean = risk_agent.evaluate(
        client=client, proposal=prop_1, market_df=market_df, as_of_date=target_date
    )
    assess_shocked = risk_agent.evaluate(
        client=client, proposal=prop_1, market_df=shocked, as_of_date=target_date
    )
    assert assess_clean.model_dump() == assess_shocked.model_dump()

    # Original objects must remain completely unmodified
    assert client == client_snap
    assert portfolio == portfolio_snap
    assert insight == insight_snap
    pd.testing.assert_frame_equal(market_df, market_snap)


def test_50_clients_allocation_passes_risk_across_market_dates():
    market_df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(market_df)
    clients = generate_50_clients(seed=42)

    intel_agent = MarketIntelligenceAgent("volatility_regime")
    allocator = PortfolioAllocationAgent()
    risk_agent = RiskManagementAgent(cov_window=60)

    # Sample across early, mid, and late simulation dates (including stress periods)
    sample_dates = sim_dates[::63]
    for d in sample_dates:
        insight = intel_agent.analyze(market_df, d)
        for client in clients:
            proposal = allocator.propose(
                run_id="RUN-50",
                rebalance_id=f"REB-{d.isoformat()}",
                client=client,
                market_insight=insight,
            )
            assessment = risk_agent.evaluate(
                client=client,
                proposal=proposal,
                market_df=market_df,
                as_of_date=d,
            )
            assert assessment.approved is True, (
                f"{client.client_id} ({client.risk_tolerance.value}) breached on {d} "
                f"({insight.regime_label}): {assessment.breaches}"
            )


def test_risk_agent_rejects_unpermitted_and_restricted_assets_independently():
    market_df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(market_df)
    target_date = sim_dates[100]
    risk_agent = RiskManagementAgent()

    # Conservative client permitting only SHY, IEF, SPY, CASH and explicitly restricting TLT
    cons = _make_client(
        RiskTolerance.CONSERVATIVE,
        permitted=["SHY", "IEF", "SPY", "CASH"],
        restricted=["TLT"],
    )

    # 1. Known catalog asset (GLD) that is NOT in client.permitted_assets
    unpermitted_prop = AllocationProposal(
        run_id="RUN-SUIT",
        rebalance_id="REB-UNPERM",
        client_id=cons.client_id,
        as_of_date=target_date,
        target_weights={"SHY": 0.40, "IEF": 0.30, "GLD": 0.15, "CASH": 0.15},
    )
    unperm_res = risk_agent.evaluate(
        client=cons, proposal=unpermitted_prop, market_df=market_df, as_of_date=target_date
    )
    assert unperm_res.approved is False
    assert any("UNPERMITTED_ASSET" in b for b in unperm_res.breaches)

    # 2. Explicitly restricted asset (TLT)
    restricted_prop = AllocationProposal(
        run_id="RUN-SUIT",
        rebalance_id="REB-RESTR",
        client_id=cons.client_id,
        as_of_date=target_date,
        target_weights={"SHY": 0.40, "IEF": 0.30, "TLT": 0.15, "CASH": 0.15},
    )
    restr_res = risk_agent.evaluate(
        client=cons, proposal=restricted_prop, market_df=market_df, as_of_date=target_date
    )
    assert restr_res.approved is False
    assert any("RESTRICTED_ASSET" in b for b in restr_res.breaches)


def test_risk_agent_rejects_mismatched_evaluation_date():
    market_df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(market_df)
    prop_date = sim_dates[100]
    eval_date = sim_dates[105]

    client = _make_client(RiskTolerance.MODERATE)
    prop = AllocationProposal(
        run_id="RUN-DATE",
        rebalance_id="REB-DATE",
        client_id=client.client_id,
        as_of_date=prop_date,
        target_weights={"SHY": 0.30, "IEF": 0.30, "SPY": 0.30, "CASH": 0.10},
    )
    risk_agent = RiskManagementAgent()
    with pytest.raises(ValueError, match="Evaluation date mismatch"):
        risk_agent.evaluate(
            client=client, proposal=prop, market_df=market_df, as_of_date=eval_date
        )


def test_risk_agent_validates_external_covariance_matrix_and_provenance():
    market_df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(market_df)
    eval_date = sim_dates[120]
    future_date = sim_dates[130]

    client = _make_client(RiskTolerance.MODERATE)
    syms = ["IEF", "SHY", "SPY", "TLT"]
    prop = AllocationProposal(
        run_id="RUN-COV",
        rebalance_id="REB-COV",
        client_id=client.client_id,
        as_of_date=eval_date,
        target_weights={"SHY": 0.22, "IEF": 0.22, "TLT": 0.22, "SPY": 0.24, "CASH": 0.10},
    )
    risk_agent = RiskManagementAgent()

    # Valid causal covariance matrix accepted
    valid_cov = build_causal_covariance(market_df, syms, as_of_date=eval_date, window=60)
    ok_res = risk_agent.evaluate(
        client=client,
        proposal=prop,
        market_df=market_df,
        as_of_date=eval_date,
        cov_matrix=valid_cov,
    )
    assert ok_res.approved is True
    assert ok_res.estimated_portfolio_vol > 0.0

    # Raw DataFrame without temporal provenance rejected
    with pytest.raises(ValueError, match="unverifiable temporal provenance"):
        risk_agent.evaluate(
            client=client,
            proposal=prop,
            market_df=market_df,
            as_of_date=eval_date,
            cov_matrix=valid_cov.matrix,  # type: ignore[arg-type]
        )

    # Future as_of_date covariance matrix rejected
    future_cov = build_causal_covariance(market_df, syms, as_of_date=future_date, window=60)
    with pytest.raises(ValueError, match="later than evaluation as_of_date"):
        risk_agent.evaluate(
            client=client,
            proposal=prop,
            market_df=market_df,
            as_of_date=eval_date,
            cov_matrix=future_cov,
        )

    # NaN and Infinity in covariance matrix rejected
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_mat = valid_cov.matrix.copy()
        bad_mat.iloc[0, 1] = bad_val
        bad_mat.iloc[1, 0] = bad_val
        with pytest.raises(ValueError, match="NaN or infinite"):
            risk_agent.evaluate(
                client=client,
                proposal=prop,
                market_df=market_df,
                as_of_date=eval_date,
                cov_matrix=CausalCovarianceMatrix(matrix=bad_mat, as_of_date=eval_date),
            )

    # Asymmetric covariance matrix rejected
    asym_mat = valid_cov.matrix.copy()
    asym_mat.iloc[0, 1] = asym_mat.iloc[1, 0] + 0.05
    with pytest.raises(ValueError, match="not symmetric"):
        risk_agent.evaluate(
            client=client,
            proposal=prop,
            market_df=market_df,
            as_of_date=eval_date,
            cov_matrix=CausalCovarianceMatrix(matrix=asym_mat, as_of_date=eval_date),
        )

    # Materially non-PSD covariance matrix rejected (off-diagonal > diagonal => neg eigenvalue)
    non_psd = pd.DataFrame(
        [
            [0.04, 0.08, 0.00, 0.00],
            [0.08, 0.04, 0.00, 0.00],
            [0.00, 0.00, 0.04, 0.00],
            [0.00, 0.00, 0.00, 0.04],
        ],
        index=syms,
        columns=syms,
    )
    with pytest.raises(ValueError, match="not positive semidefinite"):
        risk_agent.evaluate(
            client=client,
            proposal=prop,
            market_df=market_df,
            as_of_date=eval_date,
            cov_matrix=CausalCovarianceMatrix(matrix=non_psd, as_of_date=eval_date),
        )

    # Missing, duplicate, or unexpected symbols rejected
    missing_mat = valid_cov.matrix.iloc[:2, :2].copy()
    with pytest.raises(ValueError, match="dimensions"):
        risk_agent.evaluate(
            client=client,
            proposal=prop,
            market_df=market_df,
            as_of_date=eval_date,
            cov_matrix=CausalCovarianceMatrix(matrix=missing_mat, as_of_date=eval_date),
        )

    dup_mat = valid_cov.matrix.copy()
    dup_mat.index = ["IEF", "IEF", "SPY", "TLT"]
    with pytest.raises(ValueError, match="duplicate"):
        risk_agent.evaluate(
            client=client,
            proposal=prop,
            market_df=market_df,
            as_of_date=eval_date,
            cov_matrix=CausalCovarianceMatrix(matrix=dup_mat, as_of_date=eval_date),
        )

    unexp_mat = valid_cov.matrix.copy()
    unexp_mat.index = ["IEF", "SHY", "GLD", "TLT"]
    unexp_mat.columns = ["IEF", "SHY", "GLD", "TLT"]
    with pytest.raises(ValueError, match="mismatch"):
        risk_agent.evaluate(
            client=client,
            proposal=prop,
            market_df=market_df,
            as_of_date=eval_date,
            cov_matrix=CausalCovarianceMatrix(matrix=unexp_mat, as_of_date=eval_date),
        )
