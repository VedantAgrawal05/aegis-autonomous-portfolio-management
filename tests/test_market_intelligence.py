"""Unit tests for causal features, regime detection, Regime Alpha adapter, and no-lookahead."""

from datetime import date
import numpy as np
import pandas as pd
import pytest

from src.agents.market_intelligence import MarketIntelligenceAgent
from src.core.config import INVESTABLE_SYMBOLS
from src.data.market_loader import get_simulation_dates, load_synthetic_market_data
from src.models.assets import MarketRegime
from src.services.regime_adapter import (
    CausalVolatilityRegimeDetector,
    _sort_states_by_volatility,
    create_regime_detector,
)
from src.utils.finance_math import compute_market_feature_panel


def _build_constant_vol_market(
    days: int,
    daily_drift: float,
    daily_vol: float,
    seed: int = 7,
) -> pd.DataFrame:
    """Create a controlled synthetic multi-asset OHLCV panel for regime boundary tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=date(2023, 1, 2), periods=days).date
    rows: list[dict[str, object]] = []
    for sym in INVESTABLE_SYMBOLS:
        px = 100.0
        is_eq = sym in {"SPY", "EFA", "QQQ", "IWM"}
        sym_drift = daily_drift if is_eq else 0.0001
        sym_vol = daily_vol if is_eq else 0.002
        for d in dates:
            ret = sym_drift + sym_vol * float(rng.normal())
            new_close = max(1.0, px * float(np.exp(ret)))
            open_px = px
            spread = max(0.001, sym_vol * 0.5)
            high_px = max(open_px, new_close) * (1.0 + spread)
            low_px = max(0.5, min(open_px, new_close) * (1.0 - spread))
            rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": new_close,
                    "volume": 1_000_000.0,
                    "is_synthetic": True,
                }
            )
            px = new_close
    return pd.DataFrame(rows)


def _inject_future_crash(df: pd.DataFrame, after_date: date) -> pd.DataFrame:
    """Severely corrupt all prices strictly after `after_date` to test lookahead immunity."""
    shocked = df.copy()
    future_mask = shocked["date"] > after_date
    for col in ("open", "high", "low", "close"):
        shocked.loc[future_mask, col] = shocked.loc[future_mask, col] * 0.35
    shocked.loc[future_mask, "volume"] = shocked.loc[future_mask, "volume"] * 12.0
    return shocked


def test_causal_features_have_zero_lookahead_bias():
    df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(df)
    target_date = sim_dates[120]

    truncated = df[df["date"] <= target_date].copy()
    shocked_future = _inject_future_crash(df, after_date=target_date)

    panel_trunc, assets_trunc = compute_market_feature_panel(truncated, as_of_date=target_date)
    panel_full, assets_full = compute_market_feature_panel(df, as_of_date=target_date)
    panel_shock, assets_shock = compute_market_feature_panel(shocked_future, as_of_date=target_date)

    pd.testing.assert_frame_equal(panel_trunc, panel_full)
    pd.testing.assert_frame_equal(panel_trunc, panel_shock)
    for sym in INVESTABLE_SYMBOLS:
        pd.testing.assert_frame_equal(assets_trunc[sym], assets_full[sym])
        pd.testing.assert_frame_equal(assets_trunc[sym], assets_shock[sym])


@pytest.mark.parametrize("method", ["volatility_regime", "regime_alpha_gmm", "regime_alpha_hmm"])
def test_market_intelligence_agent_has_zero_lookahead_bias(method):
    df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(df)
    target_date = sim_dates[200]

    truncated = df[df["date"] <= target_date].copy()
    shocked_future = _inject_future_crash(df, after_date=target_date)

    agent = MarketIntelligenceAgent(detector_method=method)
    insight_trunc = agent.analyze(truncated, as_of_date=target_date)
    insight_full = agent.analyze(df, as_of_date=target_date)
    insight_shock = agent.analyze(shocked_future, as_of_date=target_date)

    assert insight_trunc.regime_id == insight_full.regime_id == insight_shock.regime_id
    assert insight_trunc.regime_probabilities == insight_full.regime_probabilities == insight_shock.regime_probabilities
    assert insight_trunc.market_volatility_20d == pytest.approx(insight_shock.market_volatility_20d)
    assert insight_trunc.market_trend_20d == pytest.approx(insight_shock.market_trend_20d)
    assert insight_trunc.market_drawdown_60d == pytest.approx(insight_shock.market_drawdown_60d)
    assert insight_trunc.asset_volatilities == insight_shock.asset_volatilities
    assert insight_trunc.asset_momentum == insight_shock.asset_momentum


def test_volatility_detector_classifies_calm_vs_crisis_regimes():
    calm_df = _build_constant_vol_market(days=120, daily_drift=0.0006, daily_vol=0.0045, seed=11)
    calm_date = sorted(calm_df["date"].unique())[-1]
    agent = MarketIntelligenceAgent(detector_method="volatility_regime")
    calm_insight = agent.analyze(calm_df, as_of_date=calm_date)

    assert calm_insight.regime_id in (MarketRegime.CALM_BULL, MarketRegime.NORMAL)
    assert sum(calm_insight.regime_probabilities.values()) == pytest.approx(1.0, abs=1e-4)

    # Inject a sharp multi-week crisis at the tail
    crisis_df = _build_constant_vol_market(days=120, daily_drift=0.0004, daily_vol=0.005, seed=12)
    dates = sorted(crisis_df["date"].unique())
    crisis_tail = set(dates[-25:])
    eq_mask = crisis_df["symbol"].isin(["SPY", "EFA", "QQQ", "IWM"]) & crisis_df["date"].isin(crisis_tail)
    # Apply progressive sharp drawdown + high daily volatility
    rng = np.random.default_rng(99)
    for sym in ("SPY", "EFA", "QQQ", "IWM"):
        mask = (crisis_df["symbol"] == sym) & crisis_df["date"].isin(crisis_tail)
        idxs = crisis_df.index[mask].tolist()
        prev_px = float(crisis_df.loc[idxs[0] - 1, "close"]) if idxs[0] > 0 else 100.0
        for pos, row_idx in enumerate(idxs):
            shock_ret = -0.012 + 0.025 * float(rng.normal())
            new_close = max(1.0, prev_px * float(np.exp(shock_ret)))
            crisis_df.loc[row_idx, "open"] = prev_px
            crisis_df.loc[row_idx, "close"] = new_close
            crisis_df.loc[row_idx, "high"] = max(prev_px, new_close) * 1.018
            crisis_df.loc[row_idx, "low"] = min(prev_px, new_close) * 0.982
            prev_px = new_close

    crisis_date = dates[-1]
    crisis_insight = agent.analyze(crisis_df, as_of_date=crisis_date)
    assert crisis_insight.regime_id == MarketRegime.HIGH_VOL_STRESS
    assert crisis_insight.market_drawdown_60d < -0.08
    assert sum(crisis_insight.regime_probabilities.values()) == pytest.approx(1.0, abs=1e-4)


def test_simulation_horizon_regime_detection_across_sampled_days():
    df = load_synthetic_market_data()
    sim_dates = get_simulation_dates(df)
    agent = MarketIntelligenceAgent(detector_method="volatility_regime")

    insights = [agent.analyze(df, d) for d in sim_dates[::10]]
    assert len(insights) > 40
    observed_regimes = {ins.regime_id for ins in insights}
    assert len(observed_regimes) >= 3

    calm_vols = [ins.market_volatility_20d for ins in insights if ins.regime_id == MarketRegime.CALM_BULL]
    stress_vols = [ins.market_volatility_20d for ins in insights if ins.regime_id == MarketRegime.HIGH_VOL_STRESS]
    if calm_vols and stress_vols:
        assert np.mean(stress_vols) > np.mean(calm_vols)


def test_semantic_volatility_ordering_prevents_label_switching():
    raw_vols = np.array([0.35, 0.38, 0.08, 0.09, 0.21, 0.22, 0.14, 0.15])
    # Arbitrary unordered cluster IDs: 0=stress, 1=calm, 2=elevated, 3=normal
    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    mapping = _sort_states_by_volatility(raw_vols, labels, n_components=4)

    assert mapping[1] == 0  # lowest vol -> CALM_BULL (0)
    assert mapping[3] == 1  # second lowest -> NORMAL (1)
    assert mapping[2] == 2  # third -> ELEVATED_VOL (2)
    assert mapping[0] == 3  # highest vol -> HIGH_VOL_STRESS (3)


def test_market_intelligence_edge_cases():
    df = load_synthetic_market_data()

    # Unsupported detector method
    with pytest.raises(ValueError, match="Unsupported regime detector"):
        create_regime_detector("unknown_magic_model")

    agent = MarketIntelligenceAgent(detector_method="volatility_regime")

    # Missing exact date (e.g. weekend)
    with pytest.raises(KeyError, match="not present in market data"):
        agent.analyze(df, as_of_date=date(2024, 1, 6))  # Saturday

    # Insufficient warmup history (< 20 days -> NaN 20d indicators)
    early_date = sorted(df["date"].unique())[5]
    with pytest.raises(ValueError, match="Insufficient history"):
        agent.analyze(df, as_of_date=early_date)

    # Insufficient history for ML adapter (< 90 valid rows)
    gmm_agent = MarketIntelligenceAgent(detector_method="regime_alpha_gmm")
    mid_warmup_date = sorted(df["date"].unique())[70]
    with pytest.raises(ValueError, match="Insufficient history"):
        gmm_agent.analyze(df, as_of_date=mid_warmup_date)


def _panel_with_tail_override(
    vol_20d: float,
    gk_vol_20d: float,
    ret_20d: float,
    drawdown_60d: float,
) -> tuple[pd.DataFrame, date]:
    dates = pd.bdate_range(start=date(2024, 1, 2), periods=65).date
    panel = pd.DataFrame(
        {
            "date": dates,
            "mkt_vol_20d": np.full(65, 0.12, dtype=float),
            "mkt_gk_vol_20d": np.full(65, 0.12, dtype=float),
            "mkt_ret_20d": np.full(65, 0.01, dtype=float),
            "mkt_drawdown_60d": np.full(65, -0.01, dtype=float),
        }
    )
    panel.loc[panel.index[-1], "mkt_vol_20d"] = vol_20d
    panel.loc[panel.index[-1], "mkt_gk_vol_20d"] = gk_vol_20d
    panel.loc[panel.index[-1], "mkt_ret_20d"] = ret_20d
    panel.loc[panel.index[-1], "mkt_drawdown_60d"] = drawdown_60d
    return panel, dates[-1]


def test_crisis_guardrail_forces_stress_and_probability_agreement():
    detector = CausalVolatilityRegimeDetector()

    # Case 1: Severe drawdown (-14%) even with low trailing volatility (9%)
    dd_panel, dd_date = _panel_with_tail_override(
        vol_20d=0.09, gk_vol_20d=0.09, ret_20d=-0.02, drawdown_60d=-0.14
    )
    # Case 2: Extreme volatility (33%) even with mild drawdown (-2%)
    vol_panel, vol_date = _panel_with_tail_override(
        vol_20d=0.34, gk_vol_20d=0.32, ret_20d=0.01, drawdown_60d=-0.02
    )

    for panel, target_date in ((dd_panel, dd_date), (vol_panel, vol_date)):
        res = detector.detect(panel, as_of_date=target_date)
        probs = res.probabilities

        assert res.regime_id == MarketRegime.HIGH_VOL_STRESS
        assert all(0.0 <= p <= 1.0 for p in probs.values())
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-6)
        assert probs["3"] > max(probs["0"], probs["1"], probs["2"])
        max_regime = max(probs, key=lambda k: probs[k])
        assert int(max_regime) == int(res.regime_id.value)
        assert res.confidence == pytest.approx(probs["3"])
