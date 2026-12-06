"""Unit tests for synthetic market generation, loading, integrity, and causal slicing."""

from datetime import date
import pandas as pd
import pytest

from datasets.generate_synthetic_market import generate_synthetic_market_data
from src.core.config import INVESTABLE_SYMBOLS, SIMULATION_HORIZON_DAYS, WARMUP_DAYS
from src.data.market_loader import (
    get_causal_market_slice,
    get_prices_on_date,
    get_simulation_dates,
    load_synthetic_market_data,
    validate_market_dataframe,
)


def test_synthetic_market_generation_is_deterministic():
    df_a = generate_synthetic_market_data(seed=42)
    df_b = generate_synthetic_market_data(seed=42)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_frozen_synthetic_csv_matches_generator_and_integrity_rules():
    df = load_synthetic_market_data()
    expected = validate_market_dataframe(generate_synthetic_market_data(seed=42))

    assert len(df) == (WARMUP_DAYS + SIMULATION_HORIZON_DAYS) * len(INVESTABLE_SYMBOLS)
    assert df["date"].nunique() == 756
    assert set(df["symbol"].unique()) == set(INVESTABLE_SYMBOLS)
    assert bool(df["is_synthetic"].all()) is True
    assert (df["low"] <= df[["open", "close"]].min(axis=1) + 1e-6).all()
    assert (df["high"] >= df[["open", "close"]].max(axis=1) - 1e-6).all()
    assert (df["volume"] >= 0.0).all()

    sim_dates = get_simulation_dates(df)
    assert len(sim_dates) == SIMULATION_HORIZON_DAYS
    assert sim_dates[0] > pd.to_datetime(df["date"].min()).date()

    pd.testing.assert_frame_equal(df, expected)


def test_market_validator_rejects_corrupted_data():
    base = generate_synthetic_market_data(seed=42)

    # Non-synthetic flag rejected
    non_syn = base.copy()
    non_syn.loc[0, "is_synthetic"] = False
    with pytest.raises(ValueError, match="is_synthetic=True"):
        validate_market_dataframe(non_syn)

    # Negative price rejected
    neg_px = base.copy()
    neg_px.loc[0, "close"] = -10.0
    with pytest.raises(ValueError, match="non-positive prices"):
        validate_market_dataframe(neg_px)

    # OHLC inconsistency rejected
    bad_ohlc = base.copy()
    bad_ohlc.loc[0, "low"] = bad_ohlc.loc[0, "high"] + 1.0
    with pytest.raises(ValueError, match="OHLC consistency violated"):
        validate_market_dataframe(bad_ohlc)

    # Missing symbol globally rejected
    missing_sym = base[base["symbol"] != "SPY"].copy()
    with pytest.raises(ValueError, match="missing investable symbols"):
        validate_market_dataframe(missing_sym)

    # One missing asset on a single otherwise complete date rejected
    drop_one_idx = base[(base["date"] == base["date"].iloc[0]) & (base["symbol"] == "SPY")].index
    missing_on_date = base.drop(index=drop_one_idx).copy()
    with pytest.raises(ValueError, match="does not contain all 10 expected symbols"):
        validate_market_dataframe(missing_on_date)

    # Unexpected symbol rejected
    extra_row = base.iloc[[0]].copy()
    extra_row["symbol"] = "FAKE_ASSET"
    with_unexpected = pd.concat([base, extra_row], ignore_index=True)
    with pytest.raises(ValueError, match="unexpected symbol"):
        validate_market_dataframe(with_unexpected)

    # Duplicate (date, symbol) rejected
    dup_df = pd.concat([base, base.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate \\(date, symbol\\)"):
        validate_market_dataframe(dup_df)

    # Empty rejected
    with pytest.raises(ValueError, match="cannot be empty"):
        validate_market_dataframe(base.iloc[0:0])


@pytest.mark.parametrize("bad_flag", ["False", "false", "no", 0, 1, None, float("nan")])
def test_market_validator_rejects_string_false_and_invalid_synthetic_flags(bad_flag):
    base = generate_synthetic_market_data(seed=42)
    corrupted = base.copy()
    corrupted["is_synthetic"] = corrupted["is_synthetic"].astype(object)
    corrupted.loc[0, "is_synthetic"] = bad_flag
    with pytest.raises(ValueError, match="is_synthetic"):
        validate_market_dataframe(corrupted)


def test_market_validator_accepts_valid_complete_dataset_including_string_true():
    base = generate_synthetic_market_data(seed=42)
    validated = validate_market_dataframe(base)
    assert len(validated) == len(base)
    assert bool(validated["is_synthetic"].all()) is True

    str_true = base.copy()
    str_true["is_synthetic"] = "true"
    validated_str = validate_market_dataframe(str_true)
    assert bool(validated_str["is_synthetic"].all()) is True


def test_causal_slice_and_prices_on_date():
    df = load_synthetic_market_data()
    all_dates = sorted(df["date"].unique())
    cutoff = all_dates[300]

    sliced = get_causal_market_slice(df, as_of_date=cutoff, drop_true_regime_labels=True)
    assert sliced["date"].max() == cutoff
    assert "true_synthetic_regime" not in sliced.columns
    assert "true_synthetic_regime_label" not in sliced.columns

    prices = get_prices_on_date(df, as_of_date=cutoff)
    assert prices["CASH"] == pytest.approx(1.0)
    for sym in INVESTABLE_SYMBOLS:
        assert prices[sym] > 0.0

    with pytest.raises(KeyError, match="No market prices found"):
        get_prices_on_date(df, as_of_date=date(1999, 1, 1))
