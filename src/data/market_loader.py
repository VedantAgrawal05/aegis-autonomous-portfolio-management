"""Offline market dataset loader and integrity validator for AEGIS."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.config import DATASETS_DIR, INVESTABLE_SYMBOLS, WARMUP_DAYS


DEFAULT_MARKET_CSV = DATASETS_DIR / "market_prices.csv"
REQUIRED_MARKET_COLUMNS = {
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "is_synthetic",
}


def _validate_synthetic_flag_column(series: pd.Series) -> pd.Series:
    """Strictly validate every row is explicitly synthetic True (rejecting 'False', 0, NaN)."""
    parsed: list[bool] = []
    for raw in series.tolist():
        if isinstance(raw, (bool, np.bool_)):
            is_true = bool(raw)
        elif isinstance(raw, str):
            text = raw.strip().lower()
            if text == "true":
                is_true = True
            elif text == "false":
                is_true = False
            else:
                raise ValueError(
                    f"Invalid is_synthetic string value {raw!r}; expected boolean True."
                )
        else:
            raise ValueError(
                f"Invalid is_synthetic value {raw!r}; expected boolean True."
            )
        if not is_true:
            raise ValueError(
                "All rows in AEGIS offline market dataset must be explicitly marked is_synthetic=True."
            )
        parsed.append(True)
    return pd.Series(parsed, index=series.index, dtype=bool)


def validate_market_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate OHLCV market data schema, positivity, bounds, and synthetic tagging."""
    if df is None or df.empty:
        raise ValueError("Market dataset cannot be empty.")

    missing_cols = sorted(REQUIRED_MARKET_COLUMNS - set(df.columns))
    if missing_cols:
        raise ValueError(f"Market dataset is missing required columns: {missing_cols}")

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.date
    work["symbol"] = work["symbol"].astype(str).str.strip().str.upper()

    # Strictly enforce explicit synthetic tagging (avoid bool("False") == True pitfall)
    work["is_synthetic"] = _validate_synthetic_flag_column(work["is_synthetic"])

    expected_symbols = set(INVESTABLE_SYMBOLS)
    present_symbols = set(work["symbol"].unique())
    unexpected_symbols = sorted(present_symbols - expected_symbols)
    if unexpected_symbols:
        raise ValueError(
            f"Market dataset contains unexpected symbol(s): {unexpected_symbols}"
        )

    missing_symbols = sorted(expected_symbols - present_symbols)
    if missing_symbols:
        raise ValueError(f"Market dataset missing investable symbols: {missing_symbols}")

    if work.duplicated(subset=["date", "symbol"]).any():
        raise ValueError("Market dataset contains duplicate (date, symbol) rows.")

    counts_per_date = work.groupby("date")["symbol"].nunique()
    incomplete_dates = counts_per_date[counts_per_date != len(expected_symbols)]
    if not incomplete_dates.empty:
        bad_date = incomplete_dates.index[0]
        present_on_bad = set(work.loc[work["date"] == bad_date, "symbol"])
        missing_on_bad = sorted(expected_symbols - present_on_bad)
        raise ValueError(
            f"Trading date {bad_date} does not contain all {len(expected_symbols)} "
            f"expected symbols; missing: {missing_on_bad}."
        )

    price_cols = ["open", "high", "low", "close"]
    for col in price_cols:
        vals = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(f"Market dataset contains non-finite values in '{col}'.")
        if (vals <= 0.0).any():
            raise ValueError(f"Market dataset contains non-positive prices in '{col}'.")
        work[col] = vals

    vol_vals = pd.to_numeric(work["volume"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(vol_vals).all() or (vol_vals < 0.0).any():
        raise ValueError("Market dataset contains invalid or negative volume.")
    work["volume"] = vol_vals

    # OHLC structural consistency: low <= min(open, close) and high >= max(open, close)
    tol = 1e-6
    if (work["low"] > work[["open", "close"]].min(axis=1) + tol).any():
        raise ValueError("OHLC consistency violated: low > min(open, close).")
    if (work["high"] < work[["open", "close"]].max(axis=1) - tol).any():
        raise ValueError("OHLC consistency violated: high < max(open, close).")

    work = work.sort_values(["date", "symbol"]).reset_index(drop=True)
    return work


def load_synthetic_market_data(csv_path: str | Path = DEFAULT_MARKET_CSV) -> pd.DataFrame:
    """Load and validate the frozen offline synthetic market CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Synthetic market CSV not found at '{path}'. "
            "Run `python -m datasets.generate_synthetic_market` first."
        )
    df = pd.read_csv(path)
    return validate_market_dataframe(df)


def get_causal_market_slice(
    market_df: pd.DataFrame,
    as_of_date: date,
    drop_true_regime_labels: bool = True,
) -> pd.DataFrame:
    """Return strictly causal market rows with date <= as_of_date (zero lookahead)."""
    if market_df.empty:
        raise ValueError("Market DataFrame is empty.")

    work = market_df.copy()
    if not isinstance(work["date"].iloc[0], date):
        work["date"] = pd.to_datetime(work["date"]).dt.date

    sliced = work[work["date"] <= as_of_date].sort_values(["date", "symbol"]).reset_index(drop=True)
    if sliced.empty:
        raise ValueError(f"No market observations available on or before {as_of_date}.")

    if drop_true_regime_labels:
        sliced = sliced.drop(
            columns=["true_synthetic_regime", "true_synthetic_regime_label"],
            errors="ignore",
        )
    return sliced


def get_prices_on_date(market_df: pd.DataFrame, as_of_date: date) -> dict[str, float]:
    """Return closing prices for all assets on as_of_date plus CASH=1.0."""
    work = market_df
    if not work.empty and not isinstance(work["date"].iloc[0], date):
        work = market_df.copy()
        work["date"] = pd.to_datetime(work["date"]).dt.date

    day_rows = work[work["date"] == as_of_date]
    if day_rows.empty:
        raise KeyError(f"No market prices found for date {as_of_date}.")

    prices = {
        str(row["symbol"]).upper(): float(row["close"])
        for _, row in day_rows.iterrows()
    }
    prices["CASH"] = 1.0
    return prices


def get_simulation_dates(
    market_df: pd.DataFrame, warmup_days: int = WARMUP_DAYS
) -> list[date]:
    """Return ordered simulation trading dates following the warmup period."""
    dates = sorted(pd.to_datetime(market_df["date"]).dt.date.unique().tolist())
    if len(dates) <= warmup_days:
        raise ValueError(
            f"Need more than {warmup_days} warmup days; dataset only has {len(dates)}."
        )
    return dates[warmup_days:]
