"""Strictly causal quantitative feature engineering utilities.

Indicator formulas (multi-horizon log returns, realized volatility, Garman-Klass
volatility, RSI-14, and ATR-14) are adapted from `regime-alpha-benchmark/src/features.py`
by `sakshibhongle1221` for daily multi-asset wealth-management bars. All rolling and
expanding calculations depend exclusively on observations at or before `as_of_date`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from src.core.config import ASSET_CATALOG, RISKY_ASSET_CLASSES, TRADING_DAYS_PER_YEAR


CORE_EQUITY_BASKET: tuple[str, ...] = ("SPY", "EFA", "QQQ", "IWM")


def _rolling_mean_1d(arr: np.ndarray, window: int) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if len(arr) < window:
        return out
    is_nan = np.isnan(arr)
    clean = np.where(is_nan, 0.0, arr)
    csum = np.empty(len(arr) + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(clean, out=csum[1:])
    nan_csum = np.empty(len(arr) + 1, dtype=np.int64)
    nan_csum[0] = 0
    np.cumsum(is_nan.astype(np.int64), out=nan_csum[1:])
    valid = (nan_csum[window:] - nan_csum[:-window]) == 0
    means = (csum[window:] - csum[:-window]) / float(window)
    out[window - 1 :] = np.where(valid, means, np.nan)
    return out


def _rolling_sum_1d(arr: np.ndarray, window: int) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if len(arr) < window:
        return out
    is_nan = np.isnan(arr)
    clean = np.where(is_nan, 0.0, arr)
    csum = np.empty(len(arr) + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(clean, out=csum[1:])
    nan_csum = np.empty(len(arr) + 1, dtype=np.int64)
    nan_csum[0] = 0
    np.cumsum(is_nan.astype(np.int64), out=nan_csum[1:])
    valid = (nan_csum[window:] - nan_csum[:-window]) == 0
    sums = csum[window:] - csum[:-window]
    out[window - 1 :] = np.where(valid, sums, np.nan)
    return out


def _rolling_std_1d(arr: np.ndarray, window: int) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if len(arr) < window or window < 2:
        return out
    win = np.lib.stride_tricks.sliding_window_view(arr, window)
    out[window - 1 :] = np.std(win, axis=1, ddof=1)
    return out


def _rolling_max_min1_1d(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n < window:
        return np.maximum.accumulate(arr)
    out = np.empty(n, dtype=np.float64)
    out[: window - 1] = np.maximum.accumulate(arr[: window - 1])
    win = np.lib.stride_tricks.sliding_window_view(arr, window)
    out[window - 1 :] = np.max(win, axis=1)
    return out


def _safe_row_nanmean(mat: np.ndarray) -> np.ndarray:
    mask = ~np.isnan(mat)
    counts = mask.sum(axis=1)
    sums = np.where(mask, mat, 0.0).sum(axis=1)
    out = np.full(mat.shape[0], np.nan, dtype=np.float64)
    valid = counts > 0
    out[valid] = sums[valid] / counts[valid]
    return out


def _rsi_from_array(close_arr: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close_arr)
    delta = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        delta[1:] = close_arr[1:] - close_arr[:-1]
    gain = np.where(np.isnan(delta), np.nan, np.maximum(delta, 0.0))
    loss = np.where(np.isnan(delta), np.nan, np.maximum(-delta, 0.0))
    avg_gain = _rolling_mean_1d(gain, period)
    avg_loss = _rolling_mean_1d(loss, period)
    rs = avg_gain / (avg_loss + 1e-12)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return np.clip(rsi, 0.0, 100.0)


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute causal Wilder-style simple-moving RSI bounded in [0, 100]."""
    close_arr = close.to_numpy(dtype=np.float64)
    return pd.Series(_rsi_from_array(close_arr, period=period), index=close.index)


def compute_garman_klass_vol(
    df: pd.DataFrame, window: int = 20, trading_days: int = TRADING_DAYS_PER_YEAR
) -> pd.Series:
    """Compute causal annualized Garman-Klass OHLC volatility."""
    high_arr = df["high"].to_numpy(dtype=np.float64)
    low_arr = df["low"].to_numpy(dtype=np.float64)
    close_arr = df["close"].to_numpy(dtype=np.float64)
    open_arr = df["open"].to_numpy(dtype=np.float64)
    log_hl = np.log(high_arr / low_arr) ** 2
    log_co = np.log(close_arr / open_arr) ** 2
    gk_var = np.maximum(0.0, 0.5 * log_hl - (2.0 * np.log(2.0) - 1.0) * log_co)
    return pd.Series(np.sqrt(_rolling_mean_1d(gk_var, window) * trading_days), index=df.index)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute causal Average True Range (ATR)."""
    high_arr = df["high"].to_numpy(dtype=np.float64)
    low_arr = df["low"].to_numpy(dtype=np.float64)
    close_arr = df["close"].to_numpy(dtype=np.float64)
    prev_close = np.empty_like(close_arr)
    prev_close[0] = np.nan
    prev_close[1:] = close_arr[:-1]
    hl = high_arr - low_arr
    hpc = np.abs(high_arr - prev_close)
    lpc = np.abs(low_arr - prev_close)
    tr = np.fmax(hl, np.fmax(hpc, lpc))
    return pd.Series(_rolling_mean_1d(tr, period), index=df.index)


def compute_drawdown(close: pd.Series, window: int = 60) -> pd.Series:
    """Compute causal rolling drawdown from the trailing `window`-day peak (<= 0.0)."""
    close_arr = close.to_numpy(dtype=np.float64)
    rolling_peak = _rolling_max_min1_1d(close_arr, window)
    dd = np.minimum(0.0, (close_arr - rolling_peak) / rolling_peak)
    return pd.Series(dd, index=close.index)


def _compute_asset_features_from_arrays(
    dates_arr: np.ndarray,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
) -> pd.DataFrame:
    n = len(close_arr)
    ann_factor = math.sqrt(TRADING_DAYS_PER_YEAR)

    data: dict[str, object] = {"date": dates_arr, "close": close_arr}
    for horizon in (1, 5, 20, 60):
        ret = np.full(n, np.nan, dtype=np.float64)
        if n > horizon:
            ret[horizon:] = np.log(close_arr[horizon:] / close_arr[:-horizon])
        data[f"ret_{horizon}d"] = ret

    ret_1d = data["ret_1d"]
    assert isinstance(ret_1d, np.ndarray)
    for window in (10, 20, 60):
        data[f"vol_{window}d"] = _rolling_std_1d(ret_1d, window) * ann_factor

    log_hl = np.log(high_arr / low_arr) ** 2
    log_co = np.log(close_arr / open_arr) ** 2
    gk_var = np.maximum(0.0, 0.5 * log_hl - (2.0 * np.log(2.0) - 1.0) * log_co)
    data["gk_vol_20d"] = np.sqrt(_rolling_mean_1d(gk_var, 20) * TRADING_DAYS_PER_YEAR)

    data["rsi_14"] = _rsi_from_array(close_arr, period=14)

    prev_close = np.empty_like(close_arr)
    prev_close[0] = np.nan
    prev_close[1:] = close_arr[:-1]
    tr = np.fmax(
        high_arr - low_arr,
        np.fmax(np.abs(high_arr - prev_close), np.abs(low_arr - prev_close)),
    )
    atr_14 = _rolling_mean_1d(tr, 14)
    data["atr_14"] = atr_14
    data["atr_pct_14"] = atr_14 / close_arr

    rolling_peak = _rolling_max_min1_1d(close_arr, 60)
    data["drawdown_60d"] = np.minimum(0.0, (close_arr - rolling_peak) / rolling_peak)
    return pd.DataFrame(data)


def compute_asset_features(asset_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal technical & volatility features for one asset."""
    df = (
        asset_df
        if asset_df["date"].is_monotonic_increasing
        else asset_df.sort_values("date")
    )
    return _compute_asset_features_from_arrays(
        dates_arr=df["date"].to_numpy(),
        open_arr=df["open"].to_numpy(dtype=np.float64),
        high_arr=df["high"].to_numpy(dtype=np.float64),
        low_arr=df["low"].to_numpy(dtype=np.float64),
        close_arr=df["close"].to_numpy(dtype=np.float64),
    )


def compute_market_feature_panel(
    market_df: pd.DataFrame,
    as_of_date: Optional[date] = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build strictly causal per-asset and composite market feature DataFrames.

    Never reads future rows past `as_of_date` and ignores any synthetic label columns.
    """
    work = market_df
    if not work.empty and not isinstance(work["date"].iloc[0], date):
        work = market_df.copy()
        work["date"] = pd.to_datetime(work["date"]).dt.date

    if as_of_date is not None:
        work = work[work["date"] <= as_of_date]

    if work.empty:
        raise ValueError("No market data available for causal feature computation.")

    work = work.sort_values(["date", "symbol"], kind="mergesort")

    per_asset: dict[str, pd.DataFrame] = {}
    symbols_arr = work["symbol"].to_numpy()
    dates_all = work["date"].to_numpy()
    open_all = work["open"].to_numpy(dtype=np.float64)
    high_all = work["high"].to_numpy(dtype=np.float64)
    low_all = work["low"].to_numpy(dtype=np.float64)
    close_all = work["close"].to_numpy(dtype=np.float64)

    for sym in sorted({str(s) for s in symbols_arr}):
        mask = symbols_arr == sym
        per_asset[sym] = _compute_asset_features_from_arrays(
            dates_arr=dates_all[mask],
            open_arr=open_all[mask],
            high_arr=high_all[mask],
            low_arr=low_all[mask],
            close_arr=close_all[mask],
        )

    # Construct an equal-weighted core equity basket composite strictly from causal asset bars
    basket_symbols = [s for s in CORE_EQUITY_BASKET if s in per_asset]
    if not basket_symbols:
        basket_symbols = sorted(per_asset.keys())

    dates_arr = per_asset[basket_symbols[0]]["date"].to_numpy()
    aligned = all(
        len(per_asset[s]) == len(dates_arr)
        and (per_asset[s]["date"].to_numpy() == dates_arr).all()
        for s in basket_symbols[1:]
    )
    if aligned:
        ret_mean = _safe_row_nanmean(
            np.column_stack([per_asset[s]["ret_1d"].to_numpy(dtype=np.float64) for s in basket_symbols])
        )
        gk_series = _safe_row_nanmean(
            np.column_stack([per_asset[s]["gk_vol_20d"].to_numpy(dtype=np.float64) for s in basket_symbols])
        )
        atr_series = _safe_row_nanmean(
            np.column_stack([per_asset[s]["atr_pct_14"].to_numpy(dtype=np.float64) for s in basket_symbols])
        )
        mkt_ret_arr = np.where(np.isnan(ret_mean), 0.0, ret_mean)
    else:
        ret_matrix = pd.concat(
            [per_asset[s].set_index("date")["ret_1d"] for s in basket_symbols],
            axis=1,
        )
        gk_matrix = pd.concat(
            [per_asset[s].set_index("date")["gk_vol_20d"] for s in basket_symbols],
            axis=1,
        )
        atr_matrix = pd.concat(
            [per_asset[s].set_index("date")["atr_pct_14"] for s in basket_symbols],
            axis=1,
        )
        mkt_ret_arr = ret_matrix.mean(axis=1).fillna(0.0).to_numpy(dtype=np.float64)
        gk_series = gk_matrix.mean(axis=1).to_numpy(dtype=np.float64)
        atr_series = atr_matrix.mean(axis=1).to_numpy(dtype=np.float64)

    synthetic_index = 100.0 * np.exp(np.cumsum(mkt_ret_arr))
    ann_factor = math.sqrt(TRADING_DAYS_PER_YEAR)
    peak_idx = _rolling_max_min1_1d(synthetic_index, 60)

    market_panel = pd.DataFrame(
        {
            "date": dates_arr,
            "mkt_ret_1d": mkt_ret_arr,
            "mkt_ret_5d": _rolling_sum_1d(mkt_ret_arr, 5),
            "mkt_ret_20d": _rolling_sum_1d(mkt_ret_arr, 20),
            "mkt_ret_60d": _rolling_sum_1d(mkt_ret_arr, 60),
            "mkt_vol_10d": _rolling_std_1d(mkt_ret_arr, 10) * ann_factor,
            "mkt_vol_20d": _rolling_std_1d(mkt_ret_arr, 20) * ann_factor,
            "mkt_vol_60d": _rolling_std_1d(mkt_ret_arr, 60) * ann_factor,
            "mkt_gk_vol_20d": gk_series,
            "mkt_atr_pct_14": atr_series,
            "mkt_rsi_14": _rsi_from_array(synthetic_index, period=14),
            "mkt_drawdown_60d": np.minimum(0.0, (synthetic_index - peak_idx) / peak_idx),
        }
    )

    return market_panel, per_asset


def compute_annualized_covariance(
    market_df: pd.DataFrame,
    symbols: list[str],
    as_of_date: Optional[date] = None,
    window: int = 60,
) -> pd.DataFrame:
    """Compute strictly causal annualized float64 covariance matrix over trailing `window` days."""
    non_cash = sorted({s.strip().upper() for s in symbols if s.strip().upper() != "CASH"})
    if not non_cash:
        return pd.DataFrame(dtype=np.float64)

    if window < 2:
        raise ValueError(f"Covariance window must be >= 2, got {window}.")

    work = market_df.copy()
    if work.empty:
        raise ValueError("Market DataFrame is empty; cannot compute covariance.")

    if not isinstance(work["date"].iloc[0], date):
        work["date"] = pd.to_datetime(work["date"]).dt.date

    if as_of_date is not None:
        work = work[work["date"] <= as_of_date]

    work = work[work["symbol"].isin(non_cash)]
    missing = sorted(set(non_cash) - set(work["symbol"].unique()))
    if missing:
        raise ValueError(f"Missing market history for symbol(s): {missing}")

    pivot = work.pivot(index="date", columns="symbol", values="close").sort_index()
    pivot = pivot[non_cash].astype(np.float64)

    if not np.isfinite(pivot.to_numpy(dtype=np.float64)).all():
        raise ValueError("Non-finite price values encountered in covariance calculation.")
    if (pivot.to_numpy(dtype=np.float64) <= 0.0).any():
        raise ValueError("Non-positive price values encountered in covariance calculation.")

    returns = pivot.pct_change().dropna(how="any")
    if len(returns) < 2:
        raise ValueError(
            f"Need at least 2 daily return observations for covariance, found {len(returns)}."
        )

    tail_returns = returns.tail(window)
    cov = tail_returns.cov(ddof=1).astype(np.float64) * float(TRADING_DAYS_PER_YEAR)

    cov_arr = cov.to_numpy(dtype=np.float64)
    if not np.isfinite(cov_arr).all():
        raise ValueError("Covariance matrix contains non-finite values.")

    # Symmetrize to remove tiny floating-point asymmetry
    cov_arr = 0.5 * (cov_arr + cov_arr.T)
    return pd.DataFrame(cov_arr, index=non_cash, columns=non_cash, dtype=np.float64)


def compute_portfolio_volatility_and_risk_contributions(
    weights: dict[str, float],
    cov_matrix: pd.DataFrame,
) -> tuple[float, dict[str, float]]:
    """Compute expected annualized portfolio volatility and component risk contributions."""
    for sym, w in weights.items():
        if not math.isfinite(float(w)) or float(w) < -1e-9:
            raise ValueError(f"Invalid weight for '{sym}': {w}")

    investable = [
        sym for sym, w in weights.items() if sym != "CASH" and float(w) > 0.0
    ]
    if not investable or cov_matrix.empty:
        return 0.0, {}

    missing = sorted(set(investable) - set(cov_matrix.index))
    if missing:
        raise ValueError(f"Covariance matrix missing symbol(s): {missing}")

    ordered = sorted(cov_matrix.index.tolist())
    w_vec = np.array([max(0.0, float(weights.get(s, 0.0))) for s in ordered], dtype=np.float64)
    cov_arr = cov_matrix.loc[ordered, ordered].to_numpy(dtype=np.float64)
    if not np.isfinite(cov_arr).all():
        raise ValueError("Covariance matrix contains non-finite values.")

    variance = max(0.0, float(w_vec @ cov_arr @ w_vec))
    portfolio_vol = float(math.sqrt(variance))
    if portfolio_vol <= 1e-12:
        return 0.0, {s: 0.0 for s in investable}

    marginal_rc = (cov_arr @ w_vec) / portfolio_vol
    component_rc = w_vec * marginal_rc
    pct_rc = {
        sym: round(float(rc_val / portfolio_vol), 6)
        for sym, w_val, rc_val in zip(ordered, w_vec, component_rc)
        if w_val > 0.0
    }
    return portfolio_vol, pct_rc


def compute_exposure_and_concentration(weights: dict[str, float]) -> dict[str, float]:
    """Calculate single-asset max weight, risky-class exposure, cash weight, and HHI."""
    for sym, w in weights.items():
        if not math.isfinite(float(w)) or float(w) < -1e-9:
            raise ValueError(f"Invalid portfolio weight for '{sym}': {w}")

    non_cash = {
        sym: max(0.0, float(w))
        for sym, w in weights.items()
        if sym != "CASH" and float(w) > 0.0
    }
    max_single = max(non_cash.values(), default=0.0)
    risky_exposure = sum(
        w
        for sym, w in non_cash.items()
        if sym in ASSET_CATALOG and ASSET_CATALOG[sym].asset_class in RISKY_ASSET_CLASSES
    )
    cash_weight = max(0.0, float(weights.get("CASH", 0.0)))
    hhi = sum(w ** 2 for w in non_cash.values())
    return {
        "max_single_weight": float(max_single),
        "risky_exposure": float(risky_exposure),
        "cash_weight": float(cash_weight),
        "concentration_hhi": float(min(1.0, max(0.0, hhi))),
    }


def compute_portfolio_drawdown(current_nav: float, peak_nav: float) -> float:
    """Compute portfolio drawdown <= 0.0 relative to historical peak NAV."""
    if not (math.isfinite(current_nav) and math.isfinite(peak_nav)):
        raise ValueError("NAV values for drawdown must be finite.")
    if peak_nav <= 0.0:
        raise ValueError(f"peak_nav must be positive, got {peak_nav}.")
    if current_nav < 0.0:
        raise ValueError(f"current_nav cannot be negative, got {current_nav}.")
    return float(min(0.0, (current_nav - peak_nav) / peak_nav))


@dataclass(frozen=True)
class CausalCovarianceMatrix:
    """Covariance matrix paired with explicit temporal provenance (`as_of_date`)."""

    matrix: pd.DataFrame
    as_of_date: date
    window: int = 60


def build_causal_covariance(
    market_df: pd.DataFrame,
    symbols: list[str],
    as_of_date: date,
    window: int = 60,
) -> CausalCovarianceMatrix:
    """Compute a CausalCovarianceMatrix anchored explicitly at `as_of_date`."""
    mat = compute_annualized_covariance(
        market_df, symbols, as_of_date=as_of_date, window=window
    )
    return CausalCovarianceMatrix(matrix=mat, as_of_date=as_of_date, window=window)


def validate_covariance_matrix(
    cov_data: object,
    required_symbols: list[str],
    evaluation_date: date,
) -> pd.DataFrame:
    """Strictly validate an externally supplied covariance matrix and its provenance."""
    if not isinstance(cov_data, CausalCovarianceMatrix):
        raise ValueError(
            "External cov_matrix must be a CausalCovarianceMatrix with explicit as_of_date; "
            "raw matrices have unverifiable temporal provenance."
        )

    if cov_data.as_of_date > evaluation_date:
        raise ValueError(
            f"Covariance matrix as_of_date ({cov_data.as_of_date}) is later than "
            f"evaluation as_of_date ({evaluation_date}); potential lookahead rejected."
        )

    mat = cov_data.matrix
    if not isinstance(mat, pd.DataFrame):
        raise ValueError("CausalCovarianceMatrix.matrix must be a pandas DataFrame.")

    req = sorted({s.strip().upper() for s in required_symbols if s.strip().upper() != "CASH"})
    if not req:
        if not mat.empty:
            raise ValueError(
                "Expected empty covariance matrix for 100% cash allocation."
            )
        return pd.DataFrame(dtype=np.float64)

    if mat.empty:
        raise ValueError("Supplied covariance matrix is empty.")

    row_labels = [str(s).strip().upper() for s in mat.index]
    col_labels = [str(s).strip().upper() for s in mat.columns]

    if len(row_labels) != len(set(row_labels)) or len(col_labels) != len(set(col_labels)):
        raise ValueError("Covariance matrix contains duplicate row or column symbols.")

    if mat.shape != (len(req), len(req)):
        raise ValueError(
            f"Covariance matrix dimensions {mat.shape} do not match required "
            f"non-cash portfolio asset count ({len(req)}, {len(req)})."
        )

    req_set = set(req)
    row_set = set(row_labels)
    col_set = set(col_labels)
    if row_set != req_set or col_set != req_set:
        missing = sorted(req_set - (row_set & col_set))
        unexpected = sorted((row_set | col_set) - req_set)
        raise ValueError(
            f"Covariance matrix symbols mismatch required assets {req}: "
            f"missing={missing}, unexpected={unexpected}."
        )

    reindexed = mat.copy()
    reindexed.index = row_labels
    reindexed.columns = col_labels
    reindexed = reindexed.loc[req, req]

    try:
        arr = reindexed.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Covariance matrix contains non-numeric values: {exc}") from exc

    if not np.isfinite(arr).all():
        raise ValueError("Covariance matrix contains NaN or infinite values.")

    if not np.allclose(arr, arr.T, rtol=1e-7, atol=1e-9):
        raise ValueError("Covariance matrix is not symmetric within numerical tolerance.")

    sym_arr = 0.5 * (arr + arr.T)
    min_eig = float(np.linalg.eigvalsh(sym_arr).min())
    if min_eig < -1e-8:
        raise ValueError(
            f"Covariance matrix is not positive semidefinite (min eigenvalue={min_eig:.6e})."
        )

    return pd.DataFrame(sym_arr, index=req, columns=req, dtype=np.float64)
