"""Causal regime detection and optional Regime Alpha Benchmark adapter.

Attribution:
The causal GMM/HMM state-filtering and probability-normalization patterns in the
optional adapter backends are adapted from `regime-alpha-benchmark`
(`src/baselines.py` and `src/walkforward_regimes.py`) by `sakshibhongle1221`.
The original `regime-alpha-benchmark/` repository is treated strictly as read-only
and is never imported directly (to avoid side effects in its `config.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.models.assets import REGIME_LABELS, MarketRegime


DETECTOR_FEATURE_COLS = [
    "mkt_ret_5d",
    "mkt_ret_20d",
    "mkt_vol_20d",
    "mkt_gk_vol_20d",
    "mkt_drawdown_60d",
    "mkt_rsi_14",
]
MIN_VOLATILITY_DETECTOR_DAYS = 60
MIN_ML_DETECTOR_DAYS = 90


@dataclass(frozen=True)
class RegimeDetectionResult:
    """Standardized output returned by all AEGIS regime detector backends."""

    regime_id: MarketRegime
    regime_label: str
    probabilities: dict[str, float]
    confidence: float
    detector_method: str
    notes: str = ""


class RegimeDetectorProtocol(Protocol):
    """Interface contract for pluggable causal market regime detectors."""

    method_name: str

    def detect(
        self, market_panel: pd.DataFrame, as_of_date: date
    ) -> RegimeDetectionResult:
        """Classify the current market regime using ONLY data <= as_of_date."""
        ...


def _normalize_four_probs(raw_probs: np.ndarray) -> np.ndarray:
    probs = np.clip(np.asarray(raw_probs, dtype=float), 0.0, None)
    total = float(probs.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.full(4, 0.25, dtype=float)
    return probs / total


def _probs_dict(probs: np.ndarray) -> dict[str, float]:
    norm = _normalize_four_probs(probs)
    return {str(k): round(float(norm[k]), 6) for k in range(4)}


class CausalVolatilityRegimeDetector:
    """Primary deterministic volatility & drawdown causal regime detector.

    Combines realized 20-day volatility, Garman-Klass OHLC volatility, trailing
    20-day trend, and 60-day drawdown using only observations <= `as_of_date`.
    """

    method_name = "volatility_regime"

    # Anchors representing annualized composite stress levels for regimes 0..3
    _REGIME_CENTERS = np.array([0.10, 0.16, 0.23, 0.34], dtype=float)
    _KERNEL_BANDWIDTH = 0.055

    def detect(
        self, market_panel: pd.DataFrame, as_of_date: date
    ) -> RegimeDetectionResult:
        causal = market_panel[market_panel["date"] <= as_of_date].dropna(
            subset=["mkt_vol_20d", "mkt_gk_vol_20d", "mkt_ret_20d", "mkt_drawdown_60d"]
        )
        if len(causal) < 20:
            raise ValueError(
                f"Insufficient valid history before {as_of_date} for regime detection "
                f"(found {len(causal)} rows, need >= 20)."
            )

        latest = causal.iloc[-1]
        vol_20d = float(latest["mkt_vol_20d"])
        gk_vol_20d = float(latest["mkt_gk_vol_20d"])
        trend_20d = float(latest["mkt_ret_20d"])
        drawdown_60d = float(latest["mkt_drawdown_60d"])

        # Composite stress blends close-to-close vol, OHLC GK vol, and drawdown severity
        blended_vol = 0.65 * vol_20d + 0.35 * gk_vol_20d
        drawdown_penalty = max(0.0, -drawdown_60d - 0.025) * 1.40
        trend_penalty = max(0.0, -trend_20d - 0.015) * 0.45

        # Mild causal percentile nudge once sufficient warmup exists (>= 60 obs)
        quantile_nudge = 0.0
        if len(causal) >= MIN_VOLATILITY_DETECTOR_DAYS:
            hist_vol = 0.65 * causal["mkt_vol_20d"] + 0.35 * causal["mkt_gk_vol_20d"]
            causal_pct = float((hist_vol <= blended_vol).mean())
            quantile_nudge = (causal_pct - 0.5) * 0.02

        stress_score = float(
            np.clip(blended_vol + drawdown_penalty + trend_penalty + quantile_nudge, 0.04, 0.55)
        )

        # Gaussian kernel distance to the 4 canonical stress centers -> smooth posteriors
        sq_dist = ((stress_score - self._REGIME_CENTERS) / self._KERNEL_BANDWIDTH) ** 2
        logits = -0.5 * sq_dist
        logits = logits - logits.max()
        probs = _normalize_four_probs(np.exp(logits))

        # Hard crisis guardrail when severe market drawdown or extreme vol occurs
        if drawdown_60d <= -0.10 or blended_vol >= 0.30:
            other_max = float(np.max(probs[:3]))
            if probs[3] <= other_max:
                boost = (other_max - probs[3]) + 0.20
                probs = _normalize_four_probs(probs + np.array([0.0, 0.0, 0.0, boost]))

        prob_map = _probs_dict(probs)
        # Recompute exact sum=1.0 after rounding on the dominant regime
        max_key = max(prob_map, key=lambda k: (prob_map[k], int(k)))
        residual = round(1.0 - sum(prob_map.values()), 6)
        prob_map[max_key] = round(max(0.0, min(1.0, prob_map[max_key] + residual)), 6)
        best_key = max(prob_map, key=lambda k: (prob_map[k], int(k)))
        regime_id = MarketRegime(int(best_key))

        return RegimeDetectionResult(
            regime_id=regime_id,
            regime_label=REGIME_LABELS[regime_id],
            probabilities=prob_map,
            confidence=float(max(prob_map.values())),
            detector_method=self.method_name,
            notes=(
                f"Causal stress_score={stress_score:.4f}, blended_vol={blended_vol:.4f}, "
                f"drawdown_60d={drawdown_60d:.4f}"
            ),
        )


def _sort_states_by_volatility(
    raw_vols: np.ndarray,
    state_labels: np.ndarray,
    n_components: int = 4,
) -> dict[int, int]:
    """Deterministically map arbitrary cluster IDs to 0..3 ordered by mean volatility."""
    state_mean_vol: list[tuple[float, int]] = []
    for comp in range(n_components):
        mask = state_labels == comp
        mean_v = float(raw_vols[mask].mean()) if mask.any() else float("inf")
        state_mean_vol.append((mean_v, comp))
    state_mean_vol.sort(key=lambda item: (item[0], item[1]))
    return {orig_comp: semantic_idx for semantic_idx, (_, orig_comp) in enumerate(state_mean_vol)}


def _filter_hmm_posteriors(model, x: np.ndarray) -> np.ndarray:
    """Causal forward filtering of HMM posteriors (adapted from Regime Alpha)."""
    if len(x) == 0:
        return np.empty((0, 4), dtype=float)
    log_likelihood = model._compute_log_likelihood(x)
    log_likelihood = log_likelihood - log_likelihood.max(axis=1, keepdims=True)
    likelihood = np.exp(log_likelihood)

    alpha = np.asarray(model.startprob_, dtype=float)
    posts = []
    for i in range(len(x)):
        prior = alpha if i == 0 else alpha @ model.transmat_
        alpha = prior * likelihood[i]
        total = float(alpha.sum())
        if not np.isfinite(total) or total <= 0.0:
            alpha = np.full(4, 0.25, dtype=float)
        else:
            alpha = alpha / total
        posts.append(alpha.copy())
    return np.vstack(posts)


class RegimeAlphaGMMAdapter:
    """Optional causal GaussianMixture regime adapter inspired by Regime Alpha."""

    method_name = "regime_alpha_gmm"

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def detect(
        self, market_panel: pd.DataFrame, as_of_date: date
    ) -> RegimeDetectionResult:
        causal = market_panel[market_panel["date"] <= as_of_date].dropna(
            subset=DETECTOR_FEATURE_COLS
        )
        if len(causal) < MIN_ML_DETECTOR_DAYS:
            raise ValueError(
                f"Insufficient history before {as_of_date} for {self.method_name} "
                f"(found {len(causal)} rows, need >= {MIN_ML_DETECTOR_DAYS})."
            )

        x_raw = causal[DETECTOR_FEATURE_COLS].to_numpy(dtype=float)
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_raw)

        gmm = GaussianMixture(
            n_components=4,
            covariance_type="full",
            n_init=5,
            reg_covar=1e-4,
            random_state=self.random_state,
        )
        gmm.fit(x_scaled)
        raw_labels = gmm.predict(x_scaled)
        raw_probs = gmm.predict_proba(x_scaled[-1:])[0]

        mapping = _sort_states_by_volatility(
            causal["mkt_vol_20d"].to_numpy(dtype=float), raw_labels, n_components=4
        )
        ordered_probs = np.zeros(4, dtype=float)
        for orig_idx, semantic_idx in mapping.items():
            ordered_probs[semantic_idx] = raw_probs[orig_idx]

        ordered_probs = _normalize_four_probs(ordered_probs)
        regime_id = MarketRegime(int(np.argmax(ordered_probs)))
        prob_map = _probs_dict(ordered_probs)
        max_key = str(regime_id.value)
        residual = round(1.0 - sum(prob_map.values()), 6)
        prob_map[max_key] = round(max(0.0, min(1.0, prob_map[max_key] + residual)), 6)

        return RegimeDetectionResult(
            regime_id=regime_id,
            regime_label=REGIME_LABELS[regime_id],
            probabilities=prob_map,
            confidence=float(max(prob_map.values())),
            detector_method=self.method_name,
            notes="Causal Regime Alpha GMM adapter with volatility-ordered semantic states.",
        )


class RegimeAlphaHMMAdapter:
    """Optional causal GaussianHMM adapter with automatic GMM fallback if hmmlearn is absent."""

    method_name = "regime_alpha_hmm"

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self._gmm_fallback = RegimeAlphaGMMAdapter(random_state=random_state)

    def detect(
        self, market_panel: pd.DataFrame, as_of_date: date
    ) -> RegimeDetectionResult:
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            res = self._gmm_fallback.detect(market_panel, as_of_date)
            return RegimeDetectionResult(
                regime_id=res.regime_id,
                regime_label=res.regime_label,
                probabilities=res.probabilities,
                confidence=res.confidence,
                detector_method="regime_alpha_hmm_gmm_fallback",
                notes="hmmlearn not installed; used causal Regime Alpha GMM fallback.",
            )

        causal = market_panel[market_panel["date"] <= as_of_date].dropna(
            subset=DETECTOR_FEATURE_COLS
        )
        if len(causal) < MIN_ML_DETECTOR_DAYS:
            raise ValueError(
                f"Insufficient history before {as_of_date} for {self.method_name} "
                f"(found {len(causal)} rows, need >= {MIN_ML_DETECTOR_DAYS})."
            )

        x_raw = causal[DETECTOR_FEATURE_COLS].to_numpy(dtype=float)
        x_scaled = StandardScaler().fit_transform(x_raw)

        hmm = GaussianHMM(
            n_components=4,
            covariance_type="diag",
            n_iter=150,
            min_covar=1e-4,
            random_state=self.random_state,
        )
        hmm.fit(x_scaled)
        posts = _filter_hmm_posteriors(hmm, x_scaled)
        raw_labels = posts.argmax(axis=1)
        last_probs = posts[-1]

        mapping = _sort_states_by_volatility(
            causal["mkt_vol_20d"].to_numpy(dtype=float), raw_labels, n_components=4
        )
        ordered_probs = np.zeros(4, dtype=float)
        for orig_idx, semantic_idx in mapping.items():
            ordered_probs[semantic_idx] = last_probs[orig_idx]

        ordered_probs = _normalize_four_probs(ordered_probs)
        regime_id = MarketRegime(int(np.argmax(ordered_probs)))
        prob_map = _probs_dict(ordered_probs)
        max_key = str(regime_id.value)
        residual = round(1.0 - sum(prob_map.values()), 6)
        prob_map[max_key] = round(max(0.0, min(1.0, prob_map[max_key] + residual)), 6)

        return RegimeDetectionResult(
            regime_id=regime_id,
            regime_label=REGIME_LABELS[regime_id],
            probabilities=prob_map,
            confidence=float(max(prob_map.values())),
            detector_method=self.method_name,
            notes="Causal Regime Alpha forward-filtered GaussianHMM with volatility-ordered states.",
        )


def create_regime_detector(method: str = "volatility_regime") -> RegimeDetectorProtocol:
    """Factory returning a causal regime detector backend."""
    normalized = method.strip().lower()
    if normalized == "volatility_regime":
        return CausalVolatilityRegimeDetector()
    if normalized == "regime_alpha_gmm":
        return RegimeAlphaGMMAdapter()
    if normalized == "regime_alpha_hmm":
        return RegimeAlphaHMMAdapter()
    raise ValueError(
        f"Unsupported regime detector method '{method}'. "
        "Choose from: volatility_regime, regime_alpha_gmm, regime_alpha_hmm."
    )
