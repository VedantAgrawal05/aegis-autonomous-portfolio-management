"""Market Intelligence Agent for strictly causal market analysis and regime insights."""

from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from src.data.market_loader import get_causal_market_slice
from src.models.domain import MarketInsight
from src.services.regime_adapter import RegimeDetectorProtocol, create_regime_detector
from src.utils.finance_math import compute_market_feature_panel


class MarketIntelligenceAgent:
    """Computes strictly causal indicators and detects market regimes up to `as_of_date`."""

    def __init__(
        self,
        detector_method: str = "volatility_regime",
        detector: Optional[RegimeDetectorProtocol] = None,
    ) -> None:
        self.detector: RegimeDetectorProtocol = (
            detector if detector is not None else create_regime_detector(detector_method)
        )

    def analyze(self, market_df: pd.DataFrame, as_of_date: date) -> MarketInsight:
        """Analyze market conditions using strictly causal data <= `as_of_date`.

        Future rows are stripped immediately on entry so downstream feature engineering
        and regime classification cannot suffer from lookahead bias.
        """
        causal_slice = get_causal_market_slice(
            market_df, as_of_date=as_of_date, drop_true_regime_labels=True
        )
        if not (causal_slice["date"] == as_of_date).any():
            raise KeyError(
                f"Exact market observation date {as_of_date} is not present in market data."
            )

        market_panel, per_asset_features = compute_market_feature_panel(
            causal_slice, as_of_date=as_of_date
        )

        latest_mkt = market_panel.iloc[-1]
        mkt_vol_20d = float(latest_mkt["mkt_vol_20d"])
        mkt_trend_20d = float(latest_mkt["mkt_ret_20d"])
        mkt_dd_60d = float(latest_mkt["mkt_drawdown_60d"])

        for name, val in (
            ("market_volatility_20d", mkt_vol_20d),
            ("market_trend_20d", mkt_trend_20d),
            ("market_drawdown_60d", mkt_dd_60d),
        ):
            if not np.isfinite(val):
                raise ValueError(
                    f"Insufficient history on {as_of_date} to compute finite '{name}'."
                )

        asset_volatilities: dict[str, float] = {}
        asset_momentum: dict[str, float] = {}
        for symbol, feat_df in per_asset_features.items():
            last_row = feat_df.iloc[-1]
            vol_val = float(last_row["vol_20d"])
            mom_val = float(last_row["ret_20d"])
            if not (np.isfinite(vol_val) and np.isfinite(mom_val)):
                raise ValueError(
                    f"Insufficient history for symbol '{symbol}' on {as_of_date}."
                )
            asset_volatilities[symbol] = vol_val
            asset_momentum[symbol] = mom_val

        regime_result = self.detector.detect(market_panel, as_of_date=as_of_date)

        return MarketInsight(
            as_of_date=as_of_date,
            regime_id=regime_result.regime_id,
            regime_label=regime_result.regime_label,
            regime_probabilities=regime_result.probabilities,
            confidence=regime_result.confidence,
            market_volatility_20d=mkt_vol_20d,
            market_trend_20d=mkt_trend_20d,
            market_drawdown_60d=min(0.0, mkt_dd_60d),
            detector_method=regime_result.detector_method,
            asset_volatilities=asset_volatilities,
            asset_momentum=asset_momentum,
            notes=regime_result.notes,
        )
