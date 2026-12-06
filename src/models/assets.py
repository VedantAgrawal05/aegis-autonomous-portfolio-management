"""Core enumerations and Asset metadata model for AEGIS."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class RiskTolerance(str, Enum):
    """Client suitability tier."""

    CONSERVATIVE = "Conservative"
    MODERATE = "Moderate"
    AGGRESSIVE = "Aggressive"


class AssetClass(str, Enum):
    """Broad asset classification for exposure and suitability checks."""

    FIXED_INCOME = "Fixed Income"
    EQUITY = "Equity"
    REAL_ASSET = "Real Asset"
    ALTERNATIVE = "Alternative"
    CASH = "Cash"


class AssetRiskTier(str, Enum):
    """Granular instrument risk classification."""

    ZERO = "Zero"
    LOW = "Low"
    LOW_MEDIUM = "Low-Medium"
    MEDIUM = "Medium"
    MEDIUM_HIGH = "Medium-High"
    HIGH = "High"
    VERY_HIGH = "Very High"


class TradeSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class TradeStatus(str, Enum):
    PROPOSED = "PROPOSED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXECUTED = "EXECUTED"


class ComplianceStatus(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class MarketRegime(int, Enum):
    """Semantically ordered market regimes (0 = calmest, 3 = highest stress)."""

    CALM_BULL = 0
    NORMAL = 1
    ELEVATED_VOL = 2
    HIGH_VOL_STRESS = 3


REGIME_LABELS: dict[MarketRegime, str] = {
    MarketRegime.CALM_BULL: "Low-Vol Calm / Expansion",
    MarketRegime.NORMAL: "Normal / Steady",
    MarketRegime.ELEVATED_VOL: "Elevated Volatility / Caution",
    MarketRegime.HIGH_VOL_STRESS: "High-Vol Stress / Defensive",
}


class Asset(BaseModel):
    """Investable financial instrument or USD cash metadata."""

    symbol: str = Field(..., min_length=1, max_length=20)
    name: str = Field(..., min_length=1)
    asset_class: AssetClass
    risk_tier: AssetRiskTier
    allowed_tolerances: list[RiskTolerance] = Field(..., min_length=1)
    is_cash: bool = False
    currency: str = "USD"

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("Asset symbol cannot be blank.")
        return cleaned
