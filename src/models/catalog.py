"""Single source of truth for the AEGIS asset catalog and risk-tier policy limits."""

from __future__ import annotations

from src.models.assets import Asset, AssetClass, AssetRiskTier, RiskTolerance


# Standardized risk limits per client risk tolerance tier
RISK_TIER_LIMITS: dict[RiskTolerance, dict[str, float]] = {
    RiskTolerance.CONSERVATIVE: {
        "max_risky_exposure": 0.35,
        "default_max_asset_exposure": 0.20,
        "min_cash_reserve": 0.10,
        "max_annualized_volatility": 0.10,
        "max_drawdown_limit": -0.08,
    },
    RiskTolerance.MODERATE: {
        "max_risky_exposure": 0.65,
        "default_max_asset_exposure": 0.25,
        "min_cash_reserve": 0.05,
        "max_annualized_volatility": 0.16,
        "max_drawdown_limit": -0.15,
    },
    RiskTolerance.AGGRESSIVE: {
        "max_risky_exposure": 0.90,
        "default_max_asset_exposure": 0.30,
        "min_cash_reserve": 0.02,
        "max_annualized_volatility": 0.26,
        "max_drawdown_limit": -0.25,
    },
}

# Offline multi-asset synthetic universe (10 investable proxies + USD CASH)
ASSET_CATALOG: dict[str, Asset] = {
    "SHY": Asset(
        symbol="SHY",
        name="Short-Term US Treasury Proxy",
        asset_class=AssetClass.FIXED_INCOME,
        risk_tier=AssetRiskTier.LOW,
        allowed_tolerances=[
            RiskTolerance.CONSERVATIVE,
            RiskTolerance.MODERATE,
            RiskTolerance.AGGRESSIVE,
        ],
    ),
    "IEF": Asset(
        symbol="IEF",
        name="Intermediate US Treasury Proxy",
        asset_class=AssetClass.FIXED_INCOME,
        risk_tier=AssetRiskTier.LOW_MEDIUM,
        allowed_tolerances=[
            RiskTolerance.CONSERVATIVE,
            RiskTolerance.MODERATE,
            RiskTolerance.AGGRESSIVE,
        ],
    ),
    "TLT": Asset(
        symbol="TLT",
        name="Long-Term US Treasury Proxy",
        asset_class=AssetClass.FIXED_INCOME,
        risk_tier=AssetRiskTier.MEDIUM,
        allowed_tolerances=[
            RiskTolerance.CONSERVATIVE,
            RiskTolerance.MODERATE,
            RiskTolerance.AGGRESSIVE,
        ],
    ),
    "SPY": Asset(
        symbol="SPY",
        name="US Large-Cap Equity Proxy",
        asset_class=AssetClass.EQUITY,
        risk_tier=AssetRiskTier.MEDIUM,
        allowed_tolerances=[
            RiskTolerance.CONSERVATIVE,
            RiskTolerance.MODERATE,
            RiskTolerance.AGGRESSIVE,
        ],
    ),
    "EFA": Asset(
        symbol="EFA",
        name="Developed International Equity Proxy",
        asset_class=AssetClass.EQUITY,
        risk_tier=AssetRiskTier.MEDIUM,
        allowed_tolerances=[
            RiskTolerance.CONSERVATIVE,
            RiskTolerance.MODERATE,
            RiskTolerance.AGGRESSIVE,
        ],
    ),
    "QQQ": Asset(
        symbol="QQQ",
        name="US Growth & Technology Equity Proxy",
        asset_class=AssetClass.EQUITY,
        risk_tier=AssetRiskTier.MEDIUM_HIGH,
        allowed_tolerances=[
            RiskTolerance.MODERATE,
            RiskTolerance.AGGRESSIVE,
        ],
    ),
    "IWM": Asset(
        symbol="IWM",
        name="US Small-Cap Equity Proxy",
        asset_class=AssetClass.EQUITY,
        risk_tier=AssetRiskTier.HIGH,
        allowed_tolerances=[
            RiskTolerance.MODERATE,
            RiskTolerance.AGGRESSIVE,
        ],
    ),
    "GLD": Asset(
        symbol="GLD",
        name="Gold Bullion Proxy",
        asset_class=AssetClass.REAL_ASSET,
        risk_tier=AssetRiskTier.MEDIUM,
        allowed_tolerances=[
            RiskTolerance.CONSERVATIVE,
            RiskTolerance.MODERATE,
            RiskTolerance.AGGRESSIVE,
        ],
    ),
    "DBC": Asset(
        symbol="DBC",
        name="Broad Commodities Index Proxy",
        asset_class=AssetClass.REAL_ASSET,
        risk_tier=AssetRiskTier.MEDIUM_HIGH,
        allowed_tolerances=[
            RiskTolerance.MODERATE,
            RiskTolerance.AGGRESSIVE,
        ],
    ),
    "BTC_PROXY": Asset(
        symbol="BTC_PROXY",
        name="Digital Asset Satellite Proxy",
        asset_class=AssetClass.ALTERNATIVE,
        risk_tier=AssetRiskTier.VERY_HIGH,
        allowed_tolerances=[
            RiskTolerance.AGGRESSIVE,
        ],
    ),
    "CASH": Asset(
        symbol="CASH",
        name="USD Cash Liquidity Reserve",
        asset_class=AssetClass.CASH,
        risk_tier=AssetRiskTier.ZERO,
        allowed_tolerances=[
            RiskTolerance.CONSERVATIVE,
            RiskTolerance.MODERATE,
            RiskTolerance.AGGRESSIVE,
        ],
        is_cash=True,
    ),
}

INVESTABLE_SYMBOLS: list[str] = [s for s in ASSET_CATALOG if s != "CASH"]
RISKY_ASSET_CLASSES: set[AssetClass] = {
    AssetClass.EQUITY,
    AssetClass.REAL_ASSET,
    AssetClass.ALTERNATIVE,
}
