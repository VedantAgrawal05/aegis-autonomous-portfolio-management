"""Central configuration and modeling constants for AEGIS."""

from __future__ import annotations

from pathlib import Path

from src.models.catalog import (
    ASSET_CATALOG,
    INVESTABLE_SYMBOLS,
    RISK_TIER_LIMITS,
    RISKY_ASSET_CLASSES,
)

BASE_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = BASE_DIR / "datasets"
DEFAULT_DB_PATH = BASE_DIR / "aegis_portfolio.db"

# Financial modeling & execution constants
BASE_CURRENCY = "USD"
QUANTITY_PRECISION = 4
CASH_PRECISION = 2
WEIGHT_TOLERANCE = 1e-4
CASH_TOLERANCE = 1e-6

# Trading & simulation parameters (2 years = 504 trading days)
TRADING_DAYS_PER_YEAR = 252
SIMULATION_HORIZON_DAYS = 504
WARMUP_DAYS = 252
REBALANCE_INTERVAL_DAYS = 21  # Monthly scheduled review
MIN_TRADE_NOTIONAL_USD = 100.0
MIN_WEIGHT_DRIFT_TO_TRADE = 0.005  # 0.5% NAV drift filter

# Transaction cost model: 5 bps commission + 5 bps slippage = 10 bps per one-way executed trade
# (~20 bps approximate full buy/sell round trip across both legs)
COMMISSION_BPS = 5.0
SLIPPAGE_BPS = 5.0
TOTAL_COST_RATE = (COMMISSION_BPS + SLIPPAGE_BPS) / 10_000.0  # 0.001 (10 bps one-way)

__all__ = [
    "ASSET_CATALOG",
    "BASE_CURRENCY",
    "BASE_DIR",
    "CASH_PRECISION",
    "CASH_TOLERANCE",
    "COMMISSION_BPS",
    "DATASETS_DIR",
    "DEFAULT_DB_PATH",
    "INVESTABLE_SYMBOLS",
    "MIN_TRADE_NOTIONAL_USD",
    "MIN_WEIGHT_DRIFT_TO_TRADE",
    "QUANTITY_PRECISION",
    "REBALANCE_INTERVAL_DAYS",
    "RISK_TIER_LIMITS",
    "RISKY_ASSET_CLASSES",
    "SIMULATION_HORIZON_DAYS",
    "SLIPPAGE_BPS",
    "TOTAL_COST_RATE",
    "TRADING_DAYS_PER_YEAR",
    "WARMUP_DAYS",
    "WEIGHT_TOLERANCE",
]
