"""SQLite persistence, client seeding, and offline synthetic market loading."""

from src.data.client_seeder import generate_50_clients, seed_database
from src.data.database import DatabaseManager
from src.data.market_loader import (
    DEFAULT_MARKET_CSV,
    get_causal_market_slice,
    get_prices_on_date,
    get_simulation_dates,
    load_synthetic_market_data,
    validate_market_dataframe,
)

__all__ = [
    "DEFAULT_MARKET_CSV",
    "DatabaseManager",
    "generate_50_clients",
    "get_causal_market_slice",
    "get_prices_on_date",
    "get_simulation_dates",
    "load_synthetic_market_data",
    "seed_database",
    "validate_market_dataframe",
]
