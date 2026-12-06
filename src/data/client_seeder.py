"""Deterministic generator for 50 simulated AEGIS wealth-management clients."""

from __future__ import annotations

import random
from datetime import datetime, timezone

from src.core.config import ASSET_CATALOG, RISK_TIER_LIMITS
from src.data.database import DatabaseManager
from src.models.domain import ClientProfile, RiskTolerance


_FIRST_NAMES = [
    "Aarav", "Aditi", "Vikram", "Meera", "Rohan",
    "Priya", "Siddharth", "Ananya", "Kabir", "Neha",
    "Arjun", "Kavya", "Dev", "Ishita", "Karan",
    "Sneha", "Nikhil", "Pooja", "Rahul", "Divya",
    "Elena", "Marcus", "Sophia", "Daniel", "Clara",
]

_LAST_NAMES = [
    "Sharma", "Patel", "Iyer", "Mehta", "Nair",
    "Desai", "Kulkarni", "Verma", "Kapoor", "Joshi",
    "Rao", "Banerjee", "Malhotra", "Bhat", "Saxena",
    "Sinha", "Gupta", "Reddy", "Menon", "Chatterjee",
    "Vance", "Mercer", "Sterling", "Hayes", "Kensington",
]

_OBJECTIVES_BY_TIER: dict[RiskTolerance, list[str]] = {
    RiskTolerance.CONSERVATIVE: [
        "Capital Preservation & Steady Income",
        "Retirement Drawdown Protection",
        "Low-Volatility Treasury & Core Income",
    ],
    RiskTolerance.MODERATE: [
        "Balanced Growth & Inflation Protection",
        "Core Wealth Accumulation with Controlled Volatility",
        "Diversified Multi-Asset Total Return",
    ],
    RiskTolerance.AGGRESSIVE: [
        "Long-Term Capital Appreciation",
        "High-Conviction Growth & Equity Tilt",
        "Opportunistic Multi-Asset Alpha Growth",
    ],
}

# Fixed tier distribution totaling exactly 50 simulated accounts
_TIER_SCHEDULE: list[RiskTolerance] = (
    [RiskTolerance.CONSERVATIVE] * 18
    + [RiskTolerance.MODERATE] * 20
    + [RiskTolerance.AGGRESSIVE] * 12
)


def _eligible_assets_for_tier(tier: RiskTolerance) -> list[str]:
    return [
        symbol
        for symbol, asset in ASSET_CATALOG.items()
        if tier in asset.allowed_tolerances
    ]


def generate_50_clients(seed: int = 42) -> list[ClientProfile]:
    """Deterministically generate 50 realistic client mandates across 3 risk tiers."""
    rng = random.Random(seed)
    tiers = list(_TIER_SCHEDULE)
    rng.shuffle(tiers)

    created_at = datetime(2024, 1, 2, 9, 30, tzinfo=timezone.utc)
    clients: list[ClientProfile] = []

    for idx, tier in enumerate(tiers, start=1):
        client_id = f"AEGIS-{idx:03d}"
        first = _FIRST_NAMES[(idx - 1) % len(_FIRST_NAMES)]
        last = _LAST_NAMES[((idx - 1) * 7 + rng.randint(0, 4)) % len(_LAST_NAMES)]
        full_name = f"{first} {last}"
        if idx % 10 == 0:
            full_name = f"{last} Family Trust ({first})"

        limits = RISK_TIER_LIMITS[tier]
        base_eligible = _eligible_assets_for_tier(tier)

        # Apply realistic per-client investment restrictions (keeping core sleeves intact)
        restricted: list[str] = []
        if tier == RiskTolerance.CONSERVATIVE:
            if idx % 3 == 0:
                restricted.append("TLT")  # Avoid long-duration rate swings
            if idx % 4 == 0:
                restricted.append("EFA")  # Domestic-only preference
            capital = round(rng.uniform(50_000, 1_500_000), -3)
            max_asset_exp = round(rng.choice([0.18, 0.20]), 2)
            min_cash = round(rng.choice([0.10, 0.12, 0.15]), 2)

        elif tier == RiskTolerance.MODERATE:
            if idx % 3 == 0:
                restricted.append("DBC")  # ESG / no broad commodities
            if idx % 5 == 0:
                restricted.append("IWM")  # Avoid small-cap volatility
            capital = round(rng.uniform(75_000, 2_000_000), -3)
            max_asset_exp = round(rng.choice([0.22, 0.25]), 2)
            min_cash = round(rng.choice([0.05, 0.07]), 2)

        else:  # AGGRESSIVE
            if idx % 2 == 0:
                restricted.append("BTC_PROXY")  # Half of aggressive clients disallow digital assets
            if idx % 6 == 0:
                restricted.append("DBC")
            capital = round(rng.uniform(100_000, 2_500_000), -3)
            max_asset_exp = round(rng.choice([0.25, 0.28, 0.30]), 2)
            min_cash = round(rng.choice([0.02, 0.04]), 2)

        permitted = [sym for sym in base_eligible if sym not in restricted]
        objective = _OBJECTIVES_BY_TIER[tier][idx % len(_OBJECTIVES_BY_TIER[tier])]

        clients.append(
            ClientProfile(
                client_id=client_id,
                full_name=full_name,
                risk_tolerance=tier,
                investment_objective=objective,
                initial_capital=float(capital),
                permitted_assets=permitted,
                restricted_assets=restricted,
                max_asset_exposure=max_asset_exp,
                max_risky_exposure=float(limits["max_risky_exposure"]),
                min_cash_reserve=min_cash,
                max_annualized_volatility=float(limits["max_annualized_volatility"]),
                max_drawdown_limit=float(limits["max_drawdown_limit"]),
                created_at=created_at,
            )
        )

    return clients


def seed_database(db: DatabaseManager, seed: int = 42, reset: bool = False) -> list[ClientProfile]:
    """Initialize schema, generate 50 clients, and persist them in SQLite."""
    db.init_schema()
    clients = generate_50_clients(seed=seed)
    db.upsert_clients(clients)
    if reset:
        db.reset_accounts_for_clients(clients)
    return clients
