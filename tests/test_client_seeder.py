"""Unit tests for deterministic 50-client mandate seeding."""

from collections import Counter

from src.core.config import ASSET_CATALOG
from src.data.client_seeder import generate_50_clients
from src.models.domain import RiskTolerance


def test_generates_exactly_50_unique_clients_deterministically():
    run_a = generate_50_clients(seed=42)
    run_b = generate_50_clients(seed=42)

    assert len(run_a) == 50
    assert [c.client_id for c in run_a] == [f"AEGIS-{i:03d}" for i in range(1, 51)]
    assert [c.model_dump() for c in run_a] == [c.model_dump() for c in run_b]


def test_tier_distribution_and_suitability_boundaries():
    clients = generate_50_clients(seed=42)
    counts = Counter(c.risk_tolerance for c in clients)

    assert counts[RiskTolerance.CONSERVATIVE] == 18
    assert counts[RiskTolerance.MODERATE] == 20
    assert counts[RiskTolerance.AGGRESSIVE] == 12

    for client in clients:
        assert "CASH" in client.permitted_assets
        assert "CASH" not in client.restricted_assets
        assert client.initial_capital >= 50_000.0
        for symbol in client.permitted_assets:
            asset = ASSET_CATALOG[symbol]
            assert client.risk_tolerance in asset.allowed_tolerances

        if client.risk_tolerance == RiskTolerance.CONSERVATIVE:
            assert "BTC_PROXY" not in client.permitted_assets
            assert "QQQ" not in client.permitted_assets
            assert "IWM" not in client.permitted_assets
            assert client.max_risky_exposure <= 0.35
        elif client.risk_tolerance == RiskTolerance.MODERATE:
            assert "BTC_PROXY" not in client.permitted_assets
            assert client.max_risky_exposure <= 0.65
        else:
            assert client.max_risky_exposure <= 0.90
