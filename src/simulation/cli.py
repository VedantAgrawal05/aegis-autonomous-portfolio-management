"""Deterministic CLI runner to populate offline AEGIS & Static SAA simulation runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.core.config import DEFAULT_DB_PATH
from src.data.database import DatabaseManager
from src.data.market_loader import load_synthetic_market_data
from src.simulation.engine import run_benchmark_comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic 50-client 504-day AEGIS & Static SAA benchmark simulations."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Target SQLite database path (default: aegis_portfolio.db).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic client mandate generation seed (default: 42).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Optional cap on simulation trading days (default: full 504 days).",
    )
    args = parser.parse_args(argv)

    market_df = load_synthetic_market_data()
    db = DatabaseManager(args.db_path)
    try:
        aegis_res, base_res, cmp_sum = run_benchmark_comparison(
            db,
            market_df=market_df,
            client_seed=args.seed,
            max_simulation_days=args.days,
        )
        # Checkpoint WAL so read-only dashboard readers see a self-contained database file
        with db.connection() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        db.close()

    print(
        f"AEGIS Run: {aegis_res.run.run_id} | Days={aegis_res.aggregate_metrics.num_trading_days} "
        f"| EndAUM=${aegis_res.aggregate_metrics.total_ending_aum:,.2f} "
        f"| Runtime={aegis_res.runtime_seconds:.2f}s"
    )
    print(
        f"Static SAA Run: {base_res.run.run_id} | Days={base_res.aggregate_metrics.num_trading_days} "
        f"| EndAUM=${base_res.aggregate_metrics.total_ending_aum:,.2f} "
        f"| Runtime={base_res.runtime_seconds:.2f}s"
    )
    print(
        f"Compliance Breaches: AEGIS={aegis_res.aggregate_metrics.total_compliance_breaches}, "
        f"StaticSAA={base_res.aggregate_metrics.total_compliance_breaches}"
    )
    print(f"Database populated cleanly at: {Path(args.db_path).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
