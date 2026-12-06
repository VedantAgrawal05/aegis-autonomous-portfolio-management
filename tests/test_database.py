"""Unit tests for SQLite schema, client isolation, and audit persistence."""

from datetime import date
import sqlite3
import pytest

from src.data.client_seeder import seed_database
from src.data.database import DatabaseManager
from src.models.domain import (
    AllocationProposal,
    ComplianceDecision,
    ComplianceStatus,
    PortfolioSnapshot,
    RiskTolerance,
    TradeOrder,
    TradeSide,
    TradeStatus,
    compute_proposal_fingerprint,
    compute_trade_fingerprint,
)


def test_schema_creation_and_50_client_seeding(tmp_path):
    db_path = tmp_path / "test_aegis.db"
    db = DatabaseManager(db_path)
    clients = seed_database(db, seed=42, reset=True)

    assert len(clients) == 50
    assert db.count_clients() == 50

    with db.connection() as conn:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    expected_tables = {
        "clients",
        "cash_accounts",
        "holdings",
        "transactions",
        "compliance_logs",
        "portfolio_snapshots",
        "simulation_runs",
    }
    assert expected_tables.issubset(tables)

    conservative = db.list_clients(RiskTolerance.CONSERVATIVE)
    assert len(conservative) == 18

    c1 = db.get_client("AEGIS-001")
    assert c1 is not None
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(c1.initial_capital)


def test_client_account_isolation_and_non_negative_constraints(tmp_path):
    db = DatabaseManager(tmp_path / "isolation.db")
    seed_database(db, seed=42, reset=True)

    c1_initial = db.get_cash_balance("AEGIS-001")
    c2_initial = db.get_cash_balance("AEGIS-002")

    # Mutate client 1 only
    db.set_cash_balance("AEGIS-001", c1_initial - 10_000.0)
    db.upsert_holding("AEGIS-001", "SPY", 15.5, 500.0)

    # Client 2 remains untouched
    assert db.get_cash_balance("AEGIS-002") == pytest.approx(c2_initial)
    assert db.get_holdings("AEGIS-002") == {}

    # App-level and DB-level guards prevent negative cash or negative holdings
    with pytest.raises(ValueError, match="cannot be negative"):
        db.set_cash_balance("AEGIS-001", -1.0)
    with pytest.raises(ValueError, match="cannot be negative"):
        db.upsert_holding("AEGIS-001", "SPY", -2.0, 500.0)


def _record_approval(
    db: DatabaseManager,
    log_id: str,
    run_id: str,
    client_id: str,
    token: str,
    trade_ids: list[str],
    as_of: date = date(2025, 1, 10),
) -> None:
    db.record_compliance_log(
        ComplianceDecision(
            log_id=log_id,
            run_id=run_id,
            client_id=client_id,
            as_of_date=as_of,
            status=ComplianceStatus.APPROVED,
            approved=True,
            approval_token=token,
            checks_passed=["SUITABILITY", "EXPOSURE_LIMITS", "CASH_SUFFICIENCY"],
            details="Test compliance approval.",
            proposed_trade_ids=trade_ids,
        )
    )


def test_duplicate_trade_id_rejected_at_database_level(tmp_path):
    db = DatabaseManager(tmp_path / "tx.db")
    seed_database(db, seed=42, reset=True)

    order = TradeOrder(
        trade_id="RUN1_REB1_AEGIS-001_SPY_BUY",
        run_id="RUN1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 10),
        symbol="SPY",
        side=TradeSide.BUY,
        quantity=10.0,
        unit_price=500.0,
        notional=5_000.0,
        fee_usd=2.5,
        slippage_usd=2.5,
        status=TradeStatus.REJECTED,
        reason="Recorded rejected proposal",
    )
    db.record_transaction(order)
    assert db.has_transaction(order.trade_id) is True

    with pytest.raises(sqlite3.IntegrityError):
        db.record_transaction(order)

    txs = db.get_transactions(client_id="AEGIS-001", run_id="RUN1")
    assert len(txs) == 1
    assert txs[0].trade_id == order.trade_id


def test_record_transaction_blocks_executed_status(tmp_path):
    db = DatabaseManager(tmp_path / "block_bypass.db")
    seed_database(db, seed=42, reset=True)

    initial_cash = db.get_cash_balance("AEGIS-001")
    _record_approval(db, "LOG-BYPASS", "RUN1", "AEGIS-001", "TOK-BYPASS", ["T-BYPASS"])

    executed_order = TradeOrder(
        trade_id="T-BYPASS",
        run_id="RUN1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 10),
        symbol="SPY",
        side=TradeSide.BUY,
        quantity=10.0,
        unit_price=500.0,
        notional=5_000.0,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-BYPASS",
    )
    with pytest.raises(ValueError, match="use execute_trade_atomically"):
        db.record_transaction(executed_order)

    assert db.get_transactions(client_id="AEGIS-001") == []
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(initial_cash)
    assert db.get_holdings("AEGIS-001") == {}

    # Non-executed status (e.g. PROPOSED) remains permitted
    proposed_order = executed_order.model_copy(
        update={"trade_id": "T-PROPOSED", "status": TradeStatus.PROPOSED, "compliance_token": None}
    )
    db.record_transaction(proposed_order)
    assert len(db.get_transactions(client_id="AEGIS-001")) == 1


def test_compliance_logs_and_snapshots_roundtrip(tmp_path):
    db = DatabaseManager(tmp_path / "audit.db")
    seed_database(db, seed=42, reset=True)

    decision = ComplianceDecision(
        log_id="LOG-001",
        run_id="RUN1",
        client_id="AEGIS-001",
        as_of_date=date(2025, 1, 10),
        status=ComplianceStatus.REJECTED,
        approved=False,
        approval_token=None,
        checks_passed=["CASH_SUFFICIENCY"],
        checks_failed=["SUITABILITY"],
        reason_codes=["ERR_UNSUITABLE_ASSET"],
        details="BTC_PROXY not permitted for Conservative client.",
        proposed_trade_ids=["T-BAD-1"],
    )
    db.record_compliance_log(decision)
    logs = db.get_compliance_logs(client_id="AEGIS-001", status=ComplianceStatus.REJECTED)
    assert len(logs) == 1
    assert logs[0].reason_codes == ["ERR_UNSUITABLE_ASSET"]

    snap = PortfolioSnapshot(
        run_id="RUN1",
        client_id="AEGIS-001",
        snapshot_date=date(2025, 1, 10),
        cash_balance=50_000.0,
        holdings_value=50_000.0,
        total_nav=100_000.0,
        daily_return=0.002,
        cumulative_return=0.002,
        drawdown=-0.005,
        rolling_volatility=0.07,
        regime_id=1,
        regime_label="Normal / Steady",
        weights={"SPY": 0.25, "IEF": 0.25, "CASH": 0.50},
    )
    db.save_snapshots([snap])
    loaded = db.get_snapshots("RUN1", client_id="AEGIS-001")
    assert len(loaded) == 1
    assert loaded[0].weights["CASH"] == pytest.approx(0.50)


def test_compliance_logs_immutability_triggers(tmp_path):
    db = DatabaseManager(tmp_path / "immutable_logs.db")
    seed_database(db, seed=42, reset=True)

    decision = ComplianceDecision(
        log_id="LOG-IMMUT-1",
        run_id="RUN1",
        client_id="AEGIS-001",
        as_of_date=date(2025, 1, 10),
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="TOK-IMMUT-1",
        checks_passed=["SUITABILITY", "EXPOSURE_LIMITS"],
        details="Approved rebalance.",
        proposed_trade_ids=["T-1"],
    )
    db.record_compliance_log(decision)
    assert len(db.get_compliance_logs(client_id="AEGIS-001")) == 1

    with pytest.raises(sqlite3.DatabaseError, match="cannot be updated"):
        with db.connection() as conn:
            conn.execute(
                "UPDATE compliance_logs SET status = 'REJECTED' WHERE log_id = ?",
                ("LOG-IMMUT-1",),
            )

    with pytest.raises(sqlite3.DatabaseError, match="cannot be deleted"):
        with db.connection() as conn:
            conn.execute(
                "DELETE FROM compliance_logs WHERE log_id = ?",
                ("LOG-IMMUT-1",),
            )

    # Record remains completely intact
    logs = db.get_compliance_logs(client_id="AEGIS-001")
    assert len(logs) == 1
    assert logs[0].status == ComplianceStatus.APPROVED
    assert logs[0].approval_token == "TOK-IMMUT-1"


def test_execute_trade_atomically_commits_and_rolls_back_on_failure(tmp_path):
    db = DatabaseManager(tmp_path / "atomic_tx.db")
    seed_database(db, seed=42, reset=True)

    initial_cash = db.get_cash_balance("AEGIS-001")
    order_1 = TradeOrder(
        trade_id="RUN1_REB1_AEGIS-001_SPY_BUY",
        run_id="RUN1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 10),
        symbol="SPY",
        side=TradeSide.BUY,
        quantity=10.0,
        unit_price=500.0,
        notional=5_000.0,
        fee_usd=2.5,
        slippage_usd=2.5,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-1",
    )
    _record_approval(db, "LOG-1", "RUN1", "AEGIS-001", "TOK-1", [order_1.trade_id])
    expected_cash_after_1 = initial_cash + order_1.cash_impact
    db.execute_trade_atomically(
        order=order_1,
        new_cash_balance=expected_cash_after_1,
        new_holding_quantity=10.0,
        new_avg_cost_basis=500.0,
    )

    assert db.get_cash_balance("AEGIS-001") == pytest.approx(expected_cash_after_1)
    assert db.get_holdings("AEGIS-001")["SPY"].quantity == pytest.approx(10.0)
    assert len(db.get_transactions(client_id="AEGIS-001")) == 1

    # Failure at step 3 (duplicate trade_id) must roll back cash & holdings from steps 1 & 2
    duplicate_order = TradeOrder(
        trade_id=order_1.trade_id,
        run_id="RUN1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 11),
        symbol="SPY",
        side=TradeSide.BUY,
        quantity=5.0,
        unit_price=500.0,
        notional=2_500.0,
        fee_usd=1.25,
        slippage_usd=1.25,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-DUP",
    )
    _record_approval(db, "LOG-DUP", "RUN1", "AEGIS-001", "TOK-DUP", [duplicate_order.trade_id])
    with pytest.raises(sqlite3.IntegrityError):
        db.execute_trade_atomically(
            order=duplicate_order,
            new_cash_balance=expected_cash_after_1 - 2_502.5,
            new_holding_quantity=15.0,
            new_avg_cost_basis=500.0,
        )

    assert db.get_cash_balance("AEGIS-001") == pytest.approx(expected_cash_after_1)
    assert db.get_holdings("AEGIS-001")["SPY"].quantity == pytest.approx(10.0)
    assert len(db.get_transactions(client_id="AEGIS-001")) == 1

    # Failure on negative holding quantity must roll back and leave state intact
    bad_holding_order = TradeOrder(
        trade_id="RUN1_REB2_AEGIS-001_SPY_SELL",
        run_id="RUN1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 12),
        symbol="SPY",
        side=TradeSide.SELL,
        quantity=12.0,
        unit_price=500.0,
        notional=6_000.0,
        fee_usd=3.0,
        slippage_usd=3.0,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-2",
    )
    _record_approval(db, "LOG-2", "RUN1", "AEGIS-001", "TOK-2", [bad_holding_order.trade_id])
    with pytest.raises(ValueError, match="cannot be negative"):
        db.execute_trade_atomically(
            order=bad_holding_order,
            new_cash_balance=expected_cash_after_1 + bad_holding_order.cash_impact,
            new_holding_quantity=-2.0,
            new_avg_cost_basis=500.0,
        )

    assert db.get_cash_balance("AEGIS-001") == pytest.approx(expected_cash_after_1)
    assert db.get_holdings("AEGIS-001")["SPY"].quantity == pytest.approx(10.0)
    assert len(db.get_transactions(client_id="AEGIS-001")) == 1


@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf")])
def test_database_helpers_reject_non_finite_values(tmp_path, bad_num):
    db = DatabaseManager(tmp_path / "nonfinite.db")
    seed_database(db, seed=42, reset=True)

    initial_cash = db.get_cash_balance("AEGIS-001")

    with pytest.raises(ValueError, match="must be finite"):
        db.set_cash_balance("AEGIS-001", bad_num)
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(initial_cash)

    with pytest.raises(ValueError, match="must be finite"):
        db.upsert_holding("AEGIS-001", "SPY", bad_num, 500.0)
    assert db.get_holdings("AEGIS-001") == {}

    with pytest.raises(ValueError, match="must be finite"):
        db.upsert_holding("AEGIS-001", "SPY", 5.0, bad_num)
    assert db.get_holdings("AEGIS-001") == {}

    valid_order = TradeOrder(
        trade_id="RUN1_NONFINITE_TEST",
        run_id="RUN1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 10),
        symbol="SPY",
        side=TradeSide.BUY,
        quantity=5.0,
        unit_price=500.0,
        notional=2_500.0,
        fee_usd=1.25,
        slippage_usd=1.25,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-NF",
    )
    with pytest.raises(ValueError, match="must be finite"):
        db.execute_trade_atomically(valid_order, bad_num, 5.0, 500.0)
    with pytest.raises(ValueError, match="must be finite"):
        db.execute_trade_atomically(
            valid_order, initial_cash + valid_order.cash_impact, bad_num, 500.0
        )
    with pytest.raises(ValueError, match="must be finite"):
        db.execute_trade_atomically(
            valid_order, initial_cash + valid_order.cash_impact, 5.0, bad_num
        )

    assert db.get_cash_balance("AEGIS-001") == pytest.approx(initial_cash)
    assert db.get_holdings("AEGIS-001") == {}
    assert db.get_transactions(client_id="AEGIS-001") == []


def test_execute_trade_atomically_enforces_execution_guards_and_consistency(tmp_path):
    db = DatabaseManager(tmp_path / "exec_guards.db")
    seed_database(db, seed=42, reset=True)

    initial_cash = db.get_cash_balance("AEGIS-001")

    # 1. Non-EXECUTED statuses rejected
    for bad_status in (TradeStatus.PROPOSED, TradeStatus.APPROVED, TradeStatus.REJECTED):
        bad_order = TradeOrder(
            trade_id=f"T-STATUS-{bad_status.value}",
            run_id="RUN1",
            client_id="AEGIS-001",
            trade_date=date(2025, 1, 10),
            symbol="SPY",
            side=TradeSide.BUY,
            quantity=10.0,
            unit_price=500.0,
            notional=5_000.0,
            status=bad_status,
            compliance_token="TOK-OK",
        )
        with pytest.raises(ValueError, match="requires status EXECUTED"):
            db.execute_trade_atomically(
                bad_order, initial_cash + bad_order.cash_impact, 10.0, 500.0
            )

    # 2. Missing or blank compliance_token rejected
    for bad_token in (None, "", "   "):
        no_tok_order = TradeOrder(
            trade_id="T-NO-TOK",
            run_id="RUN1",
            client_id="AEGIS-001",
            trade_date=date(2025, 1, 10),
            symbol="SPY",
            side=TradeSide.BUY,
            quantity=10.0,
            unit_price=500.0,
            notional=5_000.0,
            status=TradeStatus.EXECUTED,
            compliance_token=bad_token,
        )
        with pytest.raises(ValueError, match="non-empty compliance_token"):
            db.execute_trade_atomically(
                no_tok_order, initial_cash + no_tok_order.cash_impact, 10.0, 500.0
            )

    # 3. Mismatched cash impact rejected
    buy_order = TradeOrder(
        trade_id="T-BUY-1",
        run_id="RUN1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 10),
        symbol="SPY",
        side=TradeSide.BUY,
        quantity=10.0,
        unit_price=500.0,
        notional=5_000.0,
        fee_usd=2.5,
        slippage_usd=2.5,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-BUY-1",
    )
    _record_approval(db, "LOG-BUY-1", "RUN1", "AEGIS-001", "TOK-BUY-1", ["T-BUY-1"])
    with pytest.raises(ValueError, match="Cash balance update inconsistent"):
        db.execute_trade_atomically(
            buy_order,
            new_cash_balance=initial_cash - 4_000.0,  # Wrong cash delta
            new_holding_quantity=10.0,
            new_avg_cost_basis=500.0,
        )

    # 4. Mismatched holding quantity on BUY rejected
    with pytest.raises(ValueError, match="Holding quantity update inconsistent"):
        db.execute_trade_atomically(
            buy_order,
            new_cash_balance=initial_cash + buy_order.cash_impact,
            new_holding_quantity=12.0,  # Should be 10.0
            new_avg_cost_basis=500.0,
        )

    # Nothing committed yet after all rejected attempts
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(initial_cash)
    assert db.get_holdings("AEGIS-001") == {}
    assert db.get_transactions(client_id="AEGIS-001") == []

    # Valid BUY succeeds
    cash_after_buy = initial_cash + buy_order.cash_impact
    db.execute_trade_atomically(buy_order, cash_after_buy, 10.0, 500.0)
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(cash_after_buy)
    assert db.get_holdings("AEGIS-001")["SPY"].quantity == pytest.approx(10.0)

    # 5. Overselling or mismatched SELL holding quantity rejected
    oversell = TradeOrder(
        trade_id="T-OVERSELL",
        run_id="RUN1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 11),
        symbol="SPY",
        side=TradeSide.SELL,
        quantity=15.0,
        unit_price=500.0,
        notional=7_500.0,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-SELL",
    )
    _record_approval(db, "LOG-OVERSELL", "RUN1", "AEGIS-001", "TOK-SELL", ["T-OVERSELL"])
    with pytest.raises(ValueError, match="Insufficient holding quantity"):
        db.execute_trade_atomically(
            oversell, cash_after_buy + oversell.cash_impact, 0.0, 500.0
        )

    partial_sell = TradeOrder(
        trade_id="T-SELL-PARTIAL",
        run_id="RUN1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 11),
        symbol="SPY",
        side=TradeSide.SELL,
        quantity=4.0,
        unit_price=510.0,
        notional=2_040.0,
        fee_usd=1.02,
        slippage_usd=1.02,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-SELL-OK",
    )
    _record_approval(db, "LOG-SELL-OK", "RUN1", "AEGIS-001", "TOK-SELL-OK", ["T-SELL-PARTIAL"])
    with pytest.raises(ValueError, match="Holding quantity update inconsistent"):
        db.execute_trade_atomically(
            partial_sell, cash_after_buy + partial_sell.cash_impact, 5.0, 500.0
        )

    # Verify failed SELLs left state unchanged
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(cash_after_buy)
    assert db.get_holdings("AEGIS-001")["SPY"].quantity == pytest.approx(10.0)
    assert len(db.get_transactions(client_id="AEGIS-001")) == 1

    # Valid partial SELL succeeds
    cash_after_sell = cash_after_buy + partial_sell.cash_impact
    db.execute_trade_atomically(partial_sell, cash_after_sell, 6.0, 500.0)
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(cash_after_sell)
    assert db.get_holdings("AEGIS-001")["SPY"].quantity == pytest.approx(6.0)
    assert len(db.get_transactions(client_id="AEGIS-001")) == 2


def test_execute_trade_atomically_compliance_authorization_checks(tmp_path):
    db = DatabaseManager(tmp_path / "comp_auth.db")
    seed_database(db, seed=42, reset=True)

    initial_cash = db.get_cash_balance("AEGIS-001")
    base_order = TradeOrder(
        trade_id="T-AUTH-TARGET",
        run_id="RUN-AUTH-1",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 15),
        symbol="SPY",
        side=TradeSide.BUY,
        quantity=10.0,
        unit_price=500.0,
        notional=5_000.0,
        fee_usd=2.5,
        slippage_usd=2.5,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-FAKE",
    )
    cash_after = initial_cash + base_order.cash_impact

    # 1. Fake token not present in compliance_logs
    with pytest.raises(ValueError, match="not found in compliance_logs"):
        db.execute_trade_atomically(base_order, cash_after, 10.0, 500.0)

    # 2. Token belonging to a different client
    _record_approval(
        db, "LOG-OTHER-CLIENT", "RUN-AUTH-1", "AEGIS-002", "TOK-CLIENT-2", ["T-AUTH-TARGET"]
    )
    with pytest.raises(ValueError, match="belongs to client 'AEGIS-002'"):
        db.execute_trade_atomically(
            base_order.model_copy(update={"compliance_token": "TOK-CLIENT-2"}),
            cash_after,
            10.0,
            500.0,
        )

    # 3. Token belonging to a different simulation run
    _record_approval(
        db, "LOG-OTHER-RUN", "RUN-OTHER", "AEGIS-001", "TOK-RUN-OTHER", ["T-AUTH-TARGET"]
    )
    with pytest.raises(ValueError, match="belongs to run 'RUN-OTHER'"):
        db.execute_trade_atomically(
            base_order.model_copy(update={"compliance_token": "TOK-RUN-OTHER"}),
            cash_after,
            10.0,
            500.0,
        )

    # 4. Token associated with a different trade_id
    _record_approval(
        db, "LOG-OTHER-TRADE", "RUN-AUTH-1", "AEGIS-001", "TOK-OTHER-TRADE", ["T-DIFFERENT"]
    )
    with pytest.raises(ValueError, match="not associated with compliance log"):
        db.execute_trade_atomically(
            base_order.model_copy(update={"compliance_token": "TOK-OTHER-TRADE"}),
            cash_after,
            10.0,
            500.0,
        )

    # 5. Rejected compliance log row (simulated DB tampering check)
    with db.connection() as conn:
        conn.execute(
            """
            INSERT INTO compliance_logs (
                log_id, run_id, client_id, as_of_date, status, approval_token,
                checks_passed_json, checks_failed_json, reason_codes_json,
                details, proposed_trade_ids_json, created_at
            ) VALUES (?, ?, ?, ?, 'REJECTED', ?, '[]', '["SUITABILITY"]', '["ERR"]', 'Rejected', ?, '2025-01-15T00:00:00')
            """,
            ("LOG-REJ-TOK", "RUN-AUTH-1", "AEGIS-001", "2025-01-15", "TOK-REJ", '["T-AUTH-TARGET"]'),
        )
    with pytest.raises(ValueError, match="status is 'REJECTED', expected 'APPROVED'"):
        db.execute_trade_atomically(
            base_order.model_copy(update={"compliance_token": "TOK-REJ"}),
            cash_after,
            10.0,
            500.0,
        )

    # Confirm zero mutations across all failed authorization checks
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(initial_cash)
    assert db.get_holdings("AEGIS-001") == {}
    assert db.get_transactions(client_id="AEGIS-001") == []


def test_execute_trade_atomically_average_cost_basis_and_sell_deletion(tmp_path):
    db = DatabaseManager(tmp_path / "cost_basis.db")
    seed_database(db, seed=42, reset=True)

    cash_0 = db.get_cash_balance("AEGIS-001")

    # 1. Initial BUY (no previous holding): 10 @ $500 -> expected avg cost = $500
    buy_1 = TradeOrder(
        trade_id="T-CB-BUY-1",
        run_id="RUN-CB",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 10),
        symbol="SPY",
        side=TradeSide.BUY,
        quantity=10.0,
        unit_price=500.0,
        notional=5_000.0,
        fee_usd=2.5,
        slippage_usd=2.5,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-CB-1",
    )
    _record_approval(db, "LOG-CB-1", "RUN-CB", "AEGIS-001", "TOK-CB-1", [buy_1.trade_id])
    cash_1 = cash_0 + buy_1.cash_impact

    # Wrong initial BUY cost basis rejected and rolled back
    with pytest.raises(ValueError, match="Average cost basis inconsistent"):
        db.execute_trade_atomically(buy_1, cash_1, 10.0, 505.0)
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(cash_0)
    assert db.get_holdings("AEGIS-001") == {}
    assert db.get_transactions(client_id="AEGIS-001") == []

    # Correct initial BUY cost basis succeeds
    db.execute_trade_atomically(buy_1, cash_1, 10.0, 500.0)
    assert db.get_holdings("AEGIS-001")["SPY"].avg_cost_basis == pytest.approx(500.0)

    # 2. Second BUY: 10 @ $600 -> weighted avg = (10*500 + 10*600) / 20 = $550
    buy_2 = TradeOrder(
        trade_id="T-CB-BUY-2",
        run_id="RUN-CB",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 15),
        symbol="SPY",
        side=TradeSide.BUY,
        quantity=10.0,
        unit_price=600.0,
        notional=6_000.0,
        fee_usd=3.0,
        slippage_usd=3.0,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-CB-2",
    )
    _record_approval(db, "LOG-CB-2", "RUN-CB", "AEGIS-001", "TOK-CB-2", [buy_2.trade_id])
    cash_2 = cash_1 + buy_2.cash_impact

    # Wrong weighted avg cost rejected and rolled back
    with pytest.raises(ValueError, match="Average cost basis inconsistent"):
        db.execute_trade_atomically(buy_2, cash_2, 20.0, 600.0)
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(cash_1)
    assert db.get_holdings("AEGIS-001")["SPY"].quantity == pytest.approx(10.0)
    assert db.get_holdings("AEGIS-001")["SPY"].avg_cost_basis == pytest.approx(500.0)
    assert len(db.get_transactions(client_id="AEGIS-001")) == 1

    # Correct weighted avg cost ($550) succeeds
    db.execute_trade_atomically(buy_2, cash_2, 20.0, 550.0)
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(cash_2)
    assert db.get_holdings("AEGIS-001")["SPY"].quantity == pytest.approx(20.0)
    assert db.get_holdings("AEGIS-001")["SPY"].avg_cost_basis == pytest.approx(550.0)

    # 3. Partial SELL: 5 @ $620 -> must preserve existing avg_cost_basis = $550
    sell_1 = TradeOrder(
        trade_id="T-CB-SELL-1",
        run_id="RUN-CB",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 20),
        symbol="SPY",
        side=TradeSide.SELL,
        quantity=5.0,
        unit_price=620.0,
        notional=3_100.0,
        fee_usd=1.55,
        slippage_usd=1.55,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-CB-3",
    )
    _record_approval(db, "LOG-CB-3", "RUN-CB", "AEGIS-001", "TOK-CB-3", [sell_1.trade_id])
    cash_3 = cash_2 + sell_1.cash_impact

    # Changing avg cost basis on partial SELL rejected and rolled back
    with pytest.raises(ValueError, match="Average cost basis inconsistent"):
        db.execute_trade_atomically(sell_1, cash_3, 15.0, 620.0)
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(cash_2)
    assert db.get_holdings("AEGIS-001")["SPY"].quantity == pytest.approx(20.0)
    assert db.get_holdings("AEGIS-001")["SPY"].avg_cost_basis == pytest.approx(550.0)
    assert len(db.get_transactions(client_id="AEGIS-001")) == 2

    # Preserving $550 avg cost succeeds
    db.execute_trade_atomically(sell_1, cash_3, 15.0, 550.0)
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(cash_3)
    assert db.get_holdings("AEGIS-001")["SPY"].quantity == pytest.approx(15.0)
    assert db.get_holdings("AEGIS-001")["SPY"].avg_cost_basis == pytest.approx(550.0)

    # 4. Full SELL: 15 @ $630 -> deletes holding row cleanly
    sell_2 = TradeOrder(
        trade_id="T-CB-SELL-2",
        run_id="RUN-CB",
        client_id="AEGIS-001",
        trade_date=date(2025, 1, 25),
        symbol="SPY",
        side=TradeSide.SELL,
        quantity=15.0,
        unit_price=630.0,
        notional=9_450.0,
        fee_usd=4.725,
        slippage_usd=4.725,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-CB-4",
    )
    _record_approval(db, "LOG-CB-4", "RUN-CB", "AEGIS-001", "TOK-CB-4", [sell_2.trade_id])
    cash_4 = cash_3 + sell_2.cash_impact

    with pytest.raises(ValueError, match="Average cost basis inconsistent"):
        db.execute_trade_atomically(sell_2, cash_4, 0.0, 630.0)
    assert db.get_holdings("AEGIS-001")["SPY"].quantity == pytest.approx(15.0)

    db.execute_trade_atomically(sell_2, cash_4, 0.0, 0.0)
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(cash_4)
    assert "SPY" not in db.get_holdings("AEGIS-001")
    assert len(db.get_transactions(client_id="AEGIS-001")) == 4


def test_execute_trade_atomically_blocks_fingerprint_bound_approvals_while_preserving_legacy(tmp_path):
    db = DatabaseManager(tmp_path / "batch_completeness_guard.db")
    seed_database(db, seed=42, reset=True)
    initial_cash = db.get_cash_balance("AEGIS-001")
    trade_date = date(2025, 2, 3)

    t1 = TradeOrder(
        trade_id="T-COMP-1",
        run_id="RUN-COMP",
        client_id="AEGIS-001",
        trade_date=trade_date,
        symbol="SHY",
        side=TradeSide.BUY,
        quantity=10.0,
        unit_price=80.0,
        notional=800.0,
        fee_usd=0.4,
        slippage_usd=0.4,
        status=TradeStatus.PROPOSED,
    )
    t2 = TradeOrder(
        trade_id="T-COMP-2",
        run_id="RUN-COMP",
        client_id="AEGIS-001",
        trade_date=trade_date,
        symbol="IEF",
        side=TradeSide.BUY,
        quantity=5.0,
        unit_price=100.0,
        notional=500.0,
        fee_usd=0.25,
        slippage_usd=0.25,
        status=TradeStatus.PROPOSED,
    )
    proposal = AllocationProposal(
        run_id="RUN-COMP",
        rebalance_id="REB-COMP",
        client_id="AEGIS-001",
        as_of_date=trade_date,
        target_weights={"SHY": 0.10, "IEF": 0.05, "CASH": 0.85},
        proposed_trades=[t1, t2],
    )
    fp_decision = ComplianceDecision(
        log_id="LOG-COMP-FP",
        run_id="RUN-COMP",
        client_id="AEGIS-001",
        as_of_date=trade_date,
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="TOK-COMP-FP",
        proposed_trade_ids=[t1.trade_id, t2.trade_id],
        proposal_fingerprint=compute_proposal_fingerprint(proposal),
        trade_fingerprints={
            t1.trade_id: compute_trade_fingerprint(t1),
            t2.trade_id: compute_trade_fingerprint(t2),
        },
    )
    db.record_compliance_log(fp_decision)

    exec_t1 = t1.model_copy(
        update={"status": TradeStatus.EXECUTED, "compliance_token": fp_decision.approval_token}
    )
    exec_t2 = t2.model_copy(
        update={"status": TradeStatus.EXECUTED, "compliance_token": fp_decision.approval_token}
    )

    # 1 & 2. Executing only a single trade from a fingerprint-bound approval is rejected cleanly
    #         and leaves cash, holdings, and transactions completely untouched.
    cash_after_1 = initial_cash + exec_t1.cash_impact
    with pytest.raises(ValueError, match="execute_trades_batch_atomically"):
        db.execute_trade_atomically(
            order=exec_t1,
            new_cash_balance=cash_after_1,
            new_holding_quantity=exec_t1.quantity,
            new_avg_cost_basis=exec_t1.unit_price,
            expected_as_of_date=trade_date,
        )
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(initial_cash)
    assert db.get_holdings("AEGIS-001") == {}
    assert db.get_transactions(client_id="AEGIS-001") == []

    # 3. Complete unchanged batch succeeds via execute_trades_batch_atomically()
    cash_after_2 = cash_after_1 + exec_t2.cash_impact
    db.execute_trades_batch_atomically(
        execution_items=[
            (exec_t1, cash_after_1, exec_t1.quantity, exec_t1.unit_price),
            (exec_t2, cash_after_2, exec_t2.quantity, exec_t2.unit_price),
        ],
        expected_as_of_date=trade_date,
        proposal=proposal,
    )
    assert db.get_cash_balance("AEGIS-001") == pytest.approx(cash_after_2)
    holdings = db.get_holdings("AEGIS-001")
    assert set(holdings.keys()) == {"SHY", "IEF"}
    assert holdings["SHY"].quantity == pytest.approx(10.0)
    assert holdings["IEF"].quantity == pytest.approx(5.0)
    assert len(db.get_transactions(client_id="AEGIS-001")) == 2

    # 4. Legacy approval record with no proposal_fingerprint retains single-trade support
    legacy_order = TradeOrder(
        trade_id="T-LEGACY-1",
        run_id="RUN-LEGACY",
        client_id="AEGIS-002",
        trade_date=trade_date,
        symbol="SHY",
        side=TradeSide.BUY,
        quantity=5.0,
        unit_price=80.0,
        notional=400.0,
        fee_usd=0.2,
        slippage_usd=0.2,
        status=TradeStatus.EXECUTED,
        compliance_token="TOK-LEGACY-SINGLE",
    )
    legacy_decision = ComplianceDecision(
        log_id="LOG-LEGACY-SINGLE",
        run_id="RUN-LEGACY",
        client_id="AEGIS-002",
        as_of_date=trade_date,
        status=ComplianceStatus.APPROVED,
        approved=True,
        approval_token="TOK-LEGACY-SINGLE",
        proposed_trade_ids=[legacy_order.trade_id],
        proposal_fingerprint=None,
    )
    db.record_compliance_log(legacy_decision)

    c2_initial = db.get_cash_balance("AEGIS-002")
    c2_after = c2_initial + legacy_order.cash_impact
    db.execute_trade_atomically(
        order=legacy_order,
        new_cash_balance=c2_after,
        new_holding_quantity=legacy_order.quantity,
        new_avg_cost_basis=legacy_order.unit_price,
        expected_as_of_date=trade_date,
    )
    assert db.get_cash_balance("AEGIS-002") == pytest.approx(c2_after)
    assert db.get_holdings("AEGIS-002")["SHY"].quantity == pytest.approx(5.0)
