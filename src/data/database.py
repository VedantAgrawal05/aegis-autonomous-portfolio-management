"""SQLite persistence layer for AEGIS with client isolation and audit trails."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator, Optional, Sequence

from src.core.config import DEFAULT_DB_PATH
from src.models.domain import (
    AllocationProposal,
    ClientProfile,
    ComplianceDecision,
    ComplianceStatus,
    PortfolioHolding,
    PortfolioSnapshot,
    PortfolioState,
    RiskTolerance,
    SimulationRun,
    TradeOrder,
    TradeSide,
    TradeStatus,
    WorkflowAuditRecord,
    compute_proposal_fingerprint,
    compute_trade_fingerprint,
)


class DatabaseManager:
    """Thread-safe SQLite repository enforcing client isolation and auditability."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._memory_conn: Optional[sqlite3.Connection] = None
        self._session_conn: Optional[sqlite3.Connection] = None
        self._session_depth: int = 0
        self._conn_depth: int = 0
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def persistent_session(self) -> Iterator[None]:
        """Keep a single WAL connection open across high-frequency operations."""
        if self._is_memory:
            if self._memory_conn is None:
                self._memory_conn = sqlite3.connect(":memory:")
                self._memory_conn.row_factory = sqlite3.Row
                self._memory_conn.execute("PRAGMA foreign_keys = ON;")
            yield
            return

        if self._session_depth > 0 and self._session_conn is not None:
            self._session_depth += 1
            try:
                yield
            finally:
                self._session_depth -= 1
            return

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        self._session_conn = conn
        self._session_depth = 1
        try:
            yield
        finally:
            self._session_depth -= 1
            if self._session_depth == 0:
                self._session_conn = None
                conn.close()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with foreign-key enforcement and atomic commit."""
        if self._is_memory and self._memory_conn is None:
            self._memory_conn = sqlite3.connect(":memory:")
            self._memory_conn.row_factory = sqlite3.Row
            self._memory_conn.execute("PRAGMA foreign_keys = ON;")

        active_conn = self._memory_conn if self._is_memory else self._session_conn
        if active_conn is not None:
            is_outer = self._conn_depth == 0
            self._conn_depth += 1
            try:
                yield active_conn
                if is_outer and active_conn.in_transaction:
                    active_conn.commit()
            except Exception:
                if is_outer and active_conn.in_transaction:
                    active_conn.rollback()
                raise
            finally:
                self._conn_depth -= 1
            return

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            if conn.in_transaction:
                conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    def close(self) -> None:
        """Close persistent in-memory or session connections if open."""
        if self._session_conn is not None:
            self._session_conn.close()
            self._session_conn = None
            self._session_depth = 0
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def init_schema(self) -> None:
        """Create all AEGIS relational tables and indexes if they do not exist."""
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS clients (
                    client_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    risk_tolerance TEXT NOT NULL,
                    investment_objective TEXT NOT NULL,
                    initial_capital REAL NOT NULL CHECK (initial_capital > 0.0),
                    permitted_assets_json TEXT NOT NULL,
                    restricted_assets_json TEXT NOT NULL,
                    max_asset_exposure REAL NOT NULL CHECK (max_asset_exposure > 0.0 AND max_asset_exposure <= 1.0),
                    max_risky_exposure REAL NOT NULL CHECK (max_risky_exposure >= 0.0 AND max_risky_exposure <= 1.0),
                    min_cash_reserve REAL NOT NULL CHECK (min_cash_reserve >= 0.0 AND min_cash_reserve < 1.0),
                    max_annualized_volatility REAL NOT NULL CHECK (max_annualized_volatility > 0.0),
                    max_drawdown_limit REAL NOT NULL CHECK (max_drawdown_limit < 0.0 AND max_drawdown_limit > -1.0),
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cash_accounts (
                    client_id TEXT PRIMARY KEY REFERENCES clients(client_id) ON DELETE CASCADE,
                    cash_balance REAL NOT NULL CHECK (cash_balance >= 0.0),
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS holdings (
                    client_id TEXT NOT NULL REFERENCES clients(client_id) ON DELETE CASCADE,
                    symbol TEXT NOT NULL,
                    quantity REAL NOT NULL CHECK (quantity >= 0.0),
                    avg_cost_basis REAL NOT NULL DEFAULT 0.0 CHECK (avg_cost_basis >= 0.0),
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (client_id, symbol)
                );

                CREATE TABLE IF NOT EXISTS transactions (
                    trade_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    client_id TEXT NOT NULL REFERENCES clients(client_id) ON DELETE CASCADE,
                    trade_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
                    quantity REAL NOT NULL CHECK (quantity > 0.0),
                    unit_price REAL NOT NULL CHECK (unit_price > 0.0),
                    notional REAL NOT NULL CHECK (notional > 0.0),
                    fee_usd REAL NOT NULL CHECK (fee_usd >= 0.0),
                    slippage_usd REAL NOT NULL CHECK (slippage_usd >= 0.0),
                    status TEXT NOT NULL,
                    compliance_token TEXT,
                    reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS compliance_logs (
                    log_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    client_id TEXT NOT NULL REFERENCES clients(client_id) ON DELETE CASCADE,
                    as_of_date TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('APPROVED', 'REJECTED')),
                    approval_token TEXT,
                    proposal_fingerprint TEXT,
                    trade_fingerprints_json TEXT NOT NULL DEFAULT '{}',
                    checks_passed_json TEXT NOT NULL,
                    checks_failed_json TEXT NOT NULL,
                    reason_codes_json TEXT NOT NULL,
                    details TEXT NOT NULL,
                    proposed_trade_ids_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                    run_id TEXT NOT NULL,
                    client_id TEXT NOT NULL REFERENCES clients(client_id) ON DELETE CASCADE,
                    snapshot_date TEXT NOT NULL,
                    cash_balance REAL NOT NULL CHECK (cash_balance >= 0.0),
                    holdings_value REAL NOT NULL CHECK (holdings_value >= 0.0),
                    total_nav REAL NOT NULL CHECK (total_nav >= 0.0),
                    daily_return REAL NOT NULL,
                    cumulative_return REAL NOT NULL,
                    drawdown REAL NOT NULL,
                    rolling_volatility REAL NOT NULL,
                    regime_id INTEGER NOT NULL,
                    regime_label TEXT NOT NULL,
                    weights_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, client_id, snapshot_date)
                );

                CREATE TABLE IF NOT EXISTS simulation_runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    num_clients INTEGER NOT NULL,
                    detector_method TEXT NOT NULL,
                    status TEXT NOT NULL,
                    compliance_breaches INTEGER NOT NULL DEFAULT 0,
                    total_trades_executed INTEGER NOT NULL DEFAULT 0,
                    total_trades_rejected INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS workflow_audit_logs (
                    audit_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    rebalance_id TEXT NOT NULL,
                    client_id TEXT NOT NULL REFERENCES clients(client_id) ON DELETE CASCADE,
                    as_of_date TEXT NOT NULL,
                    execution_status TEXT NOT NULL,
                    risk_approved INTEGER,
                    compliance_approved INTEGER,
                    compliance_token TEXT,
                    rejection_reasons_json TEXT NOT NULL,
                    proposed_trade_ids_json TEXT NOT NULL,
                    executed_trade_ids_json TEXT NOT NULL,
                    agent_decisions_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tx_client_date ON transactions(client_id, trade_date);
                CREATE INDEX IF NOT EXISTS idx_tx_run ON transactions(run_id);
                CREATE INDEX IF NOT EXISTS idx_tx_token ON transactions(compliance_token);
                CREATE INDEX IF NOT EXISTS idx_comp_run_client ON compliance_logs(run_id, client_id);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_comp_approval_token
                    ON compliance_logs(approval_token)
                    WHERE approval_token IS NOT NULL;
                CREATE INDEX IF NOT EXISTS idx_snap_run_client ON portfolio_snapshots(run_id, client_id);
                CREATE INDEX IF NOT EXISTS idx_wf_audit_run_client ON workflow_audit_logs(run_id, client_id);

                CREATE TRIGGER IF NOT EXISTS trg_compliance_logs_no_update
                BEFORE UPDATE ON compliance_logs
                BEGIN
                    SELECT RAISE(ABORT, 'compliance_logs is append-only and cannot be updated');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_compliance_logs_no_delete
                BEFORE DELETE ON compliance_logs
                BEGIN
                    SELECT RAISE(ABORT, 'compliance_logs is append-only and cannot be deleted');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_workflow_audit_no_update
                BEFORE UPDATE ON workflow_audit_logs
                BEGIN
                    SELECT RAISE(ABORT, 'workflow_audit_logs is append-only and cannot be updated');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_workflow_audit_no_delete
                BEFORE DELETE ON workflow_audit_logs
                BEGIN
                    SELECT RAISE(ABORT, 'workflow_audit_logs is append-only and cannot be deleted');
                END;
                """
            )

    # ------------------------------------------------------------------
    # Client operations
    # ------------------------------------------------------------------
    def upsert_client(self, client: ClientProfile) -> None:
        self.upsert_clients([client])

    def upsert_clients(self, clients: Sequence[ClientProfile]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            conn.executemany(
                """
                INSERT INTO clients (
                    client_id, full_name, risk_tolerance, investment_objective,
                    initial_capital, permitted_assets_json, restricted_assets_json,
                    max_asset_exposure, max_risky_exposure, min_cash_reserve,
                    max_annualized_volatility, max_drawdown_limit, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(client_id) DO UPDATE SET
                    full_name = excluded.full_name,
                    risk_tolerance = excluded.risk_tolerance,
                    investment_objective = excluded.investment_objective,
                    initial_capital = excluded.initial_capital,
                    permitted_assets_json = excluded.permitted_assets_json,
                    restricted_assets_json = excluded.restricted_assets_json,
                    max_asset_exposure = excluded.max_asset_exposure,
                    max_risky_exposure = excluded.max_risky_exposure,
                    min_cash_reserve = excluded.min_cash_reserve,
                    max_annualized_volatility = excluded.max_annualized_volatility,
                    max_drawdown_limit = excluded.max_drawdown_limit
                """,
                [
                    (
                        c.client_id,
                        c.full_name,
                        c.risk_tolerance.value,
                        c.investment_objective,
                        c.initial_capital,
                        json.dumps(c.permitted_assets),
                        json.dumps(c.restricted_assets),
                        c.max_asset_exposure,
                        c.max_risky_exposure,
                        c.min_cash_reserve,
                        c.max_annualized_volatility,
                        c.max_drawdown_limit,
                        c.created_at.isoformat(),
                    )
                    for c in clients
                ],
            )
            # Ensure cash account exists for newly inserted clients without overwriting existing balances
            conn.executemany(
                """
                INSERT OR IGNORE INTO cash_accounts (client_id, cash_balance, updated_at)
                VALUES (?, ?, ?)
                """,
                [(c.client_id, c.initial_capital, now_iso) for c in clients],
            )

    def _row_to_client(self, row: sqlite3.Row) -> ClientProfile:
        return ClientProfile(
            client_id=row["client_id"],
            full_name=row["full_name"],
            risk_tolerance=RiskTolerance(row["risk_tolerance"]),
            investment_objective=row["investment_objective"],
            initial_capital=float(row["initial_capital"]),
            permitted_assets=json.loads(row["permitted_assets_json"]),
            restricted_assets=json.loads(row["restricted_assets_json"]),
            max_asset_exposure=float(row["max_asset_exposure"]),
            max_risky_exposure=float(row["max_risky_exposure"]),
            min_cash_reserve=float(row["min_cash_reserve"]),
            max_annualized_volatility=float(row["max_annualized_volatility"]),
            max_drawdown_limit=float(row["max_drawdown_limit"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def get_client(self, client_id: str) -> Optional[ClientProfile]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM clients WHERE client_id = ?", (client_id,)
            ).fetchone()
        return self._row_to_client(row) if row else None

    def list_clients(
        self, risk_tolerance: Optional[RiskTolerance] = None
    ) -> list[ClientProfile]:
        with self.connection() as conn:
            if risk_tolerance is not None:
                rows = conn.execute(
                    "SELECT * FROM clients WHERE risk_tolerance = ? ORDER BY client_id",
                    (risk_tolerance.value,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM clients ORDER BY client_id"
                ).fetchall()
        return [self._row_to_client(r) for r in rows]

    def count_clients(self) -> int:
        with self.connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM clients").fetchone()
        return int(row["cnt"])

    # ------------------------------------------------------------------
    # Isolated cash & holdings operations
    # ------------------------------------------------------------------
    def reset_accounts_for_clients(self, clients: Sequence[ClientProfile]) -> None:
        """Reset cash balances to initial_capital and clear holdings for the given clients."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            for c in clients:
                conn.execute(
                    """
                    INSERT INTO cash_accounts (client_id, cash_balance, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(client_id) DO UPDATE SET
                        cash_balance = excluded.cash_balance,
                        updated_at = excluded.updated_at
                    """,
                    (c.client_id, c.initial_capital, now_iso),
                )
                conn.execute("DELETE FROM holdings WHERE client_id = ?", (c.client_id,))

    def get_cash_balance(self, client_id: str) -> float:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT cash_balance FROM cash_accounts WHERE client_id = ?",
                (client_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Cash account not found for client '{client_id}'.")
        return float(row["cash_balance"])

    @staticmethod
    def _require_finite_non_negative(
        value: float, field_name: str, tol: float = 1e-9
    ) -> float:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{field_name} must be finite, got {value}.")
        if numeric < -tol:
            raise ValueError(f"{field_name} cannot be negative: {value}.")
        return max(0.0, numeric)

    def _set_cash_on_conn(
        self, conn: sqlite3.Connection, client_id: str, new_balance: float, now_iso: str
    ) -> None:
        safe_balance = self._require_finite_non_negative(
            new_balance, f"Cash balance for {client_id}"
        )
        cur = conn.execute(
            """
            UPDATE cash_accounts
            SET cash_balance = ?, updated_at = ?
            WHERE client_id = ?
            """,
            (safe_balance, now_iso, client_id),
        )
        if cur.rowcount == 0:
            raise KeyError(f"Cash account not found for client '{client_id}'.")

    def set_cash_balance(self, client_id: str, new_balance: float) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            self._set_cash_on_conn(conn, client_id, new_balance, now_iso)

    def get_holdings(self, client_id: str) -> dict[str, PortfolioHolding]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM holdings WHERE client_id = ? AND quantity > 0 ORDER BY symbol",
                (client_id,),
            ).fetchall()
        return {
            row["symbol"]: PortfolioHolding(
                client_id=row["client_id"],
                symbol=row["symbol"],
                quantity=float(row["quantity"]),
                avg_cost_basis=float(row["avg_cost_basis"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )
            for row in rows
        }

    def _upsert_holding_on_conn(
        self,
        conn: sqlite3.Connection,
        client_id: str,
        symbol: str,
        quantity: float,
        avg_cost_basis: float,
        now_iso: str,
    ) -> None:
        sym = symbol.strip().upper()
        if sym == "CASH":
            raise ValueError("CASH must not be stored in holdings table.")
        safe_qty = self._require_finite_non_negative(
            quantity, f"Holding quantity for {client_id}/{sym}"
        )
        safe_cost = self._require_finite_non_negative(
            avg_cost_basis, f"Average cost basis for {client_id}/{sym}"
        )
        if safe_qty <= 1e-9:
            conn.execute(
                "DELETE FROM holdings WHERE client_id = ? AND symbol = ?",
                (client_id, sym),
            )
        else:
            conn.execute(
                """
                INSERT INTO holdings (client_id, symbol, quantity, avg_cost_basis, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(client_id, symbol) DO UPDATE SET
                    quantity = excluded.quantity,
                    avg_cost_basis = excluded.avg_cost_basis,
                    updated_at = excluded.updated_at
                """,
                (client_id, sym, safe_qty, safe_cost, now_iso),
            )

    def upsert_holding(
        self, client_id: str, symbol: str, quantity: float, avg_cost_basis: float
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            self._upsert_holding_on_conn(
                conn, client_id, symbol, quantity, avg_cost_basis, now_iso
            )

    def get_portfolio_state(
        self, client_id: str, as_of_date: date, prices: dict[str, float]
    ) -> PortfolioState:
        cash = self.get_cash_balance(client_id)
        holdings_map = {
            sym: item.quantity for sym, item in self.get_holdings(client_id).items()
        }
        return PortfolioState(
            client_id=client_id,
            as_of_date=as_of_date,
            cash_balance=cash,
            holdings=holdings_map,
            prices=prices,
        )

    # ------------------------------------------------------------------
    # Transaction & Compliance audit log operations
    # ------------------------------------------------------------------
    def has_transaction(self, trade_id: str) -> bool:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM transactions WHERE trade_id = ?", (trade_id,)
            ).fetchone()
        return row is not None

    def _insert_transaction_on_conn(
        self, conn: sqlite3.Connection, order: TradeOrder, now_iso: str
    ) -> None:
        conn.execute(
            """
            INSERT INTO transactions (
                trade_id, run_id, client_id, trade_date, symbol, side,
                quantity, unit_price, notional, fee_usd, slippage_usd,
                status, compliance_token, reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order.trade_id,
                order.run_id,
                order.client_id,
                order.trade_date.isoformat(),
                order.symbol,
                order.side.value,
                order.quantity,
                order.unit_price,
                order.notional,
                order.fee_usd,
                order.slippage_usd,
                order.status.value,
                order.compliance_token,
                order.reason,
                now_iso,
            ),
        )

    def record_transaction(self, order: TradeOrder) -> None:
        if order.status == TradeStatus.EXECUTED:
            raise ValueError(
                "EXECUTED trades cannot be recorded via record_transaction(); "
                "use execute_trade_atomically()."
            )
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            self._insert_transaction_on_conn(conn, order, now_iso)

    def _verify_compliance_authorization_on_conn(
        self,
        conn: sqlite3.Connection,
        order: TradeOrder,
        *,
        check_unused: bool = True,
        expected_as_of_date: Optional[date] = None,
        allow_proposal_fingerprint: bool = True,
    ) -> sqlite3.Row:
        """Verify order matches an APPROVED compliance_logs record in the same DB transaction."""
        if not order.compliance_token or not order.compliance_token.strip():
            raise ValueError(
                "Atomic trade execution requires a non-empty compliance_token."
            )

        if check_unused:
            used_row = conn.execute(
                """
                SELECT 1 FROM transactions
                WHERE compliance_token = ? AND status = 'EXECUTED'
                LIMIT 1
                """,
                (order.compliance_token,),
            ).fetchone()
            if used_row is not None:
                raise ValueError(
                    f"Compliance authorization failed: token '{order.compliance_token}' "
                    "has already been used for execution."
                )

        rows = conn.execute(
            """
            SELECT log_id, run_id, client_id, as_of_date, status, approval_token,
                   proposal_fingerprint, trade_fingerprints_json, proposed_trade_ids_json
            FROM compliance_logs
            WHERE approval_token = ?
            """,
            (order.compliance_token,),
        ).fetchall()
        if not rows:
            raise ValueError(
                f"Compliance authorization failed: token '{order.compliance_token}' "
                "not found in compliance_logs."
            )
        if len(rows) > 1:
            raise ValueError(
                f"Ambiguous compliance token '{order.compliance_token}' in compliance_logs."
            )

        comp = rows[0]
        if comp["status"] != ComplianceStatus.APPROVED.value:
            raise ValueError(
                f"Compliance authorization failed: log '{comp['log_id']}' status is "
                f"'{comp['status']}', expected 'APPROVED'."
            )
        if comp["approval_token"] != order.compliance_token:
            raise ValueError("Compliance authorization failed: approval_token mismatch.")
        if comp["client_id"] != order.client_id:
            raise ValueError(
                f"Compliance authorization failed: token belongs to client "
                f"'{comp['client_id']}', not '{order.client_id}'."
            )
        if comp["run_id"] != order.run_id:
            raise ValueError(
                f"Compliance authorization failed: token belongs to run "
                f"'{comp['run_id']}', not '{order.run_id}'."
            )
        if expected_as_of_date is not None and comp["as_of_date"] != expected_as_of_date.isoformat():
            raise ValueError(
                f"Compliance authorization failed: stale token for {comp['as_of_date']}, "
                f"expected {expected_as_of_date.isoformat()}."
            )

        approved_trade_ids = json.loads(comp["proposed_trade_ids_json"])
        if order.trade_id not in approved_trade_ids:
            raise ValueError(
                f"Compliance authorization failed: trade '{order.trade_id}' is not "
                f"associated with compliance log '{comp['log_id']}'."
            )

        # Verify cryptographic binding to exact approved trade financial terms
        recorded_fp = comp["proposal_fingerprint"]
        if recorded_fp is not None and str(recorded_fp).strip():
            if not allow_proposal_fingerprint:
                raise ValueError(
                    f"Single-trade execution is not allowed for fingerprint-bound compliance "
                    f"log '{comp['log_id']}': use execute_trades_batch_atomically() with the "
                    "complete approved proposal."
                )
            trade_fps = json.loads(comp["trade_fingerprints_json"] or "{}")
            expected_trade_fp = trade_fps.get(order.trade_id)
            actual_trade_fp = compute_trade_fingerprint(order)
            if not expected_trade_fp or actual_trade_fp != expected_trade_fp:
                raise ValueError(
                    f"Compliance authorization failed: trade '{order.trade_id}' contents "
                    "do not match approved cryptographic trade fingerprint."
                )

        return comp

    def _apply_trade_on_conn(
        self,
        conn: sqlite3.Connection,
        order: TradeOrder,
        new_cash_balance: float,
        new_holding_quantity: float,
        new_avg_cost_basis: float,
        now_iso: str,
        *,
        check_unused: bool = True,
        expected_as_of_date: Optional[date] = None,
        allow_proposal_fingerprint: bool = True,
    ) -> None:
        """Verify compliance, cash, holdings, and cost basis and write within `conn`."""
        if order.status != TradeStatus.EXECUTED:
            raise ValueError(
                f"Atomic trade execution requires status EXECUTED, got {order.status.value}."
            )

        safe_cash = self._require_finite_non_negative(
            new_cash_balance, f"New cash balance for {order.client_id}"
        )
        safe_qty = self._require_finite_non_negative(
            new_holding_quantity, f"New holding quantity for {order.client_id}/{order.symbol}"
        )
        safe_cost = self._require_finite_non_negative(
            new_avg_cost_basis, f"New average cost basis for {order.client_id}/{order.symbol}"
        )

        self._verify_compliance_authorization_on_conn(
            conn,
            order,
            check_unused=check_unused,
            expected_as_of_date=expected_as_of_date,
            allow_proposal_fingerprint=allow_proposal_fingerprint,
        )

        cash_row = conn.execute(
            "SELECT cash_balance FROM cash_accounts WHERE client_id = ?",
            (order.client_id,),
        ).fetchone()
        if cash_row is None:
            raise KeyError(f"Cash account not found for client '{order.client_id}'.")

        current_cash = float(cash_row["cash_balance"])
        expected_cash = current_cash + order.cash_impact
        if expected_cash < -1e-9 or not math.isclose(
            safe_cash, expected_cash, rel_tol=1e-9, abs_tol=1e-4
        ):
            raise ValueError(
                f"Cash balance update inconsistent with order.cash_impact: "
                f"expected {expected_cash:.6f}, got {safe_cash:.6f}."
            )

        holding_row = conn.execute(
            "SELECT quantity, avg_cost_basis FROM holdings WHERE client_id = ? AND symbol = ?",
            (order.client_id, order.symbol),
        ).fetchone()
        current_qty = float(holding_row["quantity"]) if holding_row else 0.0
        current_avg_cost = float(holding_row["avg_cost_basis"]) if holding_row else 0.0

        if order.side == TradeSide.BUY:
            expected_qty = current_qty + order.quantity
            expected_avg_cost = (
                (current_qty * current_avg_cost) + (order.quantity * order.unit_price)
            ) / expected_qty
            cost_matches = math.isclose(
                safe_cost, expected_avg_cost, rel_tol=1e-6, abs_tol=1e-4
            )
        else:
            expected_qty = current_qty - order.quantity
            if expected_qty < -1e-9:
                raise ValueError(
                    f"Insufficient holding quantity for SELL {order.symbol}: "
                    f"held {current_qty:.6f}, sell order {order.quantity:.6f}."
                )
            if expected_qty <= 1e-9:
                cost_matches = math.isclose(
                    safe_cost, 0.0, abs_tol=1e-4
                ) or math.isclose(
                    safe_cost, current_avg_cost, rel_tol=1e-6, abs_tol=1e-4
                )
                expected_avg_cost = 0.0
            else:
                expected_avg_cost = current_avg_cost
                cost_matches = math.isclose(
                    safe_cost, expected_avg_cost, rel_tol=1e-6, abs_tol=1e-4
                )

        if not math.isclose(
            safe_qty, max(0.0, expected_qty), rel_tol=1e-9, abs_tol=1e-6
        ):
            raise ValueError(
                f"Holding quantity update inconsistent with {order.side.value} "
                f"order quantity {order.quantity:.6f}: expected {expected_qty:.6f}, "
                f"got {safe_qty:.6f}."
            )

        if not cost_matches:
            raise ValueError(
                f"Average cost basis inconsistent for {order.side.value} {order.symbol}: "
                f"expected {expected_avg_cost:.6f}, got {safe_cost:.6f}."
            )

        self._set_cash_on_conn(conn, order.client_id, safe_cash, now_iso)
        self._upsert_holding_on_conn(
            conn,
            order.client_id,
            order.symbol,
            safe_qty,
            safe_cost,
            now_iso,
        )
        self._insert_transaction_on_conn(conn, order, now_iso)

    def execute_trade_atomically(
        self,
        order: TradeOrder,
        new_cash_balance: float,
        new_holding_quantity: float,
        new_avg_cost_basis: float,
        *,
        expected_as_of_date: Optional[date] = None,
    ) -> None:
        """Atomically execute a single legacy (non-fingerprint-bound) trade.

        Approvals with a non-empty `proposal_fingerprint` MUST be executed via
        `execute_trades_batch_atomically()` with the complete approved proposal.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            self._apply_trade_on_conn(
                conn,
                order,
                new_cash_balance,
                new_holding_quantity,
                new_avg_cost_basis,
                now_iso,
                check_unused=True,
                expected_as_of_date=expected_as_of_date,
                allow_proposal_fingerprint=False,
            )

    def execute_trades_batch_atomically(
        self,
        execution_items: Sequence[tuple[TradeOrder, float, float, float]],
        *,
        expected_as_of_date: Optional[date] = None,
        proposal: Optional[AllocationProposal] = None,
    ) -> None:
        """Atomically execute an entire approved trade batch in one SQLite transaction.

        If `proposal` is provided (or when `compliance_logs.proposal_fingerprint` is
        recorded), verifies the full SHA-256 proposal fingerprint and exact 1-to-1
        trade completeness inside the same transaction. Rolls back all updates on any failure.
        """
        if not execution_items:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        seen_tokens_checked: set[str] = set()
        verified_proposal_tokens: set[str] = set()
        with self.connection() as conn:
            for order, new_cash, new_qty, new_cost in execution_items:
                tok = order.compliance_token or ""
                check_unused = tok not in seen_tokens_checked
                comp_row = self._verify_compliance_authorization_on_conn(
                    conn,
                    order,
                    check_unused=check_unused,
                    expected_as_of_date=expected_as_of_date,
                )
                seen_tokens_checked.add(tok)

                if tok not in verified_proposal_tokens:
                    recorded_fp = comp_row["proposal_fingerprint"]
                    if recorded_fp:
                        if proposal is None:
                            raise ValueError(
                                "Batch execution requires the approved AllocationProposal "
                                "to verify proposal_fingerprint inside SQLite."
                            )
                        actual_fp = compute_proposal_fingerprint(proposal)
                        if actual_fp != recorded_fp:
                            raise ValueError(
                                "Compliance authorization failed: proposal_fingerprint mismatch "
                                "(target weights or trades were altered)."
                            )
                        approved_map = {t.trade_id: t for t in proposal.proposed_trades}
                        batch_orders = [item[0] for item in execution_items]
                        if len(batch_orders) != len(approved_map) or {
                            o.trade_id for o in batch_orders
                        } != set(approved_map.keys()):
                            raise ValueError(
                                "Compliance authorization failed: batch trades do not match "
                                "the complete approved trade set (missing or extra trade)."
                            )
                        for b_order in batch_orders:
                            if compute_trade_fingerprint(b_order) != compute_trade_fingerprint(
                                approved_map[b_order.trade_id]
                            ):
                                raise ValueError(
                                    f"Compliance authorization failed: batch trade "
                                    f"'{b_order.trade_id}' was altered after approval."
                                )
                    verified_proposal_tokens.add(tok)

                self._apply_trade_on_conn(
                    conn,
                    order,
                    new_cash,
                    new_qty,
                    new_cost,
                    now_iso,
                    check_unused=False,  # Already verified atomically for this token above
                    expected_as_of_date=expected_as_of_date,
                )

    def get_transactions(
        self,
        client_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> list[TradeOrder]:
        clauses: list[str] = []
        params: list[str] = []
        if client_id is not None:
            clauses.append("client_id = ?")
            params.append(client_id)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM transactions {where_sql} ORDER BY trade_date, created_at",
                params,
            ).fetchall()
        return [
            TradeOrder(
                trade_id=r["trade_id"],
                run_id=r["run_id"],
                client_id=r["client_id"],
                trade_date=date.fromisoformat(r["trade_date"]),
                symbol=r["symbol"],
                side=TradeSide(r["side"]),
                quantity=float(r["quantity"]),
                unit_price=float(r["unit_price"]),
                notional=float(r["notional"]),
                fee_usd=float(r["fee_usd"]),
                slippage_usd=float(r["slippage_usd"]),
                status=TradeStatus(r["status"]),
                compliance_token=r["compliance_token"],
                reason=r["reason"],
            )
            for r in rows
        ]

    def record_compliance_log(self, decision: ComplianceDecision) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO compliance_logs (
                    log_id, run_id, client_id, as_of_date, status,
                    approval_token, proposal_fingerprint, trade_fingerprints_json,
                    checks_passed_json, checks_failed_json,
                    reason_codes_json, details, proposed_trade_ids_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision.log_id,
                    decision.run_id,
                    decision.client_id,
                    decision.as_of_date.isoformat(),
                    decision.status.value,
                    decision.approval_token,
                    decision.proposal_fingerprint,
                    json.dumps(decision.trade_fingerprints),
                    json.dumps(decision.checks_passed),
                    json.dumps(decision.checks_failed),
                    json.dumps(decision.reason_codes),
                    decision.details,
                    json.dumps(decision.proposed_trade_ids),
                    now_iso,
                ),
            )

    @staticmethod
    def _row_to_compliance_decision(r: sqlite3.Row) -> ComplianceDecision:
        return ComplianceDecision(
            log_id=r["log_id"],
            run_id=r["run_id"],
            client_id=r["client_id"],
            as_of_date=date.fromisoformat(r["as_of_date"]),
            status=ComplianceStatus(r["status"]),
            approved=ComplianceStatus(r["status"]) == ComplianceStatus.APPROVED,
            approval_token=r["approval_token"],
            proposal_fingerprint=r["proposal_fingerprint"],
            trade_fingerprints=json.loads(r["trade_fingerprints_json"] or "{}"),
            checks_passed=json.loads(r["checks_passed_json"]),
            checks_failed=json.loads(r["checks_failed_json"]),
            reason_codes=json.loads(r["reason_codes_json"]),
            details=r["details"],
            proposed_trade_ids=json.loads(r["proposed_trade_ids_json"]),
        )

    def get_compliance_logs(
        self,
        client_id: Optional[str] = None,
        run_id: Optional[str] = None,
        status: Optional[ComplianceStatus] = None,
    ) -> list[ComplianceDecision]:
        clauses: list[str] = []
        params: list[str] = []
        if client_id is not None:
            clauses.append("client_id = ?")
            params.append(client_id)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM compliance_logs {where_sql} ORDER BY as_of_date, created_at",
                params,
            ).fetchall()
        return [self._row_to_compliance_decision(r) for r in rows]

    def get_compliance_log_by_token(self, approval_token: str) -> Optional[ComplianceDecision]:
        if not approval_token or not approval_token.strip():
            return None
        with self.connection() as conn:
            r = conn.execute(
                "SELECT * FROM compliance_logs WHERE approval_token = ?",
                (approval_token,),
            ).fetchone()
        return self._row_to_compliance_decision(r) if r is not None else None

    def is_compliance_token_used(self, approval_token: str) -> bool:
        if not approval_token or not approval_token.strip():
            return False
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM transactions
                WHERE compliance_token = ? AND status = 'EXECUTED'
                LIMIT 1
                """,
                (approval_token,),
            ).fetchone()
        return row is not None

    def record_workflow_audit(self, record: WorkflowAuditRecord) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO workflow_audit_logs (
                    audit_id, run_id, rebalance_id, client_id, as_of_date,
                    execution_status, risk_approved, compliance_approved,
                    compliance_token, rejection_reasons_json,
                    proposed_trade_ids_json, executed_trade_ids_json,
                    agent_decisions_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.audit_id,
                    record.run_id,
                    record.rebalance_id,
                    record.client_id,
                    record.as_of_date.isoformat(),
                    record.execution_status,
                    None if record.risk_approved is None else int(record.risk_approved),
                    None if record.compliance_approved is None else int(record.compliance_approved),
                    record.compliance_token,
                    json.dumps(record.rejection_reasons),
                    json.dumps(record.proposed_trade_ids),
                    json.dumps(record.executed_trade_ids),
                    json.dumps(record.agent_decisions, default=str),
                    record.created_at.isoformat(),
                ),
            )

    def get_workflow_audits(
        self,
        *,
        run_id: Optional[str] = None,
        client_id: Optional[str] = None,
    ) -> list[WorkflowAuditRecord]:
        clauses: list[str] = []
        params: list[str] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if client_id is not None:
            clauses.append("client_id = ?")
            params.append(client_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM workflow_audit_logs {where_sql} ORDER BY as_of_date, created_at",
                params,
            ).fetchall()
        return [
            WorkflowAuditRecord(
                audit_id=r["audit_id"],
                run_id=r["run_id"],
                rebalance_id=r["rebalance_id"],
                client_id=r["client_id"],
                as_of_date=date.fromisoformat(r["as_of_date"]),
                execution_status=r["execution_status"],
                risk_approved=None if r["risk_approved"] is None else bool(r["risk_approved"]),
                compliance_approved=None if r["compliance_approved"] is None else bool(r["compliance_approved"]),
                compliance_token=r["compliance_token"],
                rejection_reasons=json.loads(r["rejection_reasons_json"]),
                proposed_trade_ids=json.loads(r["proposed_trade_ids_json"]),
                executed_trade_ids=json.loads(r["executed_trade_ids_json"]),
                agent_decisions=json.loads(r["agent_decisions_json"]),
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Simulation runs & snapshots
    # ------------------------------------------------------------------
    def create_simulation_run(self, run: SimulationRun) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO simulation_runs (
                    run_id, started_at, completed_at, start_date, end_date,
                    num_clients, detector_method, status, compliance_breaches,
                    total_trades_executed, total_trades_rejected, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.started_at.isoformat(),
                    run.completed_at.isoformat() if run.completed_at else None,
                    run.start_date.isoformat(),
                    run.end_date.isoformat(),
                    run.num_clients,
                    run.detector_method,
                    run.status,
                    run.compliance_breaches,
                    run.total_trades_executed,
                    run.total_trades_rejected,
                    run.notes,
                ),
            )

    def update_simulation_run(self, run: SimulationRun) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE simulation_runs SET
                    completed_at = ?,
                    status = ?,
                    compliance_breaches = ?,
                    total_trades_executed = ?,
                    total_trades_rejected = ?,
                    notes = ?
                WHERE run_id = ?
                """,
                (
                    run.completed_at.isoformat() if run.completed_at else None,
                    run.status,
                    run.compliance_breaches,
                    run.total_trades_executed,
                    run.total_trades_rejected,
                    run.notes,
                    run.run_id,
                ),
            )

    def save_snapshots(self, snapshots: Sequence[PortfolioSnapshot]) -> None:
        if not snapshots:
            return
        with self.connection() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO portfolio_snapshots (
                    run_id, client_id, snapshot_date, cash_balance, holdings_value,
                    total_nav, daily_return, cumulative_return, drawdown,
                    rolling_volatility, regime_id, regime_label, weights_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        s.run_id,
                        s.client_id,
                        s.snapshot_date.isoformat(),
                        s.cash_balance,
                        s.holdings_value,
                        s.total_nav,
                        s.daily_return,
                        s.cumulative_return,
                        s.drawdown,
                        s.rolling_volatility,
                        s.regime_id,
                        s.regime_label,
                        json.dumps(s.weights),
                    )
                    for s in snapshots
                ],
            )

    def get_snapshots(
        self, run_id: str, client_id: Optional[str] = None
    ) -> list[PortfolioSnapshot]:
        with self.connection() as conn:
            if client_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM portfolio_snapshots
                    WHERE run_id = ? AND client_id = ?
                    ORDER BY snapshot_date
                    """,
                    (run_id, client_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM portfolio_snapshots
                    WHERE run_id = ?
                    ORDER BY snapshot_date, client_id
                    """,
                    (run_id,),
                ).fetchall()
        return [
            PortfolioSnapshot(
                run_id=r["run_id"],
                client_id=r["client_id"],
                snapshot_date=date.fromisoformat(r["snapshot_date"]),
                cash_balance=float(r["cash_balance"]),
                holdings_value=float(r["holdings_value"]),
                total_nav=float(r["total_nav"]),
                daily_return=float(r["daily_return"]),
                cumulative_return=float(r["cumulative_return"]),
                drawdown=float(r["drawdown"]),
                rolling_volatility=float(r["rolling_volatility"]),
                regime_id=int(r["regime_id"]),
                regime_label=r["regime_label"],
                weights=json.loads(r["weights_json"]),
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_simulation_run(row: sqlite3.Row) -> SimulationRun:
        return SimulationRun(
            run_id=row["run_id"],
            started_at=datetime.fromisoformat(row["started_at"]),
            completed_at=(
                datetime.fromisoformat(row["completed_at"])
                if row["completed_at"] is not None
                else None
            ),
            start_date=date.fromisoformat(row["start_date"]),
            end_date=date.fromisoformat(row["end_date"]),
            num_clients=int(row["num_clients"]),
            detector_method=row["detector_method"],
            status=row["status"],
            compliance_breaches=int(row["compliance_breaches"]),
            total_trades_executed=int(row["total_trades_executed"]),
            total_trades_rejected=int(row["total_trades_rejected"]),
            notes=row["notes"] or "",
        )

    def get_simulation_run(self, run_id: str) -> Optional[SimulationRun]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM simulation_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return self._row_to_simulation_run(row) if row is not None else None

    def list_simulation_runs(self) -> list[SimulationRun]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM simulation_runs ORDER BY started_at DESC"
            ).fetchall()
        return [self._row_to_simulation_run(r) for r in rows]

    def run_id_exists(self, run_id: str) -> bool:
        """Check whether `run_id` already appears in any run, snapshot, trade, or audit table."""
        with self.connection() as conn:
            for table in (
                "simulation_runs",
                "portfolio_snapshots",
                "transactions",
                "compliance_logs",
                "workflow_audit_logs",
            ):
                row = conn.execute(
                    f"SELECT 1 FROM {table} WHERE run_id = ? LIMIT 1",
                    (run_id,),
                ).fetchone()
                if row is not None:
                    return True
        return False
