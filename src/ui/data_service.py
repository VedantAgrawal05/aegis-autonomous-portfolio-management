"""Strictly read-only SQLite data access and analytics layer for the AEGIS UI."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from src.core.config import ASSET_CATALOG, DEFAULT_DB_PATH
from src.data.market_loader import DEFAULT_MARKET_CSV, load_synthetic_market_data
from src.models.assets import ComplianceStatus, RiskTolerance, TradeSide, TradeStatus
from src.models.domain import (
    ClientProfile,
    ComplianceDecision,
    PortfolioSnapshot,
    SimulationRun,
    TradeOrder,
    WorkflowAuditRecord,
)
from src.simulation.metrics import (
    AggregatePerformanceMetrics,
    BenchmarkComparisonSummary,
    ClientPerformanceMetrics,
    ExposureDriftSummary,
    check_snapshot_invariants,
    compare_strategy_metrics,
    compute_aggregate_metrics,
    compute_client_metrics,
    compute_exposure_drift_summary,
)
from src.utils.finance_math import (
    build_causal_covariance,
    compute_exposure_and_concentration,
    compute_portfolio_volatility_and_risk_contributions,
)


def _strategy_from_detector_field(detector_method: str) -> str:
    if ":" in detector_method:
        return detector_method.split(":", 1)[0].strip().upper()
    return "AEGIS"


@dataclass(frozen=True)
class ClientHoldingPosition:
    """Reconstructed run-isolated client holding row."""

    symbol: str
    asset_name: str
    asset_class: str
    quantity: float
    market_value_usd: float
    weight: float
    implied_price: float


@dataclass(frozen=True)
class StrategyInsightSummary:
    """Lightweight run summary for Strategy Insight panel without retaining full history."""

    run_id: str
    strategy: str
    aggregate_metrics: AggregatePerformanceMetrics
    total_drift_snapshots: int

    @classmethod
    def from_bundle(cls, bundle: "RunAnalyticsBundle") -> "StrategyInsightSummary":
        return cls(
            run_id=bundle.run.run_id,
            strategy=bundle.strategy,
            aggregate_metrics=bundle.aggregate_metrics,
            total_drift_snapshots=bundle.exposure_drift.total_drift_snapshots,
        )


@dataclass(frozen=True)
class ClientDirectoryRowData:
    """Lightweight client summary row for the Portfolio Directory."""

    client_id: str
    full_name: str
    risk_tolerance: str
    investment_objective: str
    portfolio_value: float
    total_return: float
    annualized_return: float
    max_drawdown: float
    cash_balance: float
    cash_weight: float
    compliance_breaches_count: int
    risk_rejections_count: int
    drawdown_breaches_count: int
    drift_snapshots: int


@dataclass(frozen=True)
class ClientDirectorySummary:
    """Lightweight run-scoped directory summary without full snapshot/trade history."""

    run: SimulationRun
    strategy: str
    aggregate_metrics: AggregatePerformanceMetrics
    rows: list[ClientDirectoryRowData]


@dataclass
class RunAnalyticsBundle:
    """Complete read-only analytics bundle scoped strictly to a single simulation run."""

    run: SimulationRun
    strategy: str
    clients_by_id: dict[str, ClientProfile]
    snapshots: list[PortfolioSnapshot]
    transactions: list[TradeOrder]
    compliance_logs: list[ComplianceDecision]
    workflow_audits: list[WorkflowAuditRecord]
    aggregate_metrics: AggregatePerformanceMetrics
    client_metrics: dict[str, ClientPerformanceMetrics]
    exposure_drift: ExposureDriftSummary
    invariant_violations: list[str]
    daily_series: pd.DataFrame
    latest_snapshots_by_client: dict[str, PortfolioSnapshot]


class DashboardDataService:
    """Read-only SQLite reader and analytics coordinator for the AEGIS UI.

    Never writes to `cash_accounts`, `holdings`, `transactions`, `compliance_logs`,
    `portfolio_snapshots`, `simulation_runs`, or `workflow_audit_logs`.
    """

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)

    def database_exists(self) -> bool:
        return self.db_path.exists() and self.db_path.is_file()

    def _connect_readonly(self) -> Optional[sqlite3.Connection]:
        """Open SQLite strictly in read-only mode (`mode=ro`, `PRAGMA query_only=ON`)."""
        if not self.database_exists():
            return None
        resolved = self.db_path.resolve().as_posix()
        uri = f"file:{resolved}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        return conn

    @staticmethod
    def _has_table(conn: sqlite3.Connection, table_name: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ? LIMIT 1",
            (table_name,),
        ).fetchone()
        return row is not None

    def list_simulation_runs(self) -> list[SimulationRun]:
        """Return all recorded simulation runs ordered newest first, or [] if empty."""
        conn = self._connect_readonly()
        if conn is None:
            return []
        try:
            if not self._has_table(conn, "simulation_runs"):
                return []
            rows = conn.execute(
                "SELECT * FROM simulation_runs ORDER BY started_at DESC"
            ).fetchall()
            return [
                SimulationRun(
                    run_id=r["run_id"],
                    started_at=datetime.fromisoformat(r["started_at"]),
                    completed_at=(
                        datetime.fromisoformat(r["completed_at"])
                        if r["completed_at"] is not None
                        else None
                    ),
                    start_date=date.fromisoformat(r["start_date"]),
                    end_date=date.fromisoformat(r["end_date"]),
                    num_clients=int(r["num_clients"]),
                    detector_method=r["detector_method"],
                    status=r["status"],
                    compliance_breaches=int(r["compliance_breaches"]),
                    total_trades_executed=int(r["total_trades_executed"]),
                    total_trades_rejected=int(r["total_trades_rejected"]),
                    notes=r["notes"] or "",
                )
                for r in rows
            ]
        finally:
            conn.close()

    def get_run_capital_summaries(self) -> dict[str, tuple[float, float]]:
        """Return strictly run-isolated `(initial_portfolio_value, ending_portfolio_value)` per run_id."""
        conn = self._connect_readonly()
        if conn is None:
            return {}
        try:
            if not self._has_table(conn, "portfolio_snapshots"):
                return {}
            has_clients = self._has_table(conn, "clients")
            ending_rows = conn.execute(
                """
                SELECT ps.run_id, COALESCE(SUM(ps.total_nav), 0.0) AS ending_nav
                FROM portfolio_snapshots ps
                INNER JOIN (
                    SELECT run_id, MAX(snapshot_date) AS max_date
                    FROM portfolio_snapshots
                    GROUP BY run_id
                ) latest
                    ON ps.run_id = latest.run_id
                   AND ps.snapshot_date = latest.max_date
                GROUP BY ps.run_id
                """
            ).fetchall()
            ending_by_run = {r["run_id"]: float(r["ending_nav"]) for r in ending_rows}

            initial_by_run: dict[str, float] = {}
            if has_clients:
                init_rows = conn.execute(
                    """
                    SELECT part.run_id, COALESCE(SUM(c.initial_capital), 0.0) AS initial_cap
                    FROM (
                        SELECT DISTINCT run_id, client_id
                        FROM portfolio_snapshots
                    ) part
                    INNER JOIN clients c ON c.client_id = part.client_id
                    GROUP BY part.run_id
                    """
                ).fetchall()
                initial_by_run = {r["run_id"]: float(r["initial_cap"]) for r in init_rows}

            if not initial_by_run:
                start_rows = conn.execute(
                    """
                    SELECT ps.run_id, COALESCE(SUM(ps.total_nav), 0.0) AS start_nav
                    FROM portfolio_snapshots ps
                    INNER JOIN (
                        SELECT run_id, MIN(snapshot_date) AS min_date
                        FROM portfolio_snapshots
                        GROUP BY run_id
                    ) first_d
                        ON ps.run_id = first_d.run_id
                       AND ps.snapshot_date = first_d.min_date
                    GROUP BY ps.run_id
                    """
                ).fetchall()
                initial_by_run = {r["run_id"]: float(r["start_nav"]) for r in start_rows}

            run_ids = set(ending_by_run.keys()) | set(initial_by_run.keys())
            return {
                rid: (initial_by_run.get(rid, 0.0), ending_by_run.get(rid, 0.0))
                for rid in run_ids
            }
        finally:
            conn.close()

    def load_clients(
        self, risk_tolerance: Optional[RiskTolerance] = None
    ) -> list[ClientProfile]:
        """Return persisted client mandates, optionally filtered by risk tolerance."""
        conn = self._connect_readonly()
        if conn is None:
            return []
        try:
            if not self._has_table(conn, "clients"):
                return []
            if risk_tolerance is not None:
                rows = conn.execute(
                    "SELECT * FROM clients WHERE risk_tolerance = ? ORDER BY client_id",
                    (risk_tolerance.value,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM clients ORDER BY client_id").fetchall()

            return [
                ClientProfile(
                    client_id=r["client_id"],
                    full_name=r["full_name"],
                    risk_tolerance=RiskTolerance(r["risk_tolerance"]),
                    investment_objective=r["investment_objective"],
                    initial_capital=float(r["initial_capital"]),
                    permitted_assets=json.loads(r["permitted_assets_json"]),
                    restricted_assets=json.loads(r["restricted_assets_json"]),
                    max_asset_exposure=float(r["max_asset_exposure"]),
                    max_risky_exposure=float(r["max_risky_exposure"]),
                    min_cash_reserve=float(r["min_cash_reserve"]),
                    max_annualized_volatility=float(r["max_annualized_volatility"]),
                    max_drawdown_limit=float(r["max_drawdown_limit"]),
                    created_at=datetime.fromisoformat(r["created_at"]),
                )
                for r in rows
            ]
        finally:
            conn.close()

    def _load_snapshots_for_run(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> list[PortfolioSnapshot]:
        if not self._has_table(conn, "portfolio_snapshots"):
            return []
        clauses = ["run_id = ?"]
        params: list[str] = [run_id]
        if start_date is not None:
            clauses.append("snapshot_date >= ?")
            params.append(start_date.isoformat())
        if end_date is not None:
            clauses.append("snapshot_date <= ?")
            params.append(end_date.isoformat())

        prev_factory = conn.row_factory
        conn.row_factory = None
        try:
            rows = conn.execute(
                f"""
                SELECT
                    run_id, client_id, snapshot_date, cash_balance, holdings_value,
                    total_nav, daily_return, cumulative_return, drawdown,
                    rolling_volatility, regime_id, regime_label, weights_json
                FROM portfolio_snapshots
                WHERE {' AND '.join(clauses)}
                ORDER BY snapshot_date, client_id
                """,
                params,
            ).fetchall()
        finally:
            conn.row_factory = prev_factory

        date_cache: dict[str, date] = {}
        from_iso = date.fromisoformat
        loads = json.loads
        construct = PortfolioSnapshot.model_construct
        result: list[PortfolioSnapshot] = []
        append = result.append
        for (
            rid,
            cid,
            d_str,
            cash_bal,
            hold_val,
            tot_nav,
            d_ret,
            c_ret,
            dd,
            r_vol,
            reg_id,
            reg_lbl,
            w_json,
        ) in rows:
            s_date = date_cache.get(d_str)
            if s_date is None:
                s_date = from_iso(d_str)
                date_cache[d_str] = s_date
            append(
                construct(
                    run_id=rid,
                    client_id=cid,
                    snapshot_date=s_date,
                    cash_balance=float(cash_bal),
                    holdings_value=float(hold_val),
                    total_nav=float(tot_nav),
                    daily_return=float(d_ret),
                    cumulative_return=float(c_ret),
                    drawdown=float(dd),
                    rolling_volatility=float(r_vol),
                    regime_id=int(reg_id),
                    regime_label=reg_lbl,
                    weights=loads(w_json),
                )
            )
        return result

    def _load_transactions_for_run(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> list[TradeOrder]:
        if not self._has_table(conn, "transactions"):
            return []
        clauses = ["run_id = ?"]
        params: list[str] = [run_id]
        if start_date is not None:
            clauses.append("trade_date >= ?")
            params.append(start_date.isoformat())
        if end_date is not None:
            clauses.append("trade_date <= ?")
            params.append(end_date.isoformat())

        prev_factory = conn.row_factory
        conn.row_factory = None
        try:
            rows = conn.execute(
                f"""
                SELECT
                    trade_id, run_id, client_id, trade_date, symbol, side,
                    quantity, unit_price, notional, fee_usd, slippage_usd,
                    status, compliance_token, reason
                FROM transactions
                WHERE {' AND '.join(clauses)}
                ORDER BY trade_date, created_at
                """,
                params,
            ).fetchall()
        finally:
            conn.row_factory = prev_factory

        date_cache: dict[str, date] = {}
        from_iso = date.fromisoformat
        construct = TradeOrder.model_construct
        result: list[TradeOrder] = []
        append = result.append
        for (
            tid,
            rid,
            cid,
            td_str,
            sym,
            side_val,
            qty,
            u_price,
            notional,
            fee,
            slip,
            st_val,
            tok,
            reason,
        ) in rows:
            t_date = date_cache.get(td_str)
            if t_date is None:
                t_date = from_iso(td_str)
                date_cache[td_str] = t_date
            append(
                construct(
                    trade_id=tid,
                    run_id=rid,
                    client_id=cid,
                    trade_date=t_date,
                    symbol=sym,
                    side=TradeSide(side_val),
                    quantity=float(qty),
                    unit_price=float(u_price),
                    notional=float(notional),
                    fee_usd=float(fee),
                    slippage_usd=float(slip),
                    status=TradeStatus(st_val),
                    compliance_token=tok,
                    reason=reason or "",
                )
            )
        return result

    def _load_compliance_logs_for_run(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        *,
        lightweight: bool = False,
    ) -> list[ComplianceDecision]:
        if not self._has_table(conn, "compliance_logs"):
            return []
        clauses = ["run_id = ?"]
        params: list[str] = [run_id]
        if start_date is not None:
            clauses.append("as_of_date >= ?")
            params.append(start_date.isoformat())
        if end_date is not None:
            clauses.append("as_of_date <= ?")
            params.append(end_date.isoformat())

        prev_factory = conn.row_factory
        conn.row_factory = None
        try:
            if lightweight:
                rows = conn.execute(
                    f"""
                    SELECT log_id, run_id, client_id, as_of_date, status
                    FROM compliance_logs
                    WHERE {' AND '.join(clauses)}
                    ORDER BY as_of_date, created_at
                    """,
                    params,
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT
                        log_id, run_id, client_id, as_of_date, status,
                        approval_token, proposal_fingerprint, trade_fingerprints_json,
                        checks_passed_json, checks_failed_json, reason_codes_json,
                        details, proposed_trade_ids_json
                    FROM compliance_logs
                    WHERE {' AND '.join(clauses)}
                    ORDER BY as_of_date, created_at
                    """,
                    params,
                ).fetchall()
        finally:
            conn.row_factory = prev_factory

        date_cache: dict[str, date] = {}
        from_iso = date.fromisoformat
        construct = ComplianceDecision.model_construct
        approved_val = ComplianceStatus.APPROVED.value
        if lightweight:
            result: list[ComplianceDecision] = []
            for lid, rid, cid, d_str, st_val in rows:
                a_date = date_cache.get(d_str)
                if a_date is None:
                    a_date = from_iso(d_str)
                    date_cache[d_str] = a_date
                result.append(
                    construct(
                        log_id=lid,
                        run_id=rid,
                        client_id=cid,
                        as_of_date=a_date,
                        status=ComplianceStatus(st_val),
                        approved=(st_val == approved_val),
                        approval_token=None,
                        proposal_fingerprint="",
                        trade_fingerprints={},
                        checks_passed=[],
                        checks_failed=[],
                        reason_codes=[],
                        details="",
                        proposed_trade_ids=[],
                    )
                )
            return result

        loads = json.loads
        result = []
        for (
            lid,
            rid,
            cid,
            d_str,
            st_val,
            tok,
            pfp,
            tfp_j,
            cp_j,
            cf_j,
            rc_j,
            details,
            pt_j,
        ) in rows:
            a_date = date_cache.get(d_str)
            if a_date is None:
                a_date = from_iso(d_str)
                date_cache[d_str] = a_date
            result.append(
                construct(
                    log_id=lid,
                    run_id=rid,
                    client_id=cid,
                    as_of_date=a_date,
                    status=ComplianceStatus(st_val),
                    approved=(st_val == approved_val),
                    approval_token=tok,
                    proposal_fingerprint=pfp,
                    trade_fingerprints=loads(tfp_j or "{}"),
                    checks_passed=loads(cp_j),
                    checks_failed=loads(cf_j),
                    reason_codes=loads(rc_j),
                    details=details,
                    proposed_trade_ids=loads(pt_j),
                )
            )
        return result

    def _load_workflow_audits_for_run(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        *,
        lightweight: bool = False,
    ) -> list[WorkflowAuditRecord]:
        if not self._has_table(conn, "workflow_audit_logs"):
            return []
        clauses = ["run_id = ?"]
        params: list[str] = [run_id]
        if start_date is not None:
            clauses.append("as_of_date >= ?")
            params.append(start_date.isoformat())
        if end_date is not None:
            clauses.append("as_of_date <= ?")
            params.append(end_date.isoformat())

        prev_factory = conn.row_factory
        conn.row_factory = None
        try:
            if lightweight:
                rows = conn.execute(
                    f"""
                    SELECT
                        audit_id, run_id, rebalance_id, client_id, as_of_date,
                        execution_status, risk_approved, compliance_approved,
                        rejection_reasons_json, proposed_trade_ids_json
                    FROM workflow_audit_logs
                    WHERE {' AND '.join(clauses)}
                    ORDER BY as_of_date, created_at
                    """,
                    params,
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT
                        audit_id, run_id, rebalance_id, client_id, as_of_date,
                        execution_status, risk_approved, compliance_approved,
                        compliance_token, rejection_reasons_json, proposed_trade_ids_json,
                        executed_trade_ids_json, agent_decisions_json, created_at
                    FROM workflow_audit_logs
                    WHERE {' AND '.join(clauses)}
                    ORDER BY as_of_date, created_at
                    """,
                    params,
                ).fetchall()
        finally:
            conn.row_factory = prev_factory

        date_cache: dict[str, date] = {}
        from_iso = date.fromisoformat
        loads = json.loads
        construct = WorkflowAuditRecord.model_construct
        if lightweight:
            result: list[WorkflowAuditRecord] = []
            for aid, rid, reb_id, cid, d_str, ex_st, r_app, c_app, rr_j, pt_j in rows:
                a_date = date_cache.get(d_str)
                if a_date is None:
                    a_date = from_iso(d_str)
                    date_cache[d_str] = a_date
                result.append(
                    construct(
                        audit_id=aid,
                        run_id=rid,
                        rebalance_id=reb_id,
                        client_id=cid,
                        as_of_date=a_date,
                        execution_status=ex_st,
                        risk_approved=None if r_app is None else bool(r_app),
                        compliance_approved=None if c_app is None else bool(c_app),
                        compliance_token=None,
                        rejection_reasons=loads(rr_j),
                        proposed_trade_ids=loads(pt_j),
                        executed_trade_ids=[],
                        agent_decisions={},
                        created_at=datetime.min,
                    )
                )
            return result

        dt_from_iso = datetime.fromisoformat
        result = []
        for (
            aid,
            rid,
            reb_id,
            cid,
            d_str,
            ex_st,
            r_app,
            c_app,
            tok,
            rr_j,
            pt_j,
            et_j,
            ad_j,
            cr_at,
        ) in rows:
            a_date = date_cache.get(d_str)
            if a_date is None:
                a_date = from_iso(d_str)
                date_cache[d_str] = a_date
            result.append(
                construct(
                    audit_id=aid,
                    run_id=rid,
                    rebalance_id=reb_id,
                    client_id=cid,
                    as_of_date=a_date,
                    execution_status=ex_st,
                    risk_approved=None if r_app is None else bool(r_app),
                    compliance_approved=None if c_app is None else bool(c_app),
                    compliance_token=tok,
                    rejection_reasons=loads(rr_j),
                    proposed_trade_ids=loads(pt_j),
                    executed_trade_ids=loads(et_j),
                    agent_decisions=loads(ad_j),
                    created_at=dt_from_iso(cr_at),
                )
            )
        return result

    def _compute_run_core(
        self,
        run_id: str,
        *,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        lightweight: bool = False,
    ) -> Optional[dict]:
        """Single shared loader & analytics pipeline for full bundles and lightweight summaries."""
        runs = {r.run_id: r for r in self.list_simulation_runs()}
        sim_run = runs.get(run_id)
        if sim_run is None:
            return None

        clients = self.load_clients()
        clients_by_id = {c.client_id: c for c in clients}

        conn = self._connect_readonly()
        if conn is None:
            return None
        try:
            snapshots = self._load_snapshots_for_run(
                conn, run_id, start_date=start_date, end_date=end_date
            )
            transactions = self._load_transactions_for_run(
                conn, run_id, start_date=start_date, end_date=end_date
            )
            comp_logs = self._load_compliance_logs_for_run(
                conn, run_id, start_date=start_date, end_date=end_date, lightweight=lightweight
            )
            audits = self._load_workflow_audits_for_run(
                conn, run_id, start_date=start_date, end_date=end_date, lightweight=lightweight
            )
        finally:
            conn.close()

        snaps_by_client: dict[str, list[PortfolioSnapshot]] = {cid: [] for cid in clients_by_id}
        latest_by_client: dict[str, PortfolioSnapshot] = {}
        for s in snapshots:
            snaps_by_client.setdefault(s.client_id, []).append(s)
            latest_by_client[s.client_id] = s

        active_client_ids = sorted(
            {s.client_id for s in snapshots} & set(clients_by_id.keys())
        ) or sorted(clients_by_id.keys())
        active_clients = {cid: clients_by_id[cid] for cid in active_client_ids}

        txs_by_client: dict[str, list[TradeOrder]] = {cid: [] for cid in active_clients}
        for t in transactions:
            if t.client_id in txs_by_client:
                txs_by_client[t.client_id].append(t)

        comp_by_client: dict[str, list[ComplianceDecision]] = {cid: [] for cid in active_clients}
        for c_log in comp_logs:
            if c_log.client_id in comp_by_client:
                comp_by_client[c_log.client_id].append(c_log)

        audits_by_client: dict[str, list[WorkflowAuditRecord]] = {cid: [] for cid in active_clients}
        for aud in audits:
            if aud.client_id in audits_by_client:
                audits_by_client[aud.client_id].append(aud)

        drift_summary, per_client_drift = compute_exposure_drift_summary(
            active_clients, snapshots
        )
        invariant_violations = check_snapshot_invariants(active_clients, snapshots)
        strategy = _strategy_from_detector_field(sim_run.detector_method)

        per_client_metrics: dict[str, ClientPerformanceMetrics] = {}
        for cid, client in active_clients.items():
            per_client_metrics[cid] = compute_client_metrics(
                client=client,
                strategy=strategy,
                run_id=run_id,
                snapshots=snaps_by_client.get(cid, []),
                transactions=txs_by_client[cid],
                compliance_logs=comp_by_client[cid],
                workflow_audits=audits_by_client[cid],
                precomputed_drift=per_client_drift[cid],
            )

        ordered_dates = sorted({s.snapshot_date for s in snapshots})
        eff_start = ordered_dates[0] if ordered_dates else sim_run.start_date
        eff_end = ordered_dates[-1] if ordered_dates else sim_run.end_date
        agg_metrics = compute_aggregate_metrics(
            run_id=run_id,
            strategy=strategy,
            start_date=eff_start,
            end_date=eff_end,
            num_trading_days=len(ordered_dates),
            client_metrics=list(per_client_metrics.values()),
            invariant_violations=len(invariant_violations),
            exposure_drift=drift_summary,
        )

        return {
            "run": sim_run,
            "strategy": strategy,
            "active_clients": active_clients,
            "snapshots": snapshots,
            "transactions": transactions,
            "comp_logs": comp_logs,
            "audits": audits,
            "agg_metrics": agg_metrics,
            "per_client_metrics": per_client_metrics,
            "drift_summary": drift_summary,
            "invariant_violations": invariant_violations,
            "latest_by_client": latest_by_client,
        }

    def load_run_bundle(
        self,
        run_id: str,
        *,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> Optional[RunAnalyticsBundle]:
        """Load and compute run-scoped metrics, daily AUM curve, and drift analytics."""
        core = self._compute_run_core(run_id, start_date=start_date, end_date=end_date)
        if core is None:
            return None

        daily_series = _build_daily_series_df(core["snapshots"], core["active_clients"])
        return RunAnalyticsBundle(
            run=core["run"],
            strategy=core["strategy"],
            clients_by_id=core["active_clients"],
            snapshots=core["snapshots"],
            transactions=core["transactions"],
            compliance_logs=core["comp_logs"],
            workflow_audits=core["audits"],
            aggregate_metrics=core["agg_metrics"],
            client_metrics=core["per_client_metrics"],
            exposure_drift=core["drift_summary"],
            invariant_violations=core["invariant_violations"],
            daily_series=daily_series,
            latest_snapshots_by_client=core["latest_by_client"],
        )

    def load_strategy_insight_summary(
        self,
        run_id: str,
        *,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> Optional[StrategyInsightSummary]:
        """Load aggregate comparison metrics without retaining full history objects in memory."""
        core = self._compute_run_core(
            run_id, start_date=start_date, end_date=end_date, lightweight=True
        )
        if core is None:
            return None
        return StrategyInsightSummary(
            run_id=run_id,
            strategy=core["strategy"],
            aggregate_metrics=core["agg_metrics"],
            total_drift_snapshots=core["drift_summary"].total_drift_snapshots,
        )

    def load_directory_summary(
        self,
        run_id: str,
        *,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> Optional[ClientDirectorySummary]:
        """Load lightweight 50-client directory summary without retaining full snapshot history."""
        core = self._compute_run_core(
            run_id, start_date=start_date, end_date=end_date, lightweight=True
        )
        if core is None:
            return None

        rows: list[ClientDirectoryRowData] = []
        active_clients = core["active_clients"]
        per_client_metrics = core["per_client_metrics"]
        latest_by_client = core["latest_by_client"]
        for cid, client in sorted(active_clients.items()):
            metrics = per_client_metrics.get(cid)
            snap = latest_by_client.get(cid)
            if metrics is None:
                continue
            cur_nav = snap.total_nav if snap is not None else metrics.ending_nav
            cur_cash = snap.cash_balance if snap is not None else 0.0
            cash_w = snap.weights.get("CASH", 0.0) if snap is not None else 0.0
            drift_cnt = metrics.exposure_drift.total_drift_snapshots if metrics.exposure_drift else 0
            rows.append(
                ClientDirectoryRowData(
                    client_id=cid,
                    full_name=client.full_name,
                    risk_tolerance=client.risk_tolerance.value,
                    investment_objective=client.investment_objective,
                    portfolio_value=float(cur_nav),
                    total_return=float(metrics.total_return),
                    annualized_return=float(metrics.annualized_return),
                    max_drawdown=float(metrics.max_drawdown),
                    cash_balance=float(cur_cash),
                    cash_weight=float(cash_w),
                    compliance_breaches_count=metrics.compliance_breaches_count,
                    risk_rejections_count=metrics.risk_rejections_count,
                    drawdown_breaches_count=metrics.drawdown_breaches_count,
                    drift_snapshots=drift_cnt,
                )
            )
        return ClientDirectorySummary(
            run=core["run"],
            strategy=core["strategy"],
            aggregate_metrics=core["agg_metrics"],
            rows=rows,
        )

    def get_client_holdings_for_run(
        self, bundle: RunAnalyticsBundle, client_id: str
    ) -> list[ClientHoldingPosition]:
        """Reconstruct exact run-isolated holdings & quantities from run transactions + latest snapshot."""
        snap = bundle.latest_snapshots_by_client.get(client_id)
        if snap is None:
            return []

        qty_by_symbol: dict[str, float] = {}
        for tx in bundle.transactions:
            if (
                tx.client_id != client_id
                or tx.status != TradeStatus.EXECUTED
                or tx.trade_date > snap.snapshot_date
            ):
                continue
            delta = tx.quantity if tx.side == TradeSide.BUY else -tx.quantity
            qty_by_symbol[tx.symbol] = qty_by_symbol.get(tx.symbol, 0.0) + delta

        positions: list[ClientHoldingPosition] = []
        for sym, weight in sorted(snap.weights.items()):
            if sym == "CASH" or weight <= 1e-8:
                continue
            qty = max(0.0, round(qty_by_symbol.get(sym, 0.0), 4))
            mkt_val = float(weight * snap.total_nav)
            imp_price = (mkt_val / qty) if qty > 1e-8 else 0.0
            asset = ASSET_CATALOG.get(sym)
            positions.append(
                ClientHoldingPosition(
                    symbol=sym,
                    asset_name=asset.name if asset else sym,
                    asset_class=asset.asset_class.value if asset else "Unknown",
                    quantity=qty,
                    market_value_usd=mkt_val,
                    weight=float(weight),
                    implied_price=imp_price,
                )
            )
        return sorted(positions, key=lambda p: p.market_value_usd, reverse=True)

    @staticmethod
    def build_comparison(
        aegis_bundle: RunAnalyticsBundle,
        baseline_bundle: RunAnalyticsBundle,
    ) -> BenchmarkComparisonSummary:
        """Compare two loaded run bundles via `compare_strategy_metrics`."""
        return compare_strategy_metrics(
            aegis_bundle.aggregate_metrics,
            baseline_bundle.aggregate_metrics,
        )

    @staticmethod
    def build_client_risk_snapshot_table(
        bundle: RunAnalyticsBundle,
        risk_filter: Optional[RiskTolerance] = None,
    ) -> pd.DataFrame:
        """Build client-level latest risk, limit, and exposure summary DataFrame."""
        rows: list[dict] = []
        for cid, client in sorted(bundle.clients_by_id.items()):
            if risk_filter is not None and client.risk_tolerance != risk_filter:
                continue
            snap = bundle.latest_snapshots_by_client.get(cid)
            metrics = bundle.client_metrics.get(cid)
            if snap is None or metrics is None:
                continue
            exp = compute_exposure_and_concentration(snap.weights)
            drift = metrics.exposure_drift
            rows.append(
                {
                    "Client ID": cid,
                    "Name": client.full_name,
                    "Risk Tier": client.risk_tolerance.value,
                    "Current NAV ($)": round(snap.total_nav, 2),
                    "Total Return": metrics.total_return,
                    "Ann. Volatility": metrics.annualized_volatility,
                    "Rolling 20d Vol": snap.rolling_volatility,
                    "Max Vol Limit": client.max_annualized_volatility,
                    "Max Drawdown": metrics.max_drawdown,
                    "Drawdown Limit": client.max_drawdown_limit,
                    "Max Single Weight": exp["max_single_weight"],
                    "Max Single Limit": client.max_asset_exposure,
                    "Risky Weight": exp["risky_exposure"],
                    "Max Risky Limit": client.max_risky_exposure,
                    "Cash Weight": exp["cash_weight"],
                    "Min Cash Limit": client.min_cash_reserve,
                    "Concentration HHI": exp["concentration_hhi"],
                    "Drift Snapshots": drift.total_drift_snapshots if drift else 0,
                    "Compliance Breaches": metrics.compliance_breaches_count,
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def compute_asset_risk_contributions(
        bundle: RunAnalyticsBundle,
        client_id: str,
        market_df: Optional[pd.DataFrame],
    ) -> tuple[float, pd.DataFrame]:
        """Compute causal 60d asset risk contributions for a client's current snapshot weights."""
        snap = bundle.latest_snapshots_by_client.get(client_id)
        if snap is None or market_df is None or market_df.empty:
            return 0.0, pd.DataFrame(columns=["Symbol", "Weight", "Risk Contribution"])

        non_cash = sorted(
            s for s, w in snap.weights.items() if s != "CASH" and w > 0.0 and s in ASSET_CATALOG
        )
        if not non_cash:
            return 0.0, pd.DataFrame(columns=["Symbol", "Weight", "Risk Contribution"])

        cov = build_causal_covariance(
            market_df, non_cash, as_of_date=snap.snapshot_date, window=60
        )
        est_vol, rc_map = compute_portfolio_volatility_and_risk_contributions(
            snap.weights, cov.matrix
        )
        df = pd.DataFrame(
            [
                {
                    "Symbol": sym,
                    "Weight": float(snap.weights.get(sym, 0.0)),
                    "Risk Contribution": float(rc_map.get(sym, 0.0)),
                }
                for sym in non_cash
            ]
        ).sort_values("Risk Contribution", ascending=False)
        return est_vol, df


def _build_daily_series_df(
    snapshots: list[PortfolioSnapshot],
    clients_by_id: dict[str, ClientProfile],
) -> pd.DataFrame:
    if not snapshots:
        return pd.DataFrame(
            columns=[
                "date",
                "total_nav",
                "cash_balance",
                "holdings_value",
                "aum_cum_return",
                "mean_daily_return",
                "avg_drawdown",
                "worst_drawdown",
                "mean_rolling_vol",
                "regime_id",
                "regime_label",
            ]
        )

    total_init = sum(c.initial_capital for c in clients_by_id.values())
    raw = pd.DataFrame(
        [
            {
                "date": s.snapshot_date,
                "total_nav": s.total_nav,
                "cash_balance": s.cash_balance,
                "holdings_value": s.holdings_value,
                "daily_return": s.daily_return,
                "drawdown": s.drawdown,
                "rolling_volatility": s.rolling_volatility,
                "regime_id": s.regime_id,
                "regime_label": s.regime_label,
            }
            for s in snapshots
        ]
    )
    grouped = (
        raw.groupby("date", as_index=False)
        .agg(
            total_nav=("total_nav", "sum"),
            cash_balance=("cash_balance", "sum"),
            holdings_value=("holdings_value", "sum"),
            mean_daily_return=("daily_return", "mean"),
            avg_drawdown=("drawdown", "mean"),
            worst_drawdown=("drawdown", "min"),
            mean_rolling_vol=("rolling_volatility", "mean"),
            regime_id=("regime_id", "first"),
            regime_label=("regime_label", "first"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    base_nav = float(total_init) if total_init > 0.0 else float(grouped["total_nav"].iloc[0])
    grouped["aum_cum_return"] = (grouped["total_nav"] - base_nav) / base_nav if base_nav > 0 else 0.0
    return grouped


def _db_version_token(db_path: Path) -> tuple[str, int, int]:
    if not db_path.exists():
        return (str(db_path), 0, 0)
    stat = db_path.stat()
    return (str(db_path.resolve()), int(stat.st_mtime_ns), int(stat.st_size))


@st.cache_resource(show_spinner=False, max_entries=4)
def cached_list_runs(db_token: tuple[str, int, int]) -> list[SimulationRun]:
    return DashboardDataService(db_token[0]).list_simulation_runs()


@st.cache_resource(show_spinner=False, max_entries=4)
def cached_run_capital_summaries(db_token: tuple[str, int, int]) -> dict[str, tuple[float, float]]:
    return DashboardDataService(db_token[0]).get_run_capital_summaries()


@st.cache_resource(show_spinner=False, max_entries=2)
def cached_load_run_bundle(
    db_token: tuple[str, int, int],
    run_id: str,
    start_iso: Optional[str] = None,
    end_iso: Optional[str] = None,
) -> Optional[RunAnalyticsBundle]:
    s_date = date.fromisoformat(start_iso) if start_iso else None
    e_date = date.fromisoformat(end_iso) if end_iso else None
    return DashboardDataService(db_token[0]).load_run_bundle(
        run_id, start_date=s_date, end_date=e_date
    )


@st.cache_resource(show_spinner=False, max_entries=4)
def cached_load_strategy_insight_summary(
    db_token: tuple[str, int, int],
    run_id: str,
    start_iso: Optional[str] = None,
    end_iso: Optional[str] = None,
) -> Optional[StrategyInsightSummary]:
    s_date = date.fromisoformat(start_iso) if start_iso else None
    e_date = date.fromisoformat(end_iso) if end_iso else None
    return DashboardDataService(db_token[0]).load_strategy_insight_summary(
        run_id, start_date=s_date, end_date=e_date
    )


@st.cache_resource(show_spinner=False, max_entries=4)
def cached_load_directory_summary(
    db_token: tuple[str, int, int],
    run_id: str,
    start_iso: Optional[str] = None,
    end_iso: Optional[str] = None,
) -> Optional[ClientDirectorySummary]:
    s_date = date.fromisoformat(start_iso) if start_iso else None
    e_date = date.fromisoformat(end_iso) if end_iso else None
    return DashboardDataService(db_token[0]).load_directory_summary(
        run_id, start_date=s_date, end_date=e_date
    )


@st.cache_resource(show_spinner=False, max_entries=1)
def cached_market_data(csv_path_str: str = str(DEFAULT_MARKET_CSV)) -> Optional[pd.DataFrame]:
    path = Path(csv_path_str)
    if not path.exists():
        return None
    return load_synthetic_market_data(path)


def make_db_token(db_path: str | Path = DEFAULT_DB_PATH) -> tuple[str, int, int]:
    return _db_version_token(Path(db_path))
