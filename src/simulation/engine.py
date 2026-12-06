"""Deterministic, strictly causal multi-client simulation engine for AEGIS."""

from __future__ import annotations

import logging
import math
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

from src.agents.compliance import ComplianceAgent
from src.agents.execution import ExecutionAgent
from src.agents.graph import PortfolioOrchestrator
from src.agents.market_intelligence import MarketIntelligenceAgent
from src.agents.portfolio_allocation import PortfolioAllocationAgent
from src.agents.risk_management import RiskManagementAgent
from src.core.config import (
    INVESTABLE_SYMBOLS,
    REBALANCE_INTERVAL_DAYS,
    TRADING_DAYS_PER_YEAR,
    WARMUP_DAYS,
)
from src.data.client_seeder import generate_50_clients
from src.data.database import DatabaseManager
from src.data.market_loader import get_causal_market_slice, validate_market_dataframe
from src.models.assets import TradeStatus
from src.models.domain import (
    ClientProfile,
    MarketInsight,
    PortfolioSnapshot,
    PortfolioState,
    SimulationRun,
)
from src.simulation.metrics import (
    EXPOSURE_DRIFT_TOLERANCE,
    RISK_FREE_RATE_ANNUAL,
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
from src.utils.finance_math import build_causal_covariance, compute_portfolio_drawdown

log = logging.getLogger(__name__)


class StrategyMode(str, Enum):
    """Supported portfolio management strategies evaluated on identical inputs."""

    AEGIS = "AEGIS"
    STATIC_SAA = "STATIC_SAA"


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration controlling deterministic multi-client portfolio simulations."""

    strategy: StrategyMode = StrategyMode.AEGIS
    detector_method: str = "volatility_regime"
    warmup_days: int = WARMUP_DAYS
    rebalance_interval_days: int = REBALANCE_INTERVAL_DAYS
    cov_window: int = 60
    client_seed: int = 42
    annual_risk_free_rate: float = RISK_FREE_RATE_ANNUAL
    max_simulation_days: Optional[int] = None


@dataclass(frozen=True)
class SimulationResult:
    """Complete simulation output, metrics, timings, drift stats, and governance audits."""

    run: SimulationRun
    strategy: StrategyMode
    aggregate_metrics: AggregatePerformanceMetrics
    client_metrics: dict[str, ClientPerformanceMetrics]
    exposure_drift: ExposureDriftSummary
    runtime_seconds: float
    stage_timings_seconds: dict[str, float]
    rebalance_dates: list[date]
    drawdown_breach_events: list[dict[str, object]]
    invariant_violations: list[str]


class SimulationEngine:
    """Executes deterministic chronological 50-client simulations via LangGraph."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        market_agent: Optional[MarketIntelligenceAgent] = None,
        allocation_agent: Optional[PortfolioAllocationAgent] = None,
        risk_agent: Optional[RiskManagementAgent] = None,
        compliance_agent: Optional[ComplianceAgent] = None,
        execution_agent: Optional[ExecutionAgent] = None,
    ) -> None:
        self.db = db
        self._injected_market_agent = market_agent
        self._injected_allocation_agent = allocation_agent
        self._injected_risk_agent = risk_agent
        self._injected_compliance_agent = compliance_agent
        self._injected_execution_agent = execution_agent

    @staticmethod
    def build_unique_run_id(strategy: StrategyMode, prefix: str = "SIM") -> str:
        """Generate a unique simulation run identifier."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        return f"{prefix}-{strategy.value}-{stamp}-{uuid.uuid4().hex[:6].upper()}"

    def run(
        self,
        *,
        market_df: pd.DataFrame,
        clients: Optional[list[ClientProfile]] = None,
        run_id: Optional[str] = None,
        config: Optional[SimulationConfig] = None,
    ) -> SimulationResult:
        """Execute a complete strictly causal multi-client simulation and persist all audits."""
        cfg = config or SimulationConfig()
        t_start = time.perf_counter()
        timings: dict[str, float] = {
            "validation_and_setup": 0.0,
            "market_intelligence": 0.0,
            "rebalance_workflow": 0.0,
            "snapshot_persistence": 0.0,
            "metrics_and_audit": 0.0,
        }

        if cfg.warmup_days < 20:
            raise ValueError(f"warmup_days must be >= 20, got {cfg.warmup_days}.")
        if cfg.rebalance_interval_days < 1:
            raise ValueError(
                f"rebalance_interval_days must be >= 1, got {cfg.rebalance_interval_days}."
            )

        self.db.init_schema()
        resolved_run_id = run_id or self.build_unique_run_id(cfg.strategy)
        if self.db.run_id_exists(resolved_run_id):
            raise ValueError(
                f"Simulation run_id '{resolved_run_id}' already exists in database; "
                "use a unique run_id so historical snapshots and transactions are never mixed."
            )

        t0 = time.perf_counter()
        validated_df = validate_market_dataframe(market_df)
        all_dates = sorted(validated_df["date"].unique().tolist())
        if len(all_dates) <= cfg.warmup_days:
            raise ValueError(
                f"Dataset needs > {cfg.warmup_days} warmup days, has {len(all_dates)}."
            )

        sim_dates = all_dates[cfg.warmup_days :]
        if cfg.max_simulation_days is not None:
            if cfg.max_simulation_days < 1:
                raise ValueError("max_simulation_days must be >= 1 when specified.")
            sim_dates = sim_dates[: cfg.max_simulation_days]

        # Prepare strictly ordered dataframe without ground-truth synthetic regime labels
        causal_base = (
            validated_df.drop(
                columns=["true_synthetic_regime", "true_synthetic_regime_label"],
                errors="ignore",
            )
            .sort_values(["date", "symbol"])
            .reset_index(drop=True)
        )
        n_symbols = len(INVESTABLE_SYMBOLS)

        cohort = list(clients) if clients is not None else generate_50_clients(seed=cfg.client_seed)
        if not cohort:
            raise ValueError("Simulation requires at least one client profile.")

        # Reset ONLY live mutable ledgers (cash_accounts & holdings) for isolation across runs;
        # prior run_id snapshots, transactions, compliance_logs, and audits remain untouched.
        self.db.upsert_clients(cohort)
        self.db.reset_accounts_for_clients(cohort)

        mkt_agent = self._injected_market_agent or MarketIntelligenceAgent(
            detector_method=cfg.detector_method
        )
        alloc_agent = self._injected_allocation_agent or PortfolioAllocationAgent(
            enable_regime_tilts=(cfg.strategy == StrategyMode.AEGIS)
        )
        rsk_agent = self._injected_risk_agent or RiskManagementAgent(cov_window=cfg.cov_window)
        cmp_agent = self._injected_compliance_agent or ComplianceAgent()
        exec_agent = self._injected_execution_agent or ExecutionAgent()

        orchestrator = PortfolioOrchestrator(
            self.db,
            detector_method=cfg.detector_method,
            market_agent=mkt_agent,
            allocation_agent=alloc_agent,
            risk_agent=rsk_agent,
            compliance_agent=cmp_agent,
            execution_agent=exec_agent,
        )

        started_at = datetime.now(timezone.utc)
        sim_run = SimulationRun(
            run_id=resolved_run_id,
            started_at=started_at,
            completed_at=None,
            start_date=sim_dates[0],
            end_date=sim_dates[-1],
            num_clients=len(cohort),
            detector_method=f"{cfg.strategy.value}:{cfg.detector_method}",
            status="RUNNING",
            notes=f"Seed={cfg.client_seed}; rebalance_interval={cfg.rebalance_interval_days}",
        )
        self.db.create_simulation_run(sim_run)
        timings["validation_and_setup"] = time.perf_counter() - t0

        # In-memory mirrors of SQLite live cash/holdings synced on initialization & execution
        cash_cache: dict[str, float] = {c.client_id: float(c.initial_capital) for c in cohort}
        holdings_cache: dict[str, dict[str, float]] = {c.client_id: {} for c in cohort}
        prev_nav: dict[str, float] = {c.client_id: float(c.initial_capital) for c in cohort}
        peak_nav: dict[str, float] = {c.client_id: float(c.initial_capital) for c in cohort}
        ret_window: dict[str, deque[float]] = {c.client_id: deque(maxlen=20) for c in cohort}
        rebalance_dates: list[date] = []
        drawdown_events: list[dict[str, object]] = []

        try:
            with self.db.persistent_session():
                for idx, as_of in enumerate(sim_dates):
                    # Strictly causal slice: contains ONLY observations with date <= as_of
                    cutoff_rows = (cfg.warmup_days + idx + 1) * n_symbols
                    day_causal_df = causal_base.iloc[:cutoff_rows]
                    if day_causal_df.iloc[-1]["date"] != as_of:
                        day_causal_df = get_causal_market_slice(
                            causal_base, as_of_date=as_of, drop_true_regime_labels=True
                        )

                    day_slice = day_causal_df.iloc[-n_symbols:]
                    prices_d: dict[str, float] = {
                        str(sym).upper(): float(close)
                        for sym, close in zip(day_slice["symbol"], day_slice["close"])
                    }
                    prices_d["CASH"] = 1.0

                    t_mi = time.perf_counter()
                    insight: MarketInsight = mkt_agent.analyze(day_causal_df, as_of_date=as_of)
                    timings["market_intelligence"] += time.perf_counter() - t_mi

                    # Scheduled rebalance every rebalance_interval_days (starting day 0)
                    if idx % cfg.rebalance_interval_days == 0:
                        rebalance_dates.append(as_of)
                        rebalance_id = f"REB-{idx // cfg.rebalance_interval_days + 1:03d}"

                        t_reb = time.perf_counter()
                        day_cov = build_causal_covariance(
                            day_causal_df,
                            list(INVESTABLE_SYMBOLS),
                            as_of_date=as_of,
                            window=cfg.cov_window,
                        )

                        for c in cohort:
                            cid = c.client_id
                            pre_port = PortfolioState(
                                client_id=cid,
                                as_of_date=as_of,
                                cash_balance=cash_cache[cid],
                                holdings=dict(holdings_cache[cid]),
                                prices=prices_d,
                            )
                            pre_nav = pre_port.total_nav()
                            eval_peak = max(peak_nav[cid], pre_nav)

                            wf_state = orchestrator.run_client_cycle(
                                run_id=resolved_run_id,
                                rebalance_id=rebalance_id,
                                client=c,
                                as_of_date=as_of,
                                market_df=day_causal_df,
                                market_insight=insight,
                                cov_matrix=day_cov,
                                current_portfolio=pre_port,
                                current_nav=pre_nav,
                                peak_nav=eval_peak,
                            )

                            exec_res = wf_state.get("execution_result")
                            if (
                                exec_res is not None
                                and exec_res.status == "EXECUTED"
                                and exec_res.updated_portfolio is not None
                            ):
                                cash_cache[cid] = float(exec_res.updated_portfolio.cash_balance)
                                holdings_cache[cid] = dict(exec_res.updated_portfolio.holdings)

                            risk_eval = wf_state.get("risk_assessment")
                            reasons = wf_state.get("rejection_reasons", [])
                            if any("DRAWDOWN_LIMIT_BREACH" in r for r in reasons):
                                proposal = wf_state.get("allocation_proposal")
                                drawdown_events.append(
                                    {
                                        "client_id": cid,
                                        "risk_tolerance": c.risk_tolerance.value,
                                        "as_of_date": as_of.isoformat(),
                                        "rebalance_id": rebalance_id,
                                        "current_drawdown": (
                                            risk_eval.current_drawdown if risk_eval is not None else None
                                        ),
                                        "max_drawdown_limit": c.max_drawdown_limit,
                                        "proposed_trades_count": (
                                            len(proposal.proposed_trades) if proposal is not None else 0
                                        ),
                                        "audit_status": wf_state.get("audit_status"),
                                    }
                                )

                        timings["rebalance_workflow"] += time.perf_counter() - t_reb

                    # Daily valuation & snapshot persistence across all clients
                    t_snap = time.perf_counter()
                    day_snapshots: list[PortfolioSnapshot] = []
                    for c in cohort:
                        cid = c.client_id
                        port_d = PortfolioState(
                            client_id=cid,
                            as_of_date=as_of,
                            cash_balance=cash_cache[cid],
                            holdings=holdings_cache[cid],
                            prices=prices_d,
                        )
                        hold_val = port_d.holdings_value()
                        nav = cash_cache[cid] + hold_val
                        d_ret = ((nav / prev_nav[cid]) - 1.0) if prev_nav[cid] > 0.0 else 0.0
                        c_ret = ((nav / c.initial_capital) - 1.0) if c.initial_capital > 0.0 else 0.0
                        peak_nav[cid] = max(peak_nav[cid], nav)
                        dd = compute_portfolio_drawdown(nav, peak_nav[cid])
                        ret_window[cid].append(d_ret)
                        if len(ret_window[cid]) >= 2:
                            roll_vol = float(
                                np.std(ret_window[cid], ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)
                            )
                        else:
                            roll_vol = 0.0
                        prev_nav[cid] = nav

                        day_snapshots.append(
                            PortfolioSnapshot(
                                run_id=resolved_run_id,
                                client_id=cid,
                                snapshot_date=as_of,
                                cash_balance=cash_cache[cid],
                                holdings_value=hold_val,
                                total_nav=nav,
                                daily_return=d_ret,
                                cumulative_return=c_ret,
                                drawdown=dd,
                                rolling_volatility=roll_vol,
                                regime_id=int(insight.regime_id),
                                regime_label=insight.regime_label,
                                weights=port_d.weights(),
                            )
                        )

                    self.db.save_snapshots(day_snapshots)
                    timings["snapshot_persistence"] += time.perf_counter() - t_snap

                # Post-simulation reconciliation, metrics & immutable audit aggregation
                t_met = time.perf_counter()
                all_snapshots = self.db.get_snapshots(resolved_run_id)
                all_txs = self.db.get_transactions(run_id=resolved_run_id)
                all_comp_logs = self.db.get_compliance_logs(run_id=resolved_run_id)
                all_audits = self.db.get_workflow_audits(run_id=resolved_run_id)

                clients_by_id = {c.client_id: c for c in cohort}
                snaps_by_client: dict[str, list[PortfolioSnapshot]] = {c.client_id: [] for c in cohort}
                for s in all_snapshots:
                    snaps_by_client.setdefault(s.client_id, []).append(s)

                txs_by_client: dict[str, list] = {c.client_id: [] for c in cohort}
                for tx in all_txs:
                    txs_by_client.setdefault(tx.client_id, []).append(tx)

                comp_by_client: dict[str, list] = {c.client_id: [] for c in cohort}
                for comp in all_comp_logs:
                    comp_by_client.setdefault(comp.client_id, []).append(comp)

                audits_by_client: dict[str, list] = {c.client_id: [] for c in cohort}
                for aud in all_audits:
                    audits_by_client.setdefault(aud.client_id, []).append(aud)

                # Reconcile final database cash_accounts & holdings against final day's snapshots
                invariant_violations = check_snapshot_invariants(clients_by_id, all_snapshots)
                final_date = sim_dates[-1]
                final_prices = {
                    str(sym).upper(): float(close)
                    for sym, close in zip(
                        causal_base[causal_base["date"] == final_date]["symbol"],
                        causal_base[causal_base["date"] == final_date]["close"],
                    )
                }
                final_prices["CASH"] = 1.0
                for c in cohort:
                    cid = c.client_id
                    db_port = self.db.get_portfolio_state(cid, final_date, final_prices)
                    last_snap = snaps_by_client[cid][-1]
                    if not math.isclose(db_port.cash_balance, last_snap.cash_balance, abs_tol=1e-4):
                        invariant_violations.append(
                            f"Ledger cash mismatch for {cid}: db={db_port.cash_balance:.4f} "
                            f"vs snap={last_snap.cash_balance:.4f}."
                        )
                    if not math.isclose(db_port.total_nav(), last_snap.total_nav, abs_tol=1e-2):
                        invariant_violations.append(
                            f"Ledger NAV mismatch for {cid}: db={db_port.total_nav():.4f} "
                            f"vs snap={last_snap.total_nav:.4f}."
                        )

            drift_summary, per_client_drift = compute_exposure_drift_summary(
                clients_by_id,
                all_snapshots,
                drift_tolerance=EXPOSURE_DRIFT_TOLERANCE,
            )

            per_client: dict[str, ClientPerformanceMetrics] = {}
            for c in cohort:
                cid = c.client_id
                per_client[cid] = compute_client_metrics(
                    client=c,
                    strategy=cfg.strategy.value,
                    run_id=resolved_run_id,
                    snapshots=snaps_by_client[cid],
                    transactions=txs_by_client[cid],
                    compliance_logs=comp_by_client[cid],
                    workflow_audits=audits_by_client[cid],
                    annual_risk_free_rate=cfg.annual_risk_free_rate,
                    precomputed_drift=per_client_drift[cid],
                )

            agg_metrics = compute_aggregate_metrics(
                run_id=resolved_run_id,
                strategy=cfg.strategy.value,
                start_date=sim_dates[0],
                end_date=sim_dates[-1],
                num_trading_days=len(sim_dates),
                client_metrics=list(per_client.values()),
                invariant_violations=len(invariant_violations),
                annual_risk_free_rate=cfg.annual_risk_free_rate,
                exposure_drift=drift_summary,
            )

            total_runtime = time.perf_counter() - t_start
            timings["metrics_and_audit"] = time.perf_counter() - t_met

            completed_run = sim_run.model_copy(
                update={
                    "completed_at": datetime.now(timezone.utc),
                    "status": "COMPLETED",
                    "compliance_breaches": agg_metrics.total_compliance_breaches,
                    "total_trades_executed": agg_metrics.total_executed_trades,
                    "total_trades_rejected": agg_metrics.total_rejected_trades,
                    "notes": (
                        f"Strategy={cfg.strategy.value}; Seed={cfg.client_seed}; "
                        f"Runtime={total_runtime:.2f}s; DrawdownBreaches={len(drawdown_events)}; "
                        f"DriftSnapshots={drift_summary.total_drift_snapshots}"
                    ),
                }
            )
            self.db.update_simulation_run(completed_run)

            return SimulationResult(
                run=completed_run,
                strategy=cfg.strategy,
                aggregate_metrics=agg_metrics,
                client_metrics=per_client,
                exposure_drift=drift_summary,
                runtime_seconds=total_runtime,
                stage_timings_seconds=timings,
                rebalance_dates=rebalance_dates,
                drawdown_breach_events=drawdown_events,
                invariant_violations=invariant_violations,
            )

        except Exception as exc:
            log.exception("Simulation run '%s' failed", resolved_run_id)
            failed_run = sim_run.model_copy(
                update={
                    "completed_at": datetime.now(timezone.utc),
                    "status": "FAILED",
                    "notes": f"Simulation failed after {time.perf_counter() - t_start:.2f}s: {exc}",
                }
            )
            self.db.update_simulation_run(failed_run)
            raise


def run_benchmark_comparison(
    db: DatabaseManager,
    *,
    market_df: pd.DataFrame,
    clients: Optional[list[ClientProfile]] = None,
    detector_method: str = "volatility_regime",
    client_seed: int = 42,
    aegis_run_id: Optional[str] = None,
    baseline_run_id: Optional[str] = None,
    max_simulation_days: Optional[int] = None,
) -> tuple[SimulationResult, SimulationResult, BenchmarkComparisonSummary]:
    """Run AEGIS and Static SAA sequentially on identical mandates, market data, and dates."""
    engine = SimulationEngine(db)
    shared_clients = (
        list(clients) if clients is not None else generate_50_clients(seed=client_seed)
    )

    aegis_cfg = SimulationConfig(
        strategy=StrategyMode.AEGIS,
        detector_method=detector_method,
        client_seed=client_seed,
        max_simulation_days=max_simulation_days,
    )
    baseline_cfg = SimulationConfig(
        strategy=StrategyMode.STATIC_SAA,
        detector_method=detector_method,
        client_seed=client_seed,
        max_simulation_days=max_simulation_days,
    )

    aegis_res = engine.run(
        market_df=market_df,
        clients=shared_clients,
        run_id=aegis_run_id,
        config=aegis_cfg,
    )
    baseline_res = engine.run(
        market_df=market_df,
        clients=shared_clients,
        run_id=baseline_run_id,
        config=baseline_cfg,
    )
    summary = compare_strategy_metrics(
        aegis_res.aggregate_metrics,
        baseline_res.aggregate_metrics,
    )
    return aegis_res, baseline_res, summary


__all__ = [
    "SimulationConfig",
    "SimulationEngine",
    "SimulationResult",
    "StrategyMode",
    "run_benchmark_comparison",
]
