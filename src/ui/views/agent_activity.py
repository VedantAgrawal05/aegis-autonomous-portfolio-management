"""Stage 6 Part A: Autonomous Operations Centre & Multi-Agent Decision Timeline."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import streamlit as st

from src.agents.market_intelligence import MarketIntelligenceAgent
from src.models.domain import (
    ClientProfile,
    ComplianceDecision,
    MarketInsight,
    PortfolioSnapshot,
    SimulationRun,
    TradeOrder,
    WorkflowAuditRecord,
)
from src.ui.data_service import (
    DashboardDataService,
    RunAnalyticsBundle,
    cached_load_run_bundle,
    make_db_token,
)
from src.ui.design_system import (
    DESIGN_TOKENS,
    StatusTone,
    build_metric_card_html,
    status_badge_html,
)
from src.ui.styles import render_banner


@dataclass(frozen=True)
class WorkflowOverviewCounts:
    """Exact outcome breakdown for workflow audit cycles in scope."""

    total_cycles: int
    executed_cycles: int
    no_trade_cycles: int
    risk_rejections: int
    compliance_rejections: int
    execution_failures: int


@dataclass(frozen=True)
class AgentStageCardData:
    """Structured telemetry for one stage in the five-agent pipeline."""

    stage_num: str
    agent_name: str
    responsibility: str
    status_label: str
    status_tone: StatusTone
    status_icon: str
    decision: str
    relevant_output: str


@dataclass(frozen=True)
class WorkflowDecisionDetail:
    """Strictly run-isolated, linked evidence package for one rebalance cycle."""

    audit: WorkflowAuditRecord
    client: Optional[ClientProfile]
    compliance: Optional[ComplianceDecision]
    proposed_trades: list[TradeOrder]
    executed_trades: list[TradeOrder]
    snapshot: Optional[PortfolioSnapshot]
    market_insight: Optional[MarketInsight]
    market_regime: str
    risk_breaches: list[str]
    compliance_reason_codes: list[str]
    node_trace: list[str]
    error_message: Optional[str]


def _extract_regime_label(audit: WorkflowAuditRecord, snapshot: Optional[PortfolioSnapshot] = None) -> str:
    raw = audit.agent_decisions.get("market_regime") or audit.agent_decisions.get("regime")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if snapshot is not None and snapshot.regime_label.strip():
        return snapshot.regime_label.strip()
    return "Unspecified"


def _link_compliance_record(
    audit: WorkflowAuditRecord,
    comp_logs: list[ComplianceDecision],
) -> Optional[ComplianceDecision]:
    """Match an immutable WorkflowAuditRecord to its exact run-scoped ComplianceDecision."""
    same_client = [
        c
        for c in comp_logs
        if c.run_id == audit.run_id and c.client_id == audit.client_id
    ]
    if audit.compliance_token:
        for c in same_client:
            if c.approval_token == audit.compliance_token:
                return c

    same_date = [c for c in same_client if c.as_of_date == audit.as_of_date]
    if not same_date:
        return None
    proposed_sorted = sorted(audit.proposed_trade_ids)
    for c in same_date:
        if sorted(c.proposed_trade_ids) == proposed_sorted:
            return c
    if len(same_date) == 1:
        return same_date[0]
    return same_date[-1]


def compute_workflow_overview_counts(
    audits: list[WorkflowAuditRecord],
) -> WorkflowOverviewCounts:
    """Aggregate exact cycle counts without double-counting or omitting failures."""
    executed = 0
    no_trades = 0
    risk_rej = 0
    comp_rej = 0
    exec_fail = 0

    for a in audits:
        st_code = (a.execution_status or "").upper()
        if st_code == "EXECUTED":
            executed += 1
        elif st_code == "NO_TRADES":
            no_trades += 1
        elif st_code == "REJECTED_RISK" or (
            a.risk_approved is False and st_code not in {"REJECTED_COMPLIANCE", "EXECUTION_FAILED"}
        ):
            risk_rej += 1
        elif st_code == "REJECTED_COMPLIANCE" or (
            a.compliance_approved is False and st_code != "EXECUTION_FAILED"
        ):
            comp_rej += 1
        else:
            exec_fail += 1

    return WorkflowOverviewCounts(
        total_cycles=len(audits),
        executed_cycles=executed,
        no_trade_cycles=no_trades,
        risk_rejections=risk_rej,
        compliance_rejections=comp_rej,
        execution_failures=exec_fail,
    )


def filter_workflow_audits(
    audits: list[WorkflowAuditRecord],
    *,
    client_id: str = "All Clients",
    status: str = "All Statuses",
    rebalance_date: str = "All Dates",
    regime: str = "All Regimes",
) -> list[WorkflowAuditRecord]:
    """Filter workflow audit logs deterministically by client, status, date, and detected regime."""
    result: list[WorkflowAuditRecord] = []
    for a in audits:
        if client_id != "All Clients" and a.client_id != client_id:
            continue
        if status != "All Statuses" and a.execution_status != status:
            continue
        if rebalance_date != "All Dates" and a.as_of_date.isoformat() != rebalance_date:
            continue
        if regime != "All Regimes" and _extract_regime_label(a) != regime:
            continue
        result.append(a)
    return result


def _replay_causal_market_insight(
    bundle: RunAnalyticsBundle,
    audit: WorkflowAuditRecord,
    market_df: Optional[pd.DataFrame],
) -> Optional[MarketInsight]:
    """Deterministically reconstruct causal MarketInsight on `audit.as_of_date` when OHLCV data is available."""
    if market_df is None or market_df.empty:
        return None
    if not (market_df["date"] == audit.as_of_date).any():
        return None
    raw_det = (
        bundle.run.detector_method.split(":", 1)[1].strip()
        if ":" in bundle.run.detector_method
        else bundle.run.detector_method
    )
    try:
        agent = MarketIntelligenceAgent(detector_method=raw_det or "volatility_regime")
        return agent.analyze(market_df, as_of_date=audit.as_of_date)
    except Exception:
        return None


def build_workflow_decision_detail(
    audit: WorkflowAuditRecord,
    bundle: RunAnalyticsBundle,
    market_df: Optional[pd.DataFrame] = None,
) -> WorkflowDecisionDetail:
    """Assemble full strictly run-isolated decision timeline details for one workflow audit."""
    if audit.run_id != bundle.run.run_id:
        raise ValueError(
            f"Run isolation violation: audit run_id={audit.run_id} != bundle run_id={bundle.run.run_id}."
        )

    client = bundle.clients_by_id.get(audit.client_id)
    comp = _link_compliance_record(audit, bundle.compliance_logs)

    proposed_set = set(audit.proposed_trade_ids)
    executed_set = set(audit.executed_trade_ids)

    scoped_txs = [
        t
        for t in bundle.transactions
        if t.run_id == audit.run_id and t.client_id == audit.client_id
    ]
    proposed_trades = [t for t in scoped_txs if t.trade_id in proposed_set]
    executed_trades = [t for t in scoped_txs if t.trade_id in executed_set]

    snapshot = next(
        (
            s
            for s in bundle.snapshots
            if s.run_id == audit.run_id
            and s.client_id == audit.client_id
            and s.snapshot_date == audit.as_of_date
        ),
        None,
    )

    insight = _replay_causal_market_insight(bundle, audit, market_df)
    regime_label = _extract_regime_label(audit, snapshot)

    raw_breaches = audit.agent_decisions.get("risk_breaches")
    risk_breaches = [str(b) for b in raw_breaches] if isinstance(raw_breaches, list) else []

    raw_codes = audit.agent_decisions.get("compliance_reason_codes")
    comp_codes = [str(c) for c in raw_codes] if isinstance(raw_codes, list) else []

    raw_trace = audit.agent_decisions.get("node_trace")
    node_trace = [str(n) for n in raw_trace] if isinstance(raw_trace, list) else []

    err_raw = audit.agent_decisions.get("error_message")
    err_msg = str(err_raw) if err_raw else None

    return WorkflowDecisionDetail(
        audit=audit,
        client=client,
        compliance=comp,
        proposed_trades=proposed_trades,
        executed_trades=executed_trades,
        snapshot=snapshot,
        market_insight=insight,
        market_regime=regime_label,
        risk_breaches=risk_breaches,
        compliance_reason_codes=comp_codes,
        node_trace=node_trace,
        error_message=err_msg,
    )


def build_five_agent_stage_cards(
    detail: Optional[WorkflowDecisionDetail],
    counts: WorkflowOverviewCounts,
    strategy: str,
    *,
    guided_mode: bool = True,
) -> list[AgentStageCardData]:
    """Build status, decision, and telemetry output for all 5 pipeline agents."""
    if detail is None:
        return [
            AgentStageCardData(
                stage_num="Agent 1",
                agent_name="Market Intelligence",
                responsibility=(
                    "Reads market history up to the cycle date and classifies the regime."
                    if guided_mode
                    else "Strictly causal feature extraction & volatility-regime classification (<= t)."
                ),
                status_label="No Cycle Selected",
                status_tone="neutral",
                status_icon="•",
                decision="Awaiting matching cycle",
                relevant_output="Adjust filters to inspect a recorded rebalance cycle.",
            ),
            AgentStageCardData(
                stage_num="Agent 2",
                agent_name="Portfolio Allocation",
                responsibility=(
                    "Translates target strategy weights into candidate buy/sell orders."
                    if guided_mode
                    else "Computes target weights (SAA + regime tilts) and integer/fractional order deltas."
                ),
                status_label="No Cycle Selected",
                status_tone="neutral",
                status_icon="•",
                decision="Awaiting matching cycle",
                relevant_output=f"{counts.total_cycles:,} filtered cycles in view.",
            ),
            AgentStageCardData(
                stage_num="Agent 3",
                agent_name="Risk Management",
                responsibility=(
                    "Checks volatility, drawdown, and single-asset/risky exposure limits."
                    if guided_mode
                    else "Evaluates 60-day causal covariance vol, drawdown floor & concentration bounds."
                ),
                status_label="No Cycle Selected",
                status_tone="neutral",
                status_icon="•",
                decision=f"{counts.risk_rejections:,} rejections",
                relevant_output="No active workflow cycle matched current filters.",
            ),
            AgentStageCardData(
                stage_num="Agent 4",
                agent_name="Compliance",
                responsibility=(
                    "Verifies client suitability rules and issues a signed authorization token."
                    if guided_mode
                    else "Deterministic gate issuing SHA-256 proposal fingerprint & approval_token."
                ),
                status_label="No Cycle Selected",
                status_tone="neutral",
                status_icon="•",
                decision=f"{counts.compliance_rejections:,} rejections",
                relevant_output="No active workflow cycle matched current filters.",
            ),
            AgentStageCardData(
                stage_num="Agent 5",
                agent_name="Atomic Execution",
                responsibility=(
                    "Settles approved orders together and applies linear trading costs."
                    if guided_mode
                    else "All-or-nothing SQLite settlement with 5 bps fee + 5 bps slippage."
                ),
                status_label="No Cycle Selected",
                status_tone="neutral",
                status_icon="•",
                decision=f"{counts.executed_cycles:,} executed",
                relevant_output="No active workflow cycle matched current filters.",
            ),
        ]

    a = detail.audit
    comp = detail.compliance
    insight = detail.market_insight
    strategy_note = (
        "SAA fixed mandate weights (regime logged, tilt off)"
        if strategy == "STATIC_SAA"
        else "SAA + regime tilt within mandate bounds"
    )

    # Agent 1: Market Intelligence
    conf_txt = (
        f" · Confidence {insight.confidence * 100:.1f}%"
        if insight is not None
        else " · Confidence not persisted"
    )
    s1_status = ("Completed", "healthy", "✓") if detail.market_regime != "Unspecified" else ("Skipped / Failed", "critical", "✕")

    # Agent 2: Portfolio Allocation
    prop_n = len(a.proposed_trade_ids)
    if prop_n > 0:
        prop_notional = sum(t.notional for t in detail.proposed_trades)
        s2_out = f"{prop_n} proposed order(s)" + (f" · ${prop_notional:,.0f} notional" if detail.proposed_trades else "")
        s2_dec = "Rebalance Orders Proposed"
        s2_st = ("Proposed", "healthy", "✓")
    else:
        s2_out = "Target weights aligned within drift threshold (0 orders)"
        s2_dec = "Hold / Zero Trades Needed"
        s2_st = ("Hold", "neutral", "•")

    # Agent 3: Risk Management
    if a.risk_approved is True:
        s3_st = ("Approved", "healthy", "✓")
        s3_dec = "Passed All Risk Checks"
        snap_vol_txt = (
            f"20d vol {detail.snapshot.rolling_volatility * 100:.2f}% · DD {detail.snapshot.drawdown * 100:.2f}%"
            if detail.snapshot is not None
            else "0 risk breaches flagged"
        )
        s3_out = snap_vol_txt
    elif a.risk_approved is False:
        s3_st = ("Rejected", "critical", "✕")
        s3_dec = "Halted by Risk Gate"
        s3_out = "; ".join(detail.risk_breaches[:2]) or "Risk constraint breach detected"
    else:
        s3_st = ("Not Reached", "neutral", "•")
        s3_dec = "Skipped (Prior Failure)"
        s3_out = "Pipeline stopped prior to Risk Management."

    # Agent 4: Compliance
    if a.compliance_approved is True:
        s4_st = ("Authorized", "healthy", "✓")
        s4_dec = f"Token {a.compliance_token or 'Issued'}"
        chk_cnt = len(comp.checks_passed) if comp is not None else 0
        s4_out = (
            f"{chk_cnt} checks passed · SHA-256 {(comp.proposal_fingerprint or '')[:12]}..."
            if comp is not None and comp.proposal_fingerprint
            else f"{chk_cnt} deterministic rule checks passed"
        )
    elif a.compliance_approved is False:
        s4_st = ("Rejected", "critical", "✕")
        s4_dec = "Compliance Rejection (No Token)"
        s4_out = ", ".join(detail.compliance_reason_codes) or (comp.details if comp else "Compliance gate rejected proposal.")
    else:
        s4_st = ("Not Reached", "neutral", "•")
        s4_dec = "Bypassed (Risk Rejection)"
        s4_out = "Compliance never issues tokens without Risk approval."

    # Agent 5: Atomic Execution
    exec_n = len(a.executed_trade_ids)
    if a.execution_status == "EXECUTED":
        s5_st = ("Executed", "healthy", "✓")
        s5_dec = f"Settled {exec_n} Atomic Order(s)"
        tot_cost = sum(t.total_transaction_cost for t in detail.executed_trades)
        s5_out = f"All {exec_n} orders persisted · Total cost ${tot_cost:,.2f}"
    elif a.execution_status == "NO_TRADES":
        s5_st = ("No Trades", "neutral", "•")
        s5_dec = "Verified Zero-Trade Cycle"
        s5_out = "Positions unchanged; audit & token recorded."
    elif a.execution_status in {"REJECTED_RISK", "REJECTED_COMPLIANCE"}:
        s5_st = ("Blocked", "attention", "⚠")
        s5_dec = "Execution Prevented by Gate"
        s5_out = "Zero orders touched cash or holdings."
    else:
        s5_st = ("Failed", "critical", "✕")
        s5_dec = a.execution_status
        s5_out = detail.error_message or "Execution failed safely with rollback."

    return [
        AgentStageCardData(
            stage_num="Agent 1",
            agent_name="Market Intelligence",
            responsibility=(
                "Evaluates past market prices only to classify the current market climate."
                if guided_mode
                else "Strictly causal rolling feature extraction & regime classification (<= as_of_date)."
            ),
            status_label=s1_status[0],
            status_tone=s1_status[1],
            status_icon=s1_status[2],
            decision=detail.market_regime,
            relevant_output=f"Causal window <= {a.as_of_date.isoformat()}{conf_txt}",
        ),
        AgentStageCardData(
            stage_num="Agent 2",
            agent_name="Portfolio Allocation",
            responsibility=(
                "Determines target asset weights and candidate rebalance trades."
                if guided_mode
                else "Generates target weights (SAA +/- regime tilt) & delta TradeOrders."
            ),
            status_label=s2_st[0],
            status_tone=s2_st[1],
            status_icon=s2_st[2],
            decision=s2_dec,
            relevant_output=f"{s2_out} ({strategy_note})",
        ),
        AgentStageCardData(
            stage_num="Agent 3",
            agent_name="Risk Management",
            responsibility=(
                "Guards volatility, drawdown limits, cash floor & position concentration."
                if guided_mode
                else "Validates 60d causal covariance vol, drawdown ceiling, HHI & exposure caps."
            ),
            status_label=s3_st[0],
            status_tone=s3_st[1],
            status_icon=s3_st[2],
            decision=s3_dec,
            relevant_output=s3_out,
        ),
        AgentStageCardData(
            stage_num="Agent 4",
            agent_name="Compliance",
            responsibility=(
                "Independently checks permitted assets & cash before issuing an approval token."
                if guided_mode
                else "Hard deterministic mandate check + SHA-256 fingerprint & approval_token."
            ),
            status_label=s4_st[0],
            status_tone=s4_st[1],
            status_icon=s4_st[2],
            decision=s4_dec,
            relevant_output=s4_out,
        ),
        AgentStageCardData(
            stage_num="Agent 5",
            agent_name="Atomic Execution",
            responsibility=(
                "Applies approved buys/sells atomically with linear trading friction."
                if guided_mode
                else "Token-validated atomic SQLite ledger commit (5 bps fee + 5 bps slippage)."
            ),
            status_label=s5_st[0],
            status_tone=s5_st[1],
            status_icon=s5_st[2],
            decision=s5_dec,
            relevant_output=s5_out,
        ),
    ]


def _render_agent_activity_hero(bundle: RunAnalyticsBundle, *, guided_mode: bool) -> None:
    total_cycles = len(bundle.workflow_audits)
    comp_rate = (
        sum(1 for a in bundle.workflow_audits if a.compliance_approved is True) / total_cycles * 100.0
        if total_cycles
        else 0.0
    )
    mode_badge = status_badge_html(
        f"Deterministic LangGraph · {'Guided' if guided_mode else 'Advanced'}",
        tone="healthy",
        icon="✓",
    )
    ro_badge = status_badge_html("Read-Only Telemetry · Zero Mutations", tone="neutral", icon="◆")
    strat_txt = (
        "AEGIS Regime-Aware Strategy" if bundle.strategy == "AEGIS" else "Static SAA Benchmark"
    )
    desc = (
        "Inspect how the five specialized AEGIS agents collaborate to analyze market conditions, "
        "propose compliant allocations, screen portfolio risk, issue cryptographic approval tokens, "
        "and record every rebalance decision deterministically."
        if guided_mode
        else "Autonomous Operations Centre for the five-stage causal LangGraph execution pipeline: "
        "Market Intelligence, Portfolio Allocation, Risk Management, Compliance Tokenization, and Atomic Settlement."
    )
    st.markdown(
        f'<div class="aegis-hero-card">'
        f'<div class="aegis-hero-top">'
        f'<div>'
        f'<div class="aegis-hero-eyebrow">AUTONOMOUS OPERATIONS CENTRE · {html.escape(strat_txt.upper())}</div>'
        f'<h1 class="aegis-hero-title">Agent Activity</h1>'
        f'<p class="aegis-hero-desc">{html.escape(desc)}</p>'
        f"</div>"
        f'<div style="display:flex;flex-direction:column;align-items:flex-end;gap:0.35rem;">{mode_badge}{ro_badge}</div>'
        f"</div>"
        f'<div class="aegis-hero-meta-row">'
        f"<span><strong>Pipeline:</strong> 5 Sequential Deterministic Gates</span>"
        f"<span>•</span>"
        f"<span><strong>Run Scope:</strong> {html.escape(bundle.run.run_id)}</span>"
        f"<span>•</span>"
        f"<span><strong>Recorded Cycles:</strong> {total_cycles:,} ({comp_rate:.1f}% Compliance Authorized)</span>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_overview_cards(counts: WorkflowOverviewCounts, total_in_run: int, *, guided_mode: bool) -> None:
    st.markdown('<div class="aegis-section-title">Rebalance Operations Overview</div>', unsafe_allow_html=True)
    all_cards = "".join(
        [
            build_metric_card_html(
                label="Total Rebalance Cycles",
                value=f"{counts.total_cycles:,}",
                delta=f"Out of {total_in_run:,} in run" if counts.total_cycles != total_in_run else "All filtered cycles",
                accent="accent-forest",
                badge_html=status_badge_html("21-Day Cadence", tone="neutral", icon="•"),
            ),
            build_metric_card_html(
                label="Successful Executions",
                value=f"{counts.executed_cycles:,}",
                delta=(
                    f"{counts.executed_cycles / counts.total_cycles * 100:.1f}% of filtered cycles"
                    if counts.total_cycles
                    else "0.0%"
                ),
                accent="accent-emerald",
                badge_html=status_badge_html("Settled", tone="healthy", icon="✓"),
            ),
            build_metric_card_html(
                label="No-Trade Cycles",
                value=f"{counts.no_trade_cycles:,}",
                delta="Already within target bounds" if guided_mode else "Zero delta orders required",
                accent="accent-sage",
                badge_html=status_badge_html("Held", tone="neutral", icon="•"),
            ),
            build_metric_card_html(
                label="Risk Rejections",
                value=f"{counts.risk_rejections:,}",
                delta="Blocked at pre-trade Risk gate" if counts.risk_rejections else "Zero proposals halted",
                accent="accent-amber" if counts.risk_rejections else "accent-emerald",
                badge_html=status_badge_html(
                    "Halted" if counts.risk_rejections else "Clear",
                    tone="attention" if counts.risk_rejections else "healthy",
                    icon="⚠" if counts.risk_rejections else "✓",
                ),
            ),
            build_metric_card_html(
                label="Compliance Rejections",
                value=f"{counts.compliance_rejections:,}",
                delta="Mandate rule gate" if counts.compliance_rejections else "100% compliant proposals",
                accent="accent-amber" if counts.compliance_rejections else "accent-emerald",
                badge_html=status_badge_html(
                    "Blocked" if counts.compliance_rejections else "Authorized",
                    tone="critical" if counts.compliance_rejections else "healthy",
                    icon="✕" if counts.compliance_rejections else "✓",
                ),
            ),
            build_metric_card_html(
                label="Execution Failures",
                value=f"{counts.execution_failures:,}",
                delta="Atomic rollback safeguard" if counts.execution_failures else "Zero settlement faults",
                accent="accent-amber" if counts.execution_failures else "accent-emerald",
                badge_html=status_badge_html(
                    "Faults" if counts.execution_failures else "Atomic OK",
                    tone="critical" if counts.execution_failures else "healthy",
                    icon="✕" if counts.execution_failures else "✓",
                ),
            ),
        ]
    )
    st.markdown(f'<div class="aegis-kpi-grid-3">{all_cards}</div>', unsafe_allow_html=True)


def _render_five_agent_strip(
    cards: list[AgentStageCardData],
    selected_label: Optional[str],
    *,
    guided_mode: bool,
) -> None:
    st.markdown('<div class="aegis-section-title">Five-Agent Decision Pipeline</div>', unsafe_allow_html=True)
    st.caption(
        (
            f"Showing step-by-step agent responsibilities, statuses, decisions, and outputs for: **{selected_label}**."
            if selected_label
            else "Each rebalance proposal passes strictly in sequence through all five deterministic AEGIS agents."
        )
    )
    html_cards = []
    for c in cards:
        badge = status_badge_html(c.status_label, tone=c.status_tone, icon=c.status_icon)
        resp_lbl = "Role" if guided_mode else "Responsibility"
        html_cards.append(
            f'<div class="aegis-stage-card" style="display:flex;flex-direction:column;justify-content:space-between;gap:0.45rem;">'
            f'<div>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:0.35rem;flex-wrap:wrap;">'
            f'<span class="aegis-stage-num">{html.escape(c.stage_num)}</span>{badge}</div>'
            f'<div class="aegis-stage-name" style="margin-top:0.3rem;">{html.escape(c.agent_name)}</div>'
            f'<div class="aegis-stage-meta" style="margin-top:0.2rem;"><strong>{resp_lbl}:</strong> {html.escape(c.responsibility)}</div>'
            f"</div>"
            f'<div style="border-top:1px solid {DESIGN_TOKENS["border"]};padding-top:0.4rem;">'
            f'<div class="aegis-stage-meta"><strong>Decision:</strong> {html.escape(c.decision)}</div>'
            f'<div class="aegis-stage-meta" style="margin-top:0.15rem;color:{DESIGN_TOKENS["text_muted"]};"><strong>Output:</strong> {html.escape(c.relevant_output)}</div>'
            f"</div>"
            f"</div>"
        )
    st.markdown(f'<div class="aegis-workflow-strip">{"".join(html_cards)}</div>', unsafe_allow_html=True)


def _render_decision_timeline(
    detail: WorkflowDecisionDetail,
    *,
    guided_mode: bool,
) -> None:
    a = detail.audit
    comp = detail.compliance
    client = detail.client
    client_display = f"{a.client_id} — {client.full_name}" if client else a.client_id

    st.markdown(
        f'<div class="aegis-panel">'
        f'<div class="aegis-panel-header">'
        f'<div><div class="aegis-panel-title">Decision Timeline · {html.escape(a.rebalance_id)} ({html.escape(a.as_of_date.isoformat())})</div>'
        f'<div style="font-size:0.82rem;color:{DESIGN_TOKENS["text_secondary"]};margin-top:0.15rem;">'
        f'Account: <strong>{html.escape(client_display)}</strong> · Audit ID: <code>{html.escape(a.audit_id)}</code></div></div>'
        f'{status_badge_html(a.execution_status, tone="healthy" if a.execution_status == "EXECUTED" else ("neutral" if a.execution_status == "NO_TRADES" else "critical"), icon="✓" if a.execution_status == "EXECUTED" else "•")}'
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Row 1 of Timeline: Step 1 (Market Regime) & Step 2 (Proposed Allocation)
    t_col1, t_col2 = st.columns(2)
    with t_col1:
        st.markdown("#### 1. Market Regime & Confidence")
        insight = detail.market_insight
        conf_line = (
            f"**{insight.confidence * 100:.1f}%** (causal {insight.detector_method})"
            if insight is not None
            else "Not persisted in workflow log"
        )
        st.markdown(f"- **Detected Regime:** `{detail.market_regime}`")
        st.markdown(f"- **Model Confidence:** {conf_line}")
        if insight is not None:
            st.markdown(
                f"- **20d Market Volatility:** `{insight.market_volatility_20d * 100:.2f}%` · "
                f"**20d Trend:** `{insight.market_trend_20d * 100:+.2f}%` · "
                f"**60d Drawdown:** `{insight.market_drawdown_60d * 100:.2f}%`"
            )
            if guided_mode and insight.notes:
                st.caption(insight.notes)

    with t_col2:
        st.markdown("#### 2. Proposed Allocation Snapshot")
        if detail.snapshot is not None:
            sorted_w = sorted(
                ((sym, w) for sym, w in detail.snapshot.weights.items() if w > 1e-4),
                key=lambda item: (item[0] == "CASH", -item[1]),
            )
            w_caption = (
                "Target weights reflected in day-end snapshot"
                if a.execution_status in {"EXECUTED", "NO_TRADES"}
                else "Portfolio held at prior weights after gate halt"
            )
            st.caption(f"{w_caption} ({a.as_of_date.isoformat()}):")
            w_df = pd.DataFrame(
                [
                    {"Asset": sym, "Weight (%)": f"{w * 100:.2f}%"}
                    for sym, w in sorted_w
                ]
            )
            st.dataframe(w_df, width="stretch", hide_index=True, height=min(240, 42 + 34 * len(w_df)))
        else:
            st.info("No day-end snapshot recorded for this rebalance date in the selected window.")

    # Step 3: Proposed Trades
    st.markdown("#### 3. Proposed Trades")
    if detail.proposed_trades:
        prop_df = pd.DataFrame(
            [
                {
                    "Trade ID": t.trade_id,
                    "Side": t.side.value,
                    "Asset": t.symbol,
                    "Quantity": round(t.quantity, 4),
                    "Price ($)": round(t.unit_price, 4),
                    "Notional ($)": round(t.notional, 2),
                    "Est. Fee ($)": round(t.fee_usd, 4),
                    "Est. Slippage ($)": round(t.slippage_usd, 4),
                    "Status": t.status.value,
                }
                for t in detail.proposed_trades
            ]
        )
        st.dataframe(prop_df, width="stretch", hide_index=True)
    elif a.proposed_trade_ids:
        st.caption(f"Proposed trade IDs recorded: {', '.join(a.proposed_trade_ids)}")
    else:
        st.info("Zero trades proposed for this cycle (current portfolio already aligned with target weights).")

    # Row 2 of Timeline: Step 4 (Risk Assessment), Step 5 (Compliance & Token/Fingerprint), Step 6 (Execution)
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("#### 4. Risk Assessment & Checks")
        risk_lbl = (
            "APPROVED" if a.risk_approved is True else ("REJECTED" if a.risk_approved is False else "NOT REACHED")
        )
        st.markdown(f"- **Risk Gate Verdict:** `{risk_lbl}`")
        if client is not None:
            st.markdown(
                f"- **Client Limits Enforced:** Max Single `{client.max_asset_exposure * 100:.0f}%` · "
                f"Max Risky `{client.max_risky_exposure * 100:.0f}%` · "
                f"Min Cash `{client.min_cash_reserve * 100:.0f}%` · "
                f"Max Vol `{client.max_annualized_volatility * 100:.0f}%` · "
                f"Max DD `{client.max_drawdown_limit * 100:.0f}%`"
            )
        if detail.snapshot is not None:
            st.markdown(
                f"- **Observed Snapshot Risk ({a.as_of_date.isoformat()}):** "
                f"20d Vol `{detail.snapshot.rolling_volatility * 100:.2f}%` · "
                f"Drawdown `{detail.snapshot.drawdown * 100:.2f}%`"
            )
        if detail.risk_breaches:
            st.warning("Risk breaches flagged: " + "; ".join(detail.risk_breaches))
        else:
            st.markdown("- **Breaches Found:** `0`")

    with g2:
        st.markdown("#### 5. Compliance Decision, Token & Fingerprint")
        if comp is not None:
            st.markdown(f"- **Compliance Decision:** `{comp.status.value}` (`{comp.log_id}`)")
            st.markdown(f"- **Authorization Token:** `{comp.approval_token or 'None Issued'}`")
            if comp.proposal_fingerprint:
                shown_fp = comp.proposal_fingerprint if not guided_mode else f"{comp.proposal_fingerprint[:24]}..."
                st.markdown(f"- **Proposal Fingerprint (SHA-256):** `{shown_fp}`")
            else:
                st.markdown("- **Proposal Fingerprint:** `Not recorded`")
            st.markdown(
                f"- **Checks Passed ({len(comp.checks_passed)}):** "
                + (", ".join(comp.checks_passed) if comp.checks_passed else "None")
            )
            if comp.checks_failed or comp.reason_codes:
                st.error(
                    "Compliance Failures: "
                    + ", ".join(comp.checks_failed or comp.reason_codes)
                )
        else:
            st.markdown(f"- **Compliance Decision:** `{a.compliance_approved}`")
            st.markdown(f"- **Authorization Token:** `{a.compliance_token or 'None Issued'}`")
            st.caption("No linked compliance record persisted for this workflow (halted prior to gate).")

    st.markdown("#### 6. Execution Outcome")
    if a.execution_status == "EXECUTED":
        total_notional = sum(t.notional for t in detail.executed_trades)
        total_costs = sum(t.total_transaction_cost for t in detail.executed_trades)
        st.success(
            f"Executed {len(a.executed_trade_ids)} order(s) atomically (`${total_notional:,.2f}` gross notional, "
            f"`${total_costs:,.2f}` combined linear cost at 10 bps one-way)."
        )
    elif a.execution_status == "NO_TRADES":
        st.info("Cycle completed with zero trades required (`NO_TRADES`). Token & audit snapshot persisted.")
    else:
        st.warning(
            f"Cycle ended with status `{a.execution_status}`. "
            + ("; ".join(a.rejection_reasons) if a.rejection_reasons else "Portfolio positions preserved.")
        )

    with st.expander("Technical Audit Details (Hashes, Trade IDs & LangGraph Trace)", expanded=not guided_mode):
        t_left, t_right = st.columns(2)
        with t_left:
            st.markdown(f"- **Audit ID:** `{a.audit_id}`")
            st.markdown(f"- **Run ID:** `{a.run_id}`")
            st.markdown(f"- **Rebalance ID:** `{a.rebalance_id}`")
            st.markdown(f"- **Compliance Token:** `{a.compliance_token or 'None'}`")
            st.markdown(
                f"- **LangGraph Node Trace:** `{' → '.join(detail.node_trace) if detail.node_trace else 'Unavailable'}`"
            )
            if detail.error_message:
                st.error(f"Agent Error Message: {detail.error_message}")
        with t_right:
            if comp is not None:
                st.markdown(f"- **Compliance Log ID:** `{comp.log_id}`")
                fp_val = html.escape(comp.proposal_fingerprint or "None")
                st.markdown(
                    f'<ul><li><strong>Full Proposal SHA-256:</strong> '
                    f'<code style="word-break:break-all;overflow-wrap:anywhere;">{fp_val}</code></li></ul>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"- **Bound Trade Fingerprints:** `{len(comp.trade_fingerprints)}`")
                st.caption(comp.details)
            else:
                st.caption("No compliance log entry attached to this cycle.")
        if comp is not None and comp.trade_fingerprints:
            tfp_df = pd.DataFrame(
                [
                    {"Trade ID": tid, "SHA-256 Trade Fingerprint": fp}
                    for tid, fp in sorted(comp.trade_fingerprints.items())
                ]
            )
            st.dataframe(tfp_df, width="stretch", hide_index=True, height=min(220, 42 + 34 * len(tfp_df)))


def render_agent_activity(
    bundle: Optional[RunAnalyticsBundle],
    *,
    service: Optional[DashboardDataService] = None,
    all_runs: Optional[list[SimulationRun]] = None,
    market_df: Optional[pd.DataFrame] = None,
    guided_mode: bool = True,
) -> None:
    """Render Stage 6 Part A Autonomous Operations Centre and Decision Timeline."""
    if bundle is None:
        st.warning("No completed simulation run is available to display Agent Activity.")
        return

    available_runs = [r for r in (all_runs or [bundle.run]) if r.status == "COMPLETED"] or [bundle.run]
    run_id_options = [bundle.run.run_id] + [
        r.run_id for r in available_runs if r.run_id != bundle.run.run_id
    ]

    run_label_map = {
        r.run_id: f"{r.run_id} ({r.detector_method.split(':', 1)[0]} · {r.start_date.isoformat()} → {r.end_date.isoformat()})"
        for r in available_runs
    }
    run_label_map.setdefault(bundle.run.run_id, bundle.run.run_id)

    # Sync with global header run when user switches global Active Simulation Run; keep local override otherwise
    last_global_run = st.session_state.get("_aegis_act_last_global_run")
    if last_global_run != bundle.run.run_id:
        st.session_state["_aegis_act_last_global_run"] = bundle.run.run_id
        st.session_state["aegis_act_run_id"] = bundle.run.run_id
    elif st.session_state.get("aegis_act_run_id") not in run_id_options:
        st.session_state["aegis_act_run_id"] = bundle.run.run_id

    chosen_run_id = st.session_state["aegis_act_run_id"]
    active_bundle = bundle
    if chosen_run_id != bundle.run.run_id and service is not None:
        loaded = cached_load_run_bundle(
            make_db_token(service.db_path),
            chosen_run_id,
            None,
            None,
        )
        if loaded is not None:
            active_bundle = loaded

    _render_agent_activity_hero(active_bundle, guided_mode=guided_mode)

    st.markdown('<div class="aegis-section-title">Workflow Explorer Filters</div>', unsafe_allow_html=True)
    c_run, c_cli, c_dt, c_st, c_reg = st.columns([1.85, 1.25, 0.9, 0.95, 1.1])
    with c_run:
        new_run_id = st.selectbox(
            "Simulation Run",
            options=run_id_options,
            format_func=lambda rid: run_label_map.get(rid, rid),
            key="aegis_act_run_id",
        )
    if new_run_id != chosen_run_id and service is not None:
        st.rerun()

    audits = sorted(
        active_bundle.workflow_audits,
        key=lambda a: (a.as_of_date, a.client_id, a.rebalance_id),
        reverse=True,
    )

    client_opts = ["All Clients"] + sorted(active_bundle.clients_by_id.keys())
    if st.session_state.get("aegis_act_client") not in client_opts:
        st.session_state["aegis_act_client"] = "All Clients"

    date_opts = ["All Dates"] + sorted({a.as_of_date.isoformat() for a in audits}, reverse=True)
    if st.session_state.get("aegis_act_date") not in date_opts:
        st.session_state["aegis_act_date"] = "All Dates"

    status_opts = ["All Statuses"] + sorted({a.execution_status for a in audits})
    if st.session_state.get("aegis_act_status") not in status_opts:
        st.session_state["aegis_act_status"] = "All Statuses"

    regime_opts = ["All Regimes"] + sorted({_extract_regime_label(a) for a in audits})
    if st.session_state.get("aegis_act_regime") not in regime_opts:
        st.session_state["aegis_act_regime"] = "All Regimes"

    with c_cli:
        sel_client = st.selectbox(
            "Client",
            options=client_opts,
            format_func=lambda cid: (
                "All Clients"
                if cid == "All Clients"
                else f"{cid} — {active_bundle.clients_by_id[cid].full_name}"
            ),
            key="aegis_act_client",
        )
    with c_dt:
        sel_date = st.selectbox("Rebalance Date", options=date_opts, key="aegis_act_date")
    with c_st:
        sel_status = st.selectbox("Workflow Status", options=status_opts, key="aegis_act_status")
    with c_reg:
        sel_regime = st.selectbox("Detected Regime", options=regime_opts, key="aegis_act_regime")

    filtered_audits = filter_workflow_audits(
        audits,
        client_id=sel_client,
        status=sel_status,
        rebalance_date=sel_date,
        regime=sel_regime,
    )
    counts = compute_workflow_overview_counts(filtered_audits)

    _render_overview_cards(counts, len(audits), guided_mode=guided_mode)

    selected_detail: Optional[WorkflowDecisionDetail] = None
    selected_label: Optional[str] = None

    if filtered_audits:
        cycle_map: dict[str, WorkflowAuditRecord] = {}
        for a in filtered_audits:
            cli_name = active_bundle.clients_by_id[a.client_id].full_name if a.client_id in active_bundle.clients_by_id else a.client_id
            lbl = f"{a.as_of_date.isoformat()} · {a.rebalance_id} · {a.client_id} ({cli_name}) · {a.execution_status}"
            if lbl in cycle_map:
                lbl = f"{lbl} · {a.audit_id[-6:]}"
            cycle_map[lbl] = a

        cycle_labels = list(cycle_map.keys())
        if st.session_state.get("aegis_act_selected_cycle") not in cycle_map:
            st.session_state["aegis_act_selected_cycle"] = cycle_labels[0]

        sel_cycle_lbl = st.selectbox(
            "Select Rebalance Workflow Cycle to Inspect",
            options=cycle_labels,
            key="aegis_act_selected_cycle",
        )
        selected_audit = cycle_map[sel_cycle_lbl]
        selected_label = sel_cycle_lbl
        selected_detail = build_workflow_decision_detail(
            selected_audit,
            active_bundle,
            market_df=market_df,
        )

    stage_cards = build_five_agent_stage_cards(
        selected_detail,
        counts,
        active_bundle.strategy,
        guided_mode=guided_mode,
    )
    _render_five_agent_strip(stage_cards, selected_label, guided_mode=guided_mode)

    if selected_detail is not None:
        st.markdown('<div class="aegis-section-title">Selected Workflow Decision Timeline</div>', unsafe_allow_html=True)
        _render_decision_timeline(selected_detail, guided_mode=guided_mode)

        st.markdown('<div class="aegis-section-title">Filtered Rebalance Cycles</div>', unsafe_allow_html=True)
        display_limit = 250
        shown_audits = filtered_audits[:display_limit]
        if len(filtered_audits) > display_limit:
            st.caption(
                f"Showing {display_limit:,} most recent records out of {len(filtered_audits):,} matching workflow cycles. Narrow filters to inspect specific cycles."
            )
        rows = [
            {
                "Date": a.as_of_date.isoformat(),
                "Rebalance ID": a.rebalance_id,
                "Audit ID": a.audit_id,
                "Client": a.client_id,
                "Detected Regime": _extract_regime_label(a),
                "Risk": "Approved" if a.risk_approved is True else ("Rejected" if a.risk_approved is False else "-"),
                "Compliance": "Approved" if a.compliance_approved is True else ("Rejected" if a.compliance_approved is False else "-"),
                "Status": a.execution_status,
                "Proposed": len(a.proposed_trade_ids),
                "Executed": len(a.executed_trade_ids),
                "Token": a.compliance_token or "-",
            }
            for a in shown_audits
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        render_banner(
            "No rebalance workflow records match the active filter combination.",
            tone="amber",
        )
