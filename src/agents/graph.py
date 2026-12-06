"""LangGraph StateGraph orchestration for the AEGIS multi-agent portfolio workflow."""

from __future__ import annotations

import logging
import uuid
from datetime import date
from typing import Optional, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from src.agents.compliance import ComplianceAgent
from src.agents.execution import ExecutionAgent, ExecutionRejectedError
from src.agents.market_intelligence import MarketIntelligenceAgent
from src.agents.portfolio_allocation import PortfolioAllocationAgent
from src.agents.risk_management import RiskManagementAgent
from src.data.database import DatabaseManager
from src.data.market_loader import get_prices_on_date
from src.utils.finance_math import CausalCovarianceMatrix
from src.models.domain import (
    AllocationProposal,
    ClientProfile,
    ComplianceDecision,
    ExecutionResult,
    MarketInsight,
    PortfolioState,
    RiskAssessment,
    WorkflowAuditRecord,
)

log = logging.getLogger(__name__)


class PortfolioWorkflowState(TypedDict, total=False):
    """Typed shared state flowing through the LangGraph StateGraph."""

    run_id: str
    rebalance_id: str
    as_of_date: date
    client: ClientProfile
    market_df: pd.DataFrame
    market_insight: Optional[MarketInsight]
    cov_matrix: Optional[CausalCovarianceMatrix]
    current_portfolio: Optional[PortfolioState]
    current_nav: Optional[float]
    peak_nav: Optional[float]
    allocation_proposal: Optional[AllocationProposal]
    risk_assessment: Optional[RiskAssessment]
    compliance_decision: Optional[ComplianceDecision]
    execution_result: Optional[ExecutionResult]
    audit_status: str
    rejection_reasons: list[str]
    error_message: Optional[str]
    node_trace: list[str]
    audit_record: Optional[WorkflowAuditRecord]


def build_portfolio_graph(
    db: DatabaseManager,
    *,
    detector_method: str = "volatility_regime",
    market_agent: Optional[MarketIntelligenceAgent] = None,
    allocation_agent: Optional[PortfolioAllocationAgent] = None,
    risk_agent: Optional[RiskManagementAgent] = None,
    compliance_agent: Optional[ComplianceAgent] = None,
    execution_agent: Optional[ExecutionAgent] = None,
):
    """Construct and compile the deterministic LangGraph StateGraph for AEGIS."""
    mkt_agent = market_agent or MarketIntelligenceAgent(detector_method=detector_method)
    alloc_agent = allocation_agent or PortfolioAllocationAgent()
    rsk_agent = risk_agent or RiskManagementAgent()
    cmp_agent = compliance_agent or ComplianceAgent()
    exec_agent = execution_agent or ExecutionAgent()

    def market_intelligence_node(state: PortfolioWorkflowState) -> dict:
        trace = list(state.get("node_trace", [])) + ["market_intelligence"]
        as_of_date = state["as_of_date"]
        try:
            existing = state.get("market_insight")
            if existing is not None:
                if existing.as_of_date != as_of_date:
                    return {
                        "error_message": (
                            f"Provided MarketInsight date {existing.as_of_date} != {as_of_date}."
                        ),
                        "rejection_reasons": ["ERR_STALE_MARKET_INSIGHT"],
                        "audit_status": "FAILED_MARKET_INTELLIGENCE",
                        "node_trace": trace,
                    }
                return {"market_insight": existing, "node_trace": trace}

            insight = mkt_agent.analyze(state["market_df"], as_of_date=as_of_date)
            return {"market_insight": insight, "node_trace": trace}
        except Exception as exc:
            log.exception("MarketIntelligenceAgent error on %s", as_of_date)
            return {
                "error_message": str(exc),
                "rejection_reasons": list(state.get("rejection_reasons", []))
                + [f"MARKET_INTELLIGENCE_ERROR: {exc}"],
                "audit_status": "FAILED_MARKET_INTELLIGENCE",
                "node_trace": trace,
            }

    def portfolio_allocation_node(state: PortfolioWorkflowState) -> dict:
        trace = list(state.get("node_trace", [])) + ["portfolio_allocation"]
        if state.get("error_message"):
            return {"node_trace": trace}

        client = state["client"]
        as_of_date = state["as_of_date"]
        insight = state.get("market_insight")
        if insight is None:
            return {
                "error_message": "Missing MarketInsight before portfolio_allocation.",
                "rejection_reasons": list(state.get("rejection_reasons", [])) + ["ERR_MISSING_INSIGHT"],
                "node_trace": trace,
            }

        try:
            prices = get_prices_on_date(state["market_df"], as_of_date)
            portfolio = state.get("current_portfolio")
            if portfolio is None:
                portfolio = db.get_portfolio_state(client.client_id, as_of_date, prices)

            proposal = alloc_agent.propose(
                run_id=state["run_id"],
                rebalance_id=state["rebalance_id"],
                client=client,
                market_insight=insight,
                current_portfolio=portfolio,
            )
            return {
                "current_portfolio": portfolio,
                "allocation_proposal": proposal,
                "node_trace": trace,
            }
        except Exception as exc:
            return {
                "error_message": str(exc),
                "rejection_reasons": list(state.get("rejection_reasons", [])) + [str(exc)],
                "audit_status": "REJECTED_ALLOCATION",
                "node_trace": trace,
            }

    def risk_management_node(state: PortfolioWorkflowState) -> dict:
        trace = list(state.get("node_trace", [])) + ["risk_management"]
        if state.get("error_message") or state.get("allocation_proposal") is None:
            return {"node_trace": trace}

        client = state["client"]
        as_of_date = state["as_of_date"]
        proposal = state["allocation_proposal"]
        portfolio = state.get("current_portfolio")

        nav = state.get("current_nav")
        if nav is None and portfolio is not None:
            nav = portfolio.total_nav()
        peak = state.get("peak_nav")

        try:
            ext_cov = state.get("cov_matrix")
            client_cov = None
            if ext_cov is not None:
                non_cash_syms = sorted(
                    s for s, w in proposal.target_weights.items() if s != "CASH" and w > 0.0
                )
                if not non_cash_syms:
                    client_cov = CausalCovarianceMatrix(
                        matrix=pd.DataFrame(),
                        as_of_date=ext_cov.as_of_date,
                        window=ext_cov.window,
                    )
                elif all(s in ext_cov.matrix.index for s in non_cash_syms):
                    client_cov = CausalCovarianceMatrix(
                        matrix=ext_cov.matrix.loc[non_cash_syms, non_cash_syms],
                        as_of_date=ext_cov.as_of_date,
                        window=ext_cov.window,
                    )
                else:
                    client_cov = ext_cov

            assessment = rsk_agent.evaluate(
                client=client,
                proposal=proposal,
                market_df=state["market_df"],
                as_of_date=as_of_date,
                current_nav=nav,
                peak_nav=peak,
                cov_matrix=client_cov,
            )
            updates: dict = {"risk_assessment": assessment, "node_trace": trace}
            if not assessment.approved:
                updates["rejection_reasons"] = list(state.get("rejection_reasons", [])) + list(
                    assessment.breaches
                )
                updates["audit_status"] = "REJECTED_RISK"
            return updates
        except Exception as exc:
            return {
                "error_message": str(exc),
                "rejection_reasons": list(state.get("rejection_reasons", [])) + [str(exc)],
                "audit_status": "REJECTED_RISK",
                "node_trace": trace,
            }

    def compliance_node(state: PortfolioWorkflowState) -> dict:
        trace = list(state.get("node_trace", [])) + ["compliance"]
        client = state["client"]
        as_of_date = state["as_of_date"]
        proposal = state["allocation_proposal"]
        portfolio = state["current_portfolio"]
        risk_assessment = state.get("risk_assessment")

        if proposal is None or portfolio is None:
            return {
                "error_message": "Missing proposal or portfolio before compliance.",
                "rejection_reasons": list(state.get("rejection_reasons", []))
                + ["COMPLIANCE_PREREQUISITE_MISSING"],
                "audit_status": "FAILED_COMPLIANCE",
                "node_trace": trace,
            }

        try:
            decision = cmp_agent.evaluate(
                client=client,
                proposal=proposal,
                current_portfolio=portfolio,
                db=db,
                as_of_date=as_of_date,
                risk_assessment=risk_assessment,
            )
            updates: dict = {"compliance_decision": decision, "node_trace": trace}
            if not decision.approved:
                updates["rejection_reasons"] = list(state.get("rejection_reasons", [])) + list(
                    decision.reason_codes
                )
                updates["audit_status"] = "REJECTED_COMPLIANCE"
            return updates
        except Exception as exc:
            log.exception("ComplianceAgent error for %s on %s", client.client_id, as_of_date)
            return {
                "error_message": str(exc),
                "rejection_reasons": list(state.get("rejection_reasons", []))
                + [f"COMPLIANCE_ERROR: {exc}"],
                "audit_status": "FAILED_COMPLIANCE",
                "node_trace": trace,
            }

    def execution_node(state: PortfolioWorkflowState) -> dict:
        trace = list(state.get("node_trace", [])) + ["execution"]
        client = state["client"]
        as_of_date = state["as_of_date"]
        proposal = state["allocation_proposal"]
        decision = state["compliance_decision"]
        portfolio = state["current_portfolio"]

        assert proposal is not None and decision is not None and portfolio is not None
        try:
            result = exec_agent.execute(
                db=db,
                client=client,
                proposal=proposal,
                compliance_decision=decision,
                as_of_date=as_of_date,
                prices=portfolio.prices,
            )
            return {
                "execution_result": result,
                "audit_status": result.status,
                "node_trace": trace,
            }
        except Exception as exc:
            return {
                "error_message": str(exc),
                "rejection_reasons": list(state.get("rejection_reasons", [])) + [str(exc)],
                "audit_status": "EXECUTION_FAILED",
                "node_trace": trace,
            }

    def _persist_workflow_audit(state: PortfolioWorkflowState, trace_name: str) -> dict:
        trace = list(state.get("node_trace", [])) + [trace_name]
        client = state["client"]
        proposal = state.get("allocation_proposal")
        risk = state.get("risk_assessment")
        comp = state.get("compliance_decision")
        exec_res = state.get("execution_result")

        status = state.get("audit_status") or (
            exec_res.status if exec_res is not None else "REJECTED"
        )
        decisions_summary = {
            "market_regime": (
                state["market_insight"].regime_label
                if state.get("market_insight") is not None
                else None
            ),
            "risk_approved": risk.approved if risk is not None else None,
            "risk_breaches": risk.breaches if risk is not None else [],
            "compliance_approved": comp.approved if comp is not None else None,
            "compliance_reason_codes": comp.reason_codes if comp is not None else [],
            "node_trace": trace,
            "error_message": state.get("error_message"),
        }

        record = WorkflowAuditRecord(
            audit_id=f"AUD-{uuid.uuid4().hex[:16].upper()}",
            run_id=state["run_id"],
            rebalance_id=state["rebalance_id"],
            client_id=client.client_id,
            as_of_date=state["as_of_date"],
            execution_status=status,
            risk_approved=risk.approved if risk is not None else None,
            compliance_approved=comp.approved if comp is not None else None,
            compliance_token=comp.approval_token if comp is not None else None,
            rejection_reasons=list(state.get("rejection_reasons", [])),
            proposed_trade_ids=[t.trade_id for t in proposal.proposed_trades] if proposal else [],
            executed_trade_ids=[t.trade_id for t in exec_res.executed_trades] if exec_res else [],
            agent_decisions=decisions_summary,
        )
        db.record_workflow_audit(record)
        return {"audit_status": status, "audit_record": record, "node_trace": trace}

    def rejection_audit_node(state: PortfolioWorkflowState) -> dict:
        return _persist_workflow_audit(state, "rejection_audit")

    def success_audit_node(state: PortfolioWorkflowState) -> dict:
        return _persist_workflow_audit(state, "success_audit")

    def route_after_market_intelligence(state: PortfolioWorkflowState) -> str:
        if state.get("error_message") or state.get("market_insight") is None:
            return "rejection_audit"
        return "portfolio_allocation"

    def route_after_allocation(state: PortfolioWorkflowState) -> str:
        if state.get("error_message") or state.get("allocation_proposal") is None:
            return "rejection_audit"
        return "risk_management"

    def route_after_risk(state: PortfolioWorkflowState) -> str:
        risk = state.get("risk_assessment")
        if state.get("error_message") or risk is None or not risk.approved:
            return "rejection_audit"
        return "compliance"

    def route_after_compliance(state: PortfolioWorkflowState) -> str:
        comp = state.get("compliance_decision")
        if (
            state.get("error_message")
            or comp is None
            or not comp.approved
            or not comp.approval_token
        ):
            return "rejection_audit"
        return "execution"

    def route_after_execution(state: PortfolioWorkflowState) -> str:
        exec_res = state.get("execution_result")
        if state.get("error_message") or exec_res is None or exec_res.status not in {
            "EXECUTED",
            "NO_TRADES",
        }:
            return "rejection_audit"
        return "success_audit"

    graph = StateGraph(PortfolioWorkflowState)
    graph.add_node("market_intelligence", market_intelligence_node)
    graph.add_node("portfolio_allocation", portfolio_allocation_node)
    graph.add_node("risk_management", risk_management_node)
    graph.add_node("compliance", compliance_node)
    graph.add_node("execution", execution_node)
    graph.add_node("rejection_audit", rejection_audit_node)
    graph.add_node("success_audit", success_audit_node)

    graph.add_edge(START, "market_intelligence")
    graph.add_conditional_edges(
        "market_intelligence",
        route_after_market_intelligence,
        {
            "portfolio_allocation": "portfolio_allocation",
            "rejection_audit": "rejection_audit",
        },
    )
    graph.add_conditional_edges(
        "portfolio_allocation",
        route_after_allocation,
        {
            "risk_management": "risk_management",
            "rejection_audit": "rejection_audit",
        },
    )
    graph.add_conditional_edges(
        "risk_management",
        route_after_risk,
        {"compliance": "compliance", "rejection_audit": "rejection_audit"},
    )
    graph.add_conditional_edges(
        "compliance",
        route_after_compliance,
        {"execution": "execution", "rejection_audit": "rejection_audit"},
    )
    graph.add_conditional_edges(
        "execution",
        route_after_execution,
        {"success_audit": "success_audit", "rejection_audit": "rejection_audit"},
    )
    graph.add_edge("rejection_audit", END)
    graph.add_edge("success_audit", END)

    return graph.compile()


class PortfolioOrchestrator:
    """High-level coordinator executing the compiled LangGraph workflow per client."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        detector_method: str = "volatility_regime",
        market_agent: Optional[MarketIntelligenceAgent] = None,
        allocation_agent: Optional[PortfolioAllocationAgent] = None,
        risk_agent: Optional[RiskManagementAgent] = None,
        compliance_agent: Optional[ComplianceAgent] = None,
        execution_agent: Optional[ExecutionAgent] = None,
    ) -> None:
        self.db = db
        self.graph = build_portfolio_graph(
            db,
            detector_method=detector_method,
            market_agent=market_agent,
            allocation_agent=allocation_agent,
            risk_agent=risk_agent,
            compliance_agent=compliance_agent,
            execution_agent=execution_agent,
        )

    def run_client_cycle(
        self,
        *,
        run_id: str,
        rebalance_id: str,
        client: ClientProfile,
        as_of_date: date,
        market_df: pd.DataFrame,
        market_insight: Optional[MarketInsight] = None,
        cov_matrix: Optional[CausalCovarianceMatrix] = None,
        current_portfolio: Optional[PortfolioState] = None,
        current_nav: Optional[float] = None,
        peak_nav: Optional[float] = None,
    ) -> PortfolioWorkflowState:
        """Execute one deterministic multi-agent review & rebalance cycle for a client."""
        initial_state: PortfolioWorkflowState = {
            "run_id": run_id,
            "rebalance_id": rebalance_id,
            "as_of_date": as_of_date,
            "client": client,
            "market_df": market_df,
            "market_insight": market_insight,
            "cov_matrix": cov_matrix,
            "current_portfolio": current_portfolio,
            "current_nav": current_nav,
            "peak_nav": peak_nav,
            "rejection_reasons": [],
            "node_trace": [],
        }
        return self.graph.invoke(initial_state)
