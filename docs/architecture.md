# AEGIS Architecture Guide

## System Overview

AEGIS is a deterministic, strictly causal multi-agent portfolio management platform designed to manage 50 simulated client mandates across a two-year (`504`-trading-day) horizon with zero unauthorized trades, zero unsuitable allocations, and immutable transaction auditing.

All workflow transitions are orchestrated through a typed `langgraph.graph.StateGraph` (`PortfolioWorkflowState` in `src/agents/graph.py`), where mandatory quantitative risk checks and deterministic compliance rule enforcement act as hard execution barriers.

```mermaid
flowchart TD
    MKT["Market Intelligence Agent<br/>Causal OHLCV <= as_of_date"] -->|"MarketInsight"| ALLOC["Portfolio Allocation Agent<br/>SAA +/- Regime Tilt + Projection"]
    ALLOC -->|"AllocationProposal + Target Weights"| RISK["Risk Management Agent<br/>60d Causal Covariance, DD & Concentration"]
    RISK -->|"risk_approved = True"| COMP["Compliance Agent<br/>9 Rule Checks + SHA-256 Fingerprints"]
    RISK -->|"risk_approved = False"| REJ["Rejection Audit Node<br/>Immutable Log (0 Trades)"]
    COMP -->|"APPROVED + approval_token"| EXEC["Atomic Execution Agent<br/>Token + Proposal Fingerprint + All-or-Nothing Commit"]
    COMP -->|"REJECTED"| REJ
    EXEC -->|"EXECUTED / NO_TRADES"| OK["Success Audit Node<br/>Workflow Audit Log"]
    EXEC -->|"EXECUTION_FAILED"| REJ
    COMP -.->|"Immutable Write"| SQLITE[("SQLite Ledger<br/>Triggers Prevent Mutation")]
    EXEC -.->|"Atomic Batch Transaction"| SQLITE
    OK -.->|"Immutable Audit"| SQLITE
    REJ -.->|"Immutable Audit"| SQLITE
    SQLITE -->|"URI ?mode=ro + PRAGMA query_only=ON"| UI["Streamlit Read-Only Analytics UI"]
```

## Five-Agent Responsibilities

| Order | Agent / Module | Primary Responsibility | Key Outputs & Contracts |
|---|---|---|---|
| **1** | **Market Intelligence** (`src/agents/market_intelligence.py`) | Extracts strictly causal features (`<= as_of_date`) using rolling 5d/20d returns, 20d volatility, Garman-Klass volatility, RSI-14, and 60d drawdown; classifies market regime. | `MarketInsight` (`regime_id`, `regime_label`, `probabilities`, `confidence`) |
| **2** | **Portfolio Allocation** (`src/agents/portfolio_allocation.py`) | Maps client risk tolerance (`Conservative`, `Moderate`, `Aggressive`) to strategic weights, applies regime tilts when enabled, projects onto feasibility constraints (`src/core/allocation_constraints.py`), and generates integer/fractional delta orders. | `AllocationProposal` (`target_weights` summing to `1.0` with `CASH`, `proposed_trades`) |
| **3** | **Risk Management** (`src/agents/risk_management.py`) | Independently validates catalog suitability, concentration HHI, single-asset/risky/cash exposure limits, 60-day causal covariance annualized volatility ceiling, and current portfolio drawdown floor. | `RiskAssessment` (`approved`, `estimated_portfolio_vol`, `risk_contributions`, `breaches`) |
| **4** | **Compliance** (`src/agents/compliance.py`) | Mandatory hard gate requiring valid `RiskAssessment`; executes 9 deterministic checks, binds canonical SHA-256 `proposal_fingerprint` & `trade_fingerprints`, persists immutable `compliance_logs` row, and issues single-use `CMP-...` token. | `ComplianceDecision` (`status`, `approval_token`, `proposal_fingerprint`) |
| **5** | **Atomic Execution** (`src/agents/execution.py`) | Re-validates DB compliance record, single-use token, full proposal SHA-256 integrity, and per-trade fingerprints before settling BUY/SELL orders inside one atomic SQLite transaction (`BEGIN IMMEDIATE`). | `ExecutionResult` (`EXECUTED`, `NO_TRADES`, or rolled-back failure state) |

## LangGraph Orchestration & Typed State

`build_portfolio_graph()` (`src/agents/graph.py`) compiles a directed acyclic graph over `PortfolioWorkflowState`:

1. `START -> market_intelligence`
2. Conditional edge `route_after_market_intelligence`: routes to `portfolio_allocation` on valid `MarketInsight`, or `rejection_audit` on error.
3. Conditional edge `route_after_allocation`: verifies `AllocationProposal` exists, otherwise routes to `rejection_audit`.
4. Conditional edge `route_after_risk`: requires `RiskAssessment.approved is True`; rejected proposals halt cleanly at `rejection_audit` without contacting `compliance` or `execution`.
5. Conditional edge `route_after_compliance`: requires `ComplianceDecision.approved is True` with non-empty `approval_token`; rejections route to `rejection_audit`.
6. Edge `execution -> route_after_execution`: routes settled `EXECUTED`/`NO_TRADES` cycles to `success_audit`, or exceptions/rollbacks to `rejection_audit`.

Every terminal node writes an immutable `WorkflowAuditRecord` (`workflow_audit_logs`) recording exact approval flags, compliance token, rejection reasons, proposed/executed trade IDs, and the full LangGraph `node_trace`.

## Persistence & Read-Only Presentation Layer

`src/data/database.py` manages eight normalized SQLite tables (`clients`, `cash_accounts`, `holdings`, `transactions`, `compliance_logs`, `portfolio_snapshots`, `simulation_runs`, `workflow_audit_logs`) with database triggers blocking `UPDATE`/`DELETE` on immutable `compliance_logs` and `workflow_audit_logs`.

The Streamlit interface (`app.py`, `src/ui/data_service.py`, `src/ui/views/`) connects exclusively via SQLite URI `?mode=ro` with `PRAGMA query_only = ON`, isolating six operational workspaces (`Overview`, `Portfolios`, `Strategy Lab`, `Risk & Controls`, `Agent Activity`, `Audit Trail`) per `run_id`.
