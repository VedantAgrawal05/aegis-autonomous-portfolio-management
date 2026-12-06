**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** Vedant Agrawal  
**Institution & Roll Identifier:** VIT Chennai | 23BCE1483  
**GitHub Repository Link:** `https://github.com/VedantAgrawal05/aegis-autonomous-portfolio-management`  
**Target Commit Hash:** `<FROZEN_COMMIT_SHA>`

## 1. Problem Definition
Autonomous wealth management must adapt allocations across market regimes for heterogeneous client mandates without ever executing restricted assets, breaching exposure limits, overspending cash, or corrupting ledger state. Correctness cannot depend on unverified heuristics; deterministic constraints must guarantee zero trade-time compliance breaches across a two-year horizon.

## 2. Solution Approach with Use Case
AEGIS models portfolio operations for 50 client mandates (`Conservative`, `Moderate`, `Aggressive`; `$53.545M` initial capital) rebalanced every 21 trading days (`24` cycles/client) over `504` synthetic days:
1. Classify current regime causally (`<= as_of_date`).
2. Compute regime-tilted target weights projected onto mandate limits and emit order deltas.
3. Screen post-trade volatility, concentration, and drawdown via Risk Management.
4. Validate suitability, cash/holdings, and SHA-256 proposal integrity via Compliance, issuing a single-use `CMP-...` token.
5. Settle approved batches atomically in SQLite (`10 bps` linear one-way cost: `5 bps` fee + `5 bps` slippage).

Scheduled `21`-day rebalancing plus separate passive-drift monitoring (`0.1 pp` tolerance) avoids excessive turnover on ordinary price fluctuations.

## 3. User Interface Design
An institutional light-mode Streamlit + Plotly dashboard connects strictly via read-only SQLite URI (`?mode=ro`, `PRAGMA query_only=ON`). Six workspaces (**Overview**, **Portfolios**, **Strategy Lab**, **Risk & Controls**, **Agent Activity**, **Audit Trail**) support Guided and Advanced modes, client drill-downs, paired AEGIS-vs-SAA charts, separated volatility metrics, LangGraph timelines, and SHA-256 audit lineage.

## 4. System Architecture & Technical Approach
A typed `langgraph.graph.StateGraph` (`PortfolioWorkflowState`) enforces strict conditional routing across five agents:
- **Market Intelligence:** Causal (`<= as_of_date`) 5d/20d returns, 20d realized & Garman-Klass volatility, RSI-14, and 60d drawdown (`true_synthetic_regime` stripped prior to entry).
- **Portfolio Allocation:** Combines SAA tier weights with regime tilts (`enable_regime_tilts=True`), solves simplex projection (`scipy.optimize`), and builds SELL/BUY `TradeOrder`s leaving explicit `CASH` weight summing to `1.0`.
- **Risk Management:** Evaluates `60`-day causal asset covariance volatility (`sqrt(w^T Sigma_60 w)`), HHI concentration, and drawdown floor.
- **Compliance & Atomic Execution:** `ComplianceAgent` runs 9 deterministic checks, hashes canonical sorted target weights plus orders (`compute_proposal_fingerprint`), and logs immutable SQLite decisions. `ExecutionAgent` enforces atomic batch commits (`execute_trades_batch_atomically` inside `BEGIN IMMEDIATE`).

## 5. Invariants, Concurrency & Edge Conditions
Verified invariants across `50,400` daily snapshots and `9,104` executed trades: zero unauthorized executions, zero unsuitable trades, zero trade-time compliance breaches, exact cash/holdings/NAV reconciliation (`max_err = $0.000000`), strict non-negative cash (`CHECK (cash_balance >= 0)`), and weight conservation (`max_err = 0.000000`). SQLite triggers protect `compliance_logs` and `workflow_audit_logs`; strict `run_id` partitioning isolates benchmark runs. Adversarial tests verify `NaN`/`Inf` rejection, lookahead immunity, mid-batch rollback, and proposal tampering blocks.

## 6. Empirical Benchmarks & Performance Metrics
Tested on identical `756`-day (`252` warmup + `504` active) synthetic OHLCV bars (`seed=42`, `10` asset proxies + `CASH`): `93 passed`, `0 failed`, `0 skipped` (`154.38s`), local CLI simulation `112.98s` (`45.87s` AEGIS, `52.01s` Static SAA), fresh `docker run` readiness `93.75s` (uncached `docker build` `472.14s`):
- **AEGIS (Regime-Aware):** End AUM `$63,240,665.53`, Total Return `+18.11%` (`+8.68%` ann.), Mean Vol `8.35%`, Sharpe `1.0406`, Worst MDD `-10.67%`, Turnover `4.55x`, Costs `$275,159.54`, Passive Drift `3,179 / 25,200`, Breaches `0`.
- **Static SAA Baseline:** End AUM `$65,583,006.72`, Total Return `+22.48%` (`+10.67%` ann.), Mean Vol `10.12%`, Sharpe `1.0601`, Worst MDD `-14.69%`, Turnover `1.27x`, Costs `$72,309.69`, Passive Drift `5,234 / 25,200`, Breaches `0`.

Static SAA achieved higher raw return in synthetic rallies, while AEGIS reduced volatility (`-1.77 pp`), worst drawdown (`+4.02 pp`), and passive drift excursions.

## 7. Trade-Off Analysis & Scalability Limits
We traded daily tracking tightness (`3,179` passive drift snapshots) for lower turnover cost via `21`-day rebalancing, and traded raw speed for SQLite ACID persistence and SHA-256 auditability. At `10x` scale (`500` clients / `5,040` days), sequential per-client graph invocation and single-writer SQLite `BEGIN IMMEDIATE` locks create `O(clients × cycles)` bottlenecks. Remediation: share causal covariance matrices across clients, parallelize independent client evaluations per date, bulk-insert snapshots, and shard or migrate SQLite to PostgreSQL.


## 8. AI Assistance Audit Log
- **Utilities & Roles:** Antigravity coding agent (Gemini reasoning model) was used under developer supervision for modular scaffolding, pytest/Streamlit test generation, Plotly chart styling, and documentation drafting, verified deterministically via automated tests and browser inspection.
- **Concrete Defect Diagnosed & Fixed:** During Phase 4 review, the single-trade executor (`execute_trade_atomically`) validated token status per individual order without cryptographically binding the complete approved `AllocationProposal`, leaving a multi-trade partial-execution gap. **Fix:** Added canonical SHA-256 `compute_proposal_fingerprint` / `compute_trade_fingerprint` digests in `ComplianceAgent`, enforced `execute_trades_batch_atomically()` all-or-nothing batch verification in SQLite, and blocked `execute_trade_atomically()` via `allow_proposal_fingerprint=False` for fingerprint-bound logs.