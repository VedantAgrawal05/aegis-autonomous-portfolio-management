# Risk Controls, Compliance & Execution Integrity

## Multi-Layer Governance Model

AEGIS enforces portfolio safety strictly through deterministic code—never trusting probabilistic heuristics to self-validate limits:

1. **Allocation Projection (`src/core/allocation_constraints.py`):** Projects target weights onto the feasible simplex satisfying permitted assets, non-restricted assets, `max_asset_exposure`, tier-capped `max_risky_exposure`, `min_cash_reserve`, and exact sum `sum(weights) == 1.0`.
2. **Independent Risk Management Gate (`src/agents/risk_management.py`):** Recomputes post-trade exposures, Herfindahl-Hirschman concentration index (`HHI`), 60-day causal covariance annualized portfolio volatility, component Euler risk contributions, and drawdown floor. Any breach triggers `REJECTED_RISK` and prevents compliance evaluation.
3. **Hard Deterministic Compliance Gate (`src/agents/compliance.py`):** Requires an approved, date-matched `RiskAssessment`, then verifies all 9 deterministic checks before persisting an immutable log row and generating a single-use token (`CMP-...`):
   - `CLIENT_AND_DATE_MATCH`
   - `RISK_GATE_PREREQUISITE`
   - `WEIGHT_INVARIANT`
   - `SUITABILITY_AND_PERMISSIONS`
   - `EXPOSURE_LIMITS`
   - `TRADE_VALIDITY_AND_DUPLICATES`
   - `AVAILABLE_HOLDINGS` (for all SELL orders)
   - `AVAILABLE_CASH` (for all BUY orders including fees & slippage)
   - `TRADE_WEIGHT_CONSISTENCY` (verifying post-trade simulated weights stay within limits)

## Cryptographic Fingerprinting & Atomic Settlement

To eliminate partial-batch bypasses or post-approval tampering between compliance sign-off and SQLite settlement:

- **Canonical Proposal Fingerprint (`compute_proposal_fingerprint` in `src/models/domain.py`):** Computes a sorted JSON SHA-256 digest binding `run_id`, `rebalance_id`, `client_id`, `as_of_date`, canonical 8-decimal `target_weights`, and every proposed trade's canonical terms (`trade_id`, `side`, `symbol`, `quantity`, `unit_price`, `notional`, `fee_usd`, `slippage_usd`).
- **Per-Trade Fingerprints (`compute_trade_fingerprint`):** Stored as JSON in `compliance_logs.trade_fingerprints_json`.
- **Single-Use Token & Batch-Only Guard (`src/data/database.py`):**
  - `ComplianceDecision` issues `approval_token = CMP-<16_HEX>` **only** when `approved=True`.
  - Database-level consumption marks `approval_token` used inside the same `BEGIN IMMEDIATE` transaction as execution (`execute_trades_batch_atomically()`).
  - Single-trade helper `execute_trade_atomically()` explicitly rejects any fingerprint-bound compliance record (`allow_proposal_fingerprint=False`), preventing an approved multi-trade rebalance from being partially settled trade-by-trade.
  - Database triggers forbid `UPDATE` or `DELETE` on `compliance_logs` and `workflow_audit_logs`.

## Three Strictly Separated Volatility Definitions

| Measure | Horizon / Formula | Consumer |
|---|---|---|
| **20-Day Trailing Realized Volatility** | Sample std dev of trailing 20 daily portfolio returns `× sqrt(252)` | `PortfolioSnapshot.rolling_volatility` & daily dashboard charts |
| **60-Day Causal Covariance Volatility** | Forward-looking `sqrt(w^T Sigma_60 w)` from trailing 60-day asset covariance `<= as_of_date` | `RiskManagementAgent` pre-trade check & Risk Attribution table |
| **Full-Horizon Realized Volatility** | Sample std dev of all daily portfolio returns over simulated window `× sqrt(252)` | `ClientPerformanceMetrics` & Strategy Lab comparisons |

## Trade-Time Compliance vs. Passive Market Drift

- **Trade-Time Compliance Breaches (`0` across both 504-day strategies):** Triggered only if a proposed trade or rebalance breaches mandate limits, suitability, or authorization rules.
- **Passive Market-Driven Exposure Drift (`0.1 pp` tolerance):** Between `21`-day scheduled rebalances, price appreciation or depreciation naturally shifts weights past `max_asset_exposure`, `max_risky_exposure`, or below `min_cash_reserve` without any new trades (`3,179 / 25,200` snapshots in AEGIS; `5,234 / 25,200` in Static SAA). `compute_exposure_drift_summary()` monitors and reports passive drift separately so market moves are never misclassified as unauthorized trades or compliance failures, while scheduled rebalances bring weights back inside policy limits.
