# Empirical Invariant Verification Report

This report records the empirical verification results obtained from deterministic end-to-end execution of the 50-client × 504-trading-day AEGIS and Static SAA simulation on `datasets/market_prices.csv` (`seed=42`, `cli` wall-clock runtime `112.98s`).

## Measured Invariant Verification Summary

| # | Mandatory System Invariant | Empirical Measurement (`AEGIS` / `STATIC_SAA`) | Status | Enforcement Mechanism & Automated Tests |
|---|---|---|---|---|
| 1 | **Zero unauthorized executed trades** | `0 / 5,461` (`AEGIS`), `0 / 3,643` (`STATIC_SAA`) | **PASS** | `ExecutionAgent` + DB `execute_trades_batch_atomically` require valid unused `CMP-...` token (`test_execution_cannot_be_invoked_without_approval_and_blocks_bad_tokens`) |
| 2 | **Zero unsuitable trades executed** | `0 / 5,461` (`AEGIS`), `0 / 3,643` (`STATIC_SAA`) | **PASS** | Allocation projection + `RiskManagementAgent` + `ComplianceAgent` suitability checks (`test_risk_agent_rejects_unpermitted_and_restricted_assets_independently`) |
| 3 | **Zero trade-time compliance breaches** | `0` breaches across `2,400` total workflow cycles (`1,200` per run) | **PASS** | Hard 9-check `ComplianceAgent` gate prior to execution (`test_compliance_rejects_insufficient_cash_holdings_and_suitability`) |
| 4 | **Exact cash & holdings reconciliation** | `max_cash_recon_err = $0.000000`, `max_qty_err = 0.000000` across all `100` client-run accounts | **PASS** | Initial capital + executed `cash_impact` & quantity deltas match final snapshots (`test_execute_trade_atomically_average_cost_basis_and_sell_deletion`) |
| 5 | **Exact NAV reconciliation** | `max_nav_err = $0.000000` across all `50,400` snapshots (`25,200 × 2`) | **PASS** | `check_snapshot_invariants()` enforces `|cash_balance + holdings_value - total_nav| <= 1e-2` (`test_full_504_day_50_client_simulation_and_benchmark_comparison`) |
| 6 | **Allocation weights sum to `100%`** | `max_weight_sum_err = 0.000000` across all `50,400` snapshots | **PASS** | Explicit `CASH` weight included in every `AllocationProposal` & `PortfolioSnapshot` (`test_allocation_proposal_requires_weights_sum_to_one_with_cash`) |
| 7 | **Zero negative cash balances** | `min_cash = $9,759.04` (`AEGIS`), `$9,488.11` (`STATIC_SAA`) | **PASS** | SQLite `CHECK (cash_balance >= 0)` + Pydantic `FiniteFloat` + `AVAILABLE_CASH` gate (`test_client_account_isolation_and_non_negative_constraints`) |
| 8 | **Valid client asset permissions** | `0` suitability or restricted-asset violations across `50,400` snapshots | **PASS** | `ClientProfile` model validator + `ComplianceAgent` + `check_snapshot_invariants()` (`test_restricted_and_narrow_permitted_universe_respected`) |
| 9 | **Valid token & SHA-256 fingerprint binding** | `0` mismatches across all `9,104` executed trades & `2,400` `64`-char SHA-256 proposal digests | **PASS** | `compute_proposal_fingerprint` + `compute_trade_fingerprint` re-verified at commit (`test_proposal_fingerprint_blocks_tampering_and_permits_unchanged`) |
| 10 | **Atomic batch rollback behavior** | Full rollback verified under simulated mid-batch fault | **PASS** | Single SQLite `BEGIN IMMEDIATE` transaction rolls back all prior orders in failed batch (`test_atomic_batch_rollback_when_second_trade_fails`) |
| 11 | **Database run isolation** | Zero cross-run mixing in snapshots, trades, compliance logs, or UI analytics | **PASS** | Mandatory `run_id` scoping + duplicate `run_id` rejection (`test_deterministic_reruns_and_database_run_isolation`) |
| 12 | **Deterministic reproducible results** | Two independent CLI runs produced identical Ending AUM (`$63,240,665.53` / `$65,583,006.72`) | **PASS** | Seeded RNGs (`seed=42`) & deterministic linear algebra (`test_determinism_causality_and_no_input_mutation`) |
| 13 | **Zero future market data leakage** | Identical outputs when future rows `> as_of_date` are truncated or perturbed | **PASS** | `get_causal_market_slice(..., drop_true_regime_labels=True)` enforced at entry (`test_simulation_zero_lookahead_bias`) |

## Passive Between-Rebalance Drift (Monitored Separately)

Using `EXPOSURE_DRIFT_TOLERANCE = 0.001` (`0.1` percentage points):

- **AEGIS:** `3,179 / 25,200` daily snapshots exceeded passive limits (`2,899` single-asset, `70` total risky, `246` cash reserve shortfalls).
- **Static SAA:** `5,234 / 25,200` daily snapshots exceeded passive limits (`4,647` single-asset, `139` total risky, `590` cash reserve shortfalls).
- **Interpretation:** These excursions occur solely from daily asset price movements between scheduled `21`-day rebalances (`0` executed trades involved). Every scheduled rebalance independently passes all trade-time compliance and exposure constraints.
