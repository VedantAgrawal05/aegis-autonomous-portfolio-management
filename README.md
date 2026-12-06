# AEGIS – Autonomous Multi-Agent Portfolio Management System

> ### 🚀 Live Demo
>
> **[🚀 Launch Live Demo](https://aegis-autonomous-portfolio-management.onrender.com/)**
>
> *Hosted on Render using a strictly read-only synthetic portfolio simulation.*

## A. Project Overview

- **Project Name:** AEGIS – Autonomous Multi-Agent Portfolio Management System
- **Submitted By:** Vedant Agrawal
- **Registration Number:** `23BCE1483`
- **University:** VIT Chennai

### Problem Addressed
Automated wealth-management workflows must allocate portfolios continuously across heterogeneous client mandates while guaranteeing hard regulatory and suitability boundaries. Purely heuristic or unconstrained allocators risk recommending restricted securities, exceeding concentration ceilings, over-spending available cash, executing duplicate trades, or leaking future market data.

### What AEGIS Does
AEGIS is a deterministic, strictly causal multi-agent portfolio management simulation and governance platform. It manages **50 distinct client accounts** (`Conservative`, `Moderate`, and `Aggressive`) across a **504-trading-day** (`2`-year) evaluation horizon preceded by a **252-day** warmup period (`756` synthetic trading days total). Every scheduled rebalance passes sequentially through five coordinated LangGraph agents enforcing mathematical constraint projection, independent risk verification, cryptographic compliance authorization, and atomic SQLite settlement.

---

## B. Key Features

- **Autonomous Portfolio Management:** Periodic 21-trading-day portfolio reviews across 50 isolated client mandates totaling `$53,545,000.00` initial capital.
- **Multi-Agent Orchestration:** Typed `LangGraph` `StateGraph` (`PortfolioWorkflowState`) coordinating sequential decision nodes and conditional rejection routing.
- **Market Regime Intelligence:** Strictly causal (`<= as_of_date`) multi-asset feature pipeline and four-regime classification without future-data leakage.
- **Risk-Aware Allocation:** Strategic Asset Allocation (SAA) baselines combined with causal regime tilts and exact simplex constraint projection.
- **Independent Risk & Compliance Validation:** Dual pre-execution safety barriers validating 60-day causal covariance volatility, drawdown floors, suitability, cash sufficiency, and duplicate trade prevention.
- **Atomic Execution:** Single-use token consumption, canonical SHA-256 proposal/trade fingerprint verification, and all-or-nothing SQLite transaction commits.
- **Portfolio Simulation & Benchmark Comparison:** Controlled paired comparison (`AEGIS` vs. `STATIC_SAA`) on identical OHLCV paths and client rules, plus daily between-rebalance passive exposure-drift tracking (`0.1 pp` tolerance).
- **Governance, Audit Trail & Dashboard:** Institutional light-mode Streamlit + Plotly dashboard connected via strict read-only SQLite URI (`?mode=ro`).

---

## C. System Architecture

AEGIS organizes execution around five single-responsibility agents coordinated by `build_portfolio_graph()` in [`src/agents/graph.py`](src/agents/graph.py):

1. **Market Intelligence Agent (`src/agents/market_intelligence.py`):** Evaluates trailing OHLCV history strictly up to `as_of_date` (5d/20d returns, 20d volatility, Garman-Klass volatility, RSI-14, 60d drawdown) and emits a structured `MarketInsight` across four regimes.
2. **Portfolio Allocation Agent (`src/agents/portfolio_allocation.py`):** Computes target portfolio weights (SAA + optional regime tilt), projects weights onto client feasibility constraints (`src/core/allocation_constraints.py`), and generates candidate BUY/SELL `TradeOrder`s summing cleanly with `CASH` to `1.0`.
3. **Risk Management Agent (`src/agents/risk_management.py`):** Independently computes post-trade exposures, Herfindahl concentration (`HHI`), 60-day causal covariance annualized volatility, component risk contributions, and portfolio drawdown against client-specific ceilings.
4. **Compliance Agent (`src/agents/compliance.py`):** Hard deterministic gate requiring prior `RiskAssessment` approval; evaluates 9 rule checks, persists an immutable row in `compliance_logs`, computes SHA-256 `proposal_fingerprint` and per-trade `trade_fingerprints`, and issues a single-use `CMP-...` token.
5. **Atomic Execution Agent (`src/agents/execution.py`):** Verifies the database compliance record, token freshness, and full proposal/trade SHA-256 digests before executing all orders atomically inside SQLite (`5 bps` fee + `5 bps` slippage per trade).

```mermaid
flowchart TD
    MKT["Market Intelligence Agent<br/>Causal OHLCV <= as_of_date"] -->|"MarketInsight"| ALLOC["Portfolio Allocation Agent<br/>SAA +/- Regime Tilt + Projection"]
    ALLOC -->|"AllocationProposal + Trades"| RISK["Risk Management Agent<br/>60d Covariance, DD & Limits"]
    RISK -->|"approved = True"| COMP["Compliance Agent<br/>9 Checks + SHA-256 + Token"]
    RISK -->|"approved = False"| REJ["Rejection Audit Node<br/>Immutable Log (0 Trades)"]
    COMP -->|"APPROVED"| EXEC["Atomic Execution Agent<br/>Token + Fingerprint + Batch Commit"]
    COMP -->|"REJECTED"| REJ
    EXEC -->|"EXECUTED / NO_TRADES"| OK["Success Audit Node<br/>Workflow Audit Log"]
    EXEC -->|"EXECUTION_FAILED"| REJ
    COMP -.->|"Immutable Write"| DB[("SQLite Ledger<br/>Triggers Block Mutations")]
    EXEC -.->|"Atomic Commit"| DB
    OK -.->|"Immutable Audit"| DB
    REJ -.->|"Immutable Audit"| DB
    DB -->|"URI ?mode=ro + query_only=ON"| UI["Streamlit Read-Only Dashboard"]
```

---

## D. Execution and Safety Design

- **Independent Pre-Trade Gates:** Allocation, Risk Management, and Compliance run as decoupled validators; Compliance independently blocks proposals missing a matching approved `RiskAssessment`.
- **Client Suitability & Limits:** Mandates restrict unpermitted/restricted symbols per tier (`Conservative`: risky `<= 35%`, single asset `18%–20%`, min cash `10%–15%`, vol `<= 10%`, DD `>= -8%`; `Moderate`: risky `<= 65%`, single `22%–25%`, min cash `5%–7%`, vol `<= 16%`, DD `>= -15%`; `Aggressive`: risky `<= 90%`, single `25%–30%`, min cash `2%–4%`, vol `<= 26%`, DD `>= -25%`).
- **SHA-256 Fingerprints & Single-Use Tokens:** `compute_proposal_fingerprint()` binds sorted target weights and all proposed trades into a 64-character SHA-256 digest; `execute_trades_batch_atomically()` atomically consumes the `CMP-...` token inside the SQLite `BEGIN IMMEDIATE` transaction while `execute_trade_atomically()` blocks partial single-order bypasses for fingerprint-bound logs.
- **Immutable Audits & Read-Only UI:** SQLite `BEFORE UPDATE` / `BEFORE DELETE` triggers protect `compliance_logs` and `workflow_audit_logs`. The Streamlit UI connects strictly via `?mode=ro` and `PRAGMA query_only = ON`.

---

## E. Simulation Methodology

> **Synthetic Data Disclaimer:** All historical simulation bars, returns, and benchmark comparisons in AEGIS rely strictly on **offline synthetic market data** (`datasets/market_prices.csv`). They do not reflect real historical asset prices or live-trading guarantees.

- **Horizon:** `756` synthetic trading days (`seed=42`) split into `252` causal warmup days and `504` simulation days (`2023-12-20` to `2025-11-24`).
- **Universe:** `10` asset proxies (`SHY`, `IEF`, `TLT`, `SPY`, `EFA`, `QQQ`, `IWM`, `GLD`, `DBC`, `BTC_PROXY`) plus `CASH` (`$1.00`), generated via a 4-state Markov-switching regime model (`Low-Vol Calm`, `Normal`, `Elevated Volatility`, `High-Vol Stress`). Ground-truth regime columns are stripped prior to simulation.
- **Cohort & Cadence:** `50` mandates (`18` Conservative, `20` Moderate, `12` Aggressive; `$53.545M` total initial capital) rebalanced on a deterministic `21`-trading-day cycle (`24` cycles/client = `1,200` workflows per strategy).
- **Linear Costs & Benchmark:** `5 bps` commission + `5 bps` slippage (`10 bps` one-way, `~20 bps` round-trip) applied equally to **AEGIS** (dynamic regime tilts) and **Static SAA** (fixed SAA weights).
- **Daily Drift Monitoring:** Market-driven weight excursions between scheduled rebalances are tracked separately at `0.1 pp` tolerance across single-asset, total-risky, and minimum-cash limits (`compute_exposure_drift_summary()`).

---

## F. Technology Stack

Pinned in [`requirements.txt`](requirements.txt) (Python `3.13.0`):

- `langgraph==1.2.25` — Typed multi-agent `StateGraph` orchestration
- `pydantic==2.14.4` — Domain models, finite numeric checks, and invariants
- `pandas==3.1.2` & `numpy==2.5.5` — Vectorized time-series features and covariance math
- `scipy==1.18.1` & `scikit-learn==1.9.1` — Constraint projection and optional causal GMM regime detectors
- `streamlit==1.68.0` & `plotly==7.2.0` — Read-only wealth-management UI (`6` workspaces)
- `pytest==9.2.0` — Automated invariant, unit, integration, and `AppTest` UI suite
- `sqlite3` (Python standard library) — Atomic transactions and immutable audit triggers

---

## G. Project Structure

```text
aegis/
├── .dockerignore
├── .gitignore
├── .streamlit/config.toml
├── Dockerfile
├── README.md
├── SUBMISSION.md
├── app.py
├── docker-entrypoint.sh
├── pytest.ini
├── requirements.txt
├── datasets/
│   ├── README.md
│   ├── generate_synthetic_market.py
│   └── market_prices.csv
├── docs/
│   ├── architecture.md
│   ├── empirical_invariant_verification.md
│   ├── risk_and_compliance.md
│   ├── simulation_methodology.md
│   └── testing_and_reproducibility.md
├── src/
│   ├── agents/       # market_intelligence, portfolio_allocation, risk_management, compliance, execution, graph
│   ├── core/         # config, allocation_constraints
│   ├── data/         # client_seeder, database, market_loader
│   ├── models/       # assets, catalog, domain
│   ├── services/     # regime_adapter
│   ├── simulation/   # cli, engine, metrics
│   ├── ui/           # components, data_service, design_system, layout, styles, terminology, views/
│   └── utils/        # finance_math
└── tests/            # 9 modular pytest suites covering all invariants and UI views
```

---

## H. Installation and Execution

### Option 1: Docker One-Command Run (Recommended Deliverable Route)

```bash
docker build -t aegis .
docker run --rm -p 8501:8501 aegis
```

The container automatically generates `AEGIS_DB_PATH` (`/app/data/aegis_portfolio.db`, isolated from source files) on first launch and serves the read-only Streamlit dashboard at `http://localhost:8501`.

**Verified Docker & Execution Timing Breakdown** *(base image `python:3.13-slim` downloaded cleanly and image built without disabling TLS verification or weakening container security)*:
- **Cold Docker Build (`docker build -t aegis .`):** `472.14s` (`7m 52.14s`; `exit code 0`, `1.25 GB` non-root `aegis` image with `1.52 MB` context) — exceeds 3 minutes on uncached wheel downloads.
- **Fresh Container Execution (`docker run --rm -p 8501:8501 aegis`):** **`93.75s`** (`1m 33.75s` from container start through cold DB generation to Streamlit health-ready) — satisfies the 3-minute end-to-end `docker run` execution window once the image is built.
- **Local Simulation CLI (`python -m src.simulation.cli`):** **`112.98s`** (`1m 52.98s` for both 50-client × 504-day strategies) — within 3 minutes *(note: combined uncached build + startup takes `565.89s`)*.
- **Health & HTTP Readiness:** `/_stcore/health` returned **`200 OK`** (`ok`); `/` returned HTTP **`200`**
- **In-Container Simulation Database:** Fresh `/app/data/aegis_portfolio.db` (`38 MB`) generated inside the container; **AEGIS** (`42.05s`, `5,461` trades, `$63,240,665.53`) and **Static SAA** (`40.28s`, `3,643` trades, `$65,583,006.72`) both completed with **`0` compliance breaches**

### Option 2: Local Python Setup (Verified End-to-End)

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1  (Linux/macOS: source .venv/bin/activate)
pip install --no-cache-dir -r requirements.txt

# Generate 50-client x 504-day AEGIS & Static SAA runs (measured: 112.98s)
python -m src.simulation.cli

# Launch read-only Streamlit dashboard (http://localhost:8501)
streamlit run app.py

# Run complete automated test suite
python -B -m pytest tests -p no:cacheprovider -v
```

---

## I. Testing and Validation

- **Command:** `python -B -m pytest tests -p no:cacheprovider -v`
- **Measured Result:** **`93 passed`**, `0 failed`, `0 skipped` in **`154.38s` (`2m 34s`)** across all 9 test modules.
- **Measured Execution Intervals:** Cold `docker build`: `472.14s`; Fresh `docker run --rm -p 8501:8501 aegis` (cold simulation + UI ready): `93.75s`; Local simulation CLI (`python -m src.simulation.cli`): `112.98s`.
- **Verified Invariants Across `50,400` Snapshots & `9,104` Executed Trades:**
  - `0` unauthorized executed trades; `0` unsuitable trades executed; `0` trade-time compliance breaches
  - Exact `$0.000000` max error across cash reconciliation, quantity reconstruction, daily NAV reconciliation, and portfolio weight sums
  - `0` SHA-256 proposal/trade fingerprint mismatches; minimum cash balance `$9,488.11` (`Static SAA`) and `$9,759.04` (`AEGIS`)
  - Strictly causal slicing (`0` future leakage) and repeatable identical Ending AUMs across fresh runs

Detailed verification matrices reside in [`docs/empirical_invariant_verification.md`](docs/empirical_invariant_verification.md) and [`docs/testing_and_reproducibility.md`](docs/testing_and_reproducibility.md).

---

## J. Simulation Results (50 Clients × 504 Trading Days)

| Strategy | Initial AUM | Ending AUM | Total Return | Ann. Return | Mean Vol | Sharpe | Worst MDD | Mean Turnover | Tx Costs | Executed Trades | Breaches |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **AEGIS (Regime-Aware)** | `$53,545,000.00` | `$63,240,665.53` | `+18.11%` | `+8.68%` | `8.35%` | `1.0406` | `-10.67%` | `4.55x` | `$275,159.54` | `5,461` | `0` |
| **Static SAA Benchmark** | `$53,545,000.00` | `$65,583,006.72` | `+22.48%` | `+10.67%` | `10.12%` | `1.0601` | `-14.69%` | `1.27x` | `$72,309.69` | `3,643` | `0` |

**Honest Benchmark Interpretation:** Under the synthetic dataset, **Static SAA** generated higher cumulative and annualized return (`+22.48%` vs. `+18.11%`) and lower transaction costs (`$72,309.69` vs. `$275,159.54`) because sustained equity advances rewarded static exposure without defensive whipsaw. **AEGIS** delivered lower annualized volatility (`8.35%` vs. `10.12%`, `-1.77 pp`), materially shallower worst-client drawdown (`-10.67%` vs. `-14.69%`, `+4.02 pp`), and fewer passive drift snapshots (`3,179` vs. `5,234`).

---

## K. Limitations

- **Synthetic Data Only:** `market_prices.csv` is synthetically generated and does not capture real market microstructure, regime non-stationarity, dividends, or tax drag.
- **No Live Brokerage Integration:** All execution is simulated deterministically in local SQLite (`?mode=ro` dashboard).
- **Linear Execution Cost Model:** Fixed `10 bps` one-way transaction cost omits bid-ask spread expansion during liquidity crises and market impact scaling.
- **Between-Rebalance Passive Drift:** Because portfolios trade on a scheduled 21-day cadence without continuous intraday rebalancing, passive market appreciation caused `3,179 / 25,200` (AEGIS) and `5,234 / 25,200` (Static SAA) snapshot instances outside mandate thresholds beyond `0.1 pp` tolerance (monitored separately from trade-time compliance).

---

## L. Submission Information

- **Challenge Problem:** Problem Statement 5 – Autonomous Portfolio Management System (Yubi Engineering Campus Challenge)
- **Candidate:** Vedant Agrawal (`23BCE1483`) — VIT Chennai
- **Submission Write-Up:** [`SUBMISSION.md`](SUBMISSION.md)
