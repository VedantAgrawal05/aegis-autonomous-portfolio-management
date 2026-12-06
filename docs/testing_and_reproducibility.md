# Testing & Reproducibility Guide

## Pinned Environment & Clean Installation

Exact dependencies are pinned in `requirements.txt` (verified on Python `3.13.0` with `pip check` reporting `No broken requirements found.`):

- `langgraph==1.2.25`
- `numpy==2.5.5`
- `pandas==3.1.2`
- `plotly==7.2.0`
- `pydantic==2.14.4`
- `pytest==9.2.0`
- `scikit-learn==1.9.1`
- `scipy==1.18.1`
- `streamlit==1.68.0`

Fresh virtual environment verification (`python -m venv ... && pip install --no-cache-dir -r requirements.txt`) resolved and installed all pinned packages cleanly from scratch with zero dependency conflicts.

## Automated Test Suite Breakdown (`93` Tests)

Run all unit, integration, adversarial, invariant, and Streamlit UI tests (latest verified run: **`93 passed`**, `0 failed`, `0 skipped` in **`154.38s`**):

```bash
python -B -m pytest tests -p no:cacheprovider -v
```

| Test Module | Focus Areas Verified |
|---|---|
| `tests/test_models.py` | Pydantic domain invariants, `CASH` weight sum conservation, finite numerical guards (`NaN`/`Inf`), client suitability & restriction rules, SHA-256 fingerprint determinism. |
| `tests/test_client_seeder.py` | Deterministic `seed=42` generation of `50` unique client mandates (`18` Conservative, `20` Moderate, `12` Aggressive) within tier boundaries. |
| `tests/test_database.py` | Schema & non-negative constraints, immutable audit triggers, duplicate `trade_id` rejection, atomic commit/rollback, single-use compliance token & proposal-fingerprint enforcement. |
| `tests/test_market_data.py` | Frozen `datasets/market_prices.csv` integrity (`756` days × `10` symbols), synthetic bar validation, strict causal slicing (`<= as_of_date`). |
| `tests/test_market_intelligence.py` | Zero lookahead leakage across regime detectors, semantic stress ordering, crisis probability alignment, edge-case guards. |
| `tests/test_allocation_and_risk.py` | Multi-regime allocation monotonicity, constraint projection onto feasible simplex, 60d causal covariance & Euler risk contributions, independent Risk Agent rejections. |
| `tests/test_compliance_execution_graph.py` | LangGraph conditional routing, compliance prerequisite/tampering rejection (`proposal_fingerprint`), atomic batch rollback on mid-batch failure, audit immutability. |
| `tests/test_simulation_engine.py` | Full `50`-client × `504`-day simulation & benchmark comparison, deterministic repeatability, `run_id` isolation, zero lookahead bias, drawdown gating/recovery, passive `0.1 pp` drift vs. compliance separation. |
| `tests/test_ui_dashboard.py` | Missing/empty DB handling, read-only SQLite URI (`?mode=ro`) write-blocking, `AppTest` navigation across all 6 workspaces (`Overview`, `Portfolios`, `Strategy Lab`, `Risk & Controls`, `Agent Activity`, `Audit Trail`), search/filter/sort controls, Guided/Advanced modes, and zero DB mutations. |

## Reproducible Docker Execution Verification

Once `python:3.13-slim` was downloaded to the local Docker daemon, the full image build and cold container execution passed with strict TLS verification and container security preserved (non-root `aegis` user, isolated `/app/data/aegis_portfolio.db`):

```bash
docker build -t aegis .
docker run --rm -p 8501:8501 aegis
```

- **Measured Cold Docker Build Time (`docker build -t aegis .`):** **`472.14s`** (`exit code 0`, `1.25 GB` image, `1.52 MB` build context via `.dockerignore`; uncached build alone exceeds 3 minutes due to downloading/installing pinned Linux wheels).
- **Measured Fresh Container Startup (`docker run --rm -p 8501:8501 aegis`, Start → Streamlit Health Ready):** **`93.75s`** (`< 180s` 3-minute execution window on the built container; combined uncached build + start takes `565.89s`).
- **Measured Local Simulation CLI (`python -m src.simulation.cli`):** **`112.98s`** (`< 180s`).
- **HTTP Verification:** `/_stcore/health` returned **`200 OK`** (`ok`); root `/` returned HTTP **`200`**
- **In-Container Database Seeding:** Fresh `/app/data/aegis_portfolio.db` (`38 MB`) generated cleanly (`AEGIS` `42.05s` & `Static SAA` `40.28s`; both `COMPLETED` with **`0` compliance breaches**).

## Reproducible Local Execution Workflow

```bash
# 1. Populate deterministic offline simulation database (~113s host CLI for both 50-client x 504-day runs)
python -m src.simulation.cli

# 2. Launch the read-only Streamlit dashboard
streamlit run app.py
```

All simulation inputs (`datasets/market_prices.csv`, `seed=42`) are self-contained inside the repository with zero external API keys, live feeds, or paid LLM dependencies.
