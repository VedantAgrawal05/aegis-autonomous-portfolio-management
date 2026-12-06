# AEGIS Synthetic Offline Market Dataset

> **IMPORTANT DISCLAIMER:** `market_prices.csv` contains **100% synthetic simulated market data**. It does **not** represent real historical prices or actual investment performance, and must never be presented as live or historical financial returns.

## Generation Methodology

- **Generator Script:** `datasets/generate_synthetic_market.py`
- **Random Seed:** `42` (fully deterministic and reproducible)
- **Horizon:** **756 business days**
  - **Days 1–252 (1 year):** Warmup history used for strictly causal rolling indicators and percentile/model calibration.
  - **Days 253–756 (2 years):** Active portfolio simulation horizon.
- **Asset Universe (10 Investable Proxies):**
  - Fixed Income: `SHY`, `IEF`, `TLT`
  - Equities: `SPY`, `EFA`, `QQQ`, `IWM`
  - Real Assets: `GLD`, `DBC`
  - Alternative: `BTC_PROXY`
  *(Note: `CASH` is modeled separately at constant `$1.00` USD.)*
- **Stochastic Process:**
  - A 4-state **Markov-switching chain** (`0: Low-Vol Calm / Expansion`, `1: Normal / Steady`, `2: Elevated Volatility / Caution`, `3: High-Vol Stress / Defensive`) governs daily drift, volatility, and cross-asset correlations.
  - Daily correlated log-returns are sampled via Cholesky decomposition of regime-specific positive-definite correlation matrices (including equity-equity contagion and Treasury/Gold flight-to-safety behavior during stress).
  - Intraday `open`, `high`, `low`, `close`, and `volume` are constructed consistently around daily close prices (`0 < low <= open, close <= high`).
- **No Lookahead Usage:**
  - Although `true_synthetic_regime` is recorded in the CSV for diagnostic comparison/validation, the **Market Intelligence Agent** and regime detectors **never read** `true_synthetic_regime` and operate strictly on OHLCV bars `<= as_of_date`.
