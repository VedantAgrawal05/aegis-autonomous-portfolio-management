# AEGIS Simulation Methodology & Benchmark Design

> **Synthetic Data Notice:** All asset price bars, returns, client accounts, and benchmark simulations in AEGIS use **100% synthetic offline market data** (`datasets/market_prices.csv`). Results do not represent real-market historical performance or future profitability guarantees.

## Market Universe & Horizon

Generated deterministically via `datasets/generate_synthetic_market.py` (`seed=42`):

- **Total Trading Days:** `756` business days
  - **Warmup Window (`Days 1–252`):** Reserved exclusively for strictly causal rolling feature calibration (20d returns/volatility, 60d drawdown/covariance, percentile ranking).
  - **Evaluation Window (`Days 253–756`):** `504` active trading days (2 simulated investment years, `2023-12-20` through `2025-11-24`).
- **Four Synthetic Market Regimes:** Governed by a Markov-switching process across `Low-Vol Calm / Expansion` (`0`), `Normal / Steady` (`1`), `Elevated Volatility / Caution` (`2`), and `High-Vol Stress / Defensive` (`3`). Although `true_synthetic_regime` exists in the CSV for validation diagnostics, `validate_market_dataframe()` / `SimulationEngine` strips true regime columns before passing `causal_base` into any agent (`zero lookahead leakage`).
- **Investable Asset Universe (`10` ETF Proxies + `CASH`):**
  - Fixed Income: `SHY`, `IEF`, `TLT`
  - Equities: `SPY`, `EFA`, `QQQ`, `IWM`
  - Real Assets: `GLD`, `DBC`
  - Alternative: `BTC_PROXY` (`Aggressive` mandates only)
  - Cash Reserve: `CASH` (`$1.00` constant unit price)

## Simulated Client Cohort (`50` Accounts)

Generated deterministically by `generate_50_clients(seed=42)` (`src/data/client_seeder.py`) with `$53,545,000.00` total initial capital across 3 suitability tiers:

- **Conservative (`18` clients):** Capital `$50k–$1.5M`, max single asset `18%–20%`, max risky exposure `35%`, min cash `10%–15%`, max annualized vol `10%`, drawdown floor `-8%`.
- **Moderate (`20` clients):** Capital `$75k–$2.0M`, max single asset `22%–25%`, max risky exposure `65%`, min cash `5%–7%`, max annualized vol `16%`, drawdown floor `-15%`.
- **Aggressive (`12` clients):** Capital `$100k–$2.5M`, max single asset `25%–30%`, max risky exposure `90%`, min cash `2%–4%`, max annualized vol `26%`, drawdown floor `-25%`.

## Rebalancing Cadence, Execution Model & Benchmark Controls

- **Scheduled Rebalance Cadence:** Every `21` trading days (`24` rebalance cycles per client, `1,200` workflow cycles per 50-client run). Daily drift beyond `MIN_WEIGHT_DRIFT_TO_TRADE` (`0.5%` NAV) or `MIN_TRADE_NOTIONAL_USD` (`$100`) filters trivial dust orders at rebalance time.
- **Linear Transaction Cost Model:** Every executed trade incurs **`5 bps` commission (`0.0005`) + `5 bps` slippage (`0.0005`) = `10 bps` (`0.0010`) one-way cost** (approximately `20 bps` across a buy-and-sell round trip).
- **Controlled Benchmark Protocol (`run_benchmark_comparison`):** Both strategies evaluate on identical synthetic OHLCV bars, identical 50 client mandates, identical `21`-day schedules, and identical risk/compliance/execution gates:
  - **`AEGIS` (`enable_regime_tilts=True`):** Applies causal regime-based equity defensive/expansion tilts away from client SAA weights before constraint projection.
  - **`STATIC_SAA` (`enable_regime_tilts=False`):** Holds client strategic asset allocations across regimes without dynamic tilting.

## Measured 50-Client × 504-Day Simulation Results

Measured from fresh deterministic execution (`python -m src.simulation.cli`, CLI total elapsed `112.98s` on host environment):

| Metric | AEGIS (Regime-Aware) | Static SAA Benchmark | Delta (`AEGIS - SAA`) |
|---|---|---|---|
| **Initial AUM** | `$53,545,000.00` | `$53,545,000.00` | `$0.00` |
| **Ending AUM** | `$63,240,665.53` | `$65,583,006.72` | `-$2,342,341.19` |
| **AUM-Weighted Total Return** | `+18.11%` | `+22.48%` | `-4.37 pp` |
| **AUM-Weighted Annualized Return** | `+8.68%` | `+10.67%` | `-1.99 pp` |
| **Mean Annualized Volatility** | `8.35%` | `10.12%` | `-1.77 pp` (lower) |
| **Mean Sharpe Ratio (`rf = 0%`)** | `1.0406` | `1.0601` | `-0.0195` |
| **Worst Client Max Drawdown** | `-10.67%` | `-14.69%` | `+4.02 pp` (shallower) |
| **Mean Client Max Drawdown** | `-6.08%` | `-8.29%` | `+2.21 pp` (shallower) |
| **Mean Gross Turnover** | `4.5460x` | `1.2680x` | `+3.2780x` |
| **Executed Trades / Rejected Trades** | `5,461 / 0` | `3,643 / 0` | `+1,818 / 0` |
| **Total Transaction Costs** | `$275,159.54` | `$72,309.69` | `+$202,849.85` |
| **Trade-Time Compliance Breaches** | `0` | `0` | `0` |
| **Passive Drift Snapshots (`0.1 pp` tol.)** | `3,179 / 25,200` | `5,234 / 25,200` | `-2,055` |

**Honest Trade-Off Assessment:** Static SAA outperformed AEGIS in cumulative return (`+22.48%` vs. `+18.11%`) and incurred lower trading friction (`$72.3k` vs. `$275.2k`) because synthetic bull rallies favored staying statically allocated. Conversely, AEGIS delivered materially lower volatility (`8.35%` vs. `10.12%`), shallower worst-case drawdown (`-10.67%` vs. `-14.69%`), and fewer passive exposure excursions between rebalances (`3,179` vs. `5,234`).
