# Alpha Research & Backtesting on NSE Equities

Research pipeline for three equity alpha signals on Nifty 50 stocks: momentum, mean reversion and a
volume-based signal. It includes a vectorised backtester with next-day execution and transaction costs,
train/test validation, signal combination, benchmark comparison, a turnover-reduction v2, and a live Streamlit dashboard.

**Headline finding:** the mean-reversion, volume and combined signals have statistically significant out-of-sample predictive power, but daily trading costs remove the edge. Smoothing and slower rebalancing cut turnover by about 80%, yet the strategy is still not profitable at 10 bps.

## Run
```bash
pip install -r requirements.txt
python main.py                      # v1: downloads data via yfinance, caches to data/, writes results/
python main_v2.py                   # v2: lower turnover + Newey-West statistics, writes results/v2/
python tests.py                     # 23 sanity checks (no internet needed)
python -m streamlit run app.py      # live interactive dashboard
python main.py --synthetic          # smoke test on fake data (results are meaningless)
```

## Data
44 Nifty 50 constituents (2 dropped for missing data) + `^NSEI` benchmark, daily adjusted close and volume, 2015-2025 (Yahoo Finance).
Stocks with more than 10% missing prices are dropped; gaps of up to 5 days are forward-filled.

## Signals (all cross-sectionally z-scored daily)
| Signal | Definition | Economic rationale |
|---|---|---|
| Momentum 12-1 | return from t-252 to t-21 | Under-reaction and herding make winners keep winning; skipping the last month avoids short-term reversal |
| Mean reversion | -(price - rolling mean) / rolling std | Temporary liquidity-driven price pressure reverses |
| Volume | -(5d return) x (volume / rolling avg volume) | High-volume moves are often noise or liquidity trades that reverse |
| Combined | equal-weight average of the three z-scores | Low correlation between signals gives diversification |

## Method
- **No lookahead:** signal at close *t*, trade at close *t+1*, earn the day *t+2* return (`EXEC_LAG = 2`).
- **Costs:** 10 bps per unit of turnover (configurable), with a cost-sensitivity table.
- **Portfolios:** (a) dollar-neutral long-short, weights proportional to the demeaned signal;
  (b) long-only top quintile, equal weight (shorting single stocks in the Indian cash market is restricted).
- **Validation:** parameters are chosen on **train (2015-2021) only**; **test (2022-2025)** is reported separately.
- **Metrics:** Sharpe, CAGR, volatility, max drawdown, annualised turnover, Information Coefficient (daily Spearman) and its t-stat.

## Results

**Setup:** 44 Nifty 50 stocks, 2015-2025. Parameters chosen on 2015-2021 (train) only; 2022-2025 is the out-of-sample test. Next-day execution, 10 bps cost.

**v1 (daily rebalancing), long-short, net of costs, test period**

| Signal | Sharpe | IC | IC t-stat (Newey-West) | Turnover (x/yr) |
|---|---|---|---|---|
| Momentum | -0.80 | 0.000 | 0.01 | 29 |
| Mean reversion | -0.53 | 0.017 | 2.62 | 83 |
| Volume | -1.12 | 0.021 | 3.28 | 208 |
| Combined | -0.98 | 0.017 | 2.66 | 126 |

**Benchmarks (test period Sharpe):** Nifty 50 0.83, equal-weight universe 1.27. Long-only combined (v1): 0.46.

**Findings**
- Mean-reversion, volume and combined signals kept statistically significant out-of-sample IC. Momentum worked in train (IC t = 2.7) but not in test (IC about 0).
- Daily rebalancing produces about 126x annual turnover for the combined signal, so transaction costs remove the edge: test Sharpe is +0.65 at 0 bps but -0.98 at 10 bps.

## v2: Turnover reduction and corrected statistics
`python main_v2.py` (reuses the cached data) compares v1 (daily, unsmoothed) with v2.
- **Why:** v1 showed positive out-of-sample IC but about 126x annual turnover, which cost more than the edge.
- **Changes:** signals are averaged over the last N days (`signals.smooth`), and targets are updated only every K days (`backtest.rebalance`).
  N in {1,5,10} and K in {1,5,10} are chosen on **train only** (2015-2021) by the combined long-short net Sharpe, then reported on test.
- **Statistics:** IC t-stats use Newey-West standard errors, because daily ICs are autocorrelated and the naive t-stat is too optimistic.
- **Outputs:** `results/v2/results_v1_vs_v2.csv`, `tuning_v2_train_only.csv`, `cost_sensitivity_v1_vs_v2.csv`, `v1_vs_v2.png`.
- **Caveat:** the chosen 10-day rebalance sits at the edge of the grid, so a longer window might do better. The grid was not extended after looking at test results.

### v2 results

**v2 settings:** signals smoothed over 5 days, rebalanced every 10 days. Both chosen on train data only.

| Signal (test, long-short, net 10 bps) | v1 Sharpe | v2 Sharpe | v2 IC | v2 IC t (Newey-West) | v1 turnover | v2 turnover |
|---|---|---|---|---|---|---|
| Momentum | -0.80 | -0.53 | -0.001 | -0.15 | 29x | 9x |
| Mean reversion | -0.53 | +0.24 | 0.015 | 2.31 | 83x | 23x |
| Volume | -1.12 | -0.22 | 0.024 | 3.77 | 208x | 38x |
| Combined | -0.98 | -0.23 | 0.019 | 2.89 | 126x | 27x |

**Cost sensitivity (combined, long-short, test Sharpe)**

| Cost | 0 bps | 5 bps | 10 bps | 20 bps |
|---|---|---|---|---|
| v1 | 0.65 | -0.16 | -0.98 | -2.60 |
| v2 | 0.17 | -0.03 | -0.23 | -0.63 |

**Findings**
- Smoothing and slower rebalancing cut turnover by about 80% (126x to 27x) and improved the test Sharpe from -0.98 to -0.23.
- The strategy is still not profitable at 10 bps. The break-even cost is about 5 bps.
- Long-only combined (v2) has a test Sharpe of 0.83, equal to the Nifty 50 (0.83), with higher volatility and a deeper drawdown (-25% vs -16%).
- Newey-West t-stats stayed close to the naive ones, so the significance of the IC holds after correcting for autocorrelation.

## Live app
```bash
python -m streamlit run app.py
```
Interactive dashboard: change signals, parameters, smoothing, rebalancing, cost and portfolio type, and see equity curves,
drawdowns, cost sensitivity, per-signal stats and a train-only tuning grid update live. Run `python main.py` once first so real data is cached.

## Tests
`python tests.py` runs 23 sanity checks (no internet needed): signals are causal (changing future prices does not change past signals),
a perfect-foresight signal is detected with IC = 1 while a stale one gives IC about 0, random signals show no edge, weights are
dollar-neutral / fully invested, turnover and costs are accounted correctly, and the metrics match hand-calculated values.

## Limitations
- **Survivorship bias:** uses today's Nifty 50 members, which flatters results. The equal-weight universe clearly outgrows the index itself over the sample.
- **Overfitting risk:** small parameter grid, but still some selection; the test period is short (about 4 years).
- **Simple cost model:** flat bps, no slippage, market impact, or capacity limits.
- Weights drift between rebalances is ignored.
- Risk-free rate assumed 0 in Sharpe.
- Yahoo data can have errors and adjustment issues.
- Not investment advice; this is an academic research project.