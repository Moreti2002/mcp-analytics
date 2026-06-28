# mcp-analytics — the Cálculo layer of Finance Brain

A small, **honest** quant library for cointegration-based pairs trading, exposed as an MCP
server. It is the statistical decision layer of Finance Brain: the LLM (Scout / the agent)
opines and narrates; **this layer decides and sizes**. A backtest that lies is worse than
none, so correctness and anti-lookahead discipline come before everything else.

It mirrors the structure and the `{"ok": ..., "data": ...}` return envelope of the Scout MCP
(`mcp-market-research`): every tool is a thin, stateless shell over a pure, offline-testable
core. Only the data loader, the server and the healthcheck ever touch the network.

## The anti-lookahead guarantees (the prime directive)

Every decision at time `t` uses only information available up to `t`. Concretely, enforced in
code and covered by tests:

- **Rolling statistics only.** The z-score uses a rolling mean/std (`model/spread.py`), never
  whole-series statistics. Mutating `spread[t+k]` cannot change `z[t]` for `t < t+k`.
- **D+1 execution lag.** The backtest sets `positions = signals.shift(1)` before applying
  returns (`backtest/engine.py`). Decision and execution never share a price; `equity[t]`
  depends only on prices and signals up to `t`.
- **Calibration on TRAIN only.** Pair selection, the hedge ratio and the thresholds are fixed
  on the training slice; the test slice is untouched until application
  (`validation/walk_forward.py`). In-sample and out-of-sample metrics are reported separately —
  the gap between them is the overfitting index.
- **Causal rolling hedge ratio.** The optional rolling beta uses only its trailing window.

## Costs from day 1

Never optional. `commission_bps + slippage_bps` are charged on **each leg** of **every** open
and close (four incidences per round trip), and a daily short-borrow carry
(`borrow_rate_annual / 252`) is debited on the short leg while the position is open. Enabling
costs always reduces the final return — there is a test that asserts exactly this.

## Honest warnings

`performance_report` flags a **Sharpe > 3** or a **win rate > 90%** as a probable sign of
overfitting or lookahead leakage. Too-good-to-be-true results should be loud.

## Modules (the 9 of the spec)

| Module | File | Responsibility |
|---|---|---|
| 1 | `data/loader.py` | Download (yfinance, adjusted), align (date intersection), cache to parquet |
| 2a | `selection/correlation.py` | Cheap correlation pre-filter (on returns, not levels) |
| 2b | `selection/cointegration.py` | Engle-Granger test + Bonferroni multiple-testing correction |
| 3 | `model/hedge_ratio.py` | Static OLS beta (+ optional causal rolling beta) |
| 4 | `model/spread.py` | Spread and rolling z-score |
| 5 | `signals/rules.py` | Stateful entry/exit/stop signals |
| 6 | `backtest/engine.py` | Day-by-day P&L with D+1 lag, costs and two-leg accounting |
| 7 | `validation/walk_forward.py` | Temporal split and walk-forward (in-sample vs out-of-sample) |
| 8 | `risk/sizing.py` | Half-life, vol-target position sizing, risk limits |
| 9 | `metrics/performance.py` | Sharpe, Sortino, drawdown, CAGR, vs-benchmark, warnings |

## MCP tools

- `test_cointegration(ticker_a, ticker_b, start, end)`
- `find_pairs(tickers, start, end, min_corr=0.8, alpha=0.05, bonferroni=True)`
- `analyze_spread(ticker_a, ticker_b, start, end, window=60)`
- `run_pairs_backtest(ticker_a, ticker_b, start, end, split_date, ...)` — in-sample vs
  out-of-sample, equity/trade summaries, overfitting warnings, buy-and-hold SPY benchmark
- `walk_forward(ticker_a, ticker_b, start, end, train_window, test_window, step, ...)`
- `performance_metrics(returns, periods_per_year=252)`
- `estimate_half_life(ticker_a, ticker_b, start, end, window=60)`
- `position_size(capital, n_active_pairs, vol_target=0.10, realized_vol=None)`
- `risk_limits(capital, pair_vol, vol_target=0.10, correlation=None, ...)`

Long series are returned as summaries (stats + head/tail) so payloads stay sane; the library
keeps full fidelity internally.

## Install & run

```bash
uv venv .venv
uv pip install -e ".[dev]" --python .venv/bin/python

# Run the offline test suite (the definition of done)
.venv/bin/python -m pytest -q

# Live smoke test (needs network for yfinance)
.venv/bin/python -m analytics.healthcheck            # defaults to KO vs PEP
.venv/bin/python -m analytics.healthcheck KO PEP 2021-01-01 2024-01-01
```

Console scripts (after install): `mcp-analytics` (the server) and `analytics-healthcheck`.

## Philosophy

From `ANALISE_REPOS.md`: the gap neither reference repo filled is **serious out-of-sample
validation with realistic costs**. That is exactly this layer's reason to exist. An honest
skeleton that earns little is worth infinitely more than a sophisticated system that lies.
