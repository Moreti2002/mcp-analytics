"""MCP server — exposes the analytics ("Cálculo") layer as tools for the trading agent.

Every tool returns the same JSON-serializable envelope as the Scout MCP: ``{"ok": True,
"data": ...}`` on success, ``{"ok": False, "error": ...}`` on failure, so the agent reads
errors instead of breaking. The heavy math lives in the pure library; these tools are a thin
shell that loads prices (the only network boundary), calls the library, and **summarizes** long
series (stats + head/tail) so payloads stay sane while the library keeps full fidelity.

Anti-lookahead guarantees enforced by the layer beneath these tools:
- rolling z-score only (no whole-series stats);
- D+1 execution (``positions = signals.shift(1)``);
- pair selection, hedge ratio and thresholds calibrated on TRAIN only;
- transaction + slippage + borrow costs charged on every run.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from mcp.server.fastmcp import FastMCP

from ..config import (
    DEFAULT_ALPHA,
    DEFAULT_BENCHMARK,
    DEFAULT_BORROW_RATE_ANNUAL,
    DEFAULT_CAPITAL,
    DEFAULT_COMMISSION_BPS,
    DEFAULT_ENTRY,
    DEFAULT_EXIT,
    DEFAULT_MIN_CORR,
    DEFAULT_SLIPPAGE_BPS,
    DEFAULT_STOP,
    DEFAULT_VOL_TARGET,
    DEFAULT_WINDOW,
    PERIODS_PER_YEAR,
)
from ..data.loader import load_prices
from ..metrics.performance import compute_return_metrics
from ..model.hedge_ratio import estimate_hedge_ratio
from ..model.spread import compute_spread, compute_zscore
from ..risk.sizing import estimate_half_life as _estimate_half_life
from ..risk.sizing import (
    is_tradeable_half_life,
)
from ..risk.sizing import (
    position_size as _position_size,
)
from ..risk.sizing import (
    risk_limits as _risk_limits,
)
from ..selection.cointegration import select_pairs
from ..selection.cointegration import test_cointegration as _test_cointegration
from ..selection.correlation import candidate_pairs
from ..validation.walk_forward import evaluate_split
from ..validation.walk_forward import walk_forward as _walk_forward

mcp = FastMCP("mcp-analytics")


def _ok(data: Any) -> dict:
    return {"ok": True, "data": data}


def _err(exc: Exception) -> dict:
    return {"ok": False, "error": str(exc)}


def _series_summary(series: pd.Series, head: int = 5) -> dict:
    """Compact summary of a (possibly long) numeric series: stats + head/tail samples."""
    s = pd.Series(series).dropna()
    if s.empty:
        return {"count": 0}
    return {
        "count": int(len(s)),
        "first": float(s.iloc[0]),
        "last": float(s.iloc[-1]),
        "min": float(s.min()),
        "max": float(s.max()),
        "mean": float(s.mean()),
        "head": [round(float(v), 6) for v in s.iloc[:head].tolist()],
        "tail": [round(float(v), 6) for v in s.iloc[-head:].tolist()],
    }


def _trades_summary(trades: pd.DataFrame, head: int = 10) -> dict:
    """Summarize a trade log: count + a sample of the first/last trades (dates serialized)."""
    if trades is None or len(trades) == 0:
        return {"n_trades": 0, "sample": []}

    def _row(row: pd.Series) -> dict:
        return {
            "entry_date": str(pd.Timestamp(row["entry_date"]).date()),
            "exit_date": str(pd.Timestamp(row["exit_date"]).date()),
            "direction": int(row["direction"]),
            "pnl": round(float(row["pnl"]), 2),
            "holding_days": int(row["holding_days"]),
            "still_open": bool(row["still_open"]),
        }

    sample_rows = pd.concat([trades.head(head), trades.tail(head)]).drop_duplicates()
    return {"n_trades": int(len(trades)), "sample": [_row(r) for _, r in sample_rows.iterrows()]}


def _equity_summary(equity: pd.Series) -> dict:
    s = pd.Series(equity).dropna()
    if s.empty:
        return {"count": 0}
    return {
        "count": int(len(s)),
        "start_value": float(s.iloc[0]),
        "end_value": float(s.iloc[-1]),
        "peak": float(s.max()),
        "trough": float(s.min()),
        "start_date": str(pd.Timestamp(s.index[0]).date()),
        "end_date": str(pd.Timestamp(s.index[-1]).date()),
    }


def _benchmark_returns(start: str, end: str, index: pd.Index, symbol: str) -> pd.Series | None:
    """Load the benchmark (default SPY), return its daily returns aligned to ``index``."""
    try:
        bench_prices = load_prices([symbol], start, end)
        if bench_prices.empty or symbol not in bench_prices.columns:
            return None
        returns = bench_prices[symbol].pct_change().dropna()
        return returns.reindex(index).dropna()
    except Exception:  # noqa: BLE001 — benchmark is best-effort context, never fatal
        return None


@mcp.tool()
async def test_cointegration(ticker_a: str, ticker_b: str, start: str, end: str) -> dict:
    """Engle-Granger cointegration test for two tickers over a date range.

    Downloads adjusted prices for both symbols, aligns them on common trading days, then runs
    the Engle-Granger test (regress A on B for the hedge ratio; ADF on the residual spread).
    Returns ``pvalue`` (lower → more cointegrated), ``hedge_ratio`` (beta of A on B), and
    ``is_cointegrated`` (pvalue < 0.05). Cointegration — not mere correlation — is the real
    statistical case for a mean-reverting pair. Use a TRAIN-only window to avoid leakage.
    """
    try:
        prices = load_prices([ticker_a, ticker_b], start, end)
        if prices.shape[1] < 2 or prices.empty:
            raise ValueError("Could not load aligned prices for both tickers.")
        result = _test_cointegration(prices[ticker_a], prices[ticker_b])
        result["n_obs"] = int(len(prices))
        return _ok(result)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
async def find_pairs(
    tickers: list[str],
    start: str,
    end: str,
    min_corr: float = DEFAULT_MIN_CORR,
    alpha: float = DEFAULT_ALPHA,
    bonferroni: bool = True,
) -> dict:
    """Rank cointegrated pairs from a universe: cheap correlation pre-filter, then cointegration.

    First keeps only pairs whose RETURN correlation is ``>= min_corr`` (a cheap sieve), then runs
    the Engle-Granger test on each survivor. With ``bonferroni=True`` the acceptance threshold is
    tightened to ``alpha / n_pairs`` to control false positives across many tests — so fewer pairs
    pass, but those that do are far less likely to be flukes. Returns every tested pair sorted by
    p-value, each with hedge ratio and the pass/fail flag, plus how many were tested. Run this on a
    TRAIN-only window: selecting pairs with test-period data is direct leakage.
    """
    try:
        prices = load_prices(tickers, start, end)
        if prices.shape[1] < 2:
            raise ValueError("Need at least two tickers with overlapping history.")
        candidates = candidate_pairs(prices, min_corr=min_corr, use_returns=True)
        table = select_pairs(prices, candidates, alpha=alpha, bonferroni=bonferroni)
        passed = table[table["is_cointegrated"]] if len(table) else table
        return _ok(
            {
                "n_candidates": len(candidates),
                "n_tested": int(table["n_tested"].iloc[0]) if len(table) else 0,
                "threshold": float(table["threshold"].iloc[0]) if len(table) else alpha,
                "n_passed": int(len(passed)),
                "pairs": table.to_dict(orient="records"),
            }
        )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
async def analyze_spread(
    ticker_a: str, ticker_b: str, start: str, end: str, window: int = DEFAULT_WINDOW
) -> dict:
    """Spread diagnostics for a pair: hedge ratio, half-life, current z-score and spread stats.

    Estimates the static hedge ratio (OLS A on B), builds the spread ``A - beta*B``, the **rolling**
    z-score (window-based — never whole-series stats), and the mean-reversion half-life (OU/AR(1)).
    Returns the latest z-score (how stretched the spread is right now), the half-life in days with a
    tradeability flag (slow reverters are impractical), and summary stats of spread and z-score.
    Raw diagnostics, not a trade call — the agent reads the z-score and decides.
    """
    try:
        prices = load_prices([ticker_a, ticker_b], start, end)
        if prices.shape[1] < 2 or len(prices) <= window:
            raise ValueError("Not enough aligned history for the requested window.")
        a, b = prices[ticker_a], prices[ticker_b]
        hedge_ratio = estimate_hedge_ratio(a, b)
        spread = compute_spread(a, b, hedge_ratio)
        zscore = compute_zscore(spread, window).dropna()
        half_life = _estimate_half_life(spread)
        current_z = float(zscore.iloc[-1]) if len(zscore) else None
        return _ok(
            {
                "hedge_ratio": hedge_ratio,
                "half_life_days": (None if half_life == float("inf") else round(half_life, 2)),
                "half_life_tradeable": is_tradeable_half_life(half_life),
                "current_zscore": None if current_z is None else round(current_z, 4),
                "window": window,
                "n_obs": int(len(prices)),
                "spread_stats": _series_summary(spread),
                "zscore_stats": _series_summary(zscore),
            }
        )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
async def run_pairs_backtest(
    ticker_a: str,
    ticker_b: str,
    start: str,
    end: str,
    split_date: str,
    entry: float = DEFAULT_ENTRY,
    exit: float = DEFAULT_EXIT,
    stop: float = DEFAULT_STOP,
    window: int = DEFAULT_WINDOW,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    borrow_rate_annual: float = DEFAULT_BORROW_RATE_ANNUAL,
    capital: float = DEFAULT_CAPITAL,
    execution: str = "next_close",
) -> dict:
    """Honest train/test pairs backtest with costs, reporting IN-SAMPLE vs OUT-OF-SAMPLE.

    The hedge ratio is estimated on the TRAIN slice (before ``split_date``) and frozen; signals
    come from a causal rolling z-score; execution is lagged one day (D+1); and commission +
    slippage are charged on every leg of every open and close, with a daily short-borrow carry.
    Returns metrics for both halves separately — the gap is the overfitting tell — plus an equity
    summary, a trade-log summary, the automatic overfitting warnings (Sharpe > 3 / win rate > 90%),
    and an explicit buy-and-hold SPY benchmark comparison. Expect out-of-sample degradation; severe
    degradation means the strategy is not real.
    """
    try:
        prices = load_prices([ticker_a, ticker_b], start, end)
        if prices.shape[1] < 2:
            raise ValueError("Could not load aligned prices for both tickers.")

        bench = _benchmark_returns(start, end, prices.index, DEFAULT_BENCHMARK)
        result = evaluate_split(
            prices,
            (ticker_a, ticker_b),
            split_date,
            window=window,
            entry=entry,
            exit=exit,
            stop=stop,
            capital=capital,
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            borrow_rate_annual=borrow_rate_annual,
            execution=execution,
            benchmark_returns=bench,
        )

        bt_is = result.pop("_backtest_in_sample")
        bt_oos = result.pop("_backtest_out_of_sample")

        payload = {
            "pair": result["pair"],
            "split_date": result["split_date"],
            "hedge_ratio": result["hedge_ratio"],
            "train_range": [result["train_start"], result["train_end"]],
            "test_range": [result["test_start"], result["test_end"]],
            "costs": {
                "commission_bps": commission_bps,
                "slippage_bps": slippage_bps,
                "borrow_rate_annual": borrow_rate_annual,
            },
            "in_sample": {
                "metrics": result["in_sample"],
                "equity": _equity_summary(bt_is["equity_curve"]) if bt_is else None,
                "trades": _trades_summary(bt_is["trades"]) if bt_is else None,
            },
            "out_of_sample": {
                "metrics": result["out_of_sample"],
                "equity": _equity_summary(bt_oos["equity_curve"]) if bt_oos else None,
                "trades": _trades_summary(bt_oos["trades"]) if bt_oos else None,
            },
            "benchmark": DEFAULT_BENCHMARK,
            "warnings": (
                (result["out_of_sample"] or {}).get("warnings", [])
                + (result["in_sample"] or {}).get("warnings", [])
            ),
        }
        return _ok(payload)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
async def walk_forward(
    ticker_a: str,
    ticker_b: str,
    start: str,
    end: str,
    train_window: int,
    test_window: int,
    step: int,
    entry: float = DEFAULT_ENTRY,
    exit: float = DEFAULT_EXIT,
    stop: float = DEFAULT_STOP,
    window: int = DEFAULT_WINDOW,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    borrow_rate_annual: float = DEFAULT_BORROW_RATE_ANNUAL,
    capital: float = DEFAULT_CAPITAL,
) -> dict:
    """Rolling walk-forward validation: per-window TRAIN vs TEST metrics (the overfitting table).

    Slides a ``train_window`` + ``test_window`` block (in trading days) by ``step``. In each block
    the hedge ratio is calibrated on TRAIN only, then applied unchanged to TEST. Returns one row
    per window with the date ranges, the frozen hedge ratio, and Sharpe / total return / max
    drawdown / trade count for both halves, plus aggregate means. Consistently positive
    out-of-sample numbers are the real evidence; a strong-in-sample / weak-out-of-sample pattern
    is overfitting laid bare.
    """
    try:
        prices = load_prices([ticker_a, ticker_b], start, end)
        if prices.shape[1] < 2:
            raise ValueError("Could not load aligned prices for both tickers.")
        table = _walk_forward(
            prices,
            (ticker_a, ticker_b),
            train_window,
            test_window,
            step,
            window=window,
            entry=entry,
            exit=exit,
            stop=stop,
            capital=capital,
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            borrow_rate_annual=borrow_rate_annual,
        )
        if table.empty:
            return _ok({"n_windows": 0, "windows": [], "aggregate": None})

        serializable = table.copy()
        for col in ("train_start", "train_end", "test_start", "test_end"):
            serializable[col] = serializable[col].map(lambda d: str(pd.Timestamp(d).date()))

        aggregate = {
            "mean_is_sharpe": float(table["is_sharpe"].dropna().mean())
            if table["is_sharpe"].notna().any()
            else None,
            "mean_oos_sharpe": float(table["oos_sharpe"].dropna().mean())
            if table["oos_sharpe"].notna().any()
            else None,
            "mean_is_total_return": float(table["is_total_return"].dropna().mean())
            if table["is_total_return"].notna().any()
            else None,
            "mean_oos_total_return": float(table["oos_total_return"].dropna().mean())
            if table["oos_total_return"].notna().any()
            else None,
        }
        return _ok(
            {
                "n_windows": int(len(table)),
                "windows": serializable.to_dict(orient="records"),
                "aggregate": aggregate,
            }
        )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
async def performance_metrics(
    returns: list[float], periods_per_year: int = PERIODS_PER_YEAR
) -> dict:
    """Full performance metrics for an arbitrary daily return series.

    Pass a list of period returns (e.g. 0.01 for +1%). Returns annualized Sharpe and Sortino,
    volatility, total and annualized (CAGR) return, max drawdown, and a period-based win rate and
    payoff ratio — plus automatic overfitting warnings (Sharpe > 3 / win rate > 90%). Useful to
    score any return stream the agent already holds, independent of the pairs pipeline.
    """
    try:
        series = pd.Series([float(x) for x in returns])
        metrics = compute_return_metrics(series, periods_per_year)
        warnings = []
        if metrics["sharpe"] is not None and metrics["sharpe"] > 3.0:
            warnings.append("Sharpe > 3: implausibly high — suspect overfitting or leakage.")
        if metrics["win_rate"] is not None and metrics["win_rate"] > 0.90:
            warnings.append("Win rate > 90%: implausibly high — suspect overfitting or leakage.")
        metrics["warnings"] = warnings
        return _ok(metrics)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
async def estimate_half_life(
    ticker_a: str, ticker_b: str, start: str, end: str, window: int = DEFAULT_WINDOW
) -> dict:
    """Mean-reversion half-life (days) of a pair's spread, via an OU/AR(1) fit.

    Builds the spread ``A - beta*B`` (static OLS hedge ratio) and regresses ``Δspread`` on the
    lagged spread to recover the reversion speed. Returns the half-life in days and a
    ``tradeable`` flag (a spread that reverts slower than ~60 days is impractical). A short
    half-life means the spread snaps back quickly — the regime pairs trading needs.
    """
    try:
        prices = load_prices([ticker_a, ticker_b], start, end)
        if prices.shape[1] < 2:
            raise ValueError("Could not load aligned prices for both tickers.")
        a, b = prices[ticker_a], prices[ticker_b]
        hedge_ratio = estimate_hedge_ratio(a, b)
        spread = compute_spread(a, b, hedge_ratio)
        half_life = _estimate_half_life(spread)
        return _ok(
            {
                "hedge_ratio": hedge_ratio,
                "half_life_days": (None if half_life == float("inf") else round(half_life, 2)),
                "tradeable": is_tradeable_half_life(half_life),
                "n_obs": int(len(prices)),
            }
        )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
async def position_size(
    capital: float,
    n_active_pairs: int,
    vol_target: float = DEFAULT_VOL_TARGET,
    realized_vol: float | None = None,
) -> dict:
    """Capital to allocate to one pair, diversified across the active book and vol-targeted.

    Splits ``capital`` equally across ``n_active_pairs`` (diversification beats one 'optimal'
    bet), then — if ``realized_vol`` (annualized) is given — scales the slice by
    ``vol_target / realized_vol`` so every pair contributes similar risk. Pure arithmetic, no
    network.
    """
    try:
        allocation = _position_size(capital, n_active_pairs, vol_target, realized_vol)
        return _ok(
            {
                "allocation_per_pair": round(float(allocation), 2),
                "n_active_pairs": n_active_pairs,
                "vol_target": vol_target,
                "realized_vol": realized_vol,
            }
        )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
async def risk_limits(
    capital: float,
    pair_vol: float,
    vol_target: float = DEFAULT_VOL_TARGET,
    correlation: float | None = None,
    max_correlation: float = 0.7,
    max_holding_days: int = 60,
) -> dict:
    """Hard safety limits for a pair: vol-target notional, correlation gate and a time-stop.

    ``max_notional`` scales ``capital`` by ``vol_target / pair_vol`` (a more volatile pair is
    sized smaller, never levered past the capital base). If this pair's ``correlation`` with the
    rest of the book exceeds ``max_correlation`` it is flagged (weak diversification).
    ``max_holding_days`` is the time-stop: close a non-converging position after N days even
    without a price stop. Pure arithmetic, no network.
    """
    try:
        limits = _risk_limits(
            capital,
            pair_vol,
            vol_target=vol_target,
            correlation=correlation,
            max_correlation=max_correlation,
            max_holding_days=max_holding_days,
        )
        limits["max_notional"] = round(limits["max_notional"], 2)
        return _ok(limits)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
