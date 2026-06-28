"""Módulo 7 — validation (the defense against overfitting).

Everything calibratable — pair selection, hedge ratio, thresholds — is fixed **only on the
training slice**; the test slice is untouched until the moment of application. We report
in-sample and out-of-sample metrics separately: the gap between them IS the overfitting index.
Expect out-of-sample degradation; extreme degradation (great in-sample, negative out-of-sample)
means the strategy is invalid, and we say so honestly.

This module also hosts the small, reusable pair pipeline (``build_pair_signals`` /
``backtest_pair``) shared by the walk-forward loop and the MCP server's split backtest, so the
exact same causal machinery is used everywhere.
"""

from __future__ import annotations

import pandas as pd

from ..backtest.engine import run_backtest
from ..config import (
    DEFAULT_BORROW_RATE_ANNUAL,
    DEFAULT_CAPITAL,
    DEFAULT_COMMISSION_BPS,
    DEFAULT_ENTRY,
    DEFAULT_EXECUTION,
    DEFAULT_EXIT,
    DEFAULT_SLIPPAGE_BPS,
    DEFAULT_STOP,
    DEFAULT_WINDOW,
    PERIODS_PER_YEAR,
)
from ..metrics.performance import performance_report
from ..model.hedge_ratio import estimate_hedge_ratio
from ..model.spread import compute_spread, compute_zscore
from ..signals.rules import generate_signals


def train_test_split_temporal(
    prices: pd.DataFrame, split_date: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a price panel in time: everything strictly before ``split_date`` is train; the
    rest (``>= split_date``) is test. No shuffling — the order of time is the whole point."""
    cut = pd.Timestamp(split_date)
    index = pd.to_datetime(prices.index)
    train = prices.loc[index < cut]
    test = prices.loc[index >= cut]
    return train, test


def build_pair_signals(
    prices_a: pd.Series,
    prices_b: pd.Series,
    hedge_ratio: float,
    window: int = DEFAULT_WINDOW,
    entry: float = DEFAULT_ENTRY,
    exit: float = DEFAULT_EXIT,
    stop: float = DEFAULT_STOP,
) -> pd.DataFrame:
    """Causal spread → rolling z-score → stateful signals, returned aligned (NaN warmup dropped).

    The hedge ratio is taken as given (estimated on train elsewhere). Columns: ``a, b, spread,
    zscore, signal``. The first ``window`` rows (incomplete z-score window) are dropped.
    """
    a = pd.Series(prices_a).astype(float)
    b = pd.Series(prices_b).astype(float)
    spread = compute_spread(a, b, hedge_ratio)
    zscore = compute_zscore(spread, window)
    signals = generate_signals(zscore, entry, exit, stop)

    frame = pd.concat(
        [a, b, spread, zscore, signals],
        axis=1,
        keys=["a", "b", "spread", "zscore", "signal"],
    ).dropna()
    return frame


def backtest_pair(
    prices_a: pd.Series,
    prices_b: pd.Series,
    hedge_ratio: float,
    window: int = DEFAULT_WINDOW,
    entry: float = DEFAULT_ENTRY,
    exit: float = DEFAULT_EXIT,
    stop: float = DEFAULT_STOP,
    capital: float = DEFAULT_CAPITAL,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    borrow_rate_annual: float = DEFAULT_BORROW_RATE_ANNUAL,
    execution: str = DEFAULT_EXECUTION,
) -> dict:
    """Full single-pair pipeline: build causal signals then run the cost-aware backtest."""
    frame = build_pair_signals(
        prices_a, prices_b, hedge_ratio, window=window, entry=entry, exit=exit, stop=stop
    )
    return run_backtest(
        frame["a"],
        frame["b"],
        frame["signal"],
        hedge_ratio,
        capital=capital,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        borrow_rate_annual=borrow_rate_annual,
        execution=execution,
    )


def _metrics_block(backtest: dict, benchmark_returns: pd.Series | None = None) -> dict:
    report = performance_report(
        backtest["returns"],
        backtest["equity_curve"],
        backtest["trades"],
        benchmark_returns=benchmark_returns,
    )
    report["final_equity"] = float(backtest["equity_curve"].iloc[-1]) if len(
        backtest["equity_curve"]
    ) else None
    return report


def evaluate_split(
    prices: pd.DataFrame,
    pair: tuple[str, str],
    split_date: str,
    *,
    window: int = DEFAULT_WINDOW,
    entry: float = DEFAULT_ENTRY,
    exit: float = DEFAULT_EXIT,
    stop: float = DEFAULT_STOP,
    capital: float = DEFAULT_CAPITAL,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    borrow_rate_annual: float = DEFAULT_BORROW_RATE_ANNUAL,
    execution: str = DEFAULT_EXECUTION,
    benchmark_returns: pd.Series | None = None,
) -> dict:
    """In-sample vs out-of-sample evaluation around a single ``split_date``.

    The hedge ratio is estimated on the TRAIN slice only and then frozen. The z-score is built
    causally over the full series (rolling stats never peek ahead), and the backtest is run
    separately on the train and test slices. Returns both metric blocks plus the frozen beta and
    the split index, so a caller can audit that no test data fed the calibration.
    """
    a, b = pair
    train, test = train_test_split_temporal(prices, split_date)
    if len(train) < window + 5 or len(test) < 2:
        raise ValueError("Not enough data on one side of the split to evaluate.")

    hedge_ratio = estimate_hedge_ratio(train[a], train[b])  # TRAIN ONLY — no leakage

    # Causal signals over the whole series with the frozen beta.
    full = build_pair_signals(
        prices[a], prices[b], hedge_ratio, window=window, entry=entry, exit=exit, stop=stop
    )
    cut = pd.Timestamp(split_date)
    in_sample = full.loc[full.index < cut]
    out_sample = full.loc[full.index >= cut]

    def _run(slice_frame: pd.DataFrame) -> dict | None:
        if len(slice_frame) < 2:
            return None
        return run_backtest(
            slice_frame["a"],
            slice_frame["b"],
            slice_frame["signal"],
            hedge_ratio,
            capital=capital,
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            borrow_rate_annual=borrow_rate_annual,
            execution=execution,
        )

    bt_is = _run(in_sample)
    bt_oos = _run(out_sample)

    bench_is = bench_oos = None
    if benchmark_returns is not None:
        bench = pd.Series(benchmark_returns).astype(float)
        bench_is = bench.loc[bench.index < cut]
        bench_oos = bench.loc[bench.index >= cut]

    return {
        "pair": [a, b],
        "split_date": str(pd.Timestamp(split_date).date()),
        "hedge_ratio": hedge_ratio,
        "train_start": str(train.index[0].date()) if len(train) else None,
        "train_end": str(train.index[-1].date()) if len(train) else None,
        "test_start": str(test.index[0].date()) if len(test) else None,
        "test_end": str(test.index[-1].date()) if len(test) else None,
        "in_sample": _metrics_block(bt_is, bench_is) if bt_is else None,
        "out_of_sample": _metrics_block(bt_oos, bench_oos) if bt_oos else None,
        "_backtest_in_sample": bt_is,
        "_backtest_out_of_sample": bt_oos,
    }


def walk_forward(
    prices: pd.DataFrame,
    pair: tuple[str, str],
    train_window: int,
    test_window: int,
    step: int,
    *,
    window: int = DEFAULT_WINDOW,
    entry: float = DEFAULT_ENTRY,
    exit: float = DEFAULT_EXIT,
    stop: float = DEFAULT_STOP,
    capital: float = DEFAULT_CAPITAL,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    borrow_rate_annual: float = DEFAULT_BORROW_RATE_ANNUAL,
    execution: str = DEFAULT_EXECUTION,
) -> pd.DataFrame:
    """Rolling walk-forward. For each window: calibrate (hedge ratio) on TRAIN only, then apply
    unchanged on TEST. Accumulate in-sample vs out-of-sample metrics per window.

    Returns one row per window with the train/test date ranges, the frozen hedge ratio, and the
    Sharpe / total return / max drawdown / trade count for both halves — the table that reveals
    whether the in-sample edge survives out of sample.
    """
    a, b = pair
    n = len(prices)
    rows: list[dict] = []
    block = train_window + test_window

    start = 0
    while start + block <= n:
        train = prices.iloc[start : start + train_window]
        test = prices.iloc[start + train_window : start + block]

        try:
            hedge_ratio = estimate_hedge_ratio(train[a], train[b])  # TRAIN ONLY
        except ValueError:
            start += step
            continue

        full = prices.iloc[start : start + block]
        signals_frame = build_pair_signals(
            full[a], full[b], hedge_ratio, window=window, entry=entry, exit=exit, stop=stop
        )
        is_frame = signals_frame.loc[signals_frame.index.isin(train.index)]
        oos_frame = signals_frame.loc[signals_frame.index.isin(test.index)]

        def _stats(frame: pd.DataFrame, beta: float) -> dict:
            if len(frame) < 2:
                return {"sharpe": None, "total_return": None, "max_drawdown": None, "n_trades": 0}
            bt = run_backtest(
                frame["a"],
                frame["b"],
                frame["signal"],
                beta,
                capital=capital,
                commission_bps=commission_bps,
                slippage_bps=slippage_bps,
                borrow_rate_annual=borrow_rate_annual,
                execution=execution,
            )
            rep = performance_report(bt["returns"], bt["equity_curve"], bt["trades"])
            return {
                "sharpe": rep["sharpe"],
                "total_return": rep["total_return"],
                "max_drawdown": rep["max_drawdown"],
                "n_trades": rep["n_trades"],
            }

        is_stats = _stats(is_frame, hedge_ratio)
        oos_stats = _stats(oos_frame, hedge_ratio)

        rows.append(
            {
                "window": len(rows),
                "train_start": train.index[0],
                "train_end": train.index[-1],
                "test_start": test.index[0],
                "test_end": test.index[-1],
                "hedge_ratio": hedge_ratio,
                "is_sharpe": is_stats["sharpe"],
                "is_total_return": is_stats["total_return"],
                "is_max_drawdown": is_stats["max_drawdown"],
                "is_n_trades": is_stats["n_trades"],
                "oos_sharpe": oos_stats["sharpe"],
                "oos_total_return": oos_stats["total_return"],
                "oos_max_drawdown": oos_stats["max_drawdown"],
                "oos_n_trades": oos_stats["n_trades"],
            }
        )
        start += step

    return pd.DataFrame(rows)


__all__ = [
    "train_test_split_temporal",
    "build_pair_signals",
    "backtest_pair",
    "evaluate_split",
    "walk_forward",
    "PERIODS_PER_YEAR",
]
