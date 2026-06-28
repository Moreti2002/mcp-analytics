"""Módulo 9 — performance metrics.

Evaluate a strategy honestly. Sharpe is annualized; max drawdown comes from the equity curve;
results are always comparable to a benchmark when one is supplied. Critically, the report
**flags** a Sharpe > 3 or a win rate > 90% as a probable sign of overfitting or lookahead
leakage — the layer that must not lie should be loud when a result looks too good.
"""

from __future__ import annotations

import math

import pandas as pd

from ..config import PERIODS_PER_YEAR

_SHARPE_WARN = 3.0
_WIN_RATE_WARN = 0.90


def sharpe_ratio(returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> float | None:
    """Annualized Sharpe: ``mean(daily) / std(daily) * sqrt(periods_per_year)``.

    Returns ``None`` when there is no dispersion (zero std) — the ratio is undefined, and we
    refuse to fabricate an infinite number.
    """
    r = pd.Series(returns).astype(float).dropna()
    if len(r) < 2:
        return None
    std = r.std(ddof=1)
    if std == 0 or math.isnan(std):
        return None
    return float(r.mean() / std * math.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> float | None:
    """Annualized Sortino: like Sharpe but penalizing only downside (negative) deviation."""
    r = pd.Series(returns).astype(float).dropna()
    if len(r) < 2:
        return None
    downside = r[r < 0]
    if len(downside) == 0:
        return None
    downside_std = math.sqrt(float((downside**2).mean()))
    if downside_std == 0:
        return None
    return float(r.mean() / downside_std * math.sqrt(periods_per_year))


def equity_from_returns(returns: pd.Series) -> pd.Series:
    """Reconstruct a normalized equity curve (starting at 1.0) from a return series."""
    r = pd.Series(returns).astype(float).fillna(0.0)
    return (1.0 + r).cumprod()


def max_drawdown(equity_curve: pd.Series) -> float:
    """Largest peak-to-trough decline of an equity curve, as a negative fraction (e.g. -0.25)."""
    eq = pd.Series(equity_curve).astype(float)
    if eq.empty:
        return 0.0
    running_max = eq.cummax()
    drawdown = eq / running_max - 1.0
    return float(drawdown.min())


def cagr(equity_curve: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> float | None:
    """Compound annual growth rate implied by an equity curve over its length."""
    eq = pd.Series(equity_curve).astype(float).dropna()
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return None
    total = eq.iloc[-1] / eq.iloc[0]
    years = len(eq) / periods_per_year
    if years <= 0 or total <= 0:
        return None
    return float(total ** (1.0 / years) - 1.0)


def compute_return_metrics(
    returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR
) -> dict:
    """Core metrics for an arbitrary return series (no trade log required).

    Returns sharpe, sortino, volatility, total_return, annual_return (CAGR), max_drawdown and a
    period-based win_rate / payoff_ratio (fraction of positive periods; avg gain ÷ avg loss).
    """
    r = pd.Series(returns).astype(float).dropna()
    n = len(r)
    equity = equity_from_returns(r)
    total_return = float(equity.iloc[-1] - 1.0) if n else 0.0

    wins = r[r > 0]
    losses = r[r < 0]
    win_rate = float(len(wins) / n) if n else None
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    payoff_ratio = float(avg_win / abs(avg_loss)) if avg_loss != 0 else None

    return {
        "n_periods": n,
        "sharpe": sharpe_ratio(r, periods_per_year),
        "sortino": sortino_ratio(r, periods_per_year),
        "volatility": float(r.std(ddof=1) * math.sqrt(periods_per_year)) if n > 1 else None,
        "total_return": total_return,
        "annual_return": cagr(equity, periods_per_year),
        "max_drawdown": max_drawdown(equity),
        "win_rate": win_rate,
        "payoff_ratio": payoff_ratio,
    }


def _overfitting_warnings(sharpe: float | None, win_rate: float | None) -> list[str]:
    warnings: list[str] = []
    if sharpe is not None and sharpe > _SHARPE_WARN:
        warnings.append(
            f"Sharpe {sharpe:.2f} > {_SHARPE_WARN:.0f}: implausibly high — suspect overfitting "
            "or lookahead leakage."
        )
    if win_rate is not None and win_rate > _WIN_RATE_WARN:
        warnings.append(
            f"Win rate {win_rate:.0%} > {_WIN_RATE_WARN:.0%}: implausibly high — suspect "
            "overfitting or lookahead leakage."
        )
    return warnings


def performance_report(
    returns: pd.Series,
    equity_curve: pd.Series,
    trades: pd.DataFrame | None = None,
    benchmark_returns: pd.Series | None = None,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> dict:
    """Full strategy report from returns + equity curve + (optional) trade log + benchmark.

    Drawdown and CAGR use the supplied ``equity_curve`` (the realized portfolio value), while
    Sharpe/Sortino use ``returns``. When a ``trades`` DataFrame is given, win_rate / payoff /
    avg_holding_days are computed at the **trade** level (preferred over the period level). A
    ``benchmark_returns`` series adds an excess-return comparison. ``warnings`` flags Sharpe > 3
    or win_rate > 90% as probable leakage/overfitting.
    """
    r = pd.Series(returns).astype(float).dropna()
    eq = pd.Series(equity_curve).astype(float).dropna()

    sharpe = sharpe_ratio(r, periods_per_year)
    sortino = sortino_ratio(r, periods_per_year)
    mdd = max_drawdown(eq) if len(eq) else max_drawdown(equity_from_returns(r))
    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0) if len(eq) >= 2 else None
    annual_return = cagr(eq, periods_per_year) if len(eq) >= 2 else None

    # Trade-level statistics when a trade log is available.
    n_trades = 0
    win_rate: float | None = None
    payoff_ratio: float | None = None
    avg_holding_days: float | None = None
    if trades is not None and len(trades) > 0 and "pnl" in trades.columns:
        pnl = pd.Series(trades["pnl"]).astype(float)
        n_trades = int(len(pnl))
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        win_rate = float(len(wins) / n_trades) if n_trades else None
        avg_win = float(wins.mean()) if len(wins) else 0.0
        avg_loss = float(losses.mean()) if len(losses) else 0.0
        payoff_ratio = float(avg_win / abs(avg_loss)) if avg_loss != 0 else None
        if "holding_days" in trades.columns:
            avg_holding_days = float(pd.Series(trades["holding_days"]).astype(float).mean())

    report = {
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": mdd,
        "total_return": total_return,
        "annual_return": annual_return,
        "win_rate": win_rate,
        "payoff_ratio": payoff_ratio,
        "n_trades": n_trades,
        "avg_holding_days": avg_holding_days,
        "vs_benchmark": None,
    }

    if benchmark_returns is not None:
        bench = pd.Series(benchmark_returns).astype(float).dropna()
        if len(bench) >= 1:
            bench_total = float((1.0 + bench).prod() - 1.0)
            strat_total = total_return if total_return is not None else float(
                (1.0 + r).prod() - 1.0
            )
            report["vs_benchmark"] = {
                "benchmark_total_return": bench_total,
                "strategy_total_return": strat_total,
                "excess_return": strat_total - bench_total,
                "benchmark_sharpe": sharpe_ratio(bench, periods_per_year),
            }

    report["warnings"] = _overfitting_warnings(sharpe, win_rate)
    return report
