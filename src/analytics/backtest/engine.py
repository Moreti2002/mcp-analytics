"""Módulo 6 — Backtest Engine. Simulate the trade day by day and compute P&L with costs.

This is the module where lookahead bias most easily creeps in, so the rules are strict and
encoded directly in the simulation:

1. **Execution lag (D+1).** The signal at ``t`` is acted on at ``t+1`` — positions are
   ``signals.shift(1)``. Decision and execution never share a price. ``equity[t]`` depends
   only on prices and signals up to ``t``.
2. **Costs on every transaction.** ``commission_bps + slippage_bps`` are charged on EACH leg,
   on BOTH the open and the close (four incidences per round trip), as a fraction of that
   leg's traded notional.
3. **Short-borrow carry.** ``borrow_rate_annual / 252`` per day is debited on the short leg's
   notional for every day the position is open.
4. **No future data** is read at any internal step.
5. **Two-leg P&L.** Profit = leg-A P&L + leg-B P&L, the short leg flipping the sign of its
   return. Quantities are fixed at entry: ``qty_a = capital / price_a``; ``qty_b = beta * qty_a``.

Sign convention for the spread (``A - beta*B``):
    target +1 (long spread)  → long A  (shares_a > 0), short B (shares_b < 0)
    target -1 (short spread) → short A (shares_a < 0), long B  (shares_b > 0)
"""

from __future__ import annotations

import pandas as pd

from ..config import (
    DEFAULT_BORROW_RATE_ANNUAL,
    DEFAULT_CAPITAL,
    DEFAULT_COMMISSION_BPS,
    DEFAULT_EXECUTION,
    DEFAULT_SLIPPAGE_BPS,
    PERIODS_PER_YEAR,
)


def run_backtest(
    prices_a: pd.Series,
    prices_b: pd.Series,
    signals: pd.Series,
    hedge_ratio: float,
    capital: float = DEFAULT_CAPITAL,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    borrow_rate_annual: float = DEFAULT_BORROW_RATE_ANNUAL,
    execution: str = DEFAULT_EXECUTION,
) -> dict:
    """Run the day-by-day pairs backtest. Returns equity curve, returns, trades and positions.

    Parameters mirror the spec (Módulo 6). ``execution`` is recorded for provenance; with the
    close-only price series this layer consumes, fills occur on the **next** bar's close (the
    one-day ``shift(1)`` lag), which is what ``next_close`` denotes.

    Returns
    -------
    dict with:
        ``equity_curve`` (pd.Series) — portfolio value over time (starts at ``capital``)
        ``returns`` (pd.Series)      — daily portfolio returns
        ``trades`` (pd.DataFrame)    — one row per round trip (entry/exit/pnl/holding_days)
        ``positions`` (pd.DataFrame) — per-day signal, lagged position, and leg share counts
    """
    # Align everything onto the common, sorted index.
    idx = signals.index
    a = pd.Series(prices_a).astype(float).reindex(idx)
    b = pd.Series(prices_b).astype(float).reindex(idx)
    sig = pd.Series(signals).astype(float).reindex(idx)

    frame = pd.concat([a, b, sig], axis=1, keys=["a", "b", "signal"]).dropna()
    frame = frame.sort_index()
    n = len(frame)

    cost_rate = (commission_bps + slippage_bps) / 10_000.0
    daily_borrow = borrow_rate_annual / PERIODS_PER_YEAR

    # D+1 execution: the position active on day i is YESTERDAY's signal.
    lagged = frame["signal"].shift(1).fillna(0.0)

    a_vals = frame["a"].to_numpy()
    b_vals = frame["b"].to_numpy()
    target_vals = lagged.to_numpy()

    equity = capital
    pos = 0  # current position in {-1, 0, +1}
    shares_a = 0.0
    shares_b = 0.0

    equity_curve = [0.0] * n
    pos_track = [0] * n
    shares_a_track = [0.0] * n
    shares_b_track = [0.0] * n

    trades: list[dict] = []
    open_trade: dict | None = None

    for i in range(n):
        price_a = a_vals[i]
        price_b = b_vals[i]

        # 1) Mark-to-market the position held overnight (shares from the previous bar), then
        #    debit the short-borrow carry for that day.
        if i > 0 and pos != 0:
            pnl = shares_a * (price_a - a_vals[i - 1]) + shares_b * (price_b - b_vals[i - 1])
            equity += pnl
            short_notional = 0.0
            if shares_a < 0:
                short_notional += abs(shares_a) * price_a
            if shares_b < 0:
                short_notional += abs(shares_b) * price_b
            equity -= daily_borrow * short_notional

        # 2) Execute any change toward the (already lagged) target at today's close.
        target = int(round(target_vals[i]))
        if target != pos:
            # Close the existing position first (cost on both legs).
            if pos != 0:
                close_notional = abs(shares_a) * price_a + abs(shares_b) * price_b
                equity -= cost_rate * close_notional
                if open_trade is not None:
                    open_trade.update(
                        exit_date=frame.index[i],
                        exit_equity=equity,
                        pnl=equity - open_trade["entry_equity"],
                        holding_days=i - open_trade["_entry_i"],
                        still_open=False,
                    )
                    trades.append(open_trade)
                    open_trade = None
                shares_a = 0.0
                shares_b = 0.0

            # Open the new position (cost on both legs); fix quantities at entry price.
            if target != 0:
                qty_a = capital / price_a
                qty_b = hedge_ratio * qty_a
                shares_a = target * qty_a
                shares_b = -target * qty_b
                open_notional = abs(shares_a) * price_a + abs(shares_b) * price_b
                equity -= cost_rate * open_notional
                open_trade = {
                    "entry_date": frame.index[i],
                    "direction": target,  # +1 long spread, -1 short spread
                    "entry_equity": equity,
                    "_entry_i": i,
                }

            pos = target

        equity_curve[i] = equity
        pos_track[i] = pos
        shares_a_track[i] = shares_a
        shares_b_track[i] = shares_b

    # A position still open at the end is marked to the final bar (no close cost — it isn't sold).
    if open_trade is not None:
        last_i = n - 1
        open_trade.update(
            exit_date=frame.index[last_i],
            exit_equity=equity,
            pnl=equity - open_trade["entry_equity"],
            holding_days=last_i - open_trade["_entry_i"],
            still_open=True,
        )
        trades.append(open_trade)

    equity_series = pd.Series(equity_curve, index=frame.index, name="equity")
    returns = equity_series.pct_change().fillna(0.0)
    returns.name = "returns"

    lagged_positions = pd.Series(pos_track_lagged(target_vals), index=frame.index, dtype=int)
    positions = pd.DataFrame(
        {
            "signal": frame["signal"].astype(int),
            "position": lagged_positions,
            "shares_a": shares_a_track,
            "shares_b": shares_b_track,
        },
        index=frame.index,
    )

    trades_df = _trades_to_frame(trades)

    return {
        "equity_curve": equity_series,
        "returns": returns,
        "trades": trades_df,
        "positions": positions,
    }


def pos_track_lagged(target_vals) -> list[int]:
    """The lagged (D+1) target position per bar — exposed so ``positions`` shows the D+1 shift."""
    return [int(round(v)) for v in target_vals]


def _trades_to_frame(trades: list[dict]) -> pd.DataFrame:
    columns = [
        "entry_date",
        "exit_date",
        "direction",
        "entry_equity",
        "exit_equity",
        "pnl",
        "holding_days",
        "still_open",
    ]
    if not trades:
        return pd.DataFrame(columns=columns)
    cleaned = [{k: v for k, v in t.items() if not k.startswith("_")} for t in trades]
    return pd.DataFrame(cleaned, columns=columns)
