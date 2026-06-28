"""Live smoke test: fetch two real tickers and run a cointegration test end to end.

Run with ``python -m analytics.healthcheck`` or the ``analytics-healthcheck`` script. It hits
the network (yfinance), so it is a manual check, NOT part of the offline pytest suite. Defaults
to a classic same-sector pair (Coca-Cola vs PepsiCo) over a recent window.
"""

from __future__ import annotations

import sys

from .data.loader import load_prices
from .model.hedge_ratio import estimate_hedge_ratio
from .model.spread import compute_spread, compute_zscore
from .risk.sizing import estimate_half_life, is_tradeable_half_life
from .selection.cointegration import test_cointegration


def _run(ticker_a: str, ticker_b: str, start: str, end: str) -> int:
    print(f"[..] Loading adjusted prices for {ticker_a} & {ticker_b} ({start} → {end}) ...")
    prices = load_prices([ticker_a, ticker_b], start, end, use_cache=False)
    if prices.empty or prices.shape[1] < 2:
        print("[FAIL] Could not load aligned prices — data source down or symbols invalid.")
        return 1
    print(f"[OK]   Loaded {len(prices)} aligned rows, no NaN: {bool(prices.notna().all().all())}")

    result = test_cointegration(prices[ticker_a], prices[ticker_b])
    print(
        f"[OK]   Cointegration: pvalue={result['pvalue']:.4f} "
        f"hedge_ratio={result['hedge_ratio']:.4f} is_cointegrated={result['is_cointegrated']}"
    )

    hedge_ratio = estimate_hedge_ratio(prices[ticker_a], prices[ticker_b])
    spread = compute_spread(prices[ticker_a], prices[ticker_b], hedge_ratio)
    zscore = compute_zscore(spread, window=60).dropna()
    half_life = estimate_half_life(spread)
    current_z = float(zscore.iloc[-1]) if len(zscore) else float("nan")
    hl_text = "inf" if half_life == float("inf") else f"{half_life:.1f}d"
    print(
        f"[OK]   current_zscore={current_z:.2f} half_life={hl_text} "
        f"tradeable={is_tradeable_half_life(half_life)}"
    )
    print("[DONE] Live path works.")
    return 0


def main() -> None:
    args = sys.argv[1:]
    ticker_a = args[0] if len(args) > 0 else "KO"
    ticker_b = args[1] if len(args) > 1 else "PEP"
    start = args[2] if len(args) > 2 else "2021-01-01"
    end = args[3] if len(args) > 3 else "2024-01-01"
    raise SystemExit(_run(ticker_a, ticker_b, start, end))


if __name__ == "__main__":
    main()
