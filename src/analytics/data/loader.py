"""Módulo 1 — Data Layer.

Download, clean, align and cache **adjusted** prices. Adjusted close (splits + dividends)
is non-negotiable: raw close would inject phantom jumps that look like tradable moves.

Design for testability: the network call is isolated behind an injectable ``downloader``
callable. The pure alignment/cache logic (:func:`align_prices`) takes a plain DataFrame and
is unit-testable fully offline; only the default downloader imports ``yfinance``.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd

logger = logging.getLogger("analytics.data.loader")

# Default on-disk cache for downloaded prices, under the project root's ``data/cache``.
_CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "cache"

Downloader = Callable[[list[str], str, str], pd.DataFrame]


def _yf_download(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Default downloader: yfinance adjusted close for one or more tickers.

    Uses ``auto_adjust=True`` so the returned ``Close`` is already split/dividend adjusted.
    Imported lazily so the rest of the library (and the offline tests) never need yfinance.
    """
    import yfinance  # lazy: only hit when the real network path is used

    raw = yfinance.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    if raw is None or len(raw) == 0:
        return pd.DataFrame()

    # Single ticker → columns are OHLCV; multi ticker → MultiIndex (field, ticker).
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        close = raw[["Close"]].copy()
        close.columns = [tickers[0]]

    # Keep only the requested tickers, in the requested order, where present.
    cols = [t for t in tickers if t in close.columns]
    return close[cols]


def align_prices(frame: pd.DataFrame, *, tickers: list[str] | None = None) -> pd.DataFrame:
    """Pure alignment: sort by date, keep only dates present for ALL tickers (intersection).

    - Coerces the index to a timezone-naive ``DatetimeIndex``, sorted ascending.
    - Drops any row with a missing value in any column (``dropna(how="any")``) — this is the
      date intersection across tickers.
    - Logs how many rows were discarded by the alignment (the spec requires this).
    """
    if frame.empty:
        return frame

    out = frame.copy()
    if tickers is not None:
        out = out[[t for t in tickers if t in out.columns]]

    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="first")]

    before = len(out)
    out = out.dropna(how="any")
    dropped = before - len(out)
    if dropped:
        logger.info("Alignment dropped %d of %d rows (non-common dates).", dropped, before)
    out.index.name = "date"
    return out


def _cache_path(tickers: list[str], start: str, end: str, cache_dir: Path) -> Path:
    key = "|".join([",".join(sorted(tickers)), start, end])
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"prices_{digest}.parquet"


def load_prices(
    tickers: list[str],
    start: str,
    end: str,
    use_cache: bool = True,
    *,
    downloader: Downloader | None = None,
    cache_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Return a DataFrame of **adjusted** close prices, aligned across all tickers.

    Parameters
    ----------
    tickers:
        Symbols to load (columns of the result, in this order where available).
    start, end:
        ISO dates (``YYYY-MM-DD``). ``end`` is exclusive, per yfinance convention.
    use_cache:
        If ``True``, read/write a parquet cache so repeated runs don't re-download.
    downloader:
        Injectable network function (defaults to yfinance). Tests pass a fake.
    cache_dir:
        Override the cache directory (tests use a tmp path).

    Guarantees on the result
    ------------------------
    - ``DatetimeIndex``, timezone-naive, sorted ascending, no duplicate dates.
    - No NaN anywhere (non-common dates are removed — it is the date intersection).
    - Columns are the requested tickers that were actually available.
    """
    if len(tickers) == 0:
        raise ValueError("load_prices requires at least one ticker.")

    cdir = Path(cache_dir) if cache_dir is not None else _CACHE_DIR
    path = _cache_path(tickers, start, end, cdir)

    if use_cache and path.exists():
        logger.info("Loading prices from cache: %s", path)
        cached = pd.read_parquet(path)
        return align_prices(cached, tickers=tickers)

    fetch = downloader or _yf_download
    raw = fetch(tickers, start, end)
    aligned = align_prices(raw, tickers=tickers)

    if use_cache and not aligned.empty:
        cdir.mkdir(parents=True, exist_ok=True)
        aligned.to_parquet(path)
        logger.info("Cached prices to %s (%d rows).", path, len(aligned))

    return aligned
