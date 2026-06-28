"""Módulo 1 — data loader. Alignment/cache logic tested offline via an injected downloader."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.data.loader import align_prices, load_prices


def _fake_download_with_gaps(tickers, start, end):
    """Two tickers on overlapping-but-not-identical date grids, with a stray NaN."""
    idx_a = pd.date_range("2020-01-01", periods=10, freq="D")
    idx_b = pd.date_range("2020-01-03", periods=10, freq="D")  # starts 2 days later
    a = pd.Series(np.arange(10, dtype=float) + 100, index=idx_a)
    b = pd.Series(np.arange(10, dtype=float) + 200, index=idx_b)
    frame = pd.concat([a, b], axis=1, keys=tickers)
    frame.iloc[5, 0] = np.nan  # a missing print in the middle
    return frame


def test_align_keeps_only_common_dates_and_drops_nan():
    raw = _fake_download_with_gaps(["A", "B"], "2020-01-01", "2020-01-15")
    aligned = align_prices(raw, tickers=["A", "B"])

    assert not aligned.isna().any().any()  # no NaN anywhere
    assert list(aligned.columns) == ["A", "B"]
    assert aligned.index.is_monotonic_increasing  # sorted ascending
    # Intersection only: every returned date must exist in BOTH original series.
    common = set(pd.date_range("2020-01-03", "2020-01-10", freq="D"))
    assert set(aligned.index).issubset(common)
    # The row we NaN'd out (2020-01-06) must be gone.
    assert pd.Timestamp("2020-01-06") not in aligned.index


def test_load_prices_via_injected_downloader_shape_and_order():
    df = load_prices(
        ["A", "B"], "2020-01-01", "2020-01-15", use_cache=False,
        downloader=_fake_download_with_gaps,
    )
    assert df.shape[1] == 2
    assert not df.isna().any().any()
    assert df.index.is_monotonic_increasing
    # No date is exclusive to a single ticker (it's the intersection).
    assert df.index.min() >= pd.Timestamp("2020-01-03")


def test_cache_round_trip(tmp_path):
    calls = {"n": 0}

    def counting_downloader(tickers, start, end):
        calls["n"] += 1
        return _fake_download_with_gaps(tickers, start, end)

    first = load_prices(
        ["A", "B"], "2020-01-01", "2020-01-15", use_cache=True,
        downloader=counting_downloader, cache_dir=tmp_path,
    )
    second = load_prices(
        ["A", "B"], "2020-01-01", "2020-01-15", use_cache=True,
        downloader=counting_downloader, cache_dir=tmp_path,
    )
    # Second call must hit the parquet cache, not the downloader.
    assert calls["n"] == 1
    pd.testing.assert_frame_equal(first, second)
