"""Módulo 5 — stateful signal generation."""

from __future__ import annotations

import pandas as pd

from analytics.signals.rules import generate_signals


def test_open_short_hold_then_close_on_reversion():
    # z reverts toward the mean: open short at idx 1, hold at idx 2, close at idx 3.
    # exit=0.2 so the literal spec sequence [0, 2.5, 1.0, 0.1] closes when z drops to 0.1.
    z = pd.Series([0.0, 2.5, 1.0, 0.1])
    sig = generate_signals(z, entry=2.0, exit=0.2, stop=3.5)
    assert list(sig) == [0, -1, -1, 0]


def test_open_then_stop_out():
    z = pd.Series([0.0, 2.5, 3.6])  # breaches stop=3.5 at idx 2
    sig = generate_signals(z, entry=2.0, exit=0.0, stop=3.5)
    assert list(sig) == [0, -1, 0]


def test_no_flip_flop_close_and_open_never_same_bar():
    # At idx 2 the short closes (z <= exit); even though z <= -entry would open a long,
    # the engine must NOT re-open on the same bar.
    z = pd.Series([0.0, 2.5, -2.5])
    sig = generate_signals(z, entry=2.0, exit=0.0, stop=3.5)
    assert list(sig) == [0, -1, 0]


def test_open_long_on_negative_entry():
    z = pd.Series([0.0, -2.5, -1.0, 0.0])
    sig = generate_signals(z, entry=2.0, exit=0.0, stop=3.5)
    # long opens at idx 1 (z <= -entry); closes at idx 3 when z reverts up through -exit.
    assert sig.iloc[1] == 1
    assert sig.iloc[3] == 0
