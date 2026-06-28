"""Módulo 7 — validation: temporal split and walk-forward (no test-period leakage)."""

from __future__ import annotations

import pandas as pd

from analytics.validation.walk_forward import (
    evaluate_split,
    train_test_split_temporal,
    walk_forward,
)

from .conftest import cointegrated_pair


def test_temporal_split_is_clean():
    prices = cointegrated_pair(n=300)
    split = str(prices.index[150].date())
    train, test = train_test_split_temporal(prices, split)
    assert train.index.max() < pd.Timestamp(split)
    assert test.index.min() >= pd.Timestamp(split)
    assert set(train.index).isdisjoint(set(test.index))
    assert len(train) + len(test) == len(prices)


def test_evaluate_split_calibrates_on_train_only():
    prices = cointegrated_pair(n=400, beta=2.0, seed=7)
    split = str(prices.index[250].date())

    result = evaluate_split(prices, ("A", "B"), split, window=60)
    assert result["in_sample"] is not None
    assert result["out_of_sample"] is not None
    beta_before = result["hedge_ratio"]

    # Mutate TEST-period prices only; the calibrated hedge ratio must NOT change (no leakage).
    mutated = prices.copy()
    mask = mutated.index >= pd.Timestamp(split)
    mutated.loc[mask, "A"] = mutated.loc[mask, "A"] + 50.0
    result2 = evaluate_split(mutated, ("A", "B"), split, window=60)
    assert beta_before == result2["hedge_ratio"]


def test_walk_forward_produces_per_window_table():
    prices = cointegrated_pair(n=600, beta=2.0, seed=9)
    table = walk_forward(
        prices, ("A", "B"), train_window=200, test_window=80, step=80, window=60
    )
    assert len(table) >= 2
    for col in ("is_sharpe", "oos_sharpe", "hedge_ratio", "train_start", "test_end"):
        assert col in table.columns
    # Each window's train and test ranges are temporally disjoint and ordered.
    for _, row in table.iterrows():
        assert row["train_end"] < row["test_start"]
