"""Módulo 2b — cointegration test and multiple-testing correction."""

from __future__ import annotations

from analytics.selection.cointegration import select_pairs
from analytics.selection.cointegration import test_cointegration as run_cointegration

from .conftest import cointegrated_pair, independent_random_walks


def test_cointegrated_pair_detected_with_correct_hedge_ratio():
    df = cointegrated_pair(beta=2.0, noise=0.5, seed=7)
    result = run_cointegration(df["A"], df["B"])
    assert result["is_cointegrated"] is True
    assert result["pvalue"] < 0.05
    assert abs(result["hedge_ratio"] - 2.0) < 0.1  # beta ≈ 2


def test_independent_random_walks_not_cointegrated():
    df = independent_random_walks(seed=3)
    result = run_cointegration(df["A"], df["B"])
    assert result["is_cointegrated"] is False
    assert result["pvalue"] > 0.05


def test_select_pairs_sorted_by_pvalue():
    # Two cointegrated pairs of different strength + tickers; result sorted ascending p-value.
    strong = cointegrated_pair(beta=2.0, noise=0.3, seed=1)
    weak = cointegrated_pair(beta=1.5, noise=1.5, seed=2)
    prices = strong.rename(columns={"A": "SA", "B": "SB"}).join(
        weak.rename(columns={"A": "WA", "B": "WB"})
    )
    table = select_pairs(prices, [("SA", "SB"), ("WA", "WB")], alpha=0.05, bonferroni=False)
    assert list(table["pvalue"]) == sorted(table["pvalue"])


def test_bonferroni_tightens_threshold_and_cannot_increase_approvals():
    strong = cointegrated_pair(beta=2.0, noise=0.3, seed=1)
    weak = cointegrated_pair(beta=1.0, noise=3.0, seed=11)
    walks = independent_random_walks(seed=21)
    prices = (
        strong.rename(columns={"A": "SA", "B": "SB"})
        .join(weak.rename(columns={"A": "WA", "B": "WB"}))
        .join(walks.rename(columns={"A": "RA", "B": "RB"}))
    )
    candidates = [("SA", "SB"), ("WA", "WB"), ("RA", "RB")]

    plain = select_pairs(prices, candidates, alpha=0.05, bonferroni=False)
    bonf = select_pairs(prices, candidates, alpha=0.05, bonferroni=True)

    # Bonferroni threshold is strictly tighter (alpha / n_tested) for n > 1.
    assert bonf["threshold"].iloc[0] < plain["threshold"].iloc[0]
    assert abs(bonf["threshold"].iloc[0] - 0.05 / len(candidates)) < 1e-12

    # Every pair passing under Bonferroni must also pass under plain alpha → approvals never rise.
    n_plain = int(plain["is_cointegrated"].sum())
    n_bonf = int(bonf["is_cointegrated"].sum())
    assert n_bonf <= n_plain
