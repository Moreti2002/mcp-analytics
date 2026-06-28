"""Módulo 8 — risk and position sizing.

Three jobs: estimate how fast a spread reverts (half-life), size positions to a volatility
target across diversified pairs, and impose hard safety limits (vol, correlation, max holding
days). A pair that reverts too slowly is impractical to trade; pairs that are too correlated
with each other defeat the diversification that makes the aggregate of mediocre-but-independent
signals beat a single "optimal" one.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ..config import (
    DEFAULT_MAX_HOLDING_DAYS,
    DEFAULT_VOL_TARGET,
    MAX_HALF_LIFE_DAYS,
    PERIODS_PER_YEAR,
)


def estimate_half_life(spread: pd.Series) -> float:
    """Mean-reversion half-life (in days) via an Ornstein-Uhlenbeck / AR(1) fit.

    Regress ``Δspread_t`` on the lagged level ``spread_{t-1}``: ``Δs_t = a + λ·s_{t-1} + ε``.
    For a mean-reverting spread ``λ < 0`` and the half-life is ``-ln(2) / λ``. If the spread is
    not mean-reverting (``λ >= 0``), returns ``+inf`` (i.e. "never reverts — do not trade").
    """
    s = pd.Series(spread).astype(float).dropna()
    if len(s) < 3:
        raise ValueError("Need at least 3 observations to estimate a half-life.")

    lagged = s.shift(1)
    delta = s - lagged
    df = pd.concat([delta, lagged], axis=1, keys=["delta", "lag"]).dropna()

    x = sm.add_constant(df["lag"].to_numpy())
    lam = float(sm.OLS(df["delta"].to_numpy(), x).fit().params[1])

    if lam >= 0:
        return float("inf")
    return float(-math.log(2.0) / lam)


def is_tradeable_half_life(half_life: float, max_days: float = MAX_HALF_LIFE_DAYS) -> bool:
    """A half-life is tradeable when it is positive, finite and not slower than ``max_days``."""
    return bool(half_life > 0 and math.isfinite(half_life) and half_life <= max_days)


def position_size(
    capital: float,
    n_active_pairs: int,
    vol_target: float = DEFAULT_VOL_TARGET,
    realized_vol: float | None = None,
) -> float:
    """Capital allocated to a single pair, optionally scaled toward a volatility target.

    Base allocation splits ``capital`` equally across ``n_active_pairs`` (diversification). When
    ``realized_vol`` (annualized) is supplied, the allocation is scaled by
    ``vol_target / realized_vol`` so each pair contributes roughly the same risk — a low-vol pair
    gets more capital, a high-vol pair less. Without it, the plain equal split is returned.
    """
    if n_active_pairs <= 0:
        raise ValueError("n_active_pairs must be positive.")
    base = capital / n_active_pairs
    if realized_vol is None or realized_vol <= 0:
        return float(base)
    return float(base * (vol_target / realized_vol))


def annualized_vol(returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """Annualized volatility of a return series."""
    r = pd.Series(returns).astype(float).dropna()
    if len(r) < 2:
        return 0.0
    return float(r.std(ddof=1) * math.sqrt(periods_per_year))


def risk_limits(
    capital: float,
    pair_vol: float,
    vol_target: float = DEFAULT_VOL_TARGET,
    correlation: float | None = None,
    max_correlation: float = 0.7,
    max_holding_days: int = DEFAULT_MAX_HOLDING_DAYS,
) -> dict:
    """Hard safety limits for a pair: vol-target notional, correlation gate, max holding days.

    - ``max_notional`` scales ``capital`` by ``vol_target / pair_vol`` (a more volatile pair is
      sized smaller). If ``pair_vol <= 0`` it falls back to ``capital``.
    - ``correlation`` is this pair's correlation with the rest of the active book; a value whose
      magnitude exceeds ``max_correlation`` is flagged (it erodes diversification).
    - ``max_holding_days`` is the time-stop: close a non-converging position after N days even
      without a price stop.
    """
    if pair_vol > 0:
        max_notional = float(capital * (vol_target / pair_vol))
    else:
        max_notional = float(capital)
    max_notional = min(max_notional, float(capital))  # never lever beyond the capital base

    warnings: list[str] = []
    correlation_ok = True
    if correlation is not None and abs(correlation) > max_correlation:
        correlation_ok = False
        warnings.append(
            f"Pair correlation {correlation:.2f} exceeds {max_correlation:.2f} with the active "
            "book — diversification benefit is weak; consider dropping it."
        )

    return {
        "max_notional": max_notional,
        "vol_target": vol_target,
        "pair_vol": float(pair_vol),
        "correlation": None if correlation is None else float(correlation),
        "correlation_ok": correlation_ok,
        "max_holding_days": max_holding_days,
        "warnings": warnings,
    }


def make_mean_reverting_spread(
    half_life: float = 5.0, n: int = 500, sigma: float = 1.0, seed: int = 0
) -> pd.Series:
    """Synthesize an OU spread with a known half-life (for tests/demos, offline)."""
    rng = np.random.default_rng(seed)
    lam = -math.log(2.0) / half_life  # Δs = lam * s
    phi = 1.0 + lam
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + rng.normal(0, sigma)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.Series(s, index=idx, name="spread")
