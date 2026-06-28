"""Módulo 8 — risk: half-life, position sizing, limits."""

from __future__ import annotations

from analytics.risk.sizing import (
    estimate_half_life,
    is_tradeable_half_life,
    position_size,
    risk_limits,
)

from .conftest import ou_spread


def test_half_life_recovers_known_value():
    spread = ou_spread(half_life=5.0, n=2000, sigma=1.0, seed=4)
    hl = estimate_half_life(spread)
    assert 3.0 < hl < 8.0  # close to the 5-day half-life it was generated with
    assert is_tradeable_half_life(hl)


def test_slow_reverter_flagged_untradeable():
    assert not is_tradeable_half_life(float("inf"))
    assert not is_tradeable_half_life(120.0)
    assert is_tradeable_half_life(10.0)


def test_position_size_divides_capital():
    assert position_size(100_000, 4) == 25_000.0
    assert position_size(100_000, 1) == 100_000.0


def test_position_size_vol_scaling():
    # realized vol double the target -> half the base allocation.
    sized = position_size(100_000, 4, vol_target=0.10, realized_vol=0.20)
    assert abs(sized - 12_500.0) < 1e-9


def test_risk_limits_vol_target_and_correlation_gate():
    limits = risk_limits(100_000, pair_vol=0.20, vol_target=0.10, correlation=0.9)
    assert abs(limits["max_notional"] - 50_000.0) < 1e-6  # capital * (0.10 / 0.20)
    assert limits["correlation_ok"] is False  # 0.9 > 0.7
    assert limits["warnings"]

    ok = risk_limits(100_000, pair_vol=0.05, vol_target=0.10, correlation=0.2)
    assert ok["max_notional"] == 100_000.0  # never levered past the capital base
    assert ok["correlation_ok"] is True
