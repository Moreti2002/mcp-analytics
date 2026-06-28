"""MCP server tools — the {ok, data} envelope, exercised offline with a fake price loader."""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from analytics.server import app as app_module

from .conftest import cointegrated_pair

_PANEL = cointegrated_pair(n=400, beta=2.0, seed=7)
_SPLIT = str(_PANEL.index[250].date())
_START = str(_PANEL.index[0].date())
_END = str(_PANEL.index[-1].date())


def _fake_load_prices(tickers, start, end, *args, **kwargs):
    """Offline stand-in for the network loader, keyed by the requested tickers."""
    if list(tickers) == ["SPY"]:
        rng = np.random.default_rng(99)
        prices = 100 * (1 + pd.Series(rng.normal(0.0003, 0.01, len(_PANEL))).cumsum() / 100)
        return pd.DataFrame({"SPY": prices.to_numpy()}, index=_PANEL.index)
    frame = _PANEL.copy()
    frame.columns = list(tickers)[:2]
    return frame


def _run(coro):
    return asyncio.run(coro)


def setup_function(_):
    app_module.load_prices = _fake_load_prices  # type: ignore[assignment]


def test_test_cointegration_tool_envelope():
    result = _run(app_module.test_cointegration("KO", "PEP", _START, _END))
    assert result["ok"] is True
    assert result["data"]["is_cointegrated"] is True
    assert abs(result["data"]["hedge_ratio"] - 2.0) < 0.2


def test_find_pairs_tool():
    result = _run(app_module.find_pairs(["KO", "PEP"], _START, _END, min_corr=0.0))
    assert result["ok"] is True
    assert result["data"]["n_tested"] >= 1
    assert "pairs" in result["data"]


def test_analyze_spread_tool():
    result = _run(app_module.analyze_spread("KO", "PEP", _START, _END, window=60))
    assert result["ok"] is True
    assert "current_zscore" in result["data"]
    assert "half_life_days" in result["data"]


def test_run_pairs_backtest_tool_reports_is_and_oos():
    result = _run(
        app_module.run_pairs_backtest("KO", "PEP", _START, _END, _SPLIT, window=60)
    )
    assert result["ok"] is True
    data = result["data"]
    assert data["in_sample"]["metrics"] is not None
    assert data["out_of_sample"]["metrics"] is not None
    assert data["benchmark"] == "SPY"
    assert "warnings" in data
    # Costs are recorded and non-zero by default.
    assert data["costs"]["commission_bps"] == 5


def test_walk_forward_tool():
    result = _run(
        app_module.walk_forward(
            "KO", "PEP", _START, _END, train_window=200, test_window=80, step=80, window=60
        )
    )
    assert result["ok"] is True
    assert result["data"]["n_windows"] >= 1


def test_performance_metrics_tool():
    returns = [0.01, -0.005, 0.02, 0.0, -0.01, 0.015]
    result = _run(app_module.performance_metrics(returns))
    assert result["ok"] is True
    assert "sharpe" in result["data"]
    assert "max_drawdown" in result["data"]


def test_position_size_and_risk_limits_tools():
    ps = _run(app_module.position_size(100_000, 4))
    assert ps["ok"] is True
    assert ps["data"]["allocation_per_pair"] == 25_000.0

    rl = _run(app_module.risk_limits(100_000, pair_vol=0.20, vol_target=0.10, correlation=0.9))
    assert rl["ok"] is True
    assert rl["data"]["correlation_ok"] is False


def test_estimate_half_life_tool():
    result = _run(app_module.estimate_half_life("KO", "PEP", _START, _END))
    assert result["ok"] is True
    assert "half_life_days" in result["data"]


def test_error_surfaces_as_envelope():
    def _boom(*args, **kwargs):
        raise RuntimeError("loader down")

    app_module.load_prices = _boom  # type: ignore[assignment]
    result = _run(app_module.test_cointegration("KO", "PEP", _START, _END))
    assert result["ok"] is False
    assert "loader down" in result["error"]
