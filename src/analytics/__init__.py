"""Analytics — the quantitative ("Cálculo") layer of Finance Brain.

A small, honest quant library for cointegration-based pairs trading, exposed as an MCP
server. The prime directive is **anti-lookahead discipline**: every decision at time ``t``
uses only information available up to ``t``. Rolling statistics only, execution lagged to
``t+1``, calibration confined to the training period, and transaction costs from day one.

The math lives in pure functions over ``pandas`` objects (testable offline with synthetic
data). Only :mod:`analytics.data.loader`, :mod:`analytics.server` and
:mod:`analytics.healthcheck` ever touch the network.
"""

from __future__ import annotations

__version__ = "0.1.0"
