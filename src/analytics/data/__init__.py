"""Módulo 1 — the data layer (the only place in the library that touches the network)."""

from __future__ import annotations

from .loader import align_prices, load_prices

__all__ = ["load_prices", "align_prices"]
