"""Módulo 2 — pair selection: cheap correlation pre-filter, then cointegration."""

from __future__ import annotations

from .cointegration import select_pairs, test_cointegration
from .correlation import candidate_pairs

__all__ = ["candidate_pairs", "test_cointegration", "select_pairs"]
