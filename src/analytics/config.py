"""Central defaults for the analytics layer — windows, thresholds and trading costs.

Everything here is a plain constant or a frozen dataclass so the pure library never needs
the environment or a config file to run. The MCP server and orchestrators import these as
the single source of truth for default hyperparameters; callers can always override per call.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- Statistics / model windows -------------------------------------------------------
DEFAULT_WINDOW: int = 60  # rolling window for z-score and rolling beta (trading days)
PERIODS_PER_YEAR: int = 252  # trading days per year, for annualization

# --- Pair selection -------------------------------------------------------------------
DEFAULT_MIN_CORR: float = 0.8  # correlation pre-filter floor (on returns)
DEFAULT_ALPHA: float = 0.05  # cointegration significance level
DEFAULT_BONFERRONI: bool = True  # correct for multiple testing by default

# --- Signal thresholds (in z-score units) ---------------------------------------------
DEFAULT_ENTRY: float = 2.0  # open when |z| >= entry
DEFAULT_EXIT: float = 0.0  # close when z reverts back through exit
DEFAULT_STOP: float = 3.5  # hard stop when |z| >= stop (cointegration likely broke)

# --- Costs (from day 1 — never optional in a real run) --------------------------------
DEFAULT_COMMISSION_BPS: float = 5.0  # per leg, per fill, in basis points
DEFAULT_SLIPPAGE_BPS: float = 5.0  # per leg, per fill, in basis points
DEFAULT_BORROW_RATE_ANNUAL: float = 0.02  # annual short-borrow cost on the short leg

# --- Capital / risk -------------------------------------------------------------------
DEFAULT_CAPITAL: float = 100_000.0
DEFAULT_VOL_TARGET: float = 0.10  # 10% annualized volatility target per pair
DEFAULT_MAX_HOLDING_DAYS: int = 60  # force-close a non-converging position after N days
MAX_HALF_LIFE_DAYS: float = 60.0  # pairs that revert slower than this are impractical

# --- Execution ------------------------------------------------------------------------
DEFAULT_EXECUTION: str = "next_close"  # fills happen on the NEXT bar (one-day lag)
DEFAULT_BENCHMARK: str = "SPY"


@dataclass(frozen=True)
class Defaults:
    """A bundled, immutable snapshot of the defaults (handy to log per run)."""

    window: int = DEFAULT_WINDOW
    periods_per_year: int = PERIODS_PER_YEAR
    min_corr: float = DEFAULT_MIN_CORR
    alpha: float = DEFAULT_ALPHA
    bonferroni: bool = DEFAULT_BONFERRONI
    entry: float = DEFAULT_ENTRY
    exit: float = DEFAULT_EXIT
    stop: float = DEFAULT_STOP
    commission_bps: float = DEFAULT_COMMISSION_BPS
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS
    borrow_rate_annual: float = DEFAULT_BORROW_RATE_ANNUAL
    capital: float = DEFAULT_CAPITAL
    vol_target: float = DEFAULT_VOL_TARGET
    max_holding_days: int = DEFAULT_MAX_HOLDING_DAYS
    max_half_life_days: float = MAX_HALF_LIFE_DAYS
    execution: str = DEFAULT_EXECUTION
    benchmark: str = DEFAULT_BENCHMARK


DEFAULTS = Defaults()
