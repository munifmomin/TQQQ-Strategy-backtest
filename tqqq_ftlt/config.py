"""
config.py — All configuration constants for TQQQ For The Long Term strategy.
No magic numbers elsewhere — import from here.
"""

from datetime import date
from typing import Dict, List

# ─── TICKERS ──────────────────────────────────────────────────────────────────
TICKERS: List[str] = ["SPY", "TQQQ", "SQQQ", "UVXY", "UPRO", "BSV", "IEF", "TLT", "QQQ"]
BENCHMARK_TICKERS: List[str] = ["QQQ", "TQQQ", "SPY", "IEF"]

# ─── DATE RANGES ──────────────────────────────────────────────────────────────
# Effective start is when UVXY data is available
BACKTEST_START: str = "2011-10-04"
BACKTEST_END: str = str(date.today())

# Walk-forward split
IS_START: str = "2011-10-04"
IS_END: str = "2018-12-31"
OOS_START: str = "2019-01-01"
OOS_END: str = BACKTEST_END

# Rolling walk-forward
ROLLING_WINDOW_YEARS: int = 3
ROLLING_STEP_MONTHS: int = 6

# ─── SLIPPAGE (basis points per side) ────────────────────────────────────────
# NOTE: Expense ratios are already baked into yfinance adjusted prices.
#       We DO NOT apply additional ER deductions — only slippage is modeled.
SLIPPAGE_BPS: Dict[str, float] = {
    "SPY":  5,
    "QQQ":  5,
    "TQQQ": 5,
    "SQQQ": 10,
    "UVXY": 10,
    "UPRO": 10,
    "BSV":  5,
    "IEF":  5,
    "TLT":  5,
    "DEFAULT": 5,
}

# ─── STRATEGY PARAMETERS (baseline) ──────────────────────────────────────────
SPY_SMA_PERIOD: int = 200
TQQQ_OVERBOUGHT_RSI: float = 79
TQQQ_OVERSOLD_RSI: float = 31
SPY_OVERSOLD_RSI: float = 30
TQQQ_SHORT_SMA_PERIOD: int = 20
RSI_PERIOD: int = 10

BOND_INSTRUMENTS: List[str] = ["BSV", "IEF", "TLT"]
DEFAULT_BOND: str = "IEF"

# ─── POSITION SIZING VARIANTS ─────────────────────────────────────────────────
VARIANTS: List[str] = ["V1", "V2", "V3", "V4"]

VARIANT_ALLOCATIONS: Dict[str, float] = {
    "V1": 1.00,
    "V2": 0.80,
    "V3": 0.60,
    "V4": 0.50,
}

# ─── OPTIMIZATION PARAMETER RANGES ───────────────────────────────────────────
OPT_SPY_SMA_RANGE = range(150, 251, 10)
OPT_TQQQ_OB_RSI_RANGE = range(70, 86, 1)
OPT_TQQQ_OS_RSI_RANGE = range(25, 41, 1)
OPT_SPY_OS_RSI_RANGE = range(20, 41, 1)
OPT_TQQQ_SHORT_SMA_RANGE = range(10, 31, 5)
OPT_RSI_PERIOD_RANGE = range(7, 15, 1)

OPT_FAST_MODE: bool = True
OPT_TOP_N: int = 10
OPT_MIN_CAGR_FRACTION: float = 0.80

# ─── STRUCTURAL IMPROVEMENT FLAGS ────────────────────────────────────────────
S1_VIX_BONDS: bool = False
S2_TRAILING_STOP: bool = False
S3_UVXY_REPLACE: bool = False
S4_VIX_SIZING: bool = False
S5_TWO_DAY_CONFIRM: bool = False

S1_VIX_THRESHOLD: float = 40.0
S2_TRAILING_STOP_PCT: float = 0.15
S2_CASH_DAYS: int = 5
S4_VIX_HIGH: float = 30.0
S4_VIX_LOW: float = 15.0
S4_VIX_SIZE_HIGH: float = 0.50
S4_VIX_SIZE_LOW: float = 1.00

# ─── OUTPUT PATHS ─────────────────────────────────────────────────────────────
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CACHE_DIR = os.path.join(BASE_DIR, "data", "cache")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# ─── MISC ──────────────────────────────────────────────────────────────────────
TRADING_DAYS_PER_YEAR: int = 252
RISK_FREE_RATE: float = 0.0
INITIAL_CAPITAL: float = 100_000.0
