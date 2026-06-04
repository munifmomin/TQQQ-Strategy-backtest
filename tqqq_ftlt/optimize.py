"""
optimize.py — Grid search parameter optimization and structural improvements testing.
Optimization performed on IS period only; results validated on OOS.
"""

import itertools
import logging
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

from tqqq_ftlt.config import (
    IS_START, IS_END, OOS_START, OOS_END,
    OPT_SPY_SMA_RANGE, OPT_TQQQ_OB_RSI_RANGE, OPT_TQQQ_OS_RSI_RANGE,
    OPT_SPY_OS_RSI_RANGE, OPT_TQQQ_SHORT_SMA_RANGE, OPT_RSI_PERIOD_RANGE,
    OPT_TOP_N, OPT_MIN_CAGR_FRACTION, DEFAULT_BOND,
    SPY_SMA_PERIOD, RSI_PERIOD, TQQQ_SHORT_SMA_PERIOD,
    TQQQ_OVERBOUGHT_RSI, TQQQ_OVERSOLD_RSI, SPY_OVERSOLD_RSI,
)

logger = logging.getLogger(__name__)


def _fast_grid():
    return {
        "spy_sma": list(range(150, 251, 20)),
        "tqqq_ob_rsi": list(range(70, 86, 3)),
        "tqqq_os_rsi": list(range(25, 41, 3)),
        "spy_os_rsi": list(range(20, 41, 5)),
        "tqqq_short_sma": list(range(10, 31, 10)),
        "rsi_period": list(range(7, 15, 2)),
    }


def _full_grid():
    return {
        "spy_sma": list(OPT_SPY_SMA_RANGE),
        "tqqq_ob_rsi": list(OPT_TQQQ_OB_RSI_RANGE),
        "tqqq_os_rsi": list(OPT_TQQQ_OS_RSI_RANGE),
        "spy_os_rsi": list(OPT_SPY_OS_RSI_RANGE),
        "tqqq_short_sma": list(OPT_TQQQ_SHORT_SMA_RANGE),
        "rsi_period": list(OPT_RSI_PERIOD_RANGE),
    }


def run_single_backtest_with_params(
    prices: Dict[str, pd.DataFrame],
    signals_start: str, signals_end: str,
    spy_sma: int, tqqq_ob_rsi: float, tqqq_os_rsi: float,
    spy_os_rsi: float, tqqq_short_sma: int, rsi_period: int,
    variant: str = "V1", bond_variant: str = DEFAULT_BOND,
) -> Optional[Dict[str, Any]]:
    from tqqq_ftlt.signals import compute_signals_with_params
    from tqqq_ftlt.strategy import generate_positions
    from tqqq_ftlt.backtest import run_backtest
    from tqqq_ftlt.metrics import compute_metrics
    try:
        signals = compute_signals_with_params(
            prices, spy_sma_period=spy_sma, rsi_period=rsi_period,
            tqqq_short_sma=tqqq_short_sma, tqqq_ob_rsi=tqqq_ob_rsi,
            tqqq_os_rsi=tqqq_os_rsi, spy_os_rsi=spy_os_rsi,
        )
        period_signals = signals.loc[signals_start:signals_end]
        if len(period_signals) < 100: return None
        positions = generate_positions(period_signals, variant=variant, bond_variant=bond_variant,
                                        tqqq_ob_rsi=tqqq_ob_rsi, tqqq_os_rsi=tqqq_os_rsi, spy_os_rsi=spy_os_rsi)
        equity, trades = run_backtest(positions, period_signals, variant=variant)
        return compute_metrics(equity, trades, positions)
    except Exception as e:
        logger.debug(f"Param combo failed: {e}")
        return None


def run_grid_search(
    prices: Dict[str, pd.DataFrame],
    variant: str = "V1",
    bond_variant: str = DEFAULT_BOND,
    fast_mode: bool = True,
) -> pd.DataFrame:
    """Grid search over IS period only. Returns top-N by Calmar validated on OOS."""
    grid = _fast_grid() if fast_mode else _full_grid()
    total = 1
    for v in grid.values(): total *= len(v)
    logger.info(f"Grid search: ~{total} combinations (fast_mode={fast_mode})")

    baseline = run_single_backtest_with_params(
        prices, IS_START, IS_END, SPY_SMA_PERIOD, TQQQ_OVERBOUGHT_RSI,
        TQQQ_OVERSOLD_RSI, SPY_OVERSOLD_RSI, TQQQ_SHORT_SMA_PERIOD, RSI_PERIOD,
        variant=variant, bond_variant=bond_variant,
    )
    baseline_cagr = baseline.get("cagr", 0) if baseline else 0
    min_cagr = baseline_cagr * OPT_MIN_CAGR_FRACTION
    logger.info(f"Baseline IS CAGR: {baseline_cagr:.1%}, constraint: {min_cagr:.1%}")

    results = []
    for count, (spy_sma, tqqq_ob, tqqq_os, spy_os, tqqq_sma, rsi_p) in enumerate(
        itertools.product(grid["spy_sma"], grid["tqqq_ob_rsi"], grid["tqqq_os_rsi"],
                          grid["spy_os_rsi"], grid["tqqq_short_sma"], grid["rsi_period"])
    ):
        if tqqq_os >= tqqq_ob: continue
        if count % 500 == 0: logger.info(f"Grid search: {count}/{total}")
        m = run_single_backtest_with_params(prices, IS_START, IS_END, spy_sma, tqqq_ob, tqqq_os,
                                             spy_os, tqqq_sma, rsi_p, variant=variant, bond_variant=bond_variant)
        if m is None or (m.get("cagr") or 0) < min_cagr: continue
        results.append({"spy_sma": spy_sma, "tqqq_ob_rsi": tqqq_ob, "tqqq_os_rsi": tqqq_os,
                        "spy_os_rsi": spy_os, "tqqq_short_sma": tqqq_sma, "rsi_period": rsi_p,
                        "is_cagr": m.get("cagr", 0), "is_calmar": m.get("calmar", 0),
                        "is_max_dd": m.get("max_dd", 0), "is_sharpe": m.get("sharpe", 0)})

    if not results:
        logger.warning("No valid grid search results")
        return pd.DataFrame()

    top_n = pd.DataFrame(results).sort_values("is_calmar", ascending=False).head(OPT_TOP_N).copy()

    oos_records = []
    for _, row in top_n.iterrows():
        m = run_single_backtest_with_params(
            prices, OOS_START, OOS_END, int(row.spy_sma), row.tqqq_ob_rsi, row.tqqq_os_rsi,
            row.spy_os_rsi, int(row.tqqq_short_sma), int(row.rsi_period),
            variant=variant, bond_variant=bond_variant,
        )
        if m:
            oos_records.append({**row.to_dict(), "oos_cagr": m.get("cagr", 0),
                                  "oos_calmar": m.get("calmar", 0), "oos_max_dd": m.get("max_dd", 0),
                                  "oos_sharpe": m.get("sharpe", 0)})
    return pd.DataFrame(oos_records).sort_values("is_calmar", ascending=False) if oos_records else top_n


def test_structural_improvements(
    prices: Dict[str, pd.DataFrame],
    baseline_results: Dict[str, Any],
    variant: str = "V1",
    bond_variant: str = DEFAULT_BOND,
) -> pd.DataFrame:
    """Test structural improvements S1-S5 against baseline."""
    from tqqq_ftlt.signals import compute_all_signals
    from tqqq_ftlt.strategy import generate_positions
    from tqqq_ftlt.backtest import run_backtest
    from tqqq_ftlt.metrics import compute_metrics

    signals = compute_all_signals(prices)
    improvements = [
        ("Baseline", {}, False),
        ("S1_VIX_Bonds", {"s1_vix_bonds": True}, False),
        ("S2_TrailingStop", {"s2_trailing_stop": True}, False),
        ("S3_UVXY_Replace", {"s3_uvxy_replace": True}, False),
        ("S4_VIX_Sizing", {}, True),
        ("S5_TwoDayConfirm", {"s5_two_day_confirm": True}, False),
        ("S1+S3", {"s1_vix_bonds": True, "s3_uvxy_replace": True}, False),
        ("S2+S5", {"s2_trailing_stop": True, "s5_two_day_confirm": True}, False),
    ]
    records = []
    for name, pos_flags, use_s4 in improvements:
        try:
            positions = generate_positions(signals, variant=variant, bond_variant=bond_variant, **pos_flags)
            equity, trades = run_backtest(positions, signals, variant=variant, s4_vix_sizing=use_s4)
            m = compute_metrics(equity, trades, positions)
            records.append({"improvement": name, "cagr": m.get("cagr", np.nan),
                             "calmar": m.get("calmar", np.nan), "max_dd": m.get("max_dd", np.nan),
                             "sharpe": m.get("sharpe", np.nan), "sortino": m.get("sortino", np.nan),
                             "total_return": m.get("total_return", np.nan)})
        except Exception as e:
            logger.warning(f"Structural improvement {name} failed: {e}")
            records.append({"improvement": name, "cagr": np.nan, "calmar": np.nan,
                             "max_dd": np.nan, "sharpe": np.nan, "sortino": np.nan, "total_return": np.nan})
    return pd.DataFrame(records)
