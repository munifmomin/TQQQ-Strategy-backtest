"""
walk_forward.py — Walk-forward validation.
IS: 2011-10-01 to 2018-12-31
OOS: 2019-01-01 to present
Also runs rolling 3Y windows with 6M step.
"""

from typing import Callable, Dict, List, Any
import pandas as pd
import numpy as np
import logging
from dateutil.relativedelta import relativedelta

from tqqq_ftlt.config import (
    IS_START, IS_END, OOS_START, OOS_END,
    ROLLING_WINDOW_YEARS, ROLLING_STEP_MONTHS, DEFAULT_BOND,
)
from tqqq_ftlt.metrics import compute_metrics

logger = logging.getLogger(__name__)


def run_is_oos_split(
    signals_df: pd.DataFrame,
    backtest_fn: Callable,
    variant: str = "V1",
    bond_variant: str = DEFAULT_BOND,
) -> Dict[str, Any]:
    from tqqq_ftlt.strategy import generate_positions
    results = {}
    for period_name, start, end in [("IS", IS_START, IS_END), ("OOS", OOS_START, OOS_END)]:
        period_signals = signals_df.loc[start:end]
        if period_signals.empty:
            results[period_name] = {}
            continue
        positions = generate_positions(period_signals, variant=variant, bond_variant=bond_variant)
        equity, trades = backtest_fn(positions, period_signals, variant=variant, bond_variant=bond_variant)
        results[period_name] = compute_metrics(equity, trades, positions)
        results[f"{period_name}_equity"] = equity

    is_m, oos_m = results.get("IS", {}), results.get("OOS", {})
    degradation = {}
    for key in ["cagr", "sharpe", "calmar", "sortino"]:
        is_val = is_m.get(key, 0) or 0
        oos_val = oos_m.get(key, 0) or 0
        degradation[key] = (is_val - oos_val) / abs(is_val) if abs(is_val) > 1e-6 else 0.0

    red_flags = [k for k, v in degradation.items() if v > 0.50]
    return {
        "is_metrics": is_m, "oos_metrics": oos_m,
        "degradation": degradation, "red_flags": red_flags,
        "is_equity": results.get("IS_equity", pd.Series(dtype=float)),
        "oos_equity": results.get("OOS_equity", pd.Series(dtype=float)),
    }


def run_rolling_windows(
    signals_df: pd.DataFrame,
    backtest_fn: Callable,
    variant: str = "V1",
    bond_variant: str = DEFAULT_BOND,
    window_years: int = ROLLING_WINDOW_YEARS,
    step_months: int = ROLLING_STEP_MONTHS,
) -> pd.DataFrame:
    from tqqq_ftlt.strategy import generate_positions
    records = []
    start = pd.Timestamp(signals_df.index[0])
    end = pd.Timestamp(signals_df.index[-1])
    window_end = start + relativedelta(years=window_years)
    while window_end <= end:
        window_signals = signals_df.loc[start.strftime("%Y-%m-%d"):window_end.strftime("%Y-%m-%d")]
        if len(window_signals) >= 100:
            try:
                positions = generate_positions(window_signals, variant=variant, bond_variant=bond_variant)
                equity, trades = backtest_fn(positions, window_signals, variant=variant, bond_variant=bond_variant)
                m = compute_metrics(equity, trades, positions)
                records.append({"window_start": start, "window_end": window_end,
                                 "cagr": m.get("cagr", np.nan), "sharpe": m.get("sharpe", np.nan),
                                 "calmar": m.get("calmar", np.nan), "max_dd": m.get("max_dd", np.nan),
                                 "sortino": m.get("sortino", np.nan), "total_return": m.get("total_return", np.nan)})
            except Exception as e:
                logger.warning(f"Rolling window failed: {e}")
        start += relativedelta(months=step_months)
        window_end = start + relativedelta(years=window_years)
    return pd.DataFrame(records)


def run_walk_forward(
    signals_df: pd.DataFrame,
    backtest_fn: Callable,
    variants: List[str] = None,
    bond_variant: str = DEFAULT_BOND,
) -> Dict[str, Any]:
    if variants is None:
        variants = ["V1"]
    all_results = {}
    for variant in variants:
        logger.info(f"Walk-forward for variant {variant}")
        all_results[variant] = {
            "is_oos": run_is_oos_split(signals_df, backtest_fn, variant=variant, bond_variant=bond_variant),
            "rolling": run_rolling_windows(signals_df, backtest_fn, variant=variant, bond_variant=bond_variant),
        }
    return all_results


def format_walk_forward_summary(wf_results: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for variant, result in wf_results.items():
        is_oos = result.get("is_oos", {})
        is_m = is_oos.get("is_metrics", {})
        oos_m = is_oos.get("oos_metrics", {})
        deg = is_oos.get("degradation", {})
        red_flags = is_oos.get("red_flags", [])
        rows.append({
            "variant": variant,
            "is_cagr": is_m.get("cagr", np.nan), "oos_cagr": oos_m.get("cagr", np.nan),
            "is_sharpe": is_m.get("sharpe", np.nan), "oos_sharpe": oos_m.get("sharpe", np.nan),
            "is_calmar": is_m.get("calmar", np.nan), "oos_calmar": oos_m.get("calmar", np.nan),
            "is_max_dd": is_m.get("max_dd", np.nan), "oos_max_dd": oos_m.get("max_dd", np.nan),
            "cagr_degradation": deg.get("cagr", np.nan), "sharpe_degradation": deg.get("sharpe", np.nan),
            "red_flags": "|".join(red_flags) if red_flags else "None",
        })
    return pd.DataFrame(rows)
