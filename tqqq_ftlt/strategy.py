"""
strategy.py — Apply decision logic to signals DataFrame.
Returns a position DataFrame indicating which instrument to hold each day.
"""

from typing import Optional
import pandas as pd
import numpy as np

from tqqq_ftlt.config import (
    TQQQ_OVERBOUGHT_RSI, TQQQ_OVERSOLD_RSI, SPY_OVERSOLD_RSI,
    VARIANT_ALLOCATIONS, DEFAULT_BOND,
    S1_VIX_BONDS, S1_VIX_THRESHOLD,
    S2_TRAILING_STOP, S2_TRAILING_STOP_PCT, S2_CASH_DAYS,
    S3_UVXY_REPLACE, S4_VIX_SIZING,
    S5_TWO_DAY_CONFIRM,
)


def select_bond_or_sqqq(signals_row: pd.Series, bond_variant: str = DEFAULT_BOND) -> str:
    bond_rsi_col = f"{bond_variant.lower()}_rsi10"
    sqqq_rsi = signals_row.get("sqqq_rsi10", 50.0)
    bond_rsi = signals_row.get(bond_rsi_col, 50.0)
    if pd.isna(sqqq_rsi):
        sqqq_rsi = 50.0
    if pd.isna(bond_rsi):
        bond_rsi = 50.0
    return "SQQQ" if sqqq_rsi >= bond_rsi else bond_variant


def get_target_position(
    signals_row: pd.Series,
    bond_variant: str = DEFAULT_BOND,
    tqqq_ob_rsi: float = TQQQ_OVERBOUGHT_RSI,
    tqqq_os_rsi: float = TQQQ_OVERSOLD_RSI,
    spy_os_rsi: float = SPY_OVERSOLD_RSI,
) -> str:
    """
    Decision Logic (signal at close D, execute at open D+1):
        IF spy_above_200:
            IF tqqq_rsi10 >= ob_rsi: UVXY
            ELSE: TQQQ
        ELSE:
            IF tqqq_rsi10 <= os_rsi: TQQQ
            ELIF spy_rsi10 <= spy_os: UPRO
            ELIF tqqq_above_20sma==0: max(SQQQ, BOND) by 10D RSI
            ELSE: TQQQ
    """
    spy_above = signals_row.get("spy_above_200", 1)
    tqqq_rsi = signals_row.get("tqqq_rsi10", 50.0)
    spy_rsi = signals_row.get("spy_rsi10", 50.0)
    tqqq_above_sma = signals_row.get("tqqq_above_20sma", 1)

    if pd.isna(spy_above): spy_above = 1
    if pd.isna(tqqq_rsi): tqqq_rsi = 50.0
    if pd.isna(spy_rsi): spy_rsi = 50.0
    if pd.isna(tqqq_above_sma): tqqq_above_sma = 1

    if spy_above:
        return "UVXY" if tqqq_rsi >= tqqq_ob_rsi else "TQQQ"
    else:
        if tqqq_rsi <= tqqq_os_rsi:
            return "TQQQ"
        elif spy_rsi <= spy_os_rsi:
            return "UPRO"
        elif not tqqq_above_sma:
            return select_bond_or_sqqq(signals_row, bond_variant)
        else:
            return "TQQQ"


def generate_positions(
    signals_df: pd.DataFrame,
    variant: str = "V1",
    bond_variant: str = DEFAULT_BOND,
    tqqq_ob_rsi: float = TQQQ_OVERBOUGHT_RSI,
    tqqq_os_rsi: float = TQQQ_OVERSOLD_RSI,
    spy_os_rsi: float = SPY_OVERSOLD_RSI,
    s1_vix_bonds: bool = S1_VIX_BONDS,
    s2_trailing_stop: bool = S2_TRAILING_STOP,
    s3_uvxy_replace: bool = S3_UVXY_REPLACE,
    s5_two_day_confirm: bool = S5_TWO_DAY_CONFIRM,
) -> pd.DataFrame:
    """
    Generate daily target positions DataFrame.
    V4: 50% TQQQ always-on in bull regime + 50% rotational.
    """
    allocation = VARIANT_ALLOCATIONS[variant]
    positions = []
    prev_instrument = "TQQQ"
    consecutive_signal: dict = {"instrument": None, "count": 0}

    for date, row in signals_df.iterrows():
        regime = "bull" if row.get("spy_above_200", 1) else "bear"

        if s1_vix_bonds:
            uvxy_close = row.get("uvxy_close", 0)
            if not pd.isna(uvxy_close) and uvxy_close > S1_VIX_THRESHOLD:
                positions.append({"date": date, "instrument": bond_variant,
                                   "allocation": allocation, "regime": regime,
                                   "raw_instrument": bond_variant})
                prev_instrument = bond_variant
                continue

        raw_instrument = get_target_position(
            row, bond_variant=bond_variant,
            tqqq_ob_rsi=tqqq_ob_rsi, tqqq_os_rsi=tqqq_os_rsi, spy_os_rsi=spy_os_rsi,
        )

        instrument = "IEF" if (s3_uvxy_replace and raw_instrument == "UVXY") else raw_instrument

        if s5_two_day_confirm:
            if instrument == consecutive_signal["instrument"]:
                consecutive_signal["count"] += 1
            else:
                consecutive_signal["instrument"] = instrument
                consecutive_signal["count"] = 1
            if consecutive_signal["count"] < 2:
                instrument = prev_instrument

        if variant == "V4" and regime == "bull":
            positions.append({
                "date": date,
                "instrument": f"TQQQ+{instrument}",
                "instrument_a": "TQQQ",
                "alloc_a": 0.50,
                "instrument_b": instrument,
                "alloc_b": 0.50,
                "allocation": 1.00,
                "regime": regime,
                "raw_instrument": raw_instrument,
            })
            prev_instrument = instrument
            continue

        positions.append({"date": date, "instrument": instrument,
                          "allocation": allocation, "regime": regime,
                          "raw_instrument": raw_instrument})
        prev_instrument = instrument

    pos_df = pd.DataFrame(positions).set_index("date")
    pos_df.index = pd.to_datetime(pos_df.index)
    return pos_df
