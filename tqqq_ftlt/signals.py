"""
signals.py — Technical signal computation.
Uses manual Wilder RSI implementation (NOT ta-lib, NOT pandas_ta).
"""

from typing import Optional
import numpy as np
import pandas as pd

from tqqq_ftlt.config import (
    SPY_SMA_PERIOD, TQQQ_OVERBOUGHT_RSI, TQQQ_OVERSOLD_RSI,
    SPY_OVERSOLD_RSI, TQQQ_SHORT_SMA_PERIOD, RSI_PERIOD,
    BOND_INSTRUMENTS,
)


def wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Compute Wilder's RSI (EWM-based, alpha=1/period).
    Matches TradingView / Bloomberg / most charting platforms.
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.rename(f"rsi_{period}")


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def compute_all_signals(
    prices: dict,
    spy_sma_period: int = SPY_SMA_PERIOD,
    tqqq_ob_rsi: float = TQQQ_OVERBOUGHT_RSI,
    tqqq_os_rsi: float = TQQQ_OVERSOLD_RSI,
    spy_os_rsi: float = SPY_OVERSOLD_RSI,
    tqqq_short_sma: int = TQQQ_SHORT_SMA_PERIOD,
    rsi_period: int = RSI_PERIOD,
) -> pd.DataFrame:
    """
    Compute all signals needed for strategy decision logic.
    Returns DataFrame with closes, SMAs, RSIs, and open prices for execution.
    """
    def get_close(ticker: str) -> Optional[pd.Series]:
        if ticker in prices and not prices[ticker].empty:
            return prices[ticker]["Close"]
        return None

    spy = get_close("SPY")
    tqqq = get_close("TQQQ")
    sqqq = get_close("SQQQ")
    uvxy = get_close("UVXY")
    upro = get_close("UPRO")
    bsv = get_close("BSV")
    ief = get_close("IEF")
    tlt = get_close("TLT")
    qqq = get_close("QQQ")

    all_series = [s for s in [spy, tqqq, sqqq, uvxy, upro, bsv, ief, tlt, qqq] if s is not None]
    idx = all_series[0].index
    for s in all_series[1:]:
        idx = idx.union(s.index)

    df = pd.DataFrame(index=idx)

    for name, series in [
        ("spy_close", spy), ("tqqq_close", tqqq), ("sqqq_close", sqqq),
        ("uvxy_close", uvxy), ("upro_close", upro),
        ("bsv_close", bsv), ("ief_close", ief), ("tlt_close", tlt),
        ("qqq_close", qqq),
    ]:
        df[name] = series.reindex(idx).ffill() if series is not None else np.nan

    df["spy_sma200"] = sma(df["spy_close"], spy_sma_period)
    df["spy_above_200"] = (df["spy_close"] > df["spy_sma200"]).astype(int)

    df["tqqq_rsi10"] = wilder_rsi(df["tqqq_close"], rsi_period)
    df["spy_rsi10"] = wilder_rsi(df["spy_close"], rsi_period)
    df["sqqq_rsi10"] = wilder_rsi(df["sqqq_close"], rsi_period)
    df["bsv_rsi10"] = wilder_rsi(df["bsv_close"], rsi_period)
    df["ief_rsi10"] = wilder_rsi(df["ief_close"], rsi_period)
    df["tlt_rsi10"] = wilder_rsi(df["tlt_close"], rsi_period)

    df["tqqq_sma20"] = sma(df["tqqq_close"], tqqq_short_sma)
    df["tqqq_above_20sma"] = (df["tqqq_close"] > df["tqqq_sma20"]).astype(int)

    for ticker, col in [
        ("SPY", "spy_open"), ("TQQQ", "tqqq_open"), ("SQQQ", "sqqq_open"),
        ("UVXY", "uvxy_open"), ("UPRO", "upro_open"),
        ("BSV", "bsv_open"), ("IEF", "ief_open"), ("TLT", "tlt_open"),
        ("QQQ", "qqq_open"),
    ]:
        if ticker in prices and not prices[ticker].empty:
            df[col] = prices[ticker]["Open"].reindex(idx).ffill()
        else:
            df[col] = np.nan

    core_cols = ["spy_above_200", "tqqq_rsi10", "spy_rsi10", "tqqq_above_20sma"]
    df = df.dropna(subset=core_cols)
    return df


def compute_signals_with_params(
    prices: dict,
    spy_sma_period: int = SPY_SMA_PERIOD,
    rsi_period: int = RSI_PERIOD,
    tqqq_short_sma: int = TQQQ_SHORT_SMA_PERIOD,
    tqqq_ob_rsi: float = TQQQ_OVERBOUGHT_RSI,
    tqqq_os_rsi: float = TQQQ_OVERSOLD_RSI,
    spy_os_rsi: float = SPY_OVERSOLD_RSI,
) -> pd.DataFrame:
    return compute_all_signals(
        prices,
        spy_sma_period=spy_sma_period,
        tqqq_ob_rsi=tqqq_ob_rsi,
        tqqq_os_rsi=tqqq_os_rsi,
        spy_os_rsi=spy_os_rsi,
        tqqq_short_sma=tqqq_short_sma,
        rsi_period=rsi_period,
    )
