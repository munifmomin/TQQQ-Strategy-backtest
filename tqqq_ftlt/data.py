"""
data.py — Download and cache OHLCV data using yfinance.
Data is cached to parquet files in data/cache/ to avoid repeated downloads.
"""

import os
import logging
from typing import Dict, Optional, Tuple
import pandas as pd
import numpy as np
import yfinance as yf

from tqqq_ftlt.config import (
    TICKERS, BACKTEST_START, BACKTEST_END, DATA_CACHE_DIR
)

logger = logging.getLogger(__name__)


def _cache_path(ticker: str) -> str:
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    return os.path.join(DATA_CACHE_DIR, f"{ticker}.parquet")


def fetch_ticker(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download OHLCV data for a single ticker via yfinance.
    Uses auto_adjust=True so prices already reflect splits/dividends.
    NOTE: Expense ratios are already embedded in adjusted prices — we do NOT
          apply additional ER deductions in the backtest engine.
    """
    logger.info(f"Downloading {ticker} from {start} to {end}")
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        logger.warning(f"No data returned for {ticker}")
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    return df


def load_or_fetch(
    ticker: str,
    start: str = BACKTEST_START,
    end: str = BACKTEST_END,
    force_refresh: bool = False,
) -> pd.DataFrame:
    cache_file = _cache_path(ticker)
    if not force_refresh and os.path.exists(cache_file):
        try:
            df = pd.read_parquet(cache_file)
            df.index = pd.to_datetime(df.index)
            end_dt = pd.Timestamp(end)
            if df.index[-1] >= end_dt - pd.Timedelta(days=5):
                logger.info(f"Loaded {ticker} from cache ({len(df)} rows)")
                return df.loc[start:end]
            else:
                logger.info(f"Cache for {ticker} is stale, re-downloading")
        except Exception as e:
            logger.warning(f"Cache read failed for {ticker}: {e}")

    df = fetch_ticker(ticker, start=start, end=end)
    if not df.empty:
        df.to_parquet(cache_file)
    return df


def download_data(
    tickers: list = TICKERS,
    start: str = BACKTEST_START,
    end: str = BACKTEST_END,
    force_refresh: bool = False,
) -> Dict[str, pd.DataFrame]:
    data: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        df = load_or_fetch(ticker, start=start, end=end, force_refresh=force_refresh)
        if not df.empty:
            data[ticker] = df
        else:
            logger.warning(f"Skipping {ticker} — no data available")
    return data


def validate_data(data: Dict[str, pd.DataFrame]) -> Tuple[bool, Dict[str, str]]:
    required_cols = {"Open", "High", "Low", "Close", "Volume"}
    issues: Dict[str, str] = {}
    for ticker, df in data.items():
        if df.empty:
            issues[ticker] = "Empty DataFrame"
            continue
        missing = required_cols - set(df.columns)
        if missing:
            issues[ticker] = f"Missing columns: {missing}"
        nan_pct = df[["Open", "Close"]].isna().mean().mean()
        if nan_pct > 0.05:
            issues[ticker] = f"High NaN rate: {nan_pct:.1%}"
    return len(issues) == 0, issues


def build_price_matrix(
    data: Dict[str, pd.DataFrame],
    price_type: str = "Close",
) -> pd.DataFrame:
    frames = {}
    for ticker, df in data.items():
        if price_type in df.columns:
            frames[ticker] = df[price_type]
    combined = pd.DataFrame(frames)
    combined.index = pd.to_datetime(combined.index)
    combined.sort_index(inplace=True)
    return combined


def build_open_matrix(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    return build_price_matrix(data, "Open")


def align_data(
    data: Dict[str, pd.DataFrame],
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    all_indices = [df.index for df in data.values() if not df.empty]
    if not all_indices:
        return data
    common_index = all_indices[0]
    for idx in all_indices[1:]:
        common_index = common_index.union(idx)
    aligned = {}
    for ticker, df in data.items():
        reindexed = df.reindex(common_index).ffill()
        if start:
            reindexed = reindexed.loc[start:]
        if end:
            reindexed = reindexed.loc[:end]
        aligned[ticker] = reindexed
    return aligned
