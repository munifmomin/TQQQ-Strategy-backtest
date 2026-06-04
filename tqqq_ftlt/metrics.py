"""
metrics.py — Compute performance metrics from an equity curve.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

from tqqq_ftlt.config import TRADING_DAYS_PER_YEAR, RISK_FREE_RATE


def compute_cagr(equity: pd.Series) -> float:
    if equity.empty or len(equity) < 2 or equity.iloc[0] <= 0:
        return 0.0
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    return ((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) if years > 0 else 0.0


def compute_total_return(equity: pd.Series) -> float:
    if equity.empty or equity.iloc[0] <= 0:
        return 0.0
    return (equity.iloc[-1] / equity.iloc[0]) - 1


def compute_volatility(equity: pd.Series, annualize: bool = True) -> float:
    if equity.empty or len(equity) < 2:
        return 0.0
    vol = equity.pct_change().dropna().std()
    return vol * np.sqrt(TRADING_DAYS_PER_YEAR) if annualize else vol


def compute_max_drawdown(equity: pd.Series) -> Dict[str, Any]:
    if equity.empty:
        return {"max_dd": 0.0, "duration_days": 0, "recovery_days": 0,
                "start_date": None, "trough_date": None, "recovery_date": None}
    equity_clean = equity.dropna()
    rolling_max = equity_clean.cummax()
    drawdown = (equity_clean - rolling_max) / rolling_max
    max_dd = drawdown.min()
    trough_idx = drawdown.idxmin()
    peaks_before = rolling_max[:trough_idx]
    start_idx = peaks_before[peaks_before == equity_clean[:trough_idx].max()].last_valid_index()
    if start_idx is None:
        start_idx = equity_clean.index[0]
    peak_val = rolling_max[trough_idx]
    after_trough = equity_clean[trough_idx:]
    recovered = after_trough[after_trough >= peak_val]
    recovery_date = recovered.index[0] if len(recovered) > 0 else None
    return {
        "max_dd": max_dd,
        "duration_days": (trough_idx - start_idx).days if start_idx else 0,
        "recovery_days": (recovery_date - trough_idx).days if recovery_date else None,
        "start_date": start_idx, "trough_date": trough_idx, "recovery_date": recovery_date,
    }


def compute_sharpe(equity: pd.Series, risk_free: float = RISK_FREE_RATE) -> float:
    if equity.empty or len(equity) < 2:
        return 0.0
    daily_returns = equity.pct_change().dropna()
    excess = daily_returns - risk_free / TRADING_DAYS_PER_YEAR
    return (excess.mean() / excess.std()) * np.sqrt(TRADING_DAYS_PER_YEAR) if excess.std() != 0 else 0.0


def compute_sortino(equity: pd.Series, risk_free: float = RISK_FREE_RATE) -> float:
    if equity.empty or len(equity) < 2:
        return 0.0
    daily_returns = equity.pct_change().dropna()
    excess = daily_returns - risk_free / TRADING_DAYS_PER_YEAR
    downside = excess[excess < 0]
    if len(downside) == 0:
        return 0.0
    downside_std = np.sqrt((downside ** 2).mean()) * np.sqrt(TRADING_DAYS_PER_YEAR)
    return (excess.mean() * TRADING_DAYS_PER_YEAR) / downside_std if downside_std != 0 else 0.0


def compute_calmar(equity: pd.Series) -> float:
    cagr = compute_cagr(equity)
    max_dd = abs(compute_max_drawdown(equity)["max_dd"])
    return cagr / max_dd if max_dd != 0 else float("inf")


def compute_annual_returns(equity: pd.Series) -> pd.Series:
    if equity.empty:
        return pd.Series(dtype=float)
    first_year = equity.index[0].year
    annual_returns = {}
    for yr in sorted(set(equity.index.year)):
        year_data = equity[equity.index.year == yr]
        if year_data.empty:
            continue
        start_val = equity.iloc[0] if yr == first_year else equity[equity.index.year == (yr - 1)].iloc[-1]
        if start_val > 0:
            annual_returns[yr] = (year_data.iloc[-1] / start_val) - 1
    return pd.Series(annual_returns)


def compute_trade_stats(trade_log: pd.DataFrame, equity: pd.Series) -> Dict[str, Any]:
    if trade_log is None or trade_log.empty:
        return {"trade_count": 0, "avg_holding_days": 0, "win_rate": 0.0, "trades_per_year": 0.0}
    buys = trade_log[trade_log["action"] == "BUY"].reset_index() if "action" in trade_log.columns else pd.DataFrame()
    sells = trade_log[trade_log["action"] == "SELL"].reset_index() if "action" in trade_log.columns else pd.DataFrame()
    trade_count = len(buys)
    holding_days, returns = [], []
    bi, si = 0, 0
    while bi < len(buys) and si < len(sells):
        b, s = buys.iloc[bi], sells.iloc[si]
        bd = b.get("date", b.name)
        sd = s.get("date", s.name)
        if sd >= bd:
            holding_days.append((sd - bd).days)
            bp, sp = b.get("price", 1), s.get("price", 1)
            if bp > 0: returns.append((sp / bp) - 1)
            bi += 1; si += 1
        else:
            si += 1
    years = (equity.index[-1] - equity.index[0]).days / 365.25 if not equity.empty else 1
    return {
        "trade_count": trade_count,
        "avg_holding_days": np.mean(holding_days) if holding_days else 0,
        "win_rate": np.mean([r > 0 for r in returns]) if returns else 0.0,
        "trades_per_year": trade_count / years if years > 0 else 0,
    }


def compute_regime_breakdown(equity: pd.Series, positions_df: pd.DataFrame) -> pd.DataFrame:
    if equity.empty or positions_df.empty:
        return pd.DataFrame()
    combined = pd.DataFrame({"equity": equity})
    combined["daily_return"] = combined["equity"].pct_change()
    if "regime" in positions_df.columns:
        combined = combined.join(positions_df[["regime", "instrument"]], how="left")
        combined["regime"] = combined["regime"].ffill()
        combined["instrument"] = combined["instrument"].ffill()
    else:
        combined["regime"] = "unknown"
    records = []
    for regime, group in combined.groupby("regime"):
        ge = group["equity"].dropna()
        if len(ge) < 2: continue
        records.append({"regime": regime, "days": len(group),
                        "cagr": compute_cagr(ge), "volatility": compute_volatility(ge),
                        "total_return": compute_total_return(ge)})
    return pd.DataFrame(records)


def compute_rolling_metrics(equity: pd.Series, window: int = 252) -> pd.DataFrame:
    records = []
    for i in range(window, len(equity)):
        w = equity.iloc[i - window:i + 1]
        dd = compute_max_drawdown(w)
        records.append({"date": equity.index[i], "sharpe": compute_sharpe(w),
                        "sortino": compute_sortino(w), "cagr": compute_cagr(w), "max_dd": dd["max_dd"]})
    return pd.DataFrame(records).set_index("date") if records else pd.DataFrame()


def compute_metrics(
    equity_curve: pd.Series,
    trade_log: Optional[pd.DataFrame] = None,
    positions_df: Optional[pd.DataFrame] = None,
    risk_free: float = RISK_FREE_RATE,
) -> Dict[str, Any]:
    if equity_curve.empty:
        return {}
    dd_info = compute_max_drawdown(equity_curve)
    tl = pd.DataFrame() if (trade_log is None or (hasattr(trade_log, "empty") and trade_log.empty)) else trade_log
    trade_stats = compute_trade_stats(tl, equity_curve)
    return {
        "total_return": compute_total_return(equity_curve),
        "cagr": compute_cagr(equity_curve),
        "volatility": compute_volatility(equity_curve),
        "max_dd": dd_info["max_dd"],
        "max_dd_duration_days": dd_info["duration_days"],
        "max_dd_recovery_days": dd_info["recovery_days"],
        "max_dd_start": dd_info["start_date"],
        "max_dd_trough": dd_info["trough_date"],
        "max_dd_recovery": dd_info["recovery_date"],
        "calmar": compute_calmar(equity_curve),
        "sortino": compute_sortino(equity_curve, risk_free),
        "sharpe": compute_sharpe(equity_curve, risk_free),
        "trade_count": trade_stats["trade_count"],
        "avg_holding_days": trade_stats["avg_holding_days"],
        "win_rate": trade_stats["win_rate"],
        "trades_per_year": trade_stats["trades_per_year"],
        "annual_returns": compute_annual_returns(equity_curve),
        "start_date": equity_curve.index[0],
        "end_date": equity_curve.index[-1],
    }
