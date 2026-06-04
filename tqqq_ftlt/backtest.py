"""
backtest.py — Daily event-loop backtest engine.

Signal at close D → execute at open D+1.
Applies slippage on trades; tracks portfolio value.

NOTE: Expense ratios are already embedded in yfinance adjusted prices.
      We apply only slippage (bps per side) on each trade, NOT additional ERs.
"""

from typing import Dict, Optional, Tuple, List
import numpy as np
import pandas as pd
import logging

from tqqq_ftlt.config import (
    SLIPPAGE_BPS, INITIAL_CAPITAL,
    S2_TRAILING_STOP, S2_TRAILING_STOP_PCT, S2_CASH_DAYS,
    S4_VIX_SIZING, S4_VIX_HIGH, S4_VIX_LOW,
    S4_VIX_SIZE_HIGH, S4_VIX_SIZE_LOW,
)

logger = logging.getLogger(__name__)


def get_slippage(ticker: str) -> float:
    bps = SLIPPAGE_BPS.get(ticker, SLIPPAGE_BPS["DEFAULT"])
    return bps / 10_000.0


def get_price(row: pd.Series, ticker: str, price_type: str = "open") -> Optional[float]:
    col = f"{ticker.lower()}_{price_type}"
    val = row.get(col, np.nan)
    if pd.isna(val) or val <= 0:
        other = "close" if price_type == "open" else "open"
        val = row.get(f"{ticker.lower()}_{other}", np.nan)
    return float(val) if not pd.isna(val) and val > 0 else None


def _holdings_value(holdings: Dict[str, float], row: pd.Series, price_type: str = "close") -> float:
    total = 0.0
    for ticker, shares in holdings.items():
        px = get_price(row, ticker, price_type)
        if px:
            total += shares * px
    return total


def _portfolio_value(
    cash: float, holdings: Dict[str, float], row: pd.Series, price_type: str = "close"
) -> float:
    return cash + _holdings_value(holdings, row, price_type)


def _execute_v4(
    date, row: pd.Series,
    cash: float, holdings: Dict[str, float],
    total_val: float,
    inst_a: str, inst_b: str,
    alloc_a: float, alloc_b: float,
    trade_records: list,
) -> Tuple[float, Dict[str, float]]:
    """Execute V4 two-tranche trade at today's open."""
    target_tickers = {t for t in [inst_a, inst_b] if t not in ("CASH", "", "nan")}
    new_cash = cash
    new_holdings = dict(holdings)

    for t in list(new_holdings.keys()):
        if t not in target_tickers:
            sh = new_holdings.pop(t)
            if sh <= 0: continue
            px = get_price(row, t, "open")
            if px:
                slip = get_slippage(t)
                sell_px = px * (1 - slip)
                proceeds = sh * sell_px
                trade_records.append({"date": date, "action": "SELL", "from": t, "to": "V4",
                                       "price": sell_px, "shares": sh,
                                       "slippage_cost": sh * px * slip, "portfolio_value": new_cash + proceeds})
                new_cash += proceeds

    for inst, target_val in [(inst_a, total_val * alloc_a), (inst_b, total_val * alloc_b)]:
        if inst in ("CASH", "", "nan"): continue
        open_px = get_price(row, inst, "open")
        if not open_px: continue
        curr_shares = new_holdings.get(inst, 0.0)
        diff = target_val - curr_shares * open_px
        if diff < -1.0:
            slip = get_slippage(inst)
            sell_shares = min(abs(diff) / open_px, curr_shares)
            if sell_shares > 1e-6:
                proceeds = sell_shares * open_px * (1 - slip)
                new_cash += proceeds
                new_holdings[inst] = curr_shares - sell_shares
                trade_records.append({"date": date, "action": "SELL", "from": inst, "to": "V4",
                                       "price": open_px * (1 - slip), "shares": sell_shares,
                                       "slippage_cost": sell_shares * open_px * slip, "portfolio_value": new_cash})

    for inst, target_val in [(inst_a, total_val * alloc_a), (inst_b, total_val * alloc_b)]:
        if inst in ("CASH", "", "nan"): continue
        open_px = get_price(row, inst, "open")
        if not open_px: continue
        curr_shares = new_holdings.get(inst, 0.0)
        diff = target_val - curr_shares * open_px
        if diff > 1.0:
            slip = get_slippage(inst)
            buy_val = min(diff, new_cash)
            buy_shares = buy_val / (open_px * (1 + slip))
            if buy_shares > 1e-6:
                actual_cost = buy_shares * open_px * (1 + slip)
                new_cash -= actual_cost
                new_holdings[inst] = curr_shares + buy_shares
                trade_records.append({"date": date, "action": "BUY", "from": "V4", "to": inst,
                                       "price": open_px * (1 + slip), "shares": buy_shares,
                                       "slippage_cost": buy_shares * open_px * slip, "portfolio_value": new_cash})

    return max(new_cash, 0.0), {k: v for k, v in new_holdings.items() if v > 1e-6}


def run_backtest(
    positions_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    variant: str = "V1",
    bond_variant: str = "IEF",
    initial_capital: float = INITIAL_CAPITAL,
    s2_trailing_stop: bool = S2_TRAILING_STOP,
    s2_stop_pct: float = S2_TRAILING_STOP_PCT,
    s2_cash_days: int = S2_CASH_DAYS,
    s4_vix_sizing: bool = S4_VIX_SIZING,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Run the backtest. Returns (equity_curve, trade_log)."""
    cash = initial_capital
    holdings: Dict[str, float] = {}
    current_instrument: Optional[str] = None
    prev_v4_inst_a: Optional[str] = None
    prev_v4_inst_b: Optional[str] = None
    equity_records: List[dict] = []
    trade_records: List[dict] = []
    peak_value = initial_capital
    cash_countdown = 0
    all_dates = signals_df.index.sort_values()

    for i, date in enumerate(all_dates):
        if i == 0:
            equity_records.append({"date": date, "portfolio_value": initial_capital, "instrument": "CASH"})
            continue

        prev_date = all_dates[i - 1]
        sig_row = signals_df.loc[date]

        if s2_trailing_stop:
            total_val = _portfolio_value(cash, holdings, sig_row)
            if total_val > peak_value:
                peak_value = total_val
            if peak_value > 0 and (peak_value - total_val) / peak_value >= s2_stop_pct and cash_countdown == 0:
                cash_countdown = s2_cash_days

        if cash_countdown > 0:
            if current_instrument and current_instrument not in ("CASH", ""):
                open_px = get_price(sig_row, current_instrument, "open")
                if open_px and holdings:
                    for t, sh in list(holdings.items()):
                        slip = get_slippage(t)
                        sell_px = open_px * (1 - slip)
                        proceeds = sh * sell_px
                        trade_records.append({"date": date, "action": "SELL", "from": t, "to": "CASH",
                                               "price": sell_px, "shares": sh,
                                               "slippage_cost": sh * open_px * slip,
                                               "portfolio_value": cash + proceeds})
                        cash += proceeds
                    holdings = {}
                    current_instrument = "CASH"
            cash_countdown -= 1
            equity_records.append({"date": date, "portfolio_value": cash, "instrument": "CASH"})
            continue

        if prev_date not in positions_df.index:
            pv = _portfolio_value(cash, holdings, sig_row)
            equity_records.append({"date": date, "portfolio_value": pv, "instrument": current_instrument or "CASH"})
            continue

        pos_row = positions_df.loc[prev_date]
        is_v4_split = "instrument_a" in pos_row.index and not pd.isna(pos_row.get("instrument_a", np.nan))

        if is_v4_split:
            inst_a = str(pos_row["instrument_a"])
            inst_b = str(pos_row["instrument_b"])
            alloc_a = float(pos_row["alloc_a"])
            alloc_b = float(pos_row["alloc_b"])
            if inst_a != prev_v4_inst_a or inst_b != prev_v4_inst_b:
                total_val = _portfolio_value(cash, holdings, sig_row)
                cash, holdings = _execute_v4(date, sig_row, cash, holdings, total_val,
                                              inst_a, inst_b, alloc_a, alloc_b, trade_records)
                prev_v4_inst_a, prev_v4_inst_b = inst_a, inst_b
            current_instrument = f"{inst_a}+{inst_b}"
        else:
            target = str(pos_row["instrument"])
            alloc = float(pos_row.get("allocation", 1.0))
            if target != current_instrument:
                for t, sh in list(holdings.items()):
                    if sh <= 1e-6: continue
                    open_px = get_price(sig_row, t, "open")
                    if open_px:
                        slip = get_slippage(t)
                        sell_px = open_px * (1 - slip)
                        proceeds = sh * sell_px
                        trade_records.append({"date": date, "action": "SELL", "from": t, "to": target,
                                               "price": sell_px, "shares": sh,
                                               "slippage_cost": sh * open_px * slip,
                                               "portfolio_value": cash + proceeds})
                        cash += proceeds
                holdings = {}
                if target not in ("CASH", "", "nan"):
                    open_px = get_price(sig_row, target, "open")
                    if open_px:
                        actual_deploy = min(cash * alloc, cash)
                        slip = get_slippage(target)
                        buy_px = open_px * (1 + slip)
                        shares = actual_deploy / buy_px
                        cash -= actual_deploy
                        holdings = {target: shares}
                        trade_records.append({"date": date, "action": "BUY", "from": current_instrument or "CASH",
                                               "to": target, "price": buy_px, "shares": shares,
                                               "slippage_cost": shares * open_px * slip,
                                               "portfolio_value": cash + shares * open_px})
                current_instrument = target
                prev_v4_inst_a = prev_v4_inst_b = None

        close_pv = _portfolio_value(cash, holdings, sig_row, price_type="close")
        if close_pv > peak_value:
            peak_value = close_pv
        equity_records.append({"date": date, "portfolio_value": close_pv, "instrument": current_instrument or "CASH"})

    equity_df = pd.DataFrame(equity_records).set_index("date")
    equity_curve = equity_df["portfolio_value"].astype(float)
    equity_curve.index = pd.to_datetime(equity_curve.index)
    trade_log = pd.DataFrame(trade_records)
    if not trade_log.empty:
        trade_log["date"] = pd.to_datetime(trade_log["date"])
        trade_log = trade_log.set_index("date")
    return equity_curve, trade_log


def run_benchmark(
    ticker: str, signals_df: pd.DataFrame, initial_capital: float = INITIAL_CAPITAL
) -> pd.Series:
    close_col = f"{ticker.lower()}_close"
    open_col = f"{ticker.lower()}_open"
    if close_col not in signals_df.columns:
        return pd.Series(dtype=float)
    prices_close = signals_df[close_col].dropna()
    if prices_close.empty:
        return pd.Series(dtype=float)
    entry_price = signals_df[open_col].dropna().iloc[0] if open_col in signals_df.columns else prices_close.iloc[0]
    entry_price_with_slip = entry_price * (1 + get_slippage(ticker))
    shares = initial_capital / entry_price_with_slip
    return prices_close * shares


def run_60_40_benchmark(
    signals_df: pd.DataFrame, initial_capital: float = INITIAL_CAPITAL
) -> pd.Series:
    if "spy_close" not in signals_df.columns or "ief_close" not in signals_df.columns:
        return pd.Series(dtype=float)
    prices = signals_df[["spy_close", "ief_close"]].dropna()
    if prices.empty:
        return pd.Series(dtype=float)
    spy_shares = (initial_capital * 0.60) / prices["spy_close"].iloc[0]
    ief_shares = (initial_capital * 0.40) / prices["ief_close"].iloc[0]
    equity_records = []
    current_year = prices.index[0].year
    for date, row in prices.iterrows():
        if date.year != current_year:
            current_year = date.year
            total = spy_shares * row["spy_close"] + ief_shares * row["ief_close"]
            spy_shares = (total * 0.60 * (1 - get_slippage("SPY"))) / row["spy_close"]
            ief_shares = (total * 0.40 * (1 - get_slippage("IEF"))) / row["ief_close"]
        equity_records.append({"date": date, "portfolio_value": spy_shares * row["spy_close"] + ief_shares * row["ief_close"]})
    return pd.DataFrame(equity_records).set_index("date")["portfolio_value"]
