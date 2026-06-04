"""
main.py — Orchestrates the complete TQQQ For The Long Term backtest pipeline.

Usage:
    python -m tqqq_ftlt.main
    python -m tqqq_ftlt.main --skip-optimize
    python -m tqqq_ftlt.main --force-refresh
    python -m tqqq_ftlt.main --variant V1 --bond TLT
"""

import argparse
import logging
import os
import warnings
from typing import Dict, Any

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="TQQQ For The Long Term Backtest")
    parser.add_argument("--skip-optimize", action="store_true", help="Skip grid search optimization")
    parser.add_argument("--skip-walk-forward", action="store_true", help="Skip walk-forward analysis")
    parser.add_argument("--force-refresh", action="store_true", help="Re-download all price data")
    parser.add_argument("--variant", type=str, default=None, help="Run only one variant (V1/V2/V3/V4)")
    parser.add_argument("--bond", type=str, default="IEF", help="Bond instrument (BSV/IEF/TLT)")
    return parser.parse_args()


def fmt_pct(v, digits=1) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)): return "N/A"
    return f"{v * 100:.{digits}f}%"


def fmt_float(v, digits=2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)): return "N/A"
    return f"{v:.{digits}f}"


def print_metrics_table(metrics_by_name: Dict[str, Dict[str, Any]]) -> None:
    cols = ["Name", "CAGR", "Total Ret", "Vol", "Max DD", "Sharpe", "Sortino", "Calmar", "Trades", "Win%", "Avg Hold"]
    widths = [18, 10, 10, 8, 8, 8, 8, 8, 7, 7, 9]
    header = "  ".join(c.ljust(w) for c, w in zip(cols, widths))
    sep = "  ".join("-" * w for w in widths)
    print("\n" + "=" * len(sep))
    print("TQQQ FOR THE LONG TERM — PERFORMANCE SUMMARY")
    print("=" * len(sep))
    print(header)
    print(sep)
    for name, m in metrics_by_name.items():
        row = [name[:18], fmt_pct(m.get("cagr")), fmt_pct(m.get("total_return")),
               fmt_pct(m.get("volatility")), fmt_pct(m.get("max_dd")),
               fmt_float(m.get("sharpe")), fmt_float(m.get("sortino")), fmt_float(m.get("calmar")),
               str(int(m.get("trade_count", 0))), fmt_pct(m.get("win_rate")),
               f"{m.get('avg_holding_days', 0):.1f}d"]
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))
    print(sep + "\n")


def run_pipeline(args) -> None:
    from tqqq_ftlt.config import TICKERS, BACKTEST_START, BACKTEST_END, OUTPUT_DIR, VARIANTS, DEFAULT_BOND, INITIAL_CAPITAL
    from tqqq_ftlt.data import download_data, validate_data
    from tqqq_ftlt.signals import compute_all_signals
    from tqqq_ftlt.strategy import generate_positions
    from tqqq_ftlt.backtest import run_backtest, run_benchmark, run_60_40_benchmark
    from tqqq_ftlt.metrics import compute_metrics, compute_rolling_metrics, compute_regime_breakdown
    from tqqq_ftlt.walk_forward import run_walk_forward, format_walk_forward_summary
    from tqqq_ftlt.optimize import run_grid_search, test_structural_improvements
    from tqqq_ftlt.charts import (plot_equity_curves, plot_drawdowns, plot_annual_returns_heatmap,
                                   plot_rolling_metrics, plot_optimization_surface,
                                   plot_regime_breakdown, plot_walk_forward)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    bond_variant = args.bond

    # 1. DATA
    logger.info("Step 1: Downloading/loading price data")
    price_data = download_data(tickers=TICKERS, start=BACKTEST_START, end=BACKTEST_END,
                               force_refresh=args.force_refresh)
    _, issues = validate_data(price_data)
    for ticker, issue in issues.items():
        logger.warning(f"Data issue {ticker}: {issue}")
    logger.info(f"Available tickers: {list(price_data.keys())}")

    # 2. SIGNALS
    logger.info("Step 2: Computing signals")
    signals_df = compute_all_signals(price_data)
    logger.info(f"Signals: {len(signals_df)} rows, {signals_df.index[0].date()} to {signals_df.index[-1].date()}")

    # 3. STRATEGY VARIANTS
    variants = [args.variant] if args.variant else VARIANTS
    logger.info(f"Step 3: Running variants: {variants}")
    strategy_equities, strategy_metrics, strategy_trades, strategy_positions = {}, {}, {}, {}
    all_trade_logs = []

    for variant in variants:
        logger.info(f"  Running {variant}")
        positions = generate_positions(signals_df, variant=variant, bond_variant=bond_variant)
        equity, trades = run_backtest(positions, signals_df, variant=variant, bond_variant=bond_variant)
        metrics = compute_metrics(equity, trades, positions)
        strategy_equities[variant] = equity
        strategy_metrics[variant] = metrics
        strategy_trades[variant] = trades
        strategy_positions[variant] = positions
        if not trades.empty:
            tc = trades.copy(); tc["variant"] = variant; all_trade_logs.append(tc)
        logger.info(f"  {variant}: CAGR={fmt_pct(metrics.get('cagr'))}, MaxDD={fmt_pct(metrics.get('max_dd'))}, Sharpe={fmt_float(metrics.get('sharpe'))}")

    # 4. BENCHMARKS
    logger.info("Step 4: Running benchmarks")
    benchmark_equities, benchmark_metrics = {}, {}
    for bt in ["QQQ", "TQQQ", "SPY"]:
        if bt in price_data:
            eq = run_benchmark(bt, signals_df, initial_capital=INITIAL_CAPITAL)
            key = "TQQQ_BH" if bt == "TQQQ" else bt
            benchmark_equities[key] = eq
            benchmark_metrics[key] = compute_metrics(eq, pd.DataFrame())
    eq_6040 = run_60_40_benchmark(signals_df, initial_capital=INITIAL_CAPITAL)
    benchmark_equities["60_40"] = eq_6040
    benchmark_metrics["60_40"] = compute_metrics(eq_6040, pd.DataFrame())

    # 5. WALK-FORWARD
    wf_summary_df = pd.DataFrame()
    if not args.skip_walk_forward:
        logger.info("Step 5: Walk-forward validation")
        wf_results = run_walk_forward(signals_df, backtest_fn=run_backtest,
                                      variants=variants[:2], bond_variant=bond_variant)
        wf_summary_df = format_walk_forward_summary(wf_results)
        wf_summary_df.to_csv(os.path.join(OUTPUT_DIR, "walk_forward_summary.csv"), index=False)
        logger.info("Walk-forward complete")
    else:
        logger.info("Step 5: Skipping walk-forward")

    # 6. OPTIMIZATION
    opt_results, structural_results = pd.DataFrame(), pd.DataFrame()
    if not args.skip_optimize:
        logger.info("Step 6: Running grid search optimization")
        opt_results = run_grid_search(price_data, variant="V1", bond_variant=bond_variant, fast_mode=True)
        if not opt_results.empty:
            opt_results.to_csv(os.path.join(OUTPUT_DIR, "optimization_results.csv"), index=False)
            logger.info(f"Top params by IS Calmar:")
            for _, row in opt_results.head(5).iterrows():
                logger.info(f"  SPY_SMA={int(row.spy_sma)}, OB={row.tqqq_ob_rsi}, OS={row.tqqq_os_rsi}, Calmar={row.is_calmar:.2f}")
        logger.info("Step 6b: Testing structural improvements")
        structural_results = test_structural_improvements(price_data, strategy_metrics.get("V1", {}),
                                                          variant="V1", bond_variant=bond_variant)
        if not structural_results.empty:
            structural_results.to_csv(os.path.join(OUTPUT_DIR, "structural_improvements.csv"), index=False)
    else:
        logger.info("Step 6: Skipping optimization")

    # 7. CHARTS
    logger.info("Step 7: Generating charts")
    plot_equity_curves(strategy_equities, benchmark_equities)
    plot_drawdowns(strategy_equities, benchmark_equities)
    annual_returns_all = {}
    for name, m in {**strategy_metrics, **benchmark_metrics}.items():
        ar = m.get("annual_returns")
        if ar is not None and not ar.empty:
            annual_returns_all[name] = ar
    plot_annual_returns_heatmap(annual_returns_all)
    rolling_all = {}
    for name, curve in {**strategy_equities, **benchmark_equities}.items():
        if not curve.empty and len(curve) > 252:
            rm = compute_rolling_metrics(curve, window=252)
            if not rm.empty: rolling_all[name] = rm
    plot_rolling_metrics(rolling_all)
    plot_optimization_surface(opt_results)
    if "V1" in strategy_equities and "V1" in strategy_positions:
        regime_df = compute_regime_breakdown(strategy_equities["V1"], strategy_positions["V1"])
        regime_df.to_csv(os.path.join(OUTPUT_DIR, "regime_breakdown.csv"), index=False)
        plot_regime_breakdown(regime_df)
    if not wf_summary_df.empty:
        plot_walk_forward(wf_summary_df)

    # 8. SAVE CSV OUTPUTS
    logger.info("Step 8: Saving CSV outputs")
    summary_rows = []
    for name, m in {**strategy_metrics, **benchmark_metrics}.items():
        summary_rows.append({"strategy": name, "total_return": m.get("total_return"),
                              "cagr": m.get("cagr"), "volatility": m.get("volatility"),
                              "max_dd": m.get("max_dd"), "max_dd_duration_days": m.get("max_dd_duration_days"),
                              "sharpe": m.get("sharpe"), "sortino": m.get("sortino"),
                              "calmar": m.get("calmar"), "trade_count": m.get("trade_count"),
                              "avg_holding_days": m.get("avg_holding_days"),
                              "win_rate": m.get("win_rate"), "trades_per_year": m.get("trades_per_year"),
                              "start_date": m.get("start_date"), "end_date": m.get("end_date")})
    pd.DataFrame(summary_rows).to_csv(os.path.join(OUTPUT_DIR, "results_summary.csv"), index=False)
    if all_trade_logs:
        pd.concat(all_trade_logs).to_csv(os.path.join(OUTPUT_DIR, "trade_log.csv"))
    logger.info(f"All outputs saved to {OUTPUT_DIR}")

    # 9. CONSOLE SUMMARY
    print_metrics_table({**strategy_metrics, **benchmark_metrics})
    if not wf_summary_df.empty:
        print("WALK-FORWARD SUMMARY:")
        print(wf_summary_df.to_string(index=False))
        print()
    if not structural_results.empty:
        print("STRUCTURAL IMPROVEMENTS (S1-S5):")
        print(structural_results.to_string(index=False))
        print()
    logger.info("Pipeline complete.")


def main():
    run_pipeline(parse_args())


if __name__ == "__main__":
    main()
