"""
charts.py — All matplotlib charts for backtest visualization.
"""

import os
import logging
from typing import Dict, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings("ignore")

from tqqq_ftlt.config import OUTPUT_DIR

logger = logging.getLogger(__name__)

COLORS = {
    "V1": "#1f77b4", "V2": "#ff7f0e", "V3": "#2ca02c", "V4": "#d62728",
    "QQQ": "#9467bd", "TQQQ_BH": "#8c564b", "SPY": "#e377c2", "60_40": "#7f7f7f",
}

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


def _ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_equity_curves(
    strategy_curves: Dict[str, pd.Series],
    benchmark_curves: Dict[str, pd.Series],
    save_path: Optional[str] = None,
) -> str:
    _ensure_output_dir()
    if save_path is None:
        save_path = os.path.join(OUTPUT_DIR, "equity_curves.png")
    fig, ax = plt.subplots(figsize=(14, 8))
    for name, curve in strategy_curves.items():
        if curve.empty: continue
        ax.semilogy((curve / curve.iloc[0] * 100).index,
                    (curve / curve.iloc[0] * 100).values,
                    label=name, linewidth=2, color=COLORS.get(name))
    for name, curve in benchmark_curves.items():
        if curve.empty: continue
        ax.semilogy((curve / curve.iloc[0] * 100).index,
                    (curve / curve.iloc[0] * 100).values,
                    label=f"{name} B&H", linewidth=1.5, linestyle="--",
                    color=COLORS.get(name), alpha=0.8)
    ax.set_title("TQQQ For The Long Term — Equity Curves (log scale, base=100)", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value (log scale)")
    ax.legend(loc="upper left", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved equity curves to {save_path}")
    return save_path


def plot_drawdowns(
    strategy_curves: Dict[str, pd.Series],
    benchmark_curves: Dict[str, pd.Series] = None,
    save_path: Optional[str] = None,
) -> str:
    _ensure_output_dir()
    if save_path is None:
        save_path = os.path.join(OUTPUT_DIR, "drawdown_chart.png")
    fig, ax = plt.subplots(figsize=(14, 7))
    all_curves = {**strategy_curves, **({f"{k}_BH": v for k, v in benchmark_curves.items()} if benchmark_curves else {})}
    for name, curve in all_curves.items():
        if curve.empty: continue
        dd = (curve - curve.cummax()) / curve.cummax() * 100
        color = COLORS.get(name.replace("_BH", ""))
        ax.fill_between(dd.index, dd.values, 0, alpha=0.3, color=color, label=name)
        ax.plot(dd.index, dd.values, color=color, linewidth=0.8, linestyle="--" if "_BH" in name else "-")
    ax.set_title("Drawdown Analysis", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(loc="lower left", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_annual_returns_heatmap(
    annual_returns_dict: Dict[str, pd.Series],
    save_path: Optional[str] = None,
) -> str:
    _ensure_output_dir()
    if save_path is None:
        save_path = os.path.join(OUTPUT_DIR, "annual_returns_heatmap.png")
    frames = {name: s * 100 for name, s in annual_returns_dict.items() if s is not None and not s.empty}
    if not frames:
        return save_path
    matrix = pd.DataFrame(frames).T.sort_index(axis=1)
    fig, ax = plt.subplots(figsize=(max(12, len(matrix.columns) * 0.8), max(6, len(matrix) * 0.8)))
    im = ax.imshow(matrix.values, cmap="RdYlGn", aspect="auto", vmin=-60, vmax=100)
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns.tolist(), rotation=45, ha="right")
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index.tolist())
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            val = matrix.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                        fontsize=8, color="black" if abs(val) < 50 else "white")
    plt.colorbar(im, ax=ax, label="Annual Return (%)")
    ax.set_title("Annual Returns Heatmap (%)", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_rolling_metrics(
    rolling_metrics_dict: Dict[str, pd.DataFrame],
    save_path: Optional[str] = None,
) -> str:
    _ensure_output_dir()
    if save_path is None:
        save_path = os.path.join(OUTPUT_DIR, "rolling_metrics.png")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    for ax, metric, label in zip(axes,
        ["sharpe", "sortino", "cagr", "max_dd"],
        ["Rolling Sharpe (3Y)", "Rolling Sortino (3Y)", "Rolling CAGR (3Y)", "Rolling Max DD (3Y)"]):
        for name, df in rolling_metrics_dict.items():
            if df.empty or metric not in df.columns: continue
            series = df[metric] * 100 if metric in ("cagr", "max_dd") else df[metric]
            ax.plot(series.index, series.values, label=name, color=COLORS.get(name), linewidth=1.5)
        ax.set_title(label)
        ax.set_xlabel("Date")
        ax.legend(fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.suptitle("Rolling 3-Year Metrics", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_optimization_surface(
    opt_results: pd.DataFrame,
    save_path: Optional[str] = None,
) -> str:
    _ensure_output_dir()
    if save_path is None:
        save_path = os.path.join(OUTPUT_DIR, "optimization_surface.png")
    if opt_results.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No optimization results available", ha="center", va="center", transform=ax.transAxes)
        plt.savefig(save_path, dpi=150)
        plt.close()
        return save_path
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, x_col, y_col, title in [
        (axes[0], "spy_sma", "tqqq_ob_rsi", "Calmar: SPY SMA vs TQQQ OB RSI"),
        (axes[1], "spy_os_rsi", "tqqq_os_rsi", "Calmar: TQQQ OS RSI vs SPY OS RSI"),
    ]:
        if x_col in opt_results.columns and y_col in opt_results.columns:
            pivot = opt_results.pivot_table(values="is_calmar", index=y_col, columns=x_col, aggfunc="mean")
            if not pivot.empty:
                im = ax.imshow(pivot.values, cmap="viridis", aspect="auto")
                ax.set_xticks(range(len(pivot.columns)))
                ax.set_xticklabels([str(c) for c in pivot.columns], rotation=45, fontsize=8)
                ax.set_yticks(range(len(pivot.index)))
                ax.set_yticklabels([str(r) for r in pivot.index], fontsize=8)
                ax.set_title(title)
                plt.colorbar(im, ax=ax)
    plt.suptitle("Optimization Surface (IS Period)", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_regime_breakdown(regime_df: pd.DataFrame, save_path: Optional[str] = None) -> str:
    _ensure_output_dir()
    if save_path is None:
        save_path = os.path.join(OUTPUT_DIR, "regime_breakdown.png")
    if regime_df.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No regime data", ha="center", va="center", transform=ax.transAxes)
        plt.savefig(save_path)
        plt.close()
        return save_path
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    for ax, metric, label in [(axes[0], "cagr", "CAGR (%)"), (axes[1], "volatility", "Volatility (%)"), (axes[2], "total_return", "Total Return (%)")]:
        if metric in regime_df.columns:
            colors = ["#2ca02c" if r == "bull" else "#d62728" for r in regime_df.get("regime", ["unknown"] * len(regime_df))]
            ax.bar(regime_df.get("regime", range(len(regime_df))), regime_df[metric] * 100, color=colors)
            ax.set_title(label)
    plt.suptitle("Performance by Market Regime", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_walk_forward(wf_summary: pd.DataFrame, save_path: Optional[str] = None) -> str:
    _ensure_output_dir()
    if save_path is None:
        save_path = os.path.join(OUTPUT_DIR, "walk_forward_summary.png")
    if wf_summary.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No walk-forward data", ha="center", va="center", transform=ax.transAxes)
        plt.savefig(save_path)
        plt.close()
        return save_path
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    x = range(len(wf_summary))
    labels = wf_summary.get("variant", pd.Series([str(i) for i in x])).tolist()
    for ax, (is_col, oos_col, title) in zip(axes, [
        ("is_cagr", "oos_cagr", "CAGR"), ("is_sharpe", "oos_sharpe", "Sharpe"), ("is_calmar", "oos_calmar", "Calmar")
    ]):
        if is_col in wf_summary.columns and oos_col in wf_summary.columns:
            is_vals = wf_summary[is_col] * 100 if "cagr" in is_col else wf_summary[is_col]
            oos_vals = wf_summary[oos_col] * 100 if "cagr" in oos_col else wf_summary[oos_col]
            ax.bar([xi - 0.175 for xi in x], is_vals, 0.35, label="IS", color="#1f77b4")
            ax.bar([xi + 0.175 for xi in x], oos_vals, 0.35, label="OOS", color="#ff7f0e")
            ax.set_xticks(list(x))
            ax.set_xticklabels(labels, rotation=45)
            ax.set_title(f"{title}: IS vs OOS")
            ax.legend()
    plt.suptitle("Walk-Forward Validation: IS vs OOS", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path
