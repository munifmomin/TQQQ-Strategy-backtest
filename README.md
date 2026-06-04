# TQQQ For The Long Term — Professional Backtest

A professional-grade backtest of the "TQQQ For The Long Term" algorithmic strategy.

## Strategy Overview

Rotates between leveraged ETFs (TQQQ, UVXY, UPRO, SQQQ) and bonds based on market regime and momentum signals:

- **Bull regime** (SPY > 200D SMA): Hold TQQQ; rotate to UVXY when overbought (RSI ≥ 79)
- **Bear regime** (SPY < 200D SMA): Rotate between TQQQ, UPRO, SQQQ/bonds based on RSI levels

## Quick Start

```bash
pip install -r requirements.txt

# Fast first run (skip optimization)
python -m tqqq_ftlt.main --skip-optimize

# Full run with grid search
python -m tqqq_ftlt.main

# Other options
python -m tqqq_ftlt.main --force-refresh       # re-download data
python -m tqqq_ftlt.main --variant V1           # single variant
python -m tqqq_ftlt.main --bond TLT             # different bond
```

## Project Structure

```
tqqq_ftlt/
  config.py        — All constants and parameters
  data.py          — yfinance download + parquet cache
  signals.py       — Wilder RSI (manual EWM), SMA
  strategy.py      — Decision logic, position generation
  backtest.py      — Daily event-loop engine, slippage modeling
  metrics.py       — CAGR, Sharpe, Sortino, Calmar, max DD
  walk_forward.py  — IS/OOS split + rolling 3Y windows
  optimize.py      — Grid search + structural improvements S1-S5
  charts.py        — Matplotlib visualizations
  main.py          — Pipeline orchestration
```

## Position Sizing Variants

| Variant | Description |
|---------|-------------|
| V1 | 100% allocation to signal instrument |
| V2 | 80% primary, 20% cash |
| V3 | 60% primary, 40% cash |
| V4 | 50% TQQQ always-on (bull) + 50% rotational |

## Cost Model

- **Commission**: $0
- **Slippage**: 5 bps/side (10 bps for UVXY, SQQQ, UPRO)
- **Expense Ratios**: Already in yfinance adjusted prices — not double-applied

## Outputs

All saved to `output/`:

| File | Description |
|------|-------------|
| `results_summary.csv` | All strategy + benchmark metrics |
| `equity_curves.png` | Log-scale equity curves |
| `drawdown_chart.png` | Drawdown underwater chart |
| `annual_returns_heatmap.png` | Annual returns by year |
| `rolling_metrics.png` | Rolling 3Y Sharpe/Sortino/CAGR |
| `optimization_surface.png` | Calmar heatmap over param space |
| `trade_log.csv` | All individual trades |
| `regime_breakdown.csv` | Bull/bear regime performance |
| `walk_forward_summary.csv` | IS vs OOS metrics |

## Optimization

Grid search on IS period (2011–2018) over 6 parameters. Structural improvements tested:
- **S1**: UVXY > 40 → bonds
- **S2**: 15% trailing stop → cash for N days
- **S3**: Replace UVXY with IEF when overbought
- **S4**: Position sizing based on VIX level
- **S5**: Require 2 consecutive days signal before rotating
