# RL SPY/QQQ Trader

A reinforcement learning **portfolio allocation** system between **SPY**,
**QQQ**, and **cash**. A PPO agent (via `stable-baselines3`) outputs daily
target weights `[w_spy, w_qqq, w_cash]` constrained to the 3-simplex via
softmax. Trades are executed at the next session's open (no overnight-gap
exploitation).

This project mirrors the *structure* of the sibling
[`rl-stock-trader`](../rl-stock-trader) project but is much smaller in
scope: a 3-asset continuous-allocation problem instead of discrete
BUY/HOLD/SELL across the S&P 500 + Nasdaq-100.

## Architecture

```
yfinance (SPY, QQQ, ^VIX)
    ↓
ETFDownloader → SQLite cache (incremental)
    ↓
14 features per asset (RSI, MACD, BB %B, ATR%, returns, vol, SMA/EMA, ...)
    ↓
StandardScaler (fit on train only)
    ↓
AllocationEnv (Box action → softmax weights, next-open execution)
    ↓
PPO (stable-baselines3) on VecNormalize-wrapped env
    ↓
Backtest engine → equity, weights, benchmarks (SPY/QQQ/60-40)
    ↓
CSV + Plotly HTML reports
```

### Environment Design

| Component        | Definition |
|------------------|-----------|
| Observation      | 14 features × 2 assets + previous weights (3) + portfolio state (3) + VIX (1) = **35 dims** |
| Action           | `Box(low=-5, high=5, shape=(3,))` — interpreted as softmax logits |
| Weights          | `softmax(action)` over `[SPY, QQQ, CASH]` |
| Execution        | Rebalance at next-day **open**; mark portfolio at next-day **close** |
| Reward           | `clip(log_ret * 100 - turnover_cost - dd_penalty, -10, 10)` |
| Turnover cost    | `sum(|w_new - w_drifted|) × cost_bps / 10000 × 100` |
| Drawdown penalty | `-max(0, drawdown - 10%) × 0.3 × 100` |
| Truncation       | Drawdown > 50% (training only) |

### Default PPO Hyperparameters

| Parameter        | Value             |
|------------------|-------------------|
| `learning_rate`  | `3e-5`            |
| `n_steps`        | `2048`            |
| `batch_size`     | `256`             |
| `n_epochs`       | `5`               |
| `gamma`          | `0.99`            |
| `gae_lambda`     | `0.95`            |
| `clip_range`     | `0.2`             |
| `ent_coef`       | `0.01`            |
| `net_arch`       | `[256, 128, 64]`  |

Tuned for continuous Gaussian actions and a low-dimensional obs space.

## Quick Start

```bash
# 1. Create and activate virtual environment
python3.14 -m venv .venv314
source .venv314/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy and configure environment
cp .env.example .env

# 4. Train PPO (auto-downloads SPY/QQQ/^VIX from yfinance on first run)
python train.py
python train.py --timesteps 20000      # quick smoke test (~2 min)

# 5. Backtest on the OOS test window
python backtest.py --save

# 6. Re-render plots from the most recent backtest
python evaluate.py --plot

# 7. Today's target weights
python signal_runner.py
```

## Project Structure

```
rl-sp500-qqq-trader/
├── train.py                       # PPO training pipeline
├── backtest.py                    # Walk-forward backtest + reports
├── evaluate.py                    # Print metrics, re-render HTML
├── signal_runner.py               # Daily target-weights signal
├── src/
│   ├── config/settings.py         # Pydantic settings
│   ├── data/
│   │   ├── downloader.py          # yfinance → SQLite cache
│   │   ├── features.py            # 14 technical indicators
│   │   └── dataset.py             # Panel, split, scaler
│   ├── env/allocation_env.py      # Gymnasium env
│   ├── agents/ppo_agent.py        # PPO config + train helper
│   ├── backtest/engine.py         # Walk-forward backtest
│   └── utils/
│       ├── metrics.py             # Sharpe, Sortino, Calmar, MDD, win rate
│       └── visualizer.py          # Plotly: equity, drawdown, weights, monthly
├── data/                          # Auto-created; gitignored
├── models/                        # Auto-created; gitignored
├── results/                       # Backtest output; gitignored
└── logs/                          # TensorBoard logs; gitignored
```

## Configuration

All settings live in `src/config/settings.py`; override via `.env`
(copy `.env.example`).

| Variable                  | Default       | Meaning                           |
|---------------------------|---------------|-----------------------------------|
| `INITIAL_CAPITAL`         | `100000`      | Starting capital (USD)            |
| `TRANSACTION_COST_BPS`    | `10`          | Cost per trade in basis points    |
| `MAX_DRAWDOWN_TRUNCATION` | `0.50`        | Training truncation threshold     |
| `TRAIN_START / TRAIN_END` | `2005 / 2022` | Training window                   |
| `VAL_START / VAL_END`     | `2023`        | Validation window (early stop)    |
| `TEST_START / TEST_END`   | `2024 / 2026` | OOS backtest window               |

## Backtest Outputs

`python backtest.py --save` writes to `results/`:

| File                                | Description                                   |
|-------------------------------------|-----------------------------------------------|
| `backtest_{start}_{end}.csv`        | Combined equity + benchmark time series       |
| `weights_{start}_{end}.csv`         | Daily portfolio weights (SPY, QQQ, CASH)      |
| `equity_curve.html`                 | Normalised equity vs SPY / QQQ / 60-40        |
| `drawdown.html`                     | Drawdown overlay                              |
| `weights_area.html`                 | Stacked-area weights over time                |
| `monthly_returns.html`              | Monthly returns heatmap                       |

Plus a benchmark comparison table printed to stdout.

## Requirements

- Python 3.11+
- stable-baselines3, gymnasium, yfinance, ta, scikit-learn
- pandas, numpy, plotly, SQLAlchemy
- pydantic, pydantic-settings, python-dotenv

See `requirements.txt` for pinned versions.
