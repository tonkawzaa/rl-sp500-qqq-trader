# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A reinforcement learning **portfolio allocation** system between SPY, QQQ,
and cash. A PPO agent outputs daily target weights `[w_spy, w_qqq, w_cash]`
constrained to the 3-simplex via softmax. Designed as a much narrower
sibling of [`rl-stock-trader`](../rl-stock-trader): same code structure
and tooling style, but a 3-asset continuous-allocation problem instead of
discrete BUY/HOLD/SELL across ~500 stocks.

## Commands

```bash
# Activate virtual environment
source .venv314/bin/activate

# Install dependencies
pip install -r requirements.txt

# Train PPO (downloads OHLCV on first run)
python train.py
python train.py --timesteps 20000       # quick smoke test
python train.py --turnover-penalty-scale 0.5

# Backtest on OOS test window
python backtest.py
python backtest.py --save               # CSV + HTML reports

# Re-render plots from latest backtest CSV
python evaluate.py --plot

# Today's target weights
python signal_runner.py
```

## Configuration

All settings in `src/config/settings.py` (Pydantic `BaseSettings`). Override
via `.env`. Key knobs:

| Variable                  | Default       |
|---------------------------|---------------|
| `INITIAL_CAPITAL`         | `100000`      |
| `TRANSACTION_COST_BPS`    | `10`          |
| `MAX_DRAWDOWN_TRUNCATION` | `0.50`        |
| `TRAIN_START/END`         | `2005–2022`   |
| `VAL_START/END`           | `2023`        |
| `TEST_START/END`          | `2024–2026-05`|

The `assets` tuple defaults to `("SPY", "QQQ")`; the env auto-adds the cash
weight as the final slot.

## Architecture

### Data Pipeline (in order of execution)

1. **Downloader** (`src/data/downloader.py`) — `ETFDownloader.sync_to_latest`
   fetches OHLCV for SPY, QQQ, and ^VIX from yfinance into a SQLite cache
   (`data/stocks.db`). Schema matches the sibling project's `price_data`
   table. Incremental: re-runs only fetch new dates.
2. **Features** (`src/data/features.py`) — 14 per-asset technical
   indicators (`FEATURE_COLS`): returns at 1/5/20/60d, vol_20d, RSI, MACD
   trio, Bollinger %B, ATR%, SMA/EMA ratios, high-low range. Uses the `ta`
   library. Minimum lookback ~80 trading days for full warm-up
   (`MIN_LOOKBACK_ROWS`).
3. **Dataset** (`src/data/dataset.py`) — `build_panel(assets, start, end)`
   returns `(feature_panel, close_pivot, open_pivot, vix_series)`. The
   feature panel has `MultiIndex(asset, feature)` columns; rows aligned on
   the intersection of trading dates after dropping NaN warm-up rows. The
   start argument is automatically padded backwards by 150 days so 60d
   returns are valid by the user-facing first date.
4. **Scaler** — `fit_scaler` returns a `StandardScaler` fitted on the train
   slice only; `apply_scaler` standardises a panel in place. Persisted to
   `models/scaler.pkl`.

### Environment (`src/env/allocation_env.py`)

`AllocationEnv` — single-instance Gymnasium env.

- **Observation** (35 dims): `[14 features × 2 assets] + [3 previous weights] + [ret_1d, ret_5d, drawdown] + [vix/40]`.
- **Action**: `Box(low=-5, high=5, shape=(3,))` — interpreted as raw logits
  via `_softmax(action)` to produce `[w_spy, w_qqq, w_cash]`. Bounds are
  wide enough to express extreme allocations without saturating the
  Gaussian policy.
- **Reward**: `clip(log_ret * 100 - turnover_cost - dd_penalty, -10, 10)`.
  - `log_ret` is computed on close-to-close portfolio value (next-open
    execution removes overnight-gap manipulation).
  - `turnover_cost = sum(|w_new - w_drifted|) * cost_rate * 100 * turnover_penalty_scale`.
    `w_drifted` accounts for overnight price movement on prior weights.
  - `dd_penalty = -max(0, drawdown - 0.10) * 0.3 * 100`.
- **Execution model (per step)**:
  1. Agent observes features up to and including close of day t, plus
     previous weights.
  2. Apply gap growth `open_{t+1} / close_t` to prior weights → portfolio
     value at open of day t+1.
  3. Compute turnover cost between target weights and drifted weights;
     deduct from pv_at_open.
  4. Apply close growth `close_{t+1} / open_{t+1}` to target weights →
     portfolio value at close of day t+1 (used for reward and next obs).
- **Termination**: end of data window.
- **Truncation**: drawdown ≥ `max_drawdown_truncation` (default 0.50).

### Agent & Training (`src/agents/ppo_agent.py`)

- `make_env` / `make_vec_env` — env factories with `Monitor` + `VecNormalize`.
- `train_ppo(train_data, val_data, **kwargs)` — orchestrates PPO training
  with `EvalCallback` (default every 10k steps, 3 eval episodes) and
  `StopTrainingOnNoModelImprovement` (patience 20, min 50 evals).
- Eval env shares `obs_rms` / `ret_rms` with the training env (otherwise
  the eval observations would be normalised inconsistently).
- Artifacts: `models/best/best_model.zip`, `models/vecnormalize.pkl`,
  `models/scaler.pkl`.
- TensorBoard logs: `logs/`.

**Default PPO hyperparams** (`DEFAULT_PPO_KWARGS`):

| Parameter        | Value             | Notes                                    |
|------------------|-------------------|------------------------------------------|
| `learning_rate`  | `3e-5`            | Matches rl-stock-trader's tuned value    |
| `n_steps`        | `2048`            | Smaller than rl-stock-trader (cheaper env) |
| `batch_size`     | `256`             | Half of `n_steps`                        |
| `n_epochs`       | `5`               |                                          |
| `ent_coef`       | `0.01`            | Reduced from 0.05 — Gaussian entropy ≠ categorical |
| `net_arch`       | `[256, 128, 64]`  | Smaller than `[512,256,128]` for low-dim obs |

### Backtest Engine (`src/backtest/engine.py`)

- `run_backtest(...)` loads the trained PPO model and `VecNormalize` stats,
  rolls forward deterministically through the supplied feature panel
  (typically the OOS test window), and records `(date, portfolio_value,
  weights)` each step.
- Benchmarks: `SPY B&H`, `QQQ B&H`, `60/40 Monthly` (60% SPY / 40% QQQ,
  rebalanced on the last trading day of each month).
- Output: `BacktestResult(equity, weights, benchmarks, metadata)`.
- `backtest.py --save` writes `results/backtest_*.csv`,
  `results/weights_*.csv`, and four HTML reports.

### Signal Runner (`signal_runner.py`)

- Syncs the cache, builds a 150-day window ending today, applies the saved
  scaler + `VecNormalize`, runs a single deterministic `model.predict`.
- Auto-falls back to the last available date in the cache when today's
  data isn't published yet (printed as `"fallback_used": true`).
- Assumes a cash starting position (no state history between runs); the
  printed weights are the agent's recommended "from-cash" allocation given
  current market state, not its evolved allocation.
- Output: prints JSON to stdout and saves `data/signals/{date}.json`.

## Persistent Artifacts

| Path                          | Contents                                  |
|-------------------------------|-------------------------------------------|
| `data/stocks.db`              | OHLCV cache (SPY, QQQ, ^VIX), incremental |
| `data/signals/{date}.json`    | Daily signal output files                 |
| `models/best/best_model.zip`  | Best PPO checkpoint                       |
| `models/scaler.pkl`           | Fitted StandardScaler                     |
| `models/vecnormalize.pkl`     | VecNormalize running stats                |
| `results/`                    | Backtest CSV + 4 HTML report files        |
| `logs/`                       | TensorBoard logs                          |
