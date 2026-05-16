"""Walk-forward backtest for the AllocationEnv.

Drives a trained PPO model deterministically through the test window. Outputs
the agent equity curve, per-day weights, and three benchmarks: SPY B&H,
QQQ B&H, and a 60/40 SPY/QQQ portfolio rebalanced monthly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.config.settings import get_settings
from src.env.allocation_env import AllocationEnv


@dataclass
class BacktestResult:
    equity: pd.Series
    weights: pd.DataFrame
    benchmarks: pd.DataFrame
    metadata: dict = field(default_factory=dict)

    def all_equity(self) -> dict[str, pd.Series]:
        result = {"RL Agent": self.equity}
        for col in self.benchmarks.columns:
            result[col] = self.benchmarks[col]
        return result


def _build_inference_env(
    feature_panel: pd.DataFrame,
    close_pivot: pd.DataFrame,
    open_pivot: pd.DataFrame,
    market_context: pd.DataFrame | None,
    vecnormalize_path: str | Path,
    env_kwargs: dict | None = None,
) -> tuple[VecNormalize, AllocationEnv]:
    raw_env = AllocationEnv(
        feature_panel=feature_panel,
        close_pivot=close_pivot,
        open_pivot=open_pivot,
        market_context=market_context,
        **(env_kwargs or {}),
    )
    venv = DummyVecEnv([lambda: raw_env])
    venv = VecNormalize.load(str(vecnormalize_path), venv)
    venv.training = False
    venv.norm_reward = False
    return venv, raw_env


def _benchmark_equity(
    close_pivot: pd.DataFrame,
    initial_capital: float,
    weights_dict: dict[str, float],
    rebalance: str | None = None,
) -> pd.Series:
    """Compute an equity curve from a static or periodically-rebalanced mix.

    `weights_dict` maps asset → target weight; remainder (1 - sum(weights))
    sits in cash, which earns 0%. `rebalance` is None (buy & hold) or "ME"
    (rebalance on the last trading day of each month).

    Tracks dollar positions directly so the drift between rebalances is
    handled correctly regardless of how many assets are in the basket.
    """
    assets = list(weights_dict.keys())
    px = close_pivot[assets].ffill()
    target = np.array([weights_dict[a] for a in assets], dtype=np.float64)
    cash_target = 1.0 - target.sum()

    rebalance_dates: set[pd.Timestamp] = set()
    if rebalance == "ME":
        last_per_month = (
            px.groupby([px.index.year, px.index.month])
            .apply(lambda d: d.index[-1])
            .values
        )
        rebalance_dates = set(pd.to_datetime(last_per_month))

    positions = target * float(initial_capital)  # dollars per asset
    cash = cash_target * float(initial_capital)

    equity = [float(positions.sum() + cash)]
    prev_prices = px.iloc[0].values
    for i in range(1, len(px)):
        cur_prices = px.iloc[i].values
        positions = positions * (cur_prices / prev_prices)
        prev_prices = cur_prices

        total = float(positions.sum() + cash)
        if px.index[i] in rebalance_dates:
            positions = target * total
            cash = cash_target * total

        equity.append(total)

    return pd.Series(equity, index=px.index, name="benchmark")


def _buy_and_hold_equity(close_pivot: pd.DataFrame, ticker: str, initial_capital: float) -> pd.Series:
    px = close_pivot[ticker].ffill()
    return (px / px.iloc[0] * initial_capital).rename(f"{ticker} B&H")


def run_backtest(
    feature_panel: pd.DataFrame,
    close_pivot: pd.DataFrame,
    open_pivot: pd.DataFrame,
    market_context: pd.DataFrame | None,
    *,
    model_path: str | Path | None = None,
    vecnormalize_path: str | Path | None = None,
    env_kwargs: dict | None = None,
) -> BacktestResult:
    """Run the trained PPO deterministically through the supplied window."""
    cfg = get_settings()
    models_dir = Path(cfg.models_dir)
    model_path = Path(model_path) if model_path else models_dir / "best" / "best_model.zip"
    vecnormalize_path = (
        Path(vecnormalize_path) if vecnormalize_path else models_dir / "vecnormalize.pkl"
    )

    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run train.py first.")
    if not vecnormalize_path.exists():
        raise FileNotFoundError(f"VecNormalize stats not found at {vecnormalize_path}.")

    venv, raw_env = _build_inference_env(
        feature_panel, close_pivot, open_pivot, market_context,
        vecnormalize_path=vecnormalize_path, env_kwargs=env_kwargs,
    )
    model = PPO.load(str(model_path), env=venv)

    obs = venv.reset()
    equity_rows: list[tuple[pd.Timestamp, float]] = []
    weight_rows: list[tuple[pd.Timestamp, np.ndarray]] = []

    # Record day-0 state (fully in cash)
    equity_rows.append((raw_env._dates[0], raw_env.portfolio_value))
    weight_rows.append((raw_env._dates[0], raw_env.weights))

    n_steps = raw_env.n_steps
    for _ in range(n_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _reward, done, info = venv.step(action)
        info0 = info[0]
        equity_rows.append((info0["date"], info0["portfolio_value"]))
        weight_rows.append((info0["date"], info0["weights"]))
        if done[0]:
            break

    equity = pd.Series(
        [v for _, v in equity_rows],
        index=pd.DatetimeIndex([d for d, _ in equity_rows]),
        name="RL Agent",
    )
    weights_arr = np.vstack([w for _, w in weight_rows])
    weights = pd.DataFrame(
        weights_arr,
        index=pd.DatetimeIndex([d for d, _ in weight_rows]),
        columns=list(cfg.assets) + ["CASH"],
    )

    # Benchmarks
    benchmarks = pd.DataFrame(index=equity.index)
    for asset in cfg.assets:
        if asset in close_pivot.columns:
            benchmarks[f"{asset} B&H"] = _buy_and_hold_equity(
                close_pivot, asset, cfg.initial_capital
            ).reindex(benchmarks.index).ffill()

    if all(a in close_pivot.columns for a in cfg.assets) and len(cfg.assets) == 2:
        sixty_forty = _benchmark_equity(
            close_pivot,
            cfg.initial_capital,
            {cfg.assets[0]: 0.6, cfg.assets[1]: 0.4},
            rebalance="ME",
        ).reindex(benchmarks.index).ffill()
        benchmarks["60/40 Monthly"] = sixty_forty

    metadata = {
        "model_path": str(model_path),
        "vecnormalize_path": str(vecnormalize_path),
        "start": str(equity.index[0].date()),
        "end": str(equity.index[-1].date()),
        "initial_capital": cfg.initial_capital,
    }
    return BacktestResult(equity=equity, weights=weights, benchmarks=benchmarks, metadata=metadata)
