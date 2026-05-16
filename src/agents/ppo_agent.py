"""PPO training helpers for the AllocationEnv.

The env is cheap (one step per day, ~4500 train steps per episode), so we
keep the rollout buffer modest (n_steps=2048) and use a small MLP. PPO
hyper-params are derived from the sibling rl-stock-trader project, with
two tweaks for continuous action spaces:
  - `ent_coef` reduced from 0.05 → 0.01 (Gaussian entropy has very different
    scale than categorical)
  - `net_arch` shrunk from [512,256,128] → [256,128,64] (small obs/action dims)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    EvalCallback,
    StopTrainingOnNoModelImprovement,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.config.settings import get_settings
from src.env.allocation_env import AllocationEnv


DEFAULT_PPO_KWARGS: dict = dict(
    learning_rate=3e-5,
    n_steps=2048,
    batch_size=256,
    n_epochs=5,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=dict(net_arch=[256, 128, 64]),
)


def make_env(
    feature_panel: pd.DataFrame,
    close_pivot: pd.DataFrame,
    open_pivot: pd.DataFrame,
    market_context: pd.DataFrame | None,
    *,
    monitor_dir: str | None = None,
    env_kwargs: dict | None = None,
) -> Callable[[], Monitor]:
    """Return a thunk that builds a Monitor-wrapped AllocationEnv."""

    def _init() -> Monitor:
        env = AllocationEnv(
            feature_panel=feature_panel,
            close_pivot=close_pivot,
            open_pivot=open_pivot,
            market_context=market_context,
            **(env_kwargs or {}),
        )
        return Monitor(env, filename=monitor_dir)

    return _init


def make_vec_env(
    feature_panel: pd.DataFrame,
    close_pivot: pd.DataFrame,
    open_pivot: pd.DataFrame,
    market_context: pd.DataFrame | None,
    *,
    norm_obs: bool = True,
    norm_reward: bool = True,
    training: bool = True,
    env_kwargs: dict | None = None,
) -> VecNormalize:
    venv = DummyVecEnv(
        [make_env(feature_panel, close_pivot, open_pivot, market_context, env_kwargs=env_kwargs)]
    )
    return VecNormalize(
        venv,
        norm_obs=norm_obs,
        norm_reward=norm_reward,
        training=training,
        clip_obs=10.0,
    )


def train_ppo(
    train_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None],
    val_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None],
    *,
    total_timesteps: int = 1_000_000,
    seed: int = 42,
    env_kwargs: dict | None = None,
    ppo_overrides: dict | None = None,
    eval_freq: int = 10_000,
    n_eval_episodes: int = 3,
    early_stop_min_evals: int = 50,
    early_stop_patience: int = 20,
) -> PPO:
    """Train PPO on `train_data`, evaluating on `val_data`.

    Each `*_data` tuple is `(feature_panel, close_pivot, open_pivot, vix_series)`.
    Saves best model to `models/best/`, plus `vecnormalize.pkl` alongside.
    """
    cfg = get_settings()
    models_dir = Path(cfg.models_dir)
    best_dir = models_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)

    train_panel, train_close, train_open, train_market = train_data
    val_panel, val_close, val_open, val_market = val_data

    train_venv = make_vec_env(
        train_panel, train_close, train_open, train_market,
        training=True, env_kwargs=env_kwargs,
    )
    eval_venv = make_vec_env(
        val_panel, val_close, val_open, val_market,
        training=False, env_kwargs=env_kwargs,
    )
    # The eval env must share normalisation stats with the train env.
    eval_venv.obs_rms = train_venv.obs_rms
    eval_venv.ret_rms = train_venv.ret_rms

    ppo_kwargs = {**DEFAULT_PPO_KWARGS, **(ppo_overrides or {})}
    model = PPO(
        "MlpPolicy",
        train_venv,
        verbose=1,
        tensorboard_log=cfg.logs_dir,
        seed=seed,
        **ppo_kwargs,
    )

    stop_cb = StopTrainingOnNoModelImprovement(
        max_no_improvement_evals=early_stop_patience,
        min_evals=early_stop_min_evals,
        verbose=1,
    )
    eval_cb = EvalCallback(
        eval_venv,
        best_model_save_path=str(best_dir),
        log_path=str(models_dir / "eval_logs"),
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        callback_after_eval=stop_cb,
        verbose=1,
    )

    model.learn(total_timesteps=total_timesteps, callback=CallbackList([eval_cb]))

    # Persist VecNormalize stats for inference
    train_venv.save(str(models_dir / "vecnormalize.pkl"))
    return model
