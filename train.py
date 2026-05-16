"""Train PPO on the SPY/QQQ/cash allocation env.

Steps:
  1. Sync OHLCV cache for SPY, QQQ, ^VIX.
  2. Build feature panel + chronological train/val split + StandardScaler.
  3. Train PPO with EvalCallback + StopTrainingOnNoModelImprovement.
  4. Save best_model.zip, vecnormalize.pkl, scaler.pkl under models/.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.agents.ppo_agent import train_ppo
from src.config.settings import get_settings
from src.data.dataset import (
    apply_scaler,
    build_panel,
    fit_scaler,
    save_scaler,
    split_panel,
)
from src.data.downloader import ETFDownloader


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PPO on SPY/QQQ allocation env.")
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--turnover-penalty-scale", type=float, default=1.0)
    p.add_argument("--skip-download", action="store_true",
                   help="Skip the yfinance sync step.")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = _parse_args()
    cfg = get_settings()

    # 1. Sync data
    if not args.skip_download:
        dl = ETFDownloader()
        tickers = list(cfg.assets) + list(cfg.context_symbols)
        dl.sync_to_latest(tickers, fallback_start=cfg.train_start)

    # 2. Build panel covering train + val
    feature_panel, close_pivot, open_pivot, market_context = build_panel(
        cfg.assets,
        start=cfg.train_start,
        end=cfg.val_end,
    )

    train_panel, val_panel, _ = split_panel(
        feature_panel, train_end=cfg.train_end, val_end=cfg.val_end
    )
    if train_panel.empty or val_panel.empty:
        raise RuntimeError(
            f"Empty train/val panel — check dates. "
            f"train={len(train_panel)}, val={len(val_panel)}"
        )

    # 3. Fit scaler on train; apply to both splits
    scaler = fit_scaler(train_panel)
    save_scaler(scaler, Path(cfg.models_dir) / "scaler.pkl")

    train_scaled = apply_scaler(train_panel, scaler)
    val_scaled = apply_scaler(val_panel, scaler)

    train_close = close_pivot.reindex(train_panel.index)
    train_open = open_pivot.reindex(train_panel.index)
    train_market = (
        market_context.reindex(train_panel.index).ffill().bfill()
        if market_context is not None else None
    )

    val_close = close_pivot.reindex(val_panel.index)
    val_open = open_pivot.reindex(val_panel.index)
    val_market = (
        market_context.reindex(val_panel.index).ffill().bfill()
        if market_context is not None else None
    )

    env_kwargs = dict(turnover_penalty_scale=args.turnover_penalty_scale)

    # 4. Train
    train_ppo(
        train_data=(train_scaled, train_close, train_open, train_market),
        val_data=(val_scaled, val_close, val_open, val_market),
        total_timesteps=args.timesteps,
        seed=args.seed,
        eval_freq=args.eval_freq,
        env_kwargs=env_kwargs,
    )

    print(f"\nTraining complete. Artifacts saved under {cfg.models_dir}/")


if __name__ == "__main__":
    main()
