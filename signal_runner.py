"""Print today's target [SPY, QQQ, CASH] weights from the trained model.

Auto-falls-back to the last available trading date in the cache if today
hasn't published yet (same trick as rl-stock-trader's signal runner).
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from src.config.settings import get_settings
from src.data.dataset import apply_scaler, build_panel, load_scaler
from src.data.downloader import ETFDownloader


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute today's target portfolio weights.")
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--vecnormalize", type=str, default=None)
    p.add_argument("--scaler", type=str, default=None)
    p.add_argument("--lookback-days", type=int, default=150)
    p.add_argument("--no-save", action="store_true",
                   help="Skip writing data/signals/{date}.json")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    cfg = get_settings()

    model_path = Path(args.model) if args.model else Path(cfg.models_dir) / "best" / "best_model.zip"
    vec_path = Path(args.vecnormalize) if args.vecnormalize else Path(cfg.models_dir) / "vecnormalize.pkl"
    scaler_path = Path(args.scaler) if args.scaler else Path(cfg.models_dir) / "scaler.pkl"

    for path in (model_path, vec_path, scaler_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact: {path}")

    # 1. Sync cache so we have the freshest close
    dl = ETFDownloader()
    tickers = list(cfg.assets) + list(cfg.context_symbols)
    dl.sync_to_latest(tickers, fallback_start=cfg.train_start)

    today = pd.Timestamp(date.today())
    start = (today - pd.Timedelta(days=args.lookback_days)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")

    panel, _close, _open, market_context = build_panel(cfg.assets, start=start, end=end)
    if panel.empty:
        raise RuntimeError("Empty feature panel — does the DB have recent data?")

    scaler = load_scaler(scaler_path)
    scaled = apply_scaler(panel, scaler)

    last_date = scaled.index[-1]
    feat_row = scaled.iloc[-1].values.astype(np.float32)
    market_row = (
        market_context.reindex([last_date]).ffill().bfill().iloc[0].values.astype(np.float32)
        if market_context is not None and not market_context.empty
        else np.zeros(0, dtype=np.float32)
    )

    # We don't know the agent's prior weights without a state history — use cash
    # as the safe assumption (matches env.reset()).
    n_weights = cfg.n_weights
    prev_weights = np.zeros(n_weights, dtype=np.float32)
    prev_weights[-1] = 1.0  # 100% cash
    portfolio_state = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    raw_obs = np.concatenate([feat_row, prev_weights, portfolio_state, market_row]).astype(np.float32)

    # Apply VecNormalize obs stats
    with open(vec_path, "rb") as f:
        vec_normalize = pickle.load(f)
    norm_obs = vec_normalize.normalize_obs(raw_obs.reshape(1, -1))

    model = PPO.load(str(model_path))
    action, _ = model.predict(norm_obs, deterministic=True)
    weights = _softmax(np.asarray(action[0], dtype=np.float64))

    payload = {
        "date": last_date.strftime("%Y-%m-%d"),
        "generated_at": pd.Timestamp.now().isoformat(),
        "weights": {asset: float(w) for asset, w in zip(cfg.assets, weights[:-1])}
                   | {"CASH": float(weights[-1])},
        "fallback_used": last_date.normalize() < today.normalize(),
    }

    print(json.dumps(payload, indent=2))

    if not args.no_save:
        out_path = Path(cfg.signals_dir) / f"{payload['date']}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
