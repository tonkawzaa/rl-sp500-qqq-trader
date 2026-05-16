"""Walk-forward backtest of the trained PPO model on the OOS test window.

Saves (with --save):
  results/backtest_{start}_{end}.csv     — combined equity + benchmarks
  results/weights_{start}_{end}.csv      — daily weights
  results/equity_curve.html
  results/drawdown.html
  results/weights_area.html
  results/monthly_returns.html
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.backtest.engine import run_backtest
from src.config.settings import get_settings
from src.data.dataset import apply_scaler, build_panel, load_scaler
from src.utils.metrics import summarise_returns
from src.utils.visualizer import (
    plot_drawdown,
    plot_equity_curve,
    plot_monthly_heatmap,
    plot_weights_area,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backtest trained PPO on OOS test window.")
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--vecnormalize", type=str, default=None)
    p.add_argument("--scaler", type=str, default=None)
    p.add_argument("--save", action="store_true", help="Persist CSV + HTML reports.")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    cfg = get_settings()

    scaler_path = Path(args.scaler) if args.scaler else Path(cfg.models_dir) / "scaler.pkl"
    scaler = load_scaler(scaler_path)

    panel, close_pivot, open_pivot, market_context = build_panel(
        cfg.assets, start=cfg.test_start, end=cfg.test_end
    )
    if panel.empty:
        raise RuntimeError(f"Empty test panel for [{cfg.test_start}, {cfg.test_end}].")
    panel_scaled = apply_scaler(panel, scaler)

    result = run_backtest(
        panel_scaled, close_pivot, open_pivot, market_context,
        model_path=args.model, vecnormalize_path=args.vecnormalize,
    )

    metrics = summarise_returns(result.all_equity())
    pct_rows = {"total_return", "annual_return", "annual_vol", "max_drawdown", "win_rate"}

    print("\nBenchmark Comparison")
    print("=" * 72)
    for metric, row in metrics.iterrows():
        if metric in pct_rows:
            cells = "  ".join(f"{name:>14s}={val:>8.2%}" for name, val in row.items())
        else:
            cells = "  ".join(f"{name:>14s}={val:>8.3f}" for name, val in row.items())
        print(f"  {metric:>14s}:  {cells}")
    print("=" * 72)

    if args.save:
        results_dir = Path(cfg.results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        start = result.metadata["start"]
        end = result.metadata["end"]

        combined = result.benchmarks.copy()
        combined.insert(0, "RL Agent", result.equity)
        combined.to_csv(results_dir / f"backtest_{start}_{end}.csv")
        result.weights.to_csv(results_dir / f"weights_{start}_{end}.csv")

        plot_equity_curve(result.all_equity(), save_path=results_dir / "equity_curve.html")
        plot_drawdown(result.all_equity(), save_path=results_dir / "drawdown.html")
        plot_weights_area(result.weights, save_path=results_dir / "weights_area.html")
        plot_monthly_heatmap(result.equity, save_path=results_dir / "monthly_returns.html")

        print(f"\nSaved CSV + HTML reports under {results_dir}/")


if __name__ == "__main__":
    main()
