"""Print a metrics summary from the most recent backtest CSV in results/.

Optional --plot regenerates the four HTML reports (equity, drawdown, weights, monthly).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config.settings import get_settings
from src.utils.metrics import summarise_returns
from src.utils.visualizer import (
    plot_drawdown,
    plot_equity_curve,
    plot_monthly_heatmap,
    plot_weights_area,
)


def _latest(results_dir: Path, prefix: str) -> Path | None:
    candidates = sorted(results_dir.glob(f"{prefix}_*.csv"))
    return candidates[-1] if candidates else None


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Summarise the most recent backtest output.")
    p.add_argument("--plot", action="store_true", help="Regenerate HTML reports.")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    cfg = get_settings()
    results_dir = Path(cfg.results_dir)

    bt_csv = _latest(results_dir, "backtest")
    if bt_csv is None:
        raise FileNotFoundError(
            f"No backtest CSV found in {results_dir}. Run `python backtest.py --save` first."
        )

    equity_df = pd.read_csv(bt_csv, index_col=0, parse_dates=True)
    equity_dict = {col: equity_df[col] for col in equity_df.columns}

    metrics = summarise_returns(equity_dict)
    print(f"\nBacktest source: {bt_csv.name}\n")
    print(metrics.to_string(float_format=lambda x: f"{x:.4f}"))

    if args.plot:
        weights_csv = _latest(results_dir, "weights")
        plot_equity_curve(equity_dict, save_path=results_dir / "equity_curve.html")
        plot_drawdown(equity_dict, save_path=results_dir / "drawdown.html")
        plot_monthly_heatmap(equity_dict["RL Agent"], save_path=results_dir / "monthly_returns.html")
        if weights_csv is not None:
            weights = pd.read_csv(weights_csv, index_col=0, parse_dates=True)
            plot_weights_area(weights, save_path=results_dir / "weights_area.html")
        print(f"\nRegenerated HTML reports under {results_dir}/")


if __name__ == "__main__":
    main()
