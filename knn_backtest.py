"""Backtest the kNN-based strategy on SPY and QQQ.

Runs the strategy independently on each asset, then compares equity curves
to RL agent + buy-and-hold benchmarks over the same OOS window
(TEST_START → TEST_END from settings). Uses identical execution conventions
to the rest of the project (next-open fills, 10 bps cost per side).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config.settings import get_settings
from src.data.downloader import ETFDownloader
from src.strategies.knn_strategy import KNNConfig, knn_signals, simulate_long_only
from src.utils.metrics import compute_metrics
from src.utils.visualizer import plot_drawdown, plot_equity_curve


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="kNN strategy backtest on SPY/QQQ.")
    p.add_argument("--K", type=int, default=63, help="Neighbour pool size (k=floor(sqrt(K)))")
    p.add_argument("--fast", type=int, default=14)
    p.add_argument("--slow", type=int, default=28)
    p.add_argument("--indicator", choices=["RSI", "ROC", "CCI", "MOM", "All"], default="All")
    p.add_argument("--label", choices=["next_up", "pine"], default="next_up",
                   help="Label convention: 'next_up' (intuitive) or 'pine' (verbatim port)")
    p.add_argument("--warmup", type=int, default=200,
                   help="Bars to fetch before TEST_START for indicator warm-up")
    p.add_argument("--save", action="store_true", help="Save CSVs + HTML reports under results/knn/")
    p.add_argument("--include-rl", action="store_true",
                   help="Pull RL agent equity curve from results/ for comparison")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    cfg_settings = get_settings()

    cfg_knn = KNNConfig(
        K=args.K,
        fast=args.fast,
        slow=args.slow,
        indicator=args.indicator,
        label_convention=args.label,
    )
    print(f"kNN config: K={cfg_knn.K} (k={cfg_knn.k}), fast={cfg_knn.fast}, "
          f"slow={cfg_knn.slow}, indicator={cfg_knn.indicator}, label={cfg_knn.label_convention}")

    dl = ETFDownloader()
    # Fetch starts earlier than TEST_START so indicators + kNN history are warm.
    fetch_start = (pd.Timestamp(cfg_settings.test_start) - pd.Timedelta(days=args.warmup * 2)).strftime(
        "%Y-%m-%d"
    )
    end = cfg_settings.test_end

    equity_dict: dict[str, pd.Series] = {}
    weight_records: dict[str, pd.DataFrame] = {}

    for asset in cfg_settings.assets:
        ohlcv = dl.get_ohlcv(asset, fetch_start, end)
        if ohlcv.empty:
            raise RuntimeError(f"No OHLCV cached for {asset}. Run train.py first to populate cache.")
        close = ohlcv["adj_close"]
        # adjusted-open via ratio (mirror downloader.get_adj_open_prices)
        open_adj = ohlcv["open"] * ohlcv["adj_close"] / ohlcv["close"].replace(0, pd.NA)

        out = knn_signals(close, cfg_knn)
        result = simulate_long_only(
            close, open_adj, out["signal"],
            initial_capital=cfg_settings.initial_capital,
            cost_bps=cfg_settings.transaction_cost_bps,
        )

        # Clip to OOS window for reporting
        mask = (result.index >= pd.Timestamp(cfg_settings.test_start)) & (
            result.index <= pd.Timestamp(cfg_settings.test_end)
        )
        result_oos = result.loc[mask].copy()
        # Re-base equity to initial capital at the first OOS bar
        if not result_oos.empty:
            result_oos["equity"] = result_oos["equity"] / result_oos["equity"].iloc[0] * cfg_settings.initial_capital

        equity_dict[f"kNN({asset})"] = result_oos["equity"]
        weight_records[asset] = result_oos[["position", "cash", "position_value", "equity"]]

    # Benchmarks
    close_pivot = dl.get_prices(list(cfg_settings.assets), cfg_settings.test_start, end, price_col="adj_close")
    for asset in cfg_settings.assets:
        if asset in close_pivot.columns:
            px = close_pivot[asset].ffill()
            equity_dict[f"{asset} B&H"] = (px / px.iloc[0] * cfg_settings.initial_capital).rename(f"{asset} B&H")

    # Optional: RL agent
    if args.include_rl:
        latest_csv = sorted(Path(cfg_settings.results_dir).glob("backtest_*.csv"))
        if latest_csv:
            rl_df = pd.read_csv(latest_csv[-1], index_col=0, parse_dates=True)
            if "RL Agent" in rl_df.columns:
                equity_dict["RL Agent"] = rl_df["RL Agent"]

    # Metrics
    print("\nBenchmark Comparison (OOS):")
    print("=" * 96)
    metric_rows: dict[str, dict[str, float]] = {name: compute_metrics(eq) for name, eq in equity_dict.items()}
    metric_keys = ["total_return", "annual_return", "annual_vol", "sharpe", "sortino", "calmar", "max_drawdown", "win_rate"]
    pct_keys = {"total_return", "annual_return", "annual_vol", "max_drawdown", "win_rate"}

    header = f"{'metric':<14s}" + "".join(f"{n:>16s}" for n in metric_rows.keys())
    print(header)
    print("-" * len(header))
    for key in metric_keys:
        cells = ""
        for name in metric_rows.keys():
            v = metric_rows[name].get(key, float("nan"))
            cells += f"{v:>15.2%}  " if key in pct_keys else f"{v:>15.3f}  "
        print(f"  {key:<12s}" + cells)
    print("=" * 96)

    # Trades per asset
    print("\nTrades / position stats:")
    for asset, df in weight_records.items():
        flips = (df["position"].diff().abs() > 0).sum()
        time_in_market = (df["position"] > 0).mean() * 100.0
        print(f"  kNN({asset}): trades={int(flips)}, time-in-market={time_in_market:.1f}%, "
              f"final equity=${df['equity'].iloc[-1]:,.0f}")

    if args.save:
        out_dir = Path(cfg_settings.results_dir) / "knn"
        out_dir.mkdir(parents=True, exist_ok=True)

        combined = pd.DataFrame(equity_dict)
        combined.to_csv(out_dir / f"equity_K{args.K}_{args.indicator}.csv")
        for asset, df in weight_records.items():
            df.to_csv(out_dir / f"trades_{asset}_K{args.K}_{args.indicator}.csv")
        plot_equity_curve(equity_dict, save_path=out_dir / f"equity_K{args.K}_{args.indicator}.html")
        plot_drawdown(equity_dict, save_path=out_dir / f"drawdown_K{args.K}_{args.indicator}.html")
        print(f"\nSaved outputs under {out_dir}/")


if __name__ == "__main__":
    main()
