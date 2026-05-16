"""Build the daily feature panel for SPY + QQQ, plus train/val/test split.

The panel is a wide DataFrame indexed by date with MultiIndex columns
(asset, feature). Cash is not in the panel — it's modelled implicitly by
the environment via the third weight slot.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config.settings import get_settings
from src.data.downloader import ETFDownloader
from src.data.features import (
    FEATURE_COLS,
    MARKET_FEATURE_COLS,
    compute_features,
    compute_market_context,
)


def build_panel(
    assets: tuple[str, ...] | list[str],
    start: str,
    end: str,
    *,
    lookback_pad_days: int = 150,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Return (feature_panel, close_pivot, open_pivot, market_context).

    `feature_panel` has columns MultiIndex(asset, feature). It is left-padded
    with `lookback_pad_days` so the longest-window indicator (60d return)
    has valid history by the first user-facing date.

    `market_context` is a DataFrame of market-wide regime features computed
    from the VIX term structure (cols = `MARKET_FEATURE_COLS`), aligned to
    the panel index. Returns None if no VIX symbols are cached.
    """
    cfg = get_settings()
    dl = ETFDownloader()

    fetch_start = (pd.Timestamp(start) - pd.Timedelta(days=lookback_pad_days)).strftime(
        "%Y-%m-%d"
    )

    feature_frames: dict[str, pd.DataFrame] = {}
    for asset in assets:
        ohlcv = dl.get_ohlcv(asset, fetch_start, end)
        if ohlcv.empty:
            raise ValueError(
                f"No OHLCV rows for {asset} in [{fetch_start}, {end}]. "
                "Run `ETFDownloader().sync_to_latest([...])` first."
            )
        feature_frames[asset] = compute_features(ohlcv)

    panel = pd.concat(feature_frames, axis=1)
    panel.columns.names = ["asset", "feature"]

    close_pivot = dl.get_prices(list(assets), fetch_start, end, price_col="adj_close")
    open_pivot = dl.get_adj_open_prices(list(assets), fetch_start, end)

    # Market context (VIX term structure)
    market_context: pd.DataFrame | None = None
    context_closes = dl.get_prices(list(cfg.context_symbols), fetch_start, end, price_col="close")
    if not context_closes.empty and "^VIX" in context_closes.columns:
        market_context = compute_market_context(context_closes)

    # Align everything on the panel index (after dropping NaN rows)
    panel = panel.dropna()
    panel = panel.loc[(panel.index >= pd.Timestamp(start)) & (panel.index <= pd.Timestamp(end))]
    close_pivot = close_pivot.reindex(panel.index)
    open_pivot = open_pivot.reindex(panel.index)
    if market_context is not None:
        market_context = market_context.reindex(panel.index).ffill().bfill()

    return panel, close_pivot, open_pivot, market_context


def split_panel(
    panel: pd.DataFrame,
    train_end: str,
    val_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological train/val/test split based on date bounds."""
    train = panel.loc[panel.index <= pd.Timestamp(train_end)]
    val = panel.loc[
        (panel.index > pd.Timestamp(train_end)) & (panel.index <= pd.Timestamp(val_end))
    ]
    test = panel.loc[panel.index > pd.Timestamp(val_end)]
    return train, val, test


def fit_scaler(train_panel: pd.DataFrame) -> StandardScaler:
    """Fit a StandardScaler on the train slice of the feature panel.

    The scaler treats every (asset, feature) column independently — i.e. it
    has `n_assets * n_features` output dims, same as the panel.
    """
    scaler = StandardScaler()
    scaler.fit(train_panel.values.astype(np.float64))
    return scaler


def apply_scaler(panel: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    """Return a panel with the same shape & index, values standardised."""
    scaled = scaler.transform(panel.values.astype(np.float64))
    return pd.DataFrame(scaled, index=panel.index, columns=panel.columns)


def save_scaler(scaler: StandardScaler, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(scaler, f)


def load_scaler(path: str | Path) -> StandardScaler:
    with open(path, "rb") as f:
        return pickle.load(f)


def feature_count(panel: pd.DataFrame) -> int:
    """Number of (asset, feature) columns in the panel."""
    return panel.shape[1]


__all__ = [
    "build_panel",
    "split_panel",
    "fit_scaler",
    "apply_scaler",
    "save_scaler",
    "load_scaler",
    "feature_count",
    "FEATURE_COLS",
]
