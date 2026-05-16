"""Per-asset technical indicators + market-wide context features.

`compute_features` builds the 14-feature per-asset panel from an OHLCV
DataFrame. `compute_market_context` builds a market-wide VIX-term-structure
context DataFrame used by the env's observation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

FEATURE_COLS: tuple[str, ...] = (
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "vol_20d",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_pct_b",
    "atr_pct",
    "sma_ratio",
    "ema_ratio",
    "high_low_range",
)

N_FEATURES: int = len(FEATURE_COLS)

# Minimum lookback rows required before features stabilise (60d return is the
# longest window). Caller should fetch this many trading days *before* the
# first date it actually wants to use.
MIN_LOOKBACK_ROWS: int = 80


def compute_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Compute features from a single-asset OHLCV DataFrame.

    Expects columns: open, high, low, close, adj_close, volume.
    Uses adj_close for return-based features and close for indicator math
    so indicators match what a daily trader actually sees on the chart.
    """
    if ohlcv.empty:
        return pd.DataFrame(columns=list(FEATURE_COLS))

    close = ohlcv["close"]
    adj_close = ohlcv["adj_close"]
    high = ohlcv["high"]
    low = ohlcv["low"]

    out = pd.DataFrame(index=ohlcv.index)

    # Returns (from adjusted close — dividend/split safe)
    log_ret_1d = np.log(adj_close / adj_close.shift(1))
    out["ret_1d"] = log_ret_1d
    out["ret_5d"] = np.log(adj_close / adj_close.shift(5))
    out["ret_20d"] = np.log(adj_close / adj_close.shift(20))
    out["ret_60d"] = np.log(adj_close / adj_close.shift(60))

    # Realised vol (20d annualised)
    out["vol_20d"] = log_ret_1d.rolling(20).std() * np.sqrt(252)

    # RSI
    out["rsi_14"] = RSIIndicator(close=close, window=14).rsi() / 100.0

    # MACD
    macd = MACD(close=close)
    out["macd"] = macd.macd() / close
    out["macd_signal"] = macd.macd_signal() / close
    out["macd_hist"] = macd.macd_diff() / close

    # Bollinger %B
    bb = BollingerBands(close=close, window=20, window_dev=2)
    out["bb_pct_b"] = bb.bollinger_pband()

    # ATR (as % of price)
    atr = AverageTrueRange(high=high, low=low, close=close, window=14)
    out["atr_pct"] = atr.average_true_range() / close

    # SMA / EMA ratios
    sma_50 = SMAIndicator(close=close, window=50).sma_indicator()
    ema_20 = EMAIndicator(close=close, window=20).ema_indicator()
    out["sma_ratio"] = close / sma_50 - 1.0
    out["ema_ratio"] = close / ema_20 - 1.0

    # Intraday range
    out["high_low_range"] = (high - low) / close

    return out[list(FEATURE_COLS)]


# ---------------------------------------------------------------------------
# Market-wide VIX term-structure features
# ---------------------------------------------------------------------------

MARKET_FEATURE_COLS: tuple[str, ...] = (
    "vix_norm",          # VIX / 40 — absolute fear level
    "vix3m_term",        # VIX / VIX3M — >1 backwardation (stress), <1 contango (calm)
    "vix9d_term",        # VIX9D / VIX — >1 acute near-term stress
    "vvix_norm",         # VVIX / 100 — vol of vol
    "vix_z_252d",        # (VIX - SMA252) / STD252 — VIX relative to past year
    "vix_ret_5d",        # 5-day log return of VIX — recent fear-trend
)

N_MARKET_FEATURES: int = len(MARKET_FEATURE_COLS)


def compute_market_context(closes: pd.DataFrame) -> pd.DataFrame:
    """Build the market-context feature panel from raw VIX-family close prices.

    Parameters
    ----------
    closes : pd.DataFrame
        Pivot indexed by date with at least the column "^VIX". Optional
        columns: "^VIX3M", "^VIX9D", "^VVIX". Missing columns produce a
        sensible neutral fill (1.0 for ratios, 0.5 for vvix, 0 for z-score).

    Returns
    -------
    pd.DataFrame
        Indexed by date with columns `MARKET_FEATURE_COLS`. The first
        ~252 rows of `vix_z_252d` may use a shorter expanding window.
    """
    if closes.empty:
        return pd.DataFrame(columns=list(MARKET_FEATURE_COLS))

    vix = closes["^VIX"]
    vix3m = closes["^VIX3M"] if "^VIX3M" in closes.columns else pd.Series(index=closes.index, dtype=float)
    vix9d = closes["^VIX9D"] if "^VIX9D" in closes.columns else pd.Series(index=closes.index, dtype=float)
    vvix = closes["^VVIX"] if "^VVIX" in closes.columns else pd.Series(index=closes.index, dtype=float)

    out = pd.DataFrame(index=closes.index)
    out["vix_norm"] = vix / 40.0
    out["vix3m_term"] = (vix / vix3m).where(vix3m > 0, 1.0)
    out["vix9d_term"] = (vix9d / vix).where(vix > 0, 1.0)
    out["vvix_norm"] = vvix / 100.0

    rolling = vix.rolling(window=252, min_periods=30)
    mean = rolling.mean()
    std = rolling.std()
    out["vix_z_252d"] = ((vix - mean) / std).where(std > 0, 0.0)

    out["vix_ret_5d"] = np.log(vix / vix.shift(5))

    # bfill for the gaps where derivative tickers don't yet exist (pre-2007/2011);
    # ffill for any one-off late-publish blanks.
    out = out.ffill().bfill()
    # Final defensive fill — if a column was entirely empty (missing ticker)
    fill_values = {
        "vix_norm": 0.5,
        "vix3m_term": 1.0,
        "vix9d_term": 1.0,
        "vvix_norm": 0.85,
        "vix_z_252d": 0.0,
        "vix_ret_5d": 0.0,
    }
    out = out.fillna(value=fill_values)
    return out[list(MARKET_FEATURE_COLS)]
