"""kNN-based signal strategy (port of capissimo's Pine v4 study).

Original PineScript builds 2 composite features from RSI/ROC/CCI/MOM at fast
and slow periods, labels each historical bar with the direction of its next
move, then for the current bar finds the "k nearest neighbours" in feature
space and sums their direction labels to produce a +/-/0 prediction.

This module implements the **true k-nearest-neighbours** version (the Pine
loop with `if d > maxdist` actually collects points along the running-max
distance envelope — likely a bug; true kNN is the more standard / useful
interpretation, which we follow here).

The output is a daily signal in {-1, 0, +1}. `simulate_long_only` turns
that into a long/cash backtest with next-open execution and per-trade cost
in basis points (matching this project's RL conventions).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator


# ---------------------------------------------------------------------------
# Pine-compatible indicators (close-only inputs, like the original study)
# ---------------------------------------------------------------------------

def _cci_close(close: pd.Series, period: int) -> pd.Series:
    """Pine `cci(close, p)` — single-input CCI."""
    sma = close.rolling(period).mean()
    md = (close - sma).abs().rolling(period).mean()
    return (close - sma) / (0.015 * md.replace(0, np.nan))


def _roc(close: pd.Series, period: int) -> pd.Series:
    """Pine `roc(close, p)` — percent change."""
    return (close - close.shift(period)) / close.shift(period) * 100.0


def _mom(close: pd.Series, period: int) -> pd.Series:
    """Pine `mom(close, p)` — absolute change."""
    return close - close.shift(period)


def _scale(s: pd.Series, p: int) -> pd.Series:
    """Pine `scale(x, p)` — min-max normalise over rolling window of p bars."""
    lo = s.rolling(p, min_periods=1).min()
    hi = s.rolling(p, min_periods=1).max()
    rng = (hi - lo).replace(0, np.nan)
    return (s - lo) / rng


# ---------------------------------------------------------------------------
# kNN signal generator
# ---------------------------------------------------------------------------

@dataclass
class KNNConfig:
    K: int = 63                 # neighbour pool size; actual k = floor(sqrt(K))
    fast: int = 14
    slow: int = 28
    mom_scale: int = 63
    indicator: str = "All"      # "RSI" | "ROC" | "CCI" | "MOM" | "All"
    warmup: int = 50            # min history bars before signals are emitted
    label_convention: str = "next_up"   # "next_up" (intuitive) or "pine" (verbatim port)

    @property
    def k(self) -> int:
        return max(1, int(np.floor(np.sqrt(self.K))))


def _build_features(close: pd.Series, cfg: KNNConfig) -> tuple[pd.Series, pd.Series]:
    """Return (f1_slow_composite, f2_fast_composite) per the Pine logic."""
    rs = RSIIndicator(close, window=cfg.slow).rsi()
    rf = RSIIndicator(close, window=cfg.fast).rsi()
    cs = _cci_close(close, cfg.slow)
    cf = _cci_close(close, cfg.fast)
    os_ = _roc(close, cfg.slow)
    of = _roc(close, cfg.fast)
    ms = _scale(_mom(close, cfg.slow), cfg.mom_scale) * 100.0
    mf = _scale(_mom(close, cfg.fast), cfg.mom_scale) * 100.0

    ind = cfg.indicator
    if ind == "RSI":
        return rs, rf
    if ind == "ROC":
        return os_, of
    if ind == "CCI":
        return cs, cf
    if ind == "MOM":
        return ms, mf
    # "All" — Pine averages all 4 indicators
    f1 = (rs + os_ + cs + ms) / 4.0
    f2 = (rf + of + cf + mf) / 4.0
    return f1, f2


def knn_signals(close: pd.Series, cfg: KNNConfig | None = None) -> pd.DataFrame:
    """Generate kNN-based directional signals from a close-price series.

    Returns a DataFrame indexed by `close.index` with columns:
        prediction  — sum over k nearest neighbours' direction labels
        signal      — held-position {-1, 0, +1}, with hysteresis (carry
                       prior signal when prediction is exactly 0)
    """
    cfg = cfg or KNNConfig()
    f1, f2 = _build_features(close, cfg)

    if cfg.label_convention == "pine":
        # Pine literal: close[1] < close[0] → SELL, close[1] > close[0] → BUY.
        # I.e. label is opposite of the next-bar direction.
        directions = np.where(close.shift(1) < close, -1, np.where(close.shift(1) > close, 1, 0))
    else:
        # Intuitive: label this bar by what the NEXT bar does.
        # If next close > current close → BUY (+1); next < current → SELL (-1).
        next_close = close.shift(-1)
        directions = np.where(next_close > close, 1, np.where(next_close < close, -1, 0))

    direction_arr = pd.Series(directions, index=close.index, dtype=float).values
    f1_arr = f1.values.astype(np.float64)
    f2_arr = f2.values.astype(np.float64)
    n = len(close)
    k = cfg.k

    pred = np.zeros(n, dtype=np.float64)
    valid_mask = ~(np.isnan(f1_arr) | np.isnan(f2_arr) | np.isnan(direction_arr))

    # Naive O(n^2) — fine for ~5k bars on a single asset (~25M ops, ~1s).
    for t in range(n):
        if t < cfg.warmup or not valid_mask[t]:
            continue
        hist = valid_mask[:t]
        if hist.sum() < k:
            continue
        dx = f1_arr[:t] - f1_arr[t]
        dy = f2_arr[:t] - f2_arr[t]
        d = np.sqrt(dx * dx + dy * dy)
        d_valid = d[hist]
        dirs_valid = direction_arr[:t][hist]
        # k smallest distances
        kk = min(k, len(d_valid))
        nn_idx = np.argpartition(d_valid, kk - 1)[:kk]
        pred[t] = dirs_valid[nn_idx].sum()

    prediction = pd.Series(pred, index=close.index, name="prediction")

    # Hysteresis: hold prior signal on zero prediction (matches Pine's `nz(signal[1])`)
    signal_arr = np.zeros(n, dtype=np.int64)
    cur = 0
    for t in range(n):
        if pred[t] > 0:
            cur = 1
        elif pred[t] < 0:
            cur = -1
        # else: leave cur unchanged
        signal_arr[t] = cur
    signal = pd.Series(signal_arr, index=close.index, name="signal")

    return pd.concat([prediction, signal], axis=1)


# ---------------------------------------------------------------------------
# Trading simulation — long-only, next-open execution, bps cost
# ---------------------------------------------------------------------------

def simulate_long_only(
    close: pd.Series,
    open_: pd.Series,
    signal: pd.Series,
    *,
    initial_capital: float = 100_000.0,
    cost_bps: float = 10.0,
) -> pd.DataFrame:
    """Simulate a long-only strategy: signal>0 → 100% long, else 100% cash.

    Each signal change generates a trade executed at the *next* day's open
    price (same as our RL env). Cost is `cost_bps` per side of the trade.

    Returns a DataFrame indexed by `close.index` with columns:
        position, equity, cash, position_value, ret.
    """
    cost = cost_bps / 10_000.0
    n = len(close)
    aligned_sig = signal.reindex(close.index).fillna(0).astype(int)

    # Target *next-day* position: 1 if signal>0 else 0
    target = (aligned_sig > 0).astype(int).values
    # Execution lags by one bar: position used today = target from yesterday
    exec_pos = np.concatenate([[0], target[:-1]])

    close_arr = close.values.astype(np.float64)
    open_arr = open_.values.astype(np.float64)

    cash = float(initial_capital)
    shares = 0.0
    equity = np.zeros(n, dtype=np.float64)
    position_series = np.zeros(n, dtype=np.int64)
    position_value = np.zeros(n, dtype=np.float64)

    for t in range(n):
        # 1. If exec_pos changed from yesterday, execute trade at today's open
        prev_exec_pos = exec_pos[t - 1] if t > 0 else 0
        if exec_pos[t] != prev_exec_pos:
            px = open_arr[t]
            if not np.isnan(px) and px > 0:
                if exec_pos[t] == 1 and shares == 0:
                    # BUY: deploy all cash at open price, minus cost
                    notional = cash
                    fee = notional * cost
                    shares = (notional - fee) / px
                    cash = 0.0
                elif exec_pos[t] == 0 and shares > 0:
                    # SELL: liquidate at open price, minus cost
                    proceeds = shares * px
                    fee = proceeds * cost
                    cash = proceeds - fee
                    shares = 0.0

        # 2. Mark to today's close
        cp = close_arr[t]
        position_value[t] = shares * cp if not np.isnan(cp) else shares * close_arr[t - 1]
        equity[t] = cash + position_value[t]
        position_series[t] = int(exec_pos[t])

    eq = pd.Series(equity, index=close.index, name="equity")
    ret = eq.pct_change().fillna(0.0)
    return pd.DataFrame(
        {
            "position": pd.Series(position_series, index=close.index),
            "cash": pd.Series(np.where(position_series == 0, equity, 0.0), index=close.index),
            "position_value": pd.Series(position_value, index=close.index),
            "equity": eq,
            "ret": ret,
        }
    )
