"""Continuous portfolio-allocation environment for SPY / QQQ / cash.

Action  : Box(low=-5, high=5, shape=(n_assets+1,)) — softmax → weights
Obs     : per-asset scaled features + previous weights + portfolio state +
          market-wide regime features (VIX term structure, etc.)
Reward  : log-return of reward-aligned portfolio value, minus turnover cost,
          minus drawdown penalty above 10%. Clipped to [-10, 10].

Execution model (mirrors rl-stock-trader's next-open fill):
  - At step t, agent observes features up to and including close of day t,
    plus previous weights w_{t-1}.
  - Action at step t is the *target* allocation for day t+1.
  - The actual rebalance trade happens at the OPEN of day t+1; we then mark
    portfolio value at the CLOSE of day t+1 for reward / obs / drawdown.

This removes overnight-gap noise from the gradient signal (same rationale
as the sibling project's reward_pv design).
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
import pandas as pd
from gymnasium import spaces

from src.config.settings import get_settings


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


class AllocationEnv(gym.Env):
    """Daily portfolio allocation environment for a fixed ETF universe."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        feature_panel: pd.DataFrame,
        close_pivot: pd.DataFrame,
        open_pivot: pd.DataFrame,
        market_context: pd.DataFrame | None = None,
        *,
        assets: tuple[str, ...] | None = None,
        initial_capital: float | None = None,
        transaction_cost_bps: float | None = None,
        max_drawdown_truncation: float | None = None,
        turnover_penalty_scale: float = 1.0,
        dd_penalty_threshold: float = 0.10,
        dd_penalty_scale: float = 0.3,
        reward_clip: float = 10.0,
    ) -> None:
        super().__init__()
        cfg = get_settings()

        self.assets = tuple(assets) if assets else cfg.assets
        self.n_assets = len(self.assets)
        self.n_weights = self.n_assets + 1  # + cash

        self.initial_capital = float(initial_capital or cfg.initial_capital)
        self.cost_rate = (
            (transaction_cost_bps if transaction_cost_bps is not None else cfg.transaction_cost_bps)
            / 10_000.0
        )
        self.max_dd_trunc = float(
            max_drawdown_truncation if max_drawdown_truncation is not None else cfg.max_drawdown_truncation
        )
        self.turnover_penalty_scale = float(turnover_penalty_scale)
        self.dd_penalty_threshold = float(dd_penalty_threshold)
        self.dd_penalty_scale = float(dd_penalty_scale)
        self.reward_clip = float(reward_clip)

        # Validate/align data
        self._dates = feature_panel.index
        if len(self._dates) < 5:
            raise ValueError(f"Need at least 5 trading days, got {len(self._dates)}")

        missing = [a for a in self.assets if a not in close_pivot.columns]
        if missing:
            raise ValueError(f"close_pivot missing assets: {missing}")

        self._features = feature_panel.values.astype(np.float32)
        self._close = close_pivot[list(self.assets)].values.astype(np.float64)
        self._open = open_pivot[list(self.assets)].values.astype(np.float64)
        if market_context is not None and not market_context.empty:
            self._market = market_context.reindex(self._dates).ffill().bfill().values.astype(np.float32)
        else:
            self._market = np.zeros((len(self._dates), 0), dtype=np.float32)
        self._n_market = self._market.shape[1]

        # Forward-fill any straggler NaNs in price pivots
        self._close = pd.DataFrame(self._close).ffill().bfill().values
        self._open = pd.DataFrame(self._open).ffill().bfill().values

        n_feature_cols = self._features.shape[1]
        # Obs: per-asset features + previous weights + portfolio state (3) + market_context
        self.obs_dim = n_feature_cols + self.n_weights + 3 + self._n_market

        self.action_space = spaces.Box(
            low=-5.0, high=5.0, shape=(self.n_weights,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

        self._step_idx = 0
        self._weights = np.zeros(self.n_weights, dtype=np.float64)
        self._portfolio_value = self.initial_capital
        self._pv_peak = self.initial_capital
        self._pv_history: list[float] = []

    # --------------------------- gym API ---------------------------

    def reset(self, *, seed: int | None = None, options=None):  # type: ignore[override]
        super().reset(seed=seed)
        self._step_idx = 0
        # Start fully in cash
        self._weights = np.zeros(self.n_weights, dtype=np.float64)
        self._weights[-1] = 1.0
        self._portfolio_value = self.initial_capital
        self._pv_peak = self.initial_capital
        self._pv_history = [self.initial_capital]
        return self._build_obs(), {}

    def step(self, action: np.ndarray):  # type: ignore[override]
        if self._step_idx >= len(self._dates) - 1:
            # Terminal already; return last obs + zero reward
            return self._build_obs(), 0.0, True, False, {}

        prev_weights = self._weights.copy()
        target = _softmax(np.asarray(action, dtype=np.float64))

        # Execute rebalance at OPEN of next day, then mark at CLOSE of next day
        t_close = self._step_idx
        t_next = self._step_idx + 1

        open_prices = self._open[t_next]      # shape (n_assets,)
        close_prices = self._close[t_next]    # shape (n_assets,)

        # Value at next-day open assuming we held prev weights through the gap.
        # Asset components grow by (open_{t+1} / close_t); cash unchanged.
        ratio_gap = open_prices / self._close[t_close]
        gap_growth = np.concatenate([ratio_gap, [1.0]])
        pv_at_open = self._portfolio_value * (prev_weights * gap_growth).sum()

        # Apply turnover cost in *dollar* terms vs target dollar allocation.
        # cost = pv_at_open * sum(|w_target - w_pre_rebal|) * cost_rate
        # where w_pre_rebal are the drifted weights at open
        if pv_at_open > 0:
            drifted = (prev_weights * gap_growth) * self._portfolio_value / pv_at_open
        else:
            drifted = prev_weights
        turnover = float(np.abs(target - drifted).sum())
        cost = pv_at_open * turnover * self.cost_rate
        pv_after_rebal = max(pv_at_open - cost, 1e-6)

        # Mark at next-day CLOSE: asset components grow by close_{t+1}/open_{t+1}
        ratio_close = close_prices / open_prices
        close_growth = np.concatenate([ratio_close, [1.0]])
        pv_at_close = pv_after_rebal * (target * close_growth).sum()

        # Update state
        self._step_idx = t_next
        self._weights = target
        prev_pv = self._portfolio_value
        self._portfolio_value = float(pv_at_close)
        self._pv_history.append(self._portfolio_value)
        self._pv_peak = max(self._pv_peak, self._portfolio_value)

        # Reward
        log_ret = np.log(max(self._portfolio_value, 1e-6) / max(prev_pv, 1e-6)) * 100.0
        turnover_cost_term = turnover * self.cost_rate * 100.0 * self.turnover_penalty_scale
        drawdown = 1.0 - self._portfolio_value / self._pv_peak
        dd_excess = max(0.0, drawdown - self.dd_penalty_threshold)
        dd_pen = -dd_excess * self.dd_penalty_scale * 100.0

        reward = float(np.clip(log_ret - turnover_cost_term + dd_pen, -self.reward_clip, self.reward_clip))

        terminated = self._step_idx >= len(self._dates) - 1
        truncated = drawdown >= self.max_dd_trunc

        info = {
            "portfolio_value": self._portfolio_value,
            "weights": self._weights.copy(),
            "drawdown": drawdown,
            "turnover": turnover,
            "log_ret": log_ret,
            "date": self._dates[self._step_idx],
        }
        return self._build_obs(), reward, terminated, truncated, info

    # --------------------------- helpers ---------------------------

    def _build_obs(self) -> np.ndarray:
        feats = self._features[self._step_idx]
        # Portfolio state: 1d return, 5d return, drawdown
        if len(self._pv_history) >= 2:
            ret_1d = np.log(self._pv_history[-1] / max(self._pv_history[-2], 1e-6))
        else:
            ret_1d = 0.0
        if len(self._pv_history) >= 6:
            ret_5d = np.log(self._pv_history[-1] / max(self._pv_history[-6], 1e-6))
        else:
            ret_5d = 0.0
        drawdown = 1.0 - self._pv_history[-1] / self._pv_peak if self._pv_peak > 0 else 0.0

        market = (
            self._market[self._step_idx]
            if self._n_market > 0
            else np.zeros(0, dtype=np.float32)
        )

        obs = np.concatenate(
            [
                feats,
                self._weights.astype(np.float32),
                np.array([ret_1d, ret_5d, drawdown], dtype=np.float32),
                market,
            ]
        )
        return obs.astype(np.float32)

    @property
    def n_steps(self) -> int:
        return len(self._dates) - 1

    @property
    def portfolio_value(self) -> float:
        return self._portfolio_value

    @property
    def weights(self) -> np.ndarray:
        return self._weights.copy()
