"""Backtest performance metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _to_returns(series: pd.Series) -> pd.Series:
    return series.pct_change().dropna()


def total_return(equity: pd.Series) -> float:
    if equity.empty:
        return float("nan")
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def annual_return(equity: pd.Series) -> float:
    if equity.empty:
        return float("nan")
    n_days = max(len(equity) - 1, 1)
    years = n_days / TRADING_DAYS
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def annual_vol(equity: pd.Series) -> float:
    rets = _to_returns(equity)
    if rets.empty:
        return float("nan")
    return float(rets.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(equity: pd.Series, rf: float = 0.0) -> float:
    rets = _to_returns(equity)
    if rets.empty:
        return float("nan")
    excess = rets - rf / TRADING_DAYS
    sd = excess.std()
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS))


def sortino_ratio(equity: pd.Series, rf: float = 0.0) -> float:
    rets = _to_returns(equity)
    if rets.empty:
        return float("nan")
    excess = rets - rf / TRADING_DAYS
    downside = excess[excess < 0].std()
    if downside == 0 or np.isnan(downside):
        return float("nan")
    return float(excess.mean() / downside * np.sqrt(TRADING_DAYS))


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return float("nan")
    running_peak = equity.cummax()
    dd = equity / running_peak - 1.0
    return float(dd.min())


def calmar_ratio(equity: pd.Series) -> float:
    mdd = abs(max_drawdown(equity))
    if mdd == 0 or np.isnan(mdd):
        return float("nan")
    return float(annual_return(equity) / mdd)


def win_rate(equity: pd.Series) -> float:
    rets = _to_returns(equity)
    if rets.empty:
        return float("nan")
    return float((rets > 0).mean())


def compute_metrics(equity: pd.Series) -> dict[str, float]:
    return {
        "total_return": total_return(equity),
        "annual_return": annual_return(equity),
        "annual_vol": annual_vol(equity),
        "sharpe": sharpe_ratio(equity),
        "sortino": sortino_ratio(equity),
        "calmar": calmar_ratio(equity),
        "max_drawdown": max_drawdown(equity),
        "win_rate": win_rate(equity),
    }


def summarise_returns(equity_dict: dict[str, pd.Series]) -> pd.DataFrame:
    """Return a metrics DataFrame: rows=metric, cols=strategy name."""
    return pd.DataFrame(
        {name: compute_metrics(eq) for name, eq in equity_dict.items()}
    )
