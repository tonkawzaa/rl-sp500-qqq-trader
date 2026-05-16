"""Plotly visualisations for backtest output."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def _save(fig: go.Figure, path: str | Path | None) -> go.Figure:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(path))
    return fig


def plot_equity_curve(equity_dict: dict[str, pd.Series], save_path: str | Path | None = None) -> go.Figure:
    """Overlay normalised equity curves for the strategy and benchmarks."""
    fig = go.Figure()
    for name, eq in equity_dict.items():
        if eq.empty:
            continue
        normalised = eq / eq.iloc[0] * 100.0
        fig.add_trace(go.Scatter(x=normalised.index, y=normalised.values, mode="lines", name=name))
    fig.update_layout(
        title="Equity Curve (normalised to 100)",
        xaxis_title="Date",
        yaxis_title="Value",
        hovermode="x unified",
        template="plotly_white",
    )
    return _save(fig, save_path)


def plot_drawdown(equity_dict: dict[str, pd.Series], save_path: str | Path | None = None) -> go.Figure:
    fig = go.Figure()
    for name, eq in equity_dict.items():
        if eq.empty:
            continue
        peak = eq.cummax()
        dd = (eq / peak - 1.0) * 100.0
        fig.add_trace(go.Scatter(x=dd.index, y=dd.values, mode="lines", name=name))
    fig.update_layout(
        title="Drawdown (%)",
        xaxis_title="Date",
        yaxis_title="Drawdown",
        hovermode="x unified",
        template="plotly_white",
    )
    return _save(fig, save_path)


def plot_weights_area(weights_df: pd.DataFrame, save_path: str | Path | None = None) -> go.Figure:
    """Stacked-area chart of portfolio weights over time.

    `weights_df` is indexed by date with columns including each asset + 'CASH'.
    """
    fig = go.Figure()
    for col in weights_df.columns:
        fig.add_trace(
            go.Scatter(
                x=weights_df.index,
                y=weights_df[col].values,
                mode="lines",
                name=col,
                stackgroup="one",
                hovertemplate="%{y:.2%}",
            )
        )
    fig.update_layout(
        title="Portfolio Weights",
        xaxis_title="Date",
        yaxis_title="Weight",
        yaxis=dict(tickformat=".0%"),
        template="plotly_white",
    )
    return _save(fig, save_path)


def plot_monthly_heatmap(equity: pd.Series, save_path: str | Path | None = None) -> go.Figure:
    """Heatmap of monthly returns (rows=year, cols=month)."""
    rets = equity.pct_change().dropna()
    if rets.empty:
        return _save(go.Figure(), save_path)
    monthly = (1.0 + rets).resample("ME").prod() - 1.0
    table = (
        monthly.to_frame("ret")
        .assign(year=lambda d: d.index.year, month=lambda d: d.index.month)
        .pivot(index="year", columns="month", values="ret")
    )
    table = table.reindex(columns=range(1, 13))
    fig = px.imshow(
        table.values * 100.0,
        x=[f"{m:02d}" for m in table.columns],
        y=table.index.astype(str),
        color_continuous_scale="RdYlGn",
        zmin=-np.nanmax(np.abs(table.values)) * 100.0 if np.isfinite(np.nanmax(np.abs(table.values))) else -10,
        zmax=np.nanmax(np.abs(table.values)) * 100.0 if np.isfinite(np.nanmax(np.abs(table.values))) else 10,
        aspect="auto",
        labels=dict(color="Return %"),
    )
    fig.update_layout(
        title="Monthly Returns Heatmap (%)",
        template="plotly_white",
    )
    return _save(fig, save_path)
