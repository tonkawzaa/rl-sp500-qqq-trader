"""Small OHLCV downloader for a fixed ETF universe (SPY/QQQ + context).

Same SQLite schema and helpers as the sibling rl-stock-trader project so the
on-disk cache format remains familiar, but stripped of the batched-tickers
path since this project only ever syncs a handful of symbols.
"""
from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import yfinance as yf
from sqlalchemy import create_engine, text

from src.config.settings import get_settings

logger = logging.getLogger(__name__)

_CREATE_PRICE_TABLE = """
CREATE TABLE IF NOT EXISTS price_data (
    ticker      TEXT NOT NULL,
    date        TEXT NOT NULL,
    open        REAL,
    high        REAL,
    low         REAL,
    close       REAL,
    adj_close   REAL,
    volume      REAL,
    PRIMARY KEY (ticker, date)
)
"""


class ETFDownloader:
    def __init__(self, db_path: str | None = None) -> None:
        cfg = get_settings()
        self._db_path = db_path or cfg.stocks_db_path
        self._engine = create_engine(f"sqlite:///{self._db_path}")
        with self._engine.begin() as conn:
            conn.execute(text(_CREATE_PRICE_TABLE))

    def _last_date(self, ticker: str) -> str | None:
        with self._engine.connect() as conn:
            row = conn.execute(
                text("SELECT MAX(date) FROM price_data WHERE ticker = :t"),
                {"t": ticker},
            ).fetchone()
        return row[0] if row and row[0] else None

    def _global_last_date(self) -> str | None:
        with self._engine.connect() as conn:
            row = conn.execute(text("SELECT MAX(date) FROM price_data")).fetchone()
        return row[0] if row and row[0] else None

    def _download_one(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        try:
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=False,
                progress=False,
                threads=False,
            )
        except Exception as exc:
            logger.warning("yfinance download failed for %s: %s", ticker, exc)
            return pd.DataFrame()

        if raw.empty:
            return pd.DataFrame()

        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        raw = raw.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        raw["ticker"] = ticker
        raw["date"] = raw.index.strftime("%Y-%m-%d")
        return raw.reset_index(drop=True)[
            ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
        ].dropna(subset=["adj_close"])

    def _upsert(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        for ticker, sub in df.groupby("ticker"):
            dates = ",".join(f"'{d}'" for d in sub["date"].tolist())
            with self._engine.begin() as conn:
                conn.execute(
                    text(
                        f"DELETE FROM price_data WHERE ticker=:t AND date IN ({dates})"
                    ),
                    {"t": ticker},
                )
        df.to_sql(
            "price_data",
            self._engine,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=500,
        )

    def sync_to_latest(
        self,
        tickers: list[str],
        fallback_start: str = "2005-01-01",
    ) -> str:
        """Sync each ticker from its last cached date → today; return latest DB date."""
        today = str(date.today())
        for ticker in tickers:
            last = self._last_date(ticker)
            if last and last >= today:
                logger.info("%s already up to date (last=%s)", ticker, last)
                continue
            start = last or fallback_start
            logger.info("Downloading %s from %s → %s", ticker, start, today)
            df = self._download_one(ticker, start, today)
            self._upsert(df)
        return self._global_last_date() or today

    def get_prices(
        self,
        tickers: list[str],
        start: str,
        end: str,
        price_col: str = "adj_close",
    ) -> pd.DataFrame:
        tickers_sql = ",".join(f"'{t}'" for t in tickers)
        query = f"""
            SELECT ticker, date, {price_col}
            FROM price_data
            WHERE ticker IN ({tickers_sql})
              AND date >= '{start}'
              AND date <= '{end}'
            ORDER BY date
        """
        with self._engine.connect() as conn:
            df = pd.read_sql(query, conn)
        if df.empty:
            return pd.DataFrame()
        pivot = df.pivot(index="date", columns="ticker", values=price_col)
        pivot.index = pd.to_datetime(pivot.index)
        return pivot

    def get_adj_open_prices(
        self, tickers: list[str], start: str, end: str
    ) -> pd.DataFrame:
        tickers_sql = ",".join(f"'{t}'" for t in tickers)
        query = f"""
            SELECT ticker, date,
                   open * adj_close / NULLIF(close, 0) AS adj_open
            FROM price_data
            WHERE ticker IN ({tickers_sql})
              AND date >= '{start}'
              AND date <= '{end}'
            ORDER BY date
        """
        with self._engine.connect() as conn:
            df = pd.read_sql(query, conn)
        if df.empty:
            return pd.DataFrame()
        pivot = df.pivot(index="date", columns="ticker", values="adj_open")
        pivot.index = pd.to_datetime(pivot.index)
        return pivot

    def get_ohlcv(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        query = f"""
            SELECT date, open, high, low, close, adj_close, volume
            FROM price_data
            WHERE ticker = '{ticker}'
              AND date >= '{start}'
              AND date <= '{end}'
            ORDER BY date
        """
        with self._engine.connect() as conn:
            df = pd.read_sql(query, conn, index_col="date", parse_dates=["date"])
        return df

    def db_coverage(self) -> pd.DataFrame:
        query = """
            SELECT ticker,
                   MIN(date) AS first_date,
                   MAX(date) AS last_date,
                   COUNT(*)  AS n_rows
            FROM price_data
            GROUP BY ticker
            ORDER BY ticker
        """
        with self._engine.connect() as conn:
            return pd.read_sql(query, conn)
