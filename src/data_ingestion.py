"""Data ingestion utilities for prices and news."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class IngestionBundle:
    prices: pd.DataFrame
    news: pd.DataFrame


def _flatten_download_frame(df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["date", "ticker", "close", "volume"])

    rows = []
    if isinstance(df.columns, pd.MultiIndex):
        for ticker in tickers:
            if ticker not in df.columns.get_level_values(0):
                continue
            sub = df[ticker].reset_index()
            close_name = "Close" if "Close" in sub.columns else "Adj Close"
            tmp = sub.rename(
                columns={
                    "Date": "date",
                    "Datetime": "date",
                    close_name: "close",
                    "Volume": "volume",
                }
            )[["date", "close", "volume"]]
            tmp["ticker"] = ticker
            rows.append(tmp)
    else:
        sub = df.reset_index()
        close_name = "Close" if "Close" in sub.columns else "Adj Close"
        tmp = sub.rename(
            columns={
                "Date": "date",
                "Datetime": "date",
                close_name: "close",
                "Volume": "volume",
            }
        )[["date", "close", "volume"]]
        tmp["ticker"] = tickers[0]
        rows.append(tmp)

    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if out.empty:
        return pd.DataFrame(columns=["date", "ticker", "close", "volume"])
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    out = out.dropna(subset=["close"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    return out


def download_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Download historical daily prices from Yahoo Finance."""
    raw = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    return _flatten_download_frame(raw, tickers)


def _safe_timestamp_to_date(ts: int | float | None) -> pd.Timestamp | pd.NaT:
    if ts is None or pd.isna(ts):
        return pd.NaT
    try:
        return pd.to_datetime(datetime.utcfromtimestamp(int(ts))).normalize()
    except Exception:
        return pd.NaT


def download_news(
    tickers: Iterable[str],
    max_items_per_ticker: int = 200,
) -> pd.DataFrame:
    """Download headlines from Yahoo Finance ticker feed."""
    rows: list[dict] = []
    for ticker in tickers:
        try:
            item_list = yf.Ticker(ticker).news or []
        except Exception:
            item_list = []
        for item in item_list[:max_items_per_ticker]:
            rows.append(
                {
                    "ticker": ticker,
                    "date": _safe_timestamp_to_date(item.get("providerPublishTime")),
                    "title": item.get("title", ""),
                    "publisher": item.get("publisher", ""),
                    "link": item.get("link", ""),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["date", "ticker", "title", "publisher", "link"])
    out = pd.DataFrame(rows)
    out = out.dropna(subset=["date"]).drop_duplicates(["ticker", "date", "title"])
    out["title"] = out["title"].fillna("").astype(str)
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def generate_synthetic_news(
    tickers: list[str],
    date_index: pd.DatetimeIndex,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create synthetic headlines so pipeline can run offline."""
    rng = np.random.default_rng(random_state)
    tokens = [
        "growth",
        "slowdown",
        "earnings",
        "downgrade",
        "upgrade",
        "guidance",
        "risk",
        "uncertainty",
        "outlook",
        "surprise",
    ]
    rows = []
    for date in date_index:
        n = int(rng.integers(3, 15))
        for _ in range(n):
            ticker = tickers[int(rng.integers(0, len(tickers)))]
            words = rng.choice(tokens, size=int(rng.integers(4, 8)), replace=True)
            rows.append(
                {
                    "date": pd.Timestamp(date).normalize(),
                    "ticker": ticker,
                    "title": " ".join(words),
                    "publisher": "synthetic",
                    "link": "",
                }
            )
    return pd.DataFrame(rows, columns=["date", "ticker", "title", "publisher", "link"])


def save_bundle(bundle: IngestionBundle, data_dir: str | Path) -> None:
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    bundle.prices.to_csv(data_path / "prices.csv", index=False)
    bundle.news.to_csv(data_path / "news.csv", index=False)
