"""Feature engineering for sector-level price and news signals."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


POSITIVE_WORDS = {
    "upgrade",
    "beat",
    "growth",
    "strong",
    "optimistic",
    "gain",
    "surge",
    "improve",
    "outperform",
    "record",
}
NEGATIVE_WORDS = {
    "downgrade",
    "miss",
    "weak",
    "risk",
    "uncertainty",
    "loss",
    "drop",
    "decline",
    "underperform",
    "crisis",
    "fraud",
    "lawsuit",
}


def _zscore_series(s: pd.Series, window: int = 60) -> pd.Series:
    mu = s.rolling(window, min_periods=max(10, window // 4)).mean()
    sd = s.rolling(window, min_periods=max(10, window // 4)).std()
    return (s - mu) / (sd.replace(0, np.nan))


def build_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute ticker-level log returns from long-form prices."""
    if prices.empty:
        return pd.DataFrame(columns=["date", "ticker", "log_return"])
    out = prices[["date", "ticker", "close"]].copy()
    out = out.sort_values(["ticker", "date"])
    out["log_return"] = out.groupby("ticker")["close"].transform(lambda x: np.log(x).diff())
    return out.dropna(subset=["log_return"]).reset_index(drop=True)


def build_sector_price_features(
    returns_df: pd.DataFrame,
    ticker_sector_map: dict[str, str],
) -> pd.DataFrame:
    """Aggregate ticker returns to sector-level daily returns and volatility."""
    if returns_df.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "sector",
                "sector_return",
                "realized_vol_10d",
                "realized_vol_20d",
                "vol_z_60d",
            ]
        )
    df = returns_df.copy()
    df["sector"] = df["ticker"].map(ticker_sector_map)
    df = df.dropna(subset=["sector"])

    daily = (
        df.groupby(["date", "sector"], as_index=False)["log_return"]
        .mean()
        .rename(columns={"log_return": "sector_return"})
        .sort_values(["sector", "date"])
    )
    daily["realized_vol_10d"] = (
        daily.groupby("sector")["sector_return"].transform(lambda s: s.rolling(10, min_periods=5).std())
    )
    daily["realized_vol_20d"] = (
        daily.groupby("sector")["sector_return"].transform(lambda s: s.rolling(20, min_periods=10).std())
    )
    daily["vol_z_60d"] = daily.groupby("sector")["realized_vol_10d"].transform(_zscore_series)
    return daily.reset_index(drop=True)


def _headline_sentiment_score(text: str) -> float:
    tokens = [t.strip(".,:;!?()[]{}\"'").lower() for t in text.split()]
    counts = Counter(tokens)
    pos = sum(counts[w] for w in POSITIVE_WORDS if w in counts)
    neg = sum(counts[w] for w in NEGATIVE_WORDS if w in counts)
    denom = max(1, pos + neg)
    return (pos - neg) / denom


def _compute_daily_novelty(docs: pd.Series, dates: pd.Series) -> pd.Series:
    if docs.empty:
        return pd.Series(dtype=float)
    vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), stop_words="english")
    tfidf = vec.fit_transform(docs.fillna(""))
    output = np.full(shape=(tfidf.shape[0],), fill_value=np.nan)

    unique_dates = sorted(dates.unique())
    for d in unique_dates:
        cur_idx = np.where(dates.values == d)[0]
        hist_idx = np.where(dates.values < d)[0]
        if len(cur_idx) == 0 or len(hist_idx) < 5:
            continue
        cur_vec = np.asarray(tfidf[cur_idx].mean(axis=0))
        hist_vec = np.asarray(tfidf[hist_idx].mean(axis=0))
        sim = cosine_similarity(cur_vec, hist_vec)[0, 0]
        novelty = 1.0 - float(sim)
        output[cur_idx] = novelty
    return pd.Series(output)


def build_sector_news_features(
    news_df: pd.DataFrame,
    ticker_sector_map: dict[str, str],
) -> pd.DataFrame:
    """Build sector-day sentiment and novelty features from headlines."""
    if news_df.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "sector",
                "headline_count",
                "avg_sentiment",
                "negative_headline_count",
                "novelty",
                "neg_count_z_60d",
                "novelty_z_60d",
                "shock_indicator",
            ]
        )

    df = news_df.copy()
    df["sector"] = df["ticker"].map(ticker_sector_map)
    df = df.dropna(subset=["sector"])
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["sentiment"] = df["title"].map(_headline_sentiment_score)
    df["is_negative"] = (df["sentiment"] < 0).astype(int)

    grouped = (
        df.groupby(["date", "sector"], as_index=False)
        .agg(
            headline_count=("title", "count"),
            avg_sentiment=("sentiment", "mean"),
            negative_headline_count=("is_negative", "sum"),
            joined_text=("title", lambda x: " ".join(list(x)[:100])),
        )
        .sort_values(["sector", "date"])
        .reset_index(drop=True)
    )

    grouped["novelty"] = (
        grouped.groupby("sector", group_keys=False)
        .apply(lambda x: _compute_daily_novelty(x["joined_text"], x["date"]))
        .reset_index(drop=True)
    )
    grouped["neg_count_z_60d"] = grouped.groupby("sector")["negative_headline_count"].transform(_zscore_series)
    grouped["novelty_z_60d"] = grouped.groupby("sector")["novelty"].transform(_zscore_series)

    grouped["shock_indicator"] = (
        (grouped["avg_sentiment"] < -0.25)
        | (grouped["neg_count_z_60d"] > 1.0)
        | (grouped["novelty_z_60d"] > 1.0)
    ).astype(int)

    return grouped.drop(columns=["joined_text"]).reset_index(drop=True)
