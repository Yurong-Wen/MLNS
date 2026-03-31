"""Contagion event detection and temporal path analysis."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ContagionOutput:
    shocks: pd.DataFrame
    contagion_events: pd.DataFrame


def identify_shocks(news_features: pd.DataFrame) -> pd.DataFrame:
    """Extract sector-days flagged as news shocks."""
    if news_features.empty:
        return pd.DataFrame(columns=["date", "sector", "avg_sentiment", "shock_indicator"])
    out = news_features[news_features["shock_indicator"] == 1].copy()
    return out[["date", "sector", "avg_sentiment", "shock_indicator"]].reset_index(drop=True)


def _build_edge_lookup(edges_df: pd.DataFrame) -> dict[pd.Timestamp, dict[tuple[str, str], float]]:
    lookup: dict[pd.Timestamp, dict[tuple[str, str], float]] = {}
    for day, chunk in edges_df.groupby("date"):
        d: dict[tuple[str, str], float] = {}
        for row in chunk.itertuples(index=False):
            a, b = sorted([row.source_sector, row.target_sector])
            d[(a, b)] = float(row.weight)
        lookup[pd.Timestamp(day)] = d
    return lookup


def _edge_weight(lookup: dict[pd.Timestamp, dict[tuple[str, str], float]], day: pd.Timestamp, a: str, b: str) -> float:
    key = tuple(sorted([a, b]))
    return lookup.get(day, {}).get(key, np.nan)


def _nanmean_or_nan(values: list[float]) -> float:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan
    return float(vals.mean())


def _has_time_respecting_path(
    origin: str,
    target: str,
    days: list[pd.Timestamp],
    edge_lookup: dict[pd.Timestamp, dict[tuple[str, str], float]],
    sectors: list[str],
    threshold_lookup: dict[pd.Timestamp, float],
) -> bool:
    reachable = {origin}
    for day in days:
        next_reachable = set(reachable)
        threshold = threshold_lookup.get(day, np.inf)
        for a in list(reachable):
            for b in sectors:
                if a == b:
                    continue
                w = _edge_weight(edge_lookup, day, a, b)
                if np.isfinite(w) and w >= threshold:
                    next_reachable.add(b)
        reachable = next_reachable
        if target in reachable:
            return True
    return False


def detect_contagion(
    shocks_df: pd.DataFrame,
    sector_price_features: pd.DataFrame,
    sector_edges: pd.DataFrame,
    horizon: int = 5,
    vol_z_threshold: float = 1.0,
) -> pd.DataFrame:
    """
    Link a shocked origin sector at day t to receiving sectors over t+1..t+h.

    Contagion is flagged when receiver volatility z-score becomes elevated.
    """
    if shocks_df.empty or sector_price_features.empty:
        return pd.DataFrame(
            columns=[
                "shock_date",
                "origin_sector",
                "receiver_sector",
                "contagion_flag",
                "max_future_vol_z",
                "avg_corr_jump",
                "time_respecting_path",
            ]
        )

    price = sector_price_features.copy()
    price["date"] = pd.to_datetime(price["date"]).dt.normalize()
    shocks = shocks_df.copy()
    shocks["date"] = pd.to_datetime(shocks["date"]).dt.normalize()
    edges = sector_edges.copy()
    edges["date"] = pd.to_datetime(edges["date"]).dt.normalize()

    sectors = sorted(price["sector"].dropna().unique().tolist())
    edge_lookup = _build_edge_lookup(edges)
    edge_thresholds = {d: chunk["weight"].quantile(0.75) for d, chunk in edges.groupby("date")}

    px_lookup = defaultdict(dict)
    for row in price.itertuples(index=False):
        px_lookup[(row.date, row.sector)] = {"vol_z": row.vol_z_60d}

    all_dates = sorted(price["date"].unique().tolist())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    rows = []
    for row in shocks.itertuples(index=False):
        t = pd.Timestamp(row.date)
        if t not in date_to_idx:
            continue
        i0 = date_to_idx[t]
        fut_dates = all_dates[i0 + 1 : i0 + 1 + horizon]
        if not fut_dates:
            continue

        for receiver in sectors:
            if receiver == row.sector:
                continue

            vol_values = [
                px_lookup.get((d, receiver), {}).get("vol_z", np.nan) for d in fut_dates
            ]
            max_future_vol_z = np.nanmax(vol_values) if np.any(np.isfinite(vol_values)) else np.nan
            contagion_flag = int(np.isfinite(max_future_vol_z) and max_future_vol_z > vol_z_threshold)

            baseline_dates = all_dates[max(0, i0 - horizon) : i0]
            baseline_corr = _nanmean_or_nan(
                [_edge_weight(edge_lookup, d, row.sector, receiver) for d in baseline_dates if d in edge_lookup]
            )
            future_corr = _nanmean_or_nan(
                [_edge_weight(edge_lookup, d, row.sector, receiver) for d in fut_dates if d in edge_lookup]
            )
            avg_corr_jump = future_corr - baseline_corr

            path_exists = _has_time_respecting_path(
                origin=row.sector,
                target=receiver,
                days=[pd.Timestamp(d) for d in fut_dates if pd.Timestamp(d) in edge_lookup],
                edge_lookup=edge_lookup,
                sectors=sectors,
                threshold_lookup=edge_thresholds,
            )

            rows.append(
                {
                    "shock_date": t,
                    "origin_sector": row.sector,
                    "receiver_sector": receiver,
                    "contagion_flag": contagion_flag,
                    "max_future_vol_z": max_future_vol_z,
                    "avg_corr_jump": avg_corr_jump,
                    "time_respecting_path": int(path_exists),
                }
            )
    return pd.DataFrame(rows)
