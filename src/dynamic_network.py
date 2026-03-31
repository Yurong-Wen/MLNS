"""Dynamic network construction and temporal centrality analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd


@dataclass
class DynamicNetworkArtifacts:
    sector_edges: pd.DataFrame
    centrality: pd.DataFrame


def _safe_mean_abs(matrix: np.ndarray) -> float:
    vals = np.abs(matrix.flatten())
    vals = vals[~np.isnan(vals)]
    return float(vals.mean()) if len(vals) else np.nan


def build_sector_dynamic_network(
    returns_df: pd.DataFrame,
    ticker_sector_map: dict[str, str],
    rolling_window: int = 45,
) -> pd.DataFrame:
    """
    Build sector-level edge list over time from rolling ticker correlations.

    Output columns: date, source_sector, target_sector, weight
    """
    if returns_df.empty:
        return pd.DataFrame(columns=["date", "source_sector", "target_sector", "weight"])

    r = returns_df.copy()
    r["sector"] = r["ticker"].map(ticker_sector_map)
    r = r.dropna(subset=["sector"])
    pivot = r.pivot_table(index="date", columns="ticker", values="log_return").sort_index()
    sector_tickers: dict[str, list[str]] = {}
    for t, s in ticker_sector_map.items():
        if t in pivot.columns:
            sector_tickers.setdefault(s, []).append(t)
    sectors = sorted(sector_tickers.keys())
    dates = list(pivot.index)

    records: list[dict] = []
    if len(dates) < rolling_window + 1:
        return pd.DataFrame(columns=["date", "source_sector", "target_sector", "weight"])

    for i in range(rolling_window, len(dates)):
        day = dates[i]
        window_slice = pivot.iloc[i - rolling_window : i]
        corr = window_slice.corr()
        for idx_a, s1 in enumerate(sectors):
            t1 = sector_tickers[s1]
            if len(t1) == 0:
                continue
            for s2 in sectors[idx_a + 1 :]:
                t2 = sector_tickers[s2]
                if len(t2) == 0:
                    continue
                sub = corr.loc[t1, t2]
                weight = _safe_mean_abs(sub.to_numpy())
                records.append(
                    {
                        "date": day,
                        "source_sector": s1,
                        "target_sector": s2,
                        "weight": weight,
                    }
                )

    edges = pd.DataFrame.from_records(records)
    return edges.dropna(subset=["weight"]).reset_index(drop=True)


def dynamic_centrality_from_edges(
    edges_df: pd.DataFrame,
    all_sectors: Iterable[str],
    quantile_threshold: float = 0.7,
) -> pd.DataFrame:
    """Compute weighted degree and betweenness each day."""
    if edges_df.empty:
        return pd.DataFrame(columns=["date", "sector", "weighted_degree", "betweenness"])
    records: list[dict] = []
    for day, chunk in edges_df.groupby("date"):
        g = nx.Graph()
        for s in all_sectors:
            g.add_node(s)

        threshold = chunk["weight"].quantile(quantile_threshold)
        used = chunk[chunk["weight"] >= threshold]
        for row in used.itertuples(index=False):
            g.add_edge(row.source_sector, row.target_sector, weight=float(row.weight))

        degree_dict = dict(g.degree(weight="weight"))
        if g.number_of_edges() > 0:
            for u, v, d in g.edges(data=True):
                d["distance"] = 1.0 / max(d["weight"], 1e-6)
            bt = nx.betweenness_centrality(g, weight="distance")
        else:
            bt = {s: 0.0 for s in g.nodes}

        for s in g.nodes:
            records.append(
                {
                    "date": day,
                    "sector": s,
                    "weighted_degree": degree_dict.get(s, 0.0),
                    "betweenness": bt.get(s, 0.0),
                }
            )
    out = pd.DataFrame(records).sort_values(["date", "sector"]).reset_index(drop=True)
    return out
