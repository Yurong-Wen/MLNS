"""Approach B: Temporal GNN extension using PyTorch Geometric."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_squared_error
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv


PRICE_FEATURES = ["sector_return", "realized_vol_10d", "realized_vol_20d", "vol_z_60d"]
NEWS_FEATURES = [
    "headline_count",
    "avg_sentiment",
    "negative_headline_count",
    "novelty",
    "neg_count_z_60d",
    "novelty_z_60d",
    "shock_indicator",
]


@dataclass
class TemporalGraphBundle:
    snapshots: list[Data]
    dates: list[pd.Timestamp]
    sectors: list[str]


def _directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float((np.sign(y_true) == np.sign(y_pred)).mean())


def _date_split_indices(n: int, train_ratio: float = 0.7, val_ratio: float = 0.15) -> tuple[int, int]:
    train_end = max(1, int(n * train_ratio))
    val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))
    return train_end, min(val_end, n)


def _build_day_edges(
    day_edges: pd.DataFrame,
    sector_idx: dict[str, int],
    quantile_threshold: float = 0.7,
) -> tuple[torch.Tensor, torch.Tensor]:
    if day_edges.empty:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.float32)

    threshold = day_edges["weight"].quantile(quantile_threshold)
    day_edges = day_edges[day_edges["weight"] >= threshold].copy()
    if day_edges.empty:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.float32)

    rows_src: list[int] = []
    rows_dst: list[int] = []
    w: list[float] = []

    for row in day_edges.itertuples(index=False):
        if row.source_sector not in sector_idx or row.target_sector not in sector_idx:
            continue
        s = sector_idx[row.source_sector]
        t = sector_idx[row.target_sector]
        rows_src.extend([s, t])
        rows_dst.extend([t, s])  # undirected graph represented as two directions
        w.extend([float(row.weight), float(row.weight)])

    if not rows_src:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.float32)
    edge_index = torch.tensor([rows_src, rows_dst], dtype=torch.long)
    edge_weight = torch.tensor(w, dtype=torch.float32)
    return edge_index, edge_weight


def build_temporal_graph_bundle(
    price_features: pd.DataFrame,
    news_features: pd.DataFrame,
    sector_edges: pd.DataFrame,
    feature_mode: str = "price_plus_news",
) -> TemporalGraphBundle:
    """
    Build daily graph snapshots with next-day volatility z-score target per sector.

    feature_mode: "price_only" or "price_plus_news"
    """
    if feature_mode not in {"price_only", "price_plus_news"}:
        raise ValueError("feature_mode must be one of {'price_only', 'price_plus_news'}")

    p = price_features.copy()
    n = news_features.copy()
    e = sector_edges.copy()

    p["date"] = pd.to_datetime(p["date"]).dt.normalize()
    n["date"] = pd.to_datetime(n["date"]).dt.normalize()
    e["date"] = pd.to_datetime(e["date"]).dt.normalize()

    merged = p.merge(n, on=["date", "sector"], how="left")
    for col in NEWS_FEATURES:
        if col not in merged.columns:
            merged[col] = 0.0

    merged = merged.sort_values(["sector", "date"]).reset_index(drop=True)
    merged["target_next_vol_z"] = merged.groupby("sector")["vol_z_60d"].shift(-1)
    merged = merged.dropna(subset=["target_next_vol_z"]).reset_index(drop=True)

    sectors = sorted(merged["sector"].unique().tolist())
    dates = sorted(merged["date"].unique().tolist())
    sector_idx = {s: i for i, s in enumerate(sectors)}
    feature_cols = PRICE_FEATURES if feature_mode == "price_only" else PRICE_FEATURES + NEWS_FEATURES

    snapshots: list[Data] = []
    for day in dates:
        day_frame = merged[merged["date"] == day].set_index("sector")
        if any(s not in day_frame.index for s in sectors):
            # Require complete sector panel to keep temporal node ordering stable.
            continue

        x = day_frame.loc[sectors, feature_cols].fillna(0.0).to_numpy(dtype=float)
        y = day_frame.loc[sectors, "target_next_vol_z"].fillna(0.0).to_numpy(dtype=float)

        day_edges = e[e["date"] == day]
        edge_index, edge_weight = _build_day_edges(day_edges=day_edges, sector_idx=sector_idx)

        data = Data(
            x=torch.tensor(x, dtype=torch.float32),
            edge_index=edge_index,
            edge_weight=edge_weight,
            y=torch.tensor(y, dtype=torch.float32).view(-1, 1),
        )
        snapshots.append(data)

    if not snapshots:
        raise RuntimeError("No temporal graph snapshots were created. Check input features and date overlap.")

    aligned_dates = dates[: len(snapshots)]
    return TemporalGraphBundle(snapshots=snapshots, dates=aligned_dates, sectors=sectors)


class RecurrentGCN(nn.Module):
    """Temporal GNN: graph encoder + GRU state transition over daily snapshots."""

    def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    def forward(self, snapshot: Data, prev_h: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        x = snapshot.x
        edge_index = snapshot.edge_index
        edge_weight = snapshot.edge_weight if hasattr(snapshot, "edge_weight") else None

        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)

        if prev_h is None:
            prev_h = torch.zeros_like(x)
        h = self.gru(x, prev_h)
        pred = self.head(h)
        return pred, h


def _rollout(
    model: RecurrentGCN,
    snapshots: list[Data],
    start_idx: int,
    end_idx: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    if end_idx <= start_idx:
        return float("nan"), np.array([]), np.array([])

    is_train = optimizer is not None
    model.train(is_train)
    h: torch.Tensor | None = None
    loss_sum = 0.0
    n_steps = 0
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []

    for idx, snap in enumerate(snapshots):
        if idx < start_idx:
            with torch.no_grad():
                _, h = model(snap, h)
            continue
        if idx >= end_idx:
            break

        if is_train:
            optimizer.zero_grad()
            pred, h = model(snap, h)
            loss = F.mse_loss(pred, snap.y)
            loss.backward()
            optimizer.step()
            # Truncated BPTT: keep temporal state values, drop graph history.
            h = h.detach()
        else:
            with torch.no_grad():
                pred, h = model(snap, h)
                loss = F.mse_loss(pred, snap.y)

        loss_sum += float(loss.item())
        n_steps += 1
        y_true_list.append(snap.y.detach().cpu().numpy().reshape(-1))
        y_pred_list.append(pred.detach().cpu().numpy().reshape(-1))

    if n_steps == 0:
        return float("nan"), np.array([]), np.array([])

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)
    return loss_sum / n_steps, y_true, y_pred


def train_temporal_model(
    bundle: TemporalGraphBundle,
    epochs: int = 80,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden_dim: int = 32,
) -> dict[str, float]:
    snapshots = bundle.snapshots
    n = len(snapshots)
    train_end, val_end = _date_split_indices(n)

    model = RecurrentGCN(in_dim=snapshots[0].x.shape[1], hidden_dim=hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_state = None
    best_val = float("inf")
    for _ in range(epochs):
        _rollout(model, snapshots, 0, train_end, optimizer=optimizer)
        val_loss, _, _ = _rollout(model, snapshots, train_end, val_end, optimizer=None)
        if np.isfinite(val_loss) and val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    train_loss, ytr, ptr = _rollout(model, snapshots, 0, train_end, optimizer=None)
    val_loss, yv, pv = _rollout(model, snapshots, train_end, val_end, optimizer=None)
    test_loss, yte, pte = _rollout(model, snapshots, val_end, n, optimizer=None)

    metrics = {
        "train_mse": float(train_loss),
        "val_mse": float(val_loss),
        "test_mse": float(test_loss),
        "train_directional_accuracy": _directional_accuracy(ytr, ptr),
        "val_directional_accuracy": _directional_accuracy(yv, pv),
        "test_directional_accuracy": _directional_accuracy(yte, pte),
        "n_train_days": int(train_end),
        "n_val_days": int(max(0, val_end - train_end)),
        "n_test_days": int(max(0, n - val_end)),
    }
    return metrics


def run_approach_b_comparison(
    price_features: pd.DataFrame,
    news_features: pd.DataFrame,
    sector_edges: pd.DataFrame,
    epochs: int = 80,
    hidden_dim: int = 32,
    learning_rate: float = 1e-3,
) -> pd.DataFrame:
    """Train and compare price-only vs price+news temporal GNN variants."""
    results: list[dict[str, float | str]] = []
    for mode in ["price_only", "price_plus_news"]:
        bundle = build_temporal_graph_bundle(
            price_features=price_features,
            news_features=news_features,
            sector_edges=sector_edges,
            feature_mode=mode,
        )
        metrics = train_temporal_model(
            bundle=bundle,
            epochs=epochs,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
        )
        row = {"model": mode}
        row.update(metrics)
        results.append(row)
    return pd.DataFrame(results)
