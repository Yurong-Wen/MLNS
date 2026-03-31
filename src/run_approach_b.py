"""Runner for Approach B temporal GNN extension."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from approach_b_temporal_gnn import run_approach_b_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Approach B temporal GNN comparison")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        raise RuntimeError(f"Output directory not found: {output_dir.as_posix()}")

    try:
        price_features = pd.read_csv(output_dir / "sector_price_features.csv", parse_dates=["date"])
        news_features = pd.read_csv(output_dir / "sector_news_features.csv", parse_dates=["date"])
        sector_edges = pd.read_csv(output_dir / "dynamic_sector_edges.csv", parse_dates=["date"])
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Missing baseline outputs. Run `python src/run_baseline.py` first to generate inputs for Approach B."
        ) from exc

    results = run_approach_b_comparison(
        price_features=price_features,
        news_features=news_features,
        sector_edges=sector_edges,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate,
    )
    results.to_csv(output_dir / "approach_b_temporal_gnn_metrics.csv", index=False)
    print("Saved Approach B metrics to:")
    print("-", (output_dir / "approach_b_temporal_gnn_metrics.csv").as_posix())
    print(results)


if __name__ == "__main__":
    main()
