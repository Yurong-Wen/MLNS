"""Run end-to-end baseline dynamic contagion analysis (Approach A)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import (
    DEFAULT_END_DATE,
    DEFAULT_HORIZON,
    DEFAULT_ROLLING_WINDOW,
    DEFAULT_START_DATE,
    SECTOR_TICKERS,
    ticker_to_sector,
)
from contagion_analysis import detect_contagion, identify_shocks
from data_ingestion import IngestionBundle, download_news, download_prices, generate_synthetic_news, save_bundle
from dynamic_network import build_sector_dynamic_network, dynamic_centrality_from_edges
from feature_engineering import build_returns, build_sector_news_features, build_sector_price_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dynamic sector contagion baseline runner")
    parser.add_argument("--start-date", type=str, default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=str, default=DEFAULT_END_DATE)
    parser.add_argument("--rolling-window", type=int, default=DEFAULT_ROLLING_WINDOW)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument(
        "--synthetic-news",
        action="store_true",
        help="Use generated headlines instead of downloading news",
    )
    return parser.parse_args()


def _plot_contagion_heatmap(contagion_events: pd.DataFrame, out_path: Path) -> None:
    if contagion_events.empty:
        return
    table = (
        contagion_events.groupby(["origin_sector", "receiver_sector"], as_index=False)["contagion_flag"]
        .mean()
        .pivot(index="origin_sector", columns="receiver_sector", values="contagion_flag")
        .fillna(0.0)
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(table.values, cmap="magma", aspect="auto")
    ax.set_xticks(range(len(table.columns)), labels=table.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(table.index)), labels=table.index)
    ax.set_title("Contagion Frequency by Origin -> Receiver")
    fig.colorbar(im, ax=ax, label="Flag frequency")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_sector_vol(price_features: pd.DataFrame, out_path: Path) -> None:
    if price_features.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    for sector, chunk in price_features.groupby("sector"):
        ax.plot(chunk["date"], chunk["realized_vol_10d"], label=sector, alpha=0.85)
    ax.set_title("Sector Realized Volatility (10d)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volatility")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    sector_map = ticker_to_sector()
    tickers = sorted(sector_map.keys())
    print(f"Universe size: {len(tickers)} tickers across {len(SECTOR_TICKERS)} sectors.")

    prices = download_prices(tickers=tickers, start_date=args.start_date, end_date=args.end_date)
    if prices.empty:
        raise RuntimeError("No price data retrieved. Check date range and internet access.")
    dates = pd.DatetimeIndex(sorted(prices["date"].unique()))

    if args.synthetic_news:
        news = generate_synthetic_news(tickers=tickers, date_index=dates)
    else:
        news = download_news(tickers=tickers, max_items_per_ticker=250)
        if news.empty:
            print("No live news retrieved; falling back to synthetic headlines.")
            news = generate_synthetic_news(tickers=tickers, date_index=dates)

    save_bundle(IngestionBundle(prices=prices, news=news), data_dir)
    print(f"Saved raw data to: {data_dir.resolve()}")

    returns_df = build_returns(prices)
    price_features = build_sector_price_features(returns_df, ticker_sector_map=sector_map)
    news_features = build_sector_news_features(news, ticker_sector_map=sector_map)

    sector_edges = build_sector_dynamic_network(
        returns_df=returns_df,
        ticker_sector_map=sector_map,
        rolling_window=args.rolling_window,
    )
    centrality = dynamic_centrality_from_edges(
        edges_df=sector_edges,
        all_sectors=SECTOR_TICKERS.keys(),
    )

    shocks = identify_shocks(news_features)
    contagion_events = detect_contagion(
        shocks_df=shocks,
        sector_price_features=price_features,
        sector_edges=sector_edges,
        horizon=args.horizon,
    )

    returns_df.to_csv(output_dir / "ticker_returns.csv", index=False)
    price_features.to_csv(output_dir / "sector_price_features.csv", index=False)
    news_features.to_csv(output_dir / "sector_news_features.csv", index=False)
    sector_edges.to_csv(output_dir / "dynamic_sector_edges.csv", index=False)
    centrality.to_csv(output_dir / "dynamic_centrality.csv", index=False)
    shocks.to_csv(output_dir / "detected_news_shocks.csv", index=False)
    contagion_events.to_csv(output_dir / "contagion_events.csv", index=False)

    _plot_sector_vol(price_features, output_dir / "sector_volatility.png")
    _plot_contagion_heatmap(contagion_events, output_dir / "contagion_heatmap.png")

    summary = {
        "n_news_shocks": int(len(shocks)),
        "n_contagion_rows": int(len(contagion_events)),
        "contagion_flag_rate": float(contagion_events["contagion_flag"].mean())
        if not contagion_events.empty
        else float("nan"),
        "avg_corr_jump": float(contagion_events["avg_corr_jump"].mean())
        if not contagion_events.empty
        else float("nan"),
    }
    pd.DataFrame([summary]).to_csv(output_dir / "summary_metrics.csv", index=False)
    print("Run completed.")
    print(summary)


if __name__ == "__main__":
    main()
