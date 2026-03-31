# Dynamic Network Modeling of Financial News Influence for Sector Contagion Detection

This repository implements a complete **Approach A baseline** for the MLNS project proposal:

- Build rolling dynamic correlation networks from stock returns.
- Build sector-day news features (headline volume, sentiment, novelty).
- Detect sector-level news shocks.
- Measure cross-sector contagion in future volatility and correlation shifts.
- Identify potential contagion routes via time-respecting paths.
- Train a temporal GNN extension (Approach B) with PyTorch Geometric.

## 1) Project Structure

- `src/config.py`: universe, sectors, default parameters.
- `src/data_ingestion.py`: Yahoo Finance price/news ingestion + synthetic fallback.
- `src/feature_engineering.py`: price/news feature generation + shock indicators.
- `src/dynamic_network.py`: rolling sector network + dynamic centrality.
- `src/contagion_analysis.py`: shock extraction + contagion detection logic.
- `src/run_baseline.py`: end-to-end runner and output generation.
- `src/evaluate.py`: evaluation tables for project questions.
- `src/approach_b_temporal_gnn.py`: temporal graph snapshots + recurrent GNN.
- `src/run_approach_b.py`: Approach B experiment runner.
- `data/`: raw pulled data (`prices.csv`, `news.csv`).
- `outputs/`: engineered tables, contagion events, and figures.

## 2) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3) Run the Baseline (Approach A)

### Standard run (live Yahoo news + prices)

```bash
python src/run_baseline.py --start-date 2018-01-01 --end-date 2025-12-31 --rolling-window 45 --horizon 5
```

### Offline-safe run (synthetic news, live prices)

```bash
python src/run_baseline.py --synthetic-news
```

### Run quantitative evaluation tables

```bash
python src/evaluate.py --output-dir outputs
```

### Run Approach B (Temporal GNN)

Prerequisite: run the baseline first so `outputs/` is available.

```bash
python src/run_approach_b.py --output-dir outputs --epochs 100 --hidden-dim 32 --learning-rate 1e-3
```

## 4) Outputs

Key files created in `outputs/`:

- `ticker_returns.csv`: ticker log returns.
- `sector_price_features.csv`: sector return + rolling realized vol + vol z-score.
- `sector_news_features.csv`: headline count, sentiment, novelty, and shock flags.
- `dynamic_sector_edges.csv`: time-varying inter-sector correlation edges.
- `dynamic_centrality.csv`: daily weighted degree + betweenness per sector.
- `detected_news_shocks.csv`: sector-days marked as news shocks.
- `contagion_events.csv`: origin/receiver contagion outcomes after shocks.
- `summary_metrics.csv`: high-level run metrics.
- `eval_dynamic_vs_static.csv`: dynamic-proxy vs static-proxy precision comparison.
- `eval_price_vs_news.csv`: price-only vs price+news next-volatility prediction metrics.
- `approach_b_temporal_gnn_metrics.csv`: temporal GNN results for price-only vs price+news.
- `sector_volatility.png`: sector volatility trajectories.
- `contagion_heatmap.png`: contagion frequency origin -> receiver.

## 5) Method Mapping to Proposal

### Problem setup

- Dynamic network: rolling window correlation graph over stocks, aggregated to sector-level weighted edges.
- Node/sector features: returns volatility + news sentiment/novelty.
- Shock definition: negative sentiment and/or elevated negative-news volume or novelty z-score.

### Contagion definition

For each shock at sector `s` on day `t`, for every receiving sector `r != s`:

- Check `t+1...t+h` for abnormal volatility (`vol_z > threshold`).
- Compare future inter-sector correlation with pre-shock baseline (`avg_corr_jump`).
- Determine if a time-respecting path exists from `s` to `r` through strong edges.

### Evaluation hooks

This baseline directly supports:

- Dynamic vs static comparisons (build static graph as extension from `dynamic_sector_edges.csv`).
- Price-only vs price+news (ablate `shock_indicator` and news features).
- Event studies (inspect plots and contagion events around known dates).

## 6) Approach B Design

Approach B predicts next-day sector volatility using temporal graph learning:

- Graph snapshots: one sector graph per day from `dynamic_sector_edges.csv`.
- Node features:
  - price-only: returns + rolling volatility fields
  - price+news: price features plus sentiment/novelty/shock signals
- Target: next-day `vol_z_60d` for each sector.
- Model: GCN encoder + GRU state transition through time + linear head.
- Split: chronological train/validation/test partitions.
- Metrics: MSE and directional accuracy for both variants.

## 7) Notes

- Yahoo news coverage can be sparse for some tickers and dates; synthetic fallback ensures pipeline continuity.
- Headlines are used (not full articles) to stay within project feasibility constraints.
- If `torch-geometric` install fails on your platform, install PyTorch first from the [official selector](https://pytorch.org/get-started/locally/) and then run `pip install torch-geometric`.
