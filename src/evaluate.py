"""Evaluation utilities for project research questions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate contagion project outputs")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--horizon", type=int, default=5)
    return parser.parse_args()


def _directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float((np.sign(y_true) == np.sign(y_pred)).mean())


def evaluate_dynamic_vs_static(contagion_events: pd.DataFrame) -> pd.DataFrame:
    """
    Dynamic proxy: requires both path existence and volatility spike.
    Static proxy: ignores temporal path and only uses average corr jump sign.
    """
    if contagion_events.empty:
        return pd.DataFrame(columns=["setting", "precision_proxy", "flag_rate"])

    dynamic_pred = (contagion_events["time_respecting_path"] == 1) & (
        contagion_events["avg_corr_jump"] > 0
    )
    static_pred = contagion_events["avg_corr_jump"] > 0
    y = contagion_events["contagion_flag"] == 1

    dynamic_precision = float(((dynamic_pred) & y).sum() / max(dynamic_pred.sum(), 1))
    static_precision = float(((static_pred) & y).sum() / max(static_pred.sum(), 1))

    return pd.DataFrame(
        [
            {
                "setting": "dynamic_proxy",
                "precision_proxy": dynamic_precision,
                "flag_rate": float(dynamic_pred.mean()),
            },
            {
                "setting": "static_proxy",
                "precision_proxy": static_precision,
                "flag_rate": float(static_pred.mean()),
            },
        ]
    )


def _prepare_supervised_dataset(
    price_features: pd.DataFrame,
    news_features: pd.DataFrame,
) -> pd.DataFrame:
    price = price_features.copy()
    news = news_features.copy()
    price["date"] = pd.to_datetime(price["date"])
    news["date"] = pd.to_datetime(news["date"])

    merged = price.merge(news, on=["date", "sector"], how="left")
    merged = merged.sort_values(["sector", "date"])
    merged["target_next_vol_z"] = merged.groupby("sector")["vol_z_60d"].shift(-1)
    merged["lag_vol_z"] = merged.groupby("sector")["vol_z_60d"].shift(1)
    merged["lag_return"] = merged.groupby("sector")["sector_return"].shift(1)
    return merged.dropna(subset=["target_next_vol_z", "lag_vol_z", "lag_return"])


def evaluate_price_vs_price_news(
    price_features: pd.DataFrame,
    news_features: pd.DataFrame,
) -> pd.DataFrame:
    dataset = _prepare_supervised_dataset(price_features, news_features)
    if dataset.empty:
        return pd.DataFrame(
            columns=["model", "test_mse", "test_directional_accuracy", "n_train", "n_test"]
        )

    split_date = dataset["date"].quantile(0.8)
    train = dataset[dataset["date"] <= split_date].copy()
    test = dataset[dataset["date"] > split_date].copy()
    if train.empty or test.empty:
        return pd.DataFrame(
            columns=["model", "test_mse", "test_directional_accuracy", "n_train", "n_test"]
        )

    y_train = train["target_next_vol_z"].to_numpy()
    y_test = test["target_next_vol_z"].to_numpy()

    x_price_train = train[["lag_vol_z", "lag_return"]].fillna(0.0).to_numpy()
    x_price_test = test[["lag_vol_z", "lag_return"]].fillna(0.0).to_numpy()

    news_cols = [
        "avg_sentiment",
        "headline_count",
        "negative_headline_count",
        "novelty",
        "shock_indicator",
    ]
    x_news_train = train[["lag_vol_z", "lag_return"] + news_cols].fillna(0.0).to_numpy()
    x_news_test = test[["lag_vol_z", "lag_return"] + news_cols].fillna(0.0).to_numpy()

    m_price = Ridge(alpha=1.0).fit(x_price_train, y_train)
    m_news = Ridge(alpha=1.0).fit(x_news_train, y_train)

    p_price = m_price.predict(x_price_test)
    p_news = m_news.predict(x_news_test)

    return pd.DataFrame(
        [
            {
                "model": "price_only",
                "test_mse": float(mean_squared_error(y_test, p_price)),
                "test_directional_accuracy": _directional_accuracy(y_test, p_price),
                "n_train": int(len(train)),
                "n_test": int(len(test)),
            },
            {
                "model": "price_plus_news",
                "test_mse": float(mean_squared_error(y_test, p_news)),
                "test_directional_accuracy": _directional_accuracy(y_test, p_news),
                "n_train": int(len(train)),
                "n_test": int(len(test)),
            },
        ]
    )


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)

    contagion_events = pd.read_csv(out / "contagion_events.csv", parse_dates=["shock_date"])
    price_features = pd.read_csv(out / "sector_price_features.csv", parse_dates=["date"])
    news_features = pd.read_csv(out / "sector_news_features.csv", parse_dates=["date"])

    dynamic_static = evaluate_dynamic_vs_static(contagion_events)
    price_news = evaluate_price_vs_price_news(price_features, news_features)

    dynamic_static.to_csv(out / "eval_dynamic_vs_static.csv", index=False)
    price_news.to_csv(out / "eval_price_vs_news.csv", index=False)

    print("Saved evaluation tables:")
    print("-", (out / "eval_dynamic_vs_static.csv").as_posix())
    print("-", (out / "eval_price_vs_news.csv").as_posix())


if __name__ == "__main__":
    main()
