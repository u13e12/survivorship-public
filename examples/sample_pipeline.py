"""Minimal end-to-end example of the Survivorship pipeline on synthetic data.

This is for demonstration only. The operational system uses real market data,
survivorship-bias-aware joins, and a much larger feature catalog.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from survivorship.features import point_in_time_feature_frame
from survivorship.labels import compute_triple_barrier_labels
from survivorship.validation import walk_forward_splits
from survivorship.evaluation import evaluate_binary_predictions


def make_synthetic_data(n_days: int = 2000, n_tickers: int = 50, seed: int = 42) -> pd.DataFrame:
    """Generate a simple survivorship-free synthetic panel."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n_days, freq="B")

    rows = []
    for ticker in [f"TICK{i:03d}" for i in range(n_tickers)]:
        returns = rng.normal(0.0005, 0.016, size=n_days)
        prices = 100 * np.exp(np.cumsum(returns))
        volume = rng.integers(1_000_000, 10_000_000, size=n_days)
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "close": prices,
                    "volume": volume,
                }
            )
        )

    return pd.concat(rows, ignore_index=True)


def main() -> None:
    print("Generating synthetic data...")
    df = make_synthetic_data()

    print("Engineering point-in-time features...")
    features_list = []
    labels_list = []
    for ticker, g in df.groupby("ticker"):
        g = g.sort_values("date")
        with np.errstate(invalid="ignore"):
            features = point_in_time_feature_frame(g["close"], g["volume"])
        labels = compute_triple_barrier_labels(
            g["close"], take_profit=0.05, stop_loss=0.03, max_hold=20
        )
        features["ticker"] = ticker
        features["date"] = g["date"].values
        features["label"] = labels.values
        features_list.append(features)

    full = pd.concat(features_list, ignore_index=True)
    full = full.dropna()

    feature_cols = [c for c in full.columns if c not in {"date", "ticker", "label"}]
    X = full[feature_cols].values
    y = full["label"].values
    dates = pd.to_datetime(full["date"])

    print("Running walk-forward cross-validation...")
    fold_metrics = []
    scaler = StandardScaler()

    for fold, (train_idx, test_idx) in enumerate(
        walk_forward_splits(dates, n_splits=5, embargo_pct=0.01, lookahead_gap=20)
    ):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model = LGBMClassifier(
            objective="binary",
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            verbose=-1,
        )
        model.fit(X_train_s, y_train)
        y_prob = model.predict_proba(X_test_s)[:, 1]

        metrics = evaluate_binary_predictions(y_test, y_prob)
        print(f"  Fold {fold + 1}: AUC={metrics['auc']:.3f}, F1={metrics['f1']:.3f}")
        fold_metrics.append(metrics)

    mean_auc = np.mean([m["auc"] for m in fold_metrics])
    print(f"\nMean AUC across folds: {mean_auc:.3f}")
    print("(AUC near 0.5 is expected on random synthetic data.)")


if __name__ == "__main__":
    main()
