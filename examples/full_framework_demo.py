"""Full-framework demo using config, ingestion, quality checks, and CV.

This example wires together the public modules into a coherent pipeline. It uses
synthetic data so it can run without external data sources or credentials.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from survivorship.config import ExperimentConfig
from survivorship.data.ingestion import SyntheticMarketDataSource, build_ohlcv_schema
from survivorship.data.quality import (
    DataDoctor,
    date_gap_check,
    missingness_check,
    no_duplicate_keys,
    positive_prices_check,
    price_jump_check,
    require_columns,
)
from survivorship.experiment import ExperimentRunner
from survivorship.features import point_in_time_feature_frame
from survivorship.labels import compute_triple_barrier_labels
from survivorship.registry import FeatureDefinition, FeatureRegistry, simple_moving_average


def build_config() -> ExperimentConfig:
    """Return a sanitized experiment config for the demo."""
    return ExperimentConfig.from_dict(
        {
            "experiment": {
                "name": "demo_full_framework",
                "random_state": 42,
                "n_seeds": 3,
            },
            "data": {"start_date": "2020-01-01", "end_date": "2021-12-31"},
            "features": {"lookback_windows": [5, 10, 20]},
            "label": {
                "method": "triple_barrier",
                "take_profit": 0.05,
                "stop_loss": 0.03,
                "max_hold": 20,
            },
            "cv": {
                "method": "walk_forward",
                "n_splits": 4,
                "embargo_pct": 0.01,
                "lookahead_gap": 20,  # at least the label horizon (max_hold)
                "expanding": True,
            },
            "model": {
                "type": "lightgbm",
                "objective": "binary",
                "n_estimators": 100,
                "learning_rate": 0.05,
                "max_depth": 4,
                "verbose": -1,
            },
            "hpo": {"enabled": False},
            "output": {"publish_top_n": 10, "destination": "stdout"},
        }
    )


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build point-in-time features and labels for each ticker."""
    frames = []
    for ticker, g in df.groupby("ticker"):
        g = g.sort_values("date")
        with np.errstate(invalid="ignore"):
            base = point_in_time_feature_frame(g["close"], g["volume"])
        labels = compute_triple_barrier_labels(
            g["close"], take_profit=0.05, stop_loss=0.03, max_hold=20
        )
        base["ticker"] = ticker
        base["date"] = g["date"].values
        base["label"] = labels.values
        frames.append(base)

    return pd.concat(frames, ignore_index=True).dropna()


def main() -> None:
    config = build_config()
    print(f"Running experiment: {config.name}\n")

    # 1. Ingest synthetic market data.
    print("1. Ingesting synthetic OHLCV data...")
    schema = build_ohlcv_schema()
    source = SyntheticMarketDataSource(schema, n_days=500, n_tickers=20)
    raw_df = source.load()
    print(f"   Loaded {len(raw_df):,} rows across {raw_df['ticker'].nunique()} tickers")

    # 2. Run data-quality checks.
    print("2. Running data-quality doctor checks...")
    doctor = (
        DataDoctor()
        .add_check(require_columns(schema.required_columns))
        .add_check(no_duplicate_keys(["date", "ticker"]))
        .add_check(missingness_check(schema.required_columns, max_missing=0.05))
        .add_check(positive_prices_check(schema.price_columns))
        .add_check(date_gap_check("date", group_col="ticker", max_gap_days=5))
        .add_check(price_jump_check("close", max_abs_return=0.5))
    )
    report = doctor.run(raw_df)
    print(f"   Passed: {report.passed} ({len(report.results)} checks, "
          f"{len(report.warnings)} warnings)")
    if not report.passed:
        report.raise_on_errors()

    # 3. Engineer features and labels.
    print("3. Engineering point-in-time features and labels...")
    prepared = engineer_features(raw_df)

    # 4. Register features for reproducible scoring.
    print("4. Registering features...")
    registry = FeatureRegistry()
    registry.register(
        FeatureDefinition(
            name="sma_20",
            builder=simple_moving_average("close", 20),
            category="price",
            required_columns=["close"],
        )
    )
    print(f"   Feature hash: {registry.compute_hash()}")

    # 5. Run walk-forward CV experiment. The frame is grouped by ticker, not
    #    sorted by date; the splitter works on dates, so that is safe.
    print("5. Running date-based walk-forward cross-validation...")
    feature_cols = [c for c in prepared.columns if c not in {"date", "ticker", "label"}]
    runner = ExperimentRunner(config)
    result = runner.run(prepared, feature_cols=feature_cols)
    runner.print_summary(result)


if __name__ == "__main__":
    main()
