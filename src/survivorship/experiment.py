"""Config-driven experiment runner.

This module ties together config loading, data ingestion, feature engineering,
walk-forward cross-validation, model training, and evaluation into a single
reproducible pipeline. It is a sanitized skeleton of the operational runner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from survivorship.config import ExperimentConfig, load_config
from survivorship.data.ingestion import DataSource
from survivorship.evaluation import evaluate_binary_predictions
from survivorship.models import LightGbmEnsemble
from survivorship.validation import walk_forward_splits


@dataclass
class FoldResult:
    """Results from a single CV fold."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    metrics: dict[str, float]
    feature_importance: dict[str, float] = field(default_factory=dict)


@dataclass
class ExperimentResult:
    """Aggregated results from a full experiment run."""

    config: ExperimentConfig
    folds: list[FoldResult]

    @property
    def mean_metrics(self) -> dict[str, float]:
        """Mean metrics across all folds."""
        if not self.folds:
            return {}
        keys = self.folds[0].metrics.keys()
        return {
            k: float(np.mean([f.metrics[k] for f in self.folds])) for k in keys
        }


class ExperimentRunner:
    """Run a config-defined experiment end to end."""

    def __init__(
        self,
        config: ExperimentConfig | str | Path,
        data_source: DataSource | None = None,
        feature_builder: Any | None = None,
    ) -> None:
        if isinstance(config, (str, Path)):
            self.config = load_config(config)
        else:
            self.config = config
        self.data_source = data_source
        self.feature_builder = feature_builder

    def prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply feature engineering and labeling to a base data frame."""
        if self.feature_builder is not None:
            return self.feature_builder(df)
        return df

    def run(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        label_col: str = "label",
        date_col: str = "date",
    ) -> ExperimentResult:
        """Run walk-forward CV on a prepared data frame.

        Folds are split by date (see ``walk_forward_splits``), so ``df`` may be
        in any row order, for example concatenated ticker by ticker. When the
        config sets no ``cv.lookahead_gap``, the label horizon
        (``label.max_hold``) is used, falling back to 5 dates.
        """
        df = df.reset_index(drop=True)
        dates = pd.to_datetime(df[date_col])
        X = df[feature_cols].values
        y = df[label_col].values

        cv_cfg = self.config.cv
        splits = walk_forward_splits(
            dates,
            n_splits=cv_cfg.get("n_splits", 5),
            embargo_pct=cv_cfg.get("embargo_pct", 0.02),
            lookahead_gap=cv_cfg.get(
                "lookahead_gap", self.config.label.get("max_hold", 5)
            ),
            expanding=cv_cfg.get("expanding", True),
        )

        folds: list[FoldResult] = []
        scaler = StandardScaler()

        for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            model = LightGbmEnsemble(
                model_params=self.config.model.copy(),
                n_seeds=self.config.n_seeds,
                random_state=self.config.random_state,
            )
            model.fit(X_train_s, y_train)
            y_prob = model.predict_proba(X_test_s)

            metrics = evaluate_binary_predictions(y_test, y_prob)

            folds.append(
                FoldResult(
                    fold=fold_idx,
                    train_start=dates.iloc[train_idx].min(),
                    train_end=dates.iloc[train_idx].max(),
                    test_start=dates.iloc[test_idx].min(),
                    test_end=dates.iloc[test_idx].max(),
                    metrics=metrics,
                    feature_importance=model.feature_importance_,
                )
            )

        return ExperimentResult(config=self.config, folds=folds)

    def print_summary(self, result: ExperimentResult) -> None:
        """Print a human-readable experiment summary."""
        print(f"Experiment: {result.config.name}")
        print(f"Folds: {len(result.folds)}")
        for fold in result.folds:
            print(
                f"  Fold {fold.fold}: AUC={fold.metrics['auc']:.3f}, "
                f"F1={fold.metrics['f1']:.3f}"
            )
        print("Mean metrics:")
        for k, v in result.mean_metrics.items():
            print(f"  {k}: {v:.4f}")
