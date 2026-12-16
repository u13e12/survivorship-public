"""End-to-end test of the experiment runner on a ticker-concatenated panel."""

from __future__ import annotations

import numpy as np
import pandas as pd

from survivorship.config import ExperimentConfig
from survivorship.experiment import ExperimentRunner


def test_runner_folds_are_strictly_time_ordered():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2021-01-04", periods=150)
    # Concatenated ticker by ticker, not sorted by date.
    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": t,
                    "f1": rng.normal(size=len(dates)),
                    "label": rng.integers(0, 2, size=len(dates)),
                }
            )
            for t in ["A", "B", "C"]
        ],
        ignore_index=True,
    )
    config = ExperimentConfig.from_dict(
        {
            "experiment": {"name": "t", "n_seeds": 1},
            "data": {},
            "features": {},
            "label": {"max_hold": 10},
            "cv": {"n_splits": 3, "embargo_pct": 0.0},
            "model": {"n_estimators": 10, "verbose": -1},
            "output": {},
        }
    )
    result = ExperimentRunner(config).run(df, feature_cols=["f1"])
    assert len(result.folds) == 3
    unique = list(dates)
    for fold in result.folds:
        # Gap defaults to label.max_hold (10 dates).
        assert unique.index(fold.train_end) + 10 < unique.index(fold.test_start)
