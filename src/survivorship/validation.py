"""Walk-forward cross-validation with embargo and lookahead-gap guards."""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np
import pandas as pd


def walk_forward_splits(
    dates: pd.DatetimeIndex | pd.Series,
    n_splits: int = 10,
    embargo_pct: float = 0.02,
    lookahead_gap: int = 5,
    expanding: bool = True,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Generate train/test indices for walk-forward cross-validation.

    The test set of each fold is strictly after the training set. An embargo
    period removes observations immediately after the train end, and a lookahead
    gap removes observations immediately before the test start to prevent
    leakage from future information.

    Parameters
    ----------
    dates : pd.DatetimeIndex or pd.Series
        Sorted observation dates.
    n_splits : int, default 10
        Number of walk-forward folds.
    embargo_pct : float, default 0.02
        Fraction of the total date range to drop after each train end.
    lookahead_gap : int, default 5
        Number of observations to drop before each test start.
    expanding : bool, default True
        If True, training sets grow with each fold. If False, rolling windows
        of roughly equal size are used.

    Yields
    ------
    Tuple[np.ndarray, np.ndarray]
        Train indices and test indices for each fold.
    """
    if isinstance(dates, pd.DatetimeIndex):
        dates = pd.Series(dates)

    n = len(dates)
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if n < n_splits * 2:
        raise ValueError("Not enough observations for the requested n_splits")

    embargo_n = max(1, int(n * embargo_pct))
    test_size = n // n_splits

    for i in range(1, n_splits + 1):
        test_end = min(n, i * test_size)
        test_start = max(0, test_end - test_size)

        if expanding:
            train_start = 0
        else:
            # Rolling window: keep training set size roughly equal to test_size.
            train_start = max(0, test_start - test_size)

        train_end = max(0, test_start - lookahead_gap)
        # Apply embargo after train_end: drop observations close to test start.
        train_end = max(train_start, train_end - embargo_n)

        train_idx = np.arange(train_start, train_end)
        test_idx = np.arange(test_start, test_end)

        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        yield train_idx, test_idx
