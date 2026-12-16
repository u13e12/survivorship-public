"""Tests for walk-forward cross-validation guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from survivorship.validation import walk_forward_splits


def test_walk_forward_train_before_test():
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    for train_idx, test_idx in walk_forward_splits(dates, n_splits=5):
        assert train_idx.max() < test_idx.min()


def test_walk_forward_no_overlap():
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    for train_idx, test_idx in walk_forward_splits(dates, n_splits=5):
        assert len(np.intersect1d(train_idx, test_idx)) == 0


def test_walk_forward_lookahead_gap_respected():
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    gap = 5
    for train_idx, test_idx in walk_forward_splits(
        dates, n_splits=5, lookahead_gap=gap
    ):
        # With embargo also applied, the gap between train end and test start
        # should be at least the requested lookahead gap.
        assert test_idx.min() - train_idx.max() - 1 >= gap


def test_walk_forward_insufficient_observations_raises():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    with pytest.raises(ValueError):
        list(walk_forward_splits(dates, n_splits=5))


def _panel_concatenated_by_ticker(n_days: int = 120, n_tickers: int = 4) -> pd.DataFrame:
    """Rows grouped by ticker (all of A, then all of B, ...), like a per-ticker download."""
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    return pd.concat(
        [pd.DataFrame({"date": dates, "ticker": f"T{i}"}) for i in range(n_tickers)],
        ignore_index=True,
    )


def _check_folds_are_date_separated(df: pd.DataFrame, gap: int, n_splits: int) -> int:
    unique_dates = np.sort(df["date"].unique())
    n_folds = 0
    for train_idx, test_idx in walk_forward_splits(
        df["date"], n_splits=n_splits, lookahead_gap=gap, embargo_pct=0.0
    ):
        train_dates = df["date"].iloc[train_idx]
        test_dates = df["date"].iloc[test_idx]
        # No date may appear on both sides of a fold.
        assert not set(train_dates) & set(test_dates)
        # Every training date is before every test date, with at least `gap`
        # whole trading dates in between: max(train) + gap < min(test).
        last_train = np.searchsorted(unique_dates, train_dates.max())
        first_test = np.searchsorted(unique_dates, test_dates.min())
        assert last_train + gap < first_test
        # Every row of a used date is assigned, not just some tickers' rows.
        for idx, dates in ((train_idx, train_dates), (test_idx, test_dates)):
            assert len(idx) == df["date"].isin(dates.unique()).sum()
        n_folds += 1
    return n_folds


def test_walk_forward_splits_by_date_on_ticker_concatenated_panel():
    """Regression: row-position splits leaked future dates into training."""
    df = _panel_concatenated_by_ticker()
    assert _check_folds_are_date_separated(df, gap=5, n_splits=4) == 4


def test_walk_forward_splits_independent_of_row_order():
    df = _panel_concatenated_by_ticker()
    shuffled = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    assert _check_folds_are_date_separated(shuffled, gap=3, n_splits=4) == 4

    # Same dates per fold whatever order the rows arrive in.
    def fold_dates(frame):
        return [
            (set(frame["date"].iloc[tr]), set(frame["date"].iloc[te]))
            for tr, te in walk_forward_splits(frame["date"], n_splits=4)
        ]

    assert fold_dates(df) == fold_dates(shuffled)


def test_walk_forward_test_folds_cover_tail_of_history():
    dates = pd.date_range("2020-01-01", periods=103, freq="D")
    folds = list(walk_forward_splits(dates, n_splits=5, embargo_pct=0.0, lookahead_gap=2))
    assert len(folds) == 5
    # The last test fold reaches the final date; no dates are silently dropped.
    assert folds[-1][1].max() == len(dates) - 1
