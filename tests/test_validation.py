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
