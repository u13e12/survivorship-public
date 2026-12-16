"""Walk-forward cross-validation with embargo and lookahead-gap guards.

Splits are made on dates, not on row positions. In a panel with many tickers
per date, every row of a given date goes to the same side of a fold, so a date
can never be both trained on and tested on. Rows may arrive in any order: the
returned indices are row positions into the input as given.
"""

from __future__ import annotations

from typing import Iterator, Tuple

import numpy as np
import pandas as pd


def walk_forward_splits(
    dates: pd.DatetimeIndex | pd.Series | np.ndarray,
    n_splits: int = 10,
    embargo_pct: float = 0.02,
    lookahead_gap: int = 5,
    expanding: bool = True,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Generate train/test row indices for date-based walk-forward CV.

    The unique dates are sorted and cut into ``n_splits + 1`` consecutive
    blocks. The first block is only ever used for training; each later block
    is the test set of one fold. For every fold, every training date is
    strictly earlier than every test date, and at least
    ``lookahead_gap + embargo`` whole dates are left out between them.

    Parameters
    ----------
    dates : pd.DatetimeIndex, pd.Series or np.ndarray
        The date of each row. Rows need not be sorted and may repeat dates
        (one row per ticker per date, for example).
    n_splits : int, default 10
        Number of walk-forward folds (test blocks).
    embargo_pct : float, default 0.02
        Extra dates to leave out between train and test, as a fraction of the
        number of unique dates (at least one date when positive).
    lookahead_gap : int, default 5
        Number of unique dates to leave out immediately before each test
        block, so labels that look forward from the last training date cannot
        overlap the test period. Set it to at least the label horizon.
    expanding : bool, default True
        If True, each fold trains on all eligible dates from the start. If
        False, it trains on a rolling window of one block's worth of dates.

    Yields
    ------
    Tuple[np.ndarray, np.ndarray]
        Train row indices and test row indices for each fold, as positions
        into ``dates``.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if lookahead_gap < 0 or embargo_pct < 0:
        raise ValueError("lookahead_gap and embargo_pct must be non-negative")

    row_dates = pd.to_datetime(pd.Series(np.asarray(dates)))
    if row_dates.isna().any():
        raise ValueError("dates must not contain missing values")

    values = row_dates.to_numpy(dtype="datetime64[ns]")
    # np.unique sorts; date_pos is each row's position in the sorted dates.
    unique_dates, date_pos = np.unique(values, return_inverse=True)
    date_pos = date_pos.ravel()

    m = len(unique_dates)
    if m < (n_splits + 1) * 2:
        raise ValueError(
            f"Not enough unique dates ({m}) for n_splits={n_splits}; "
            f"need at least {(n_splits + 1) * 2}"
        )

    embargo_n = int(np.ceil(m * embargo_pct)) if embargo_pct > 0 else 0
    block = m // (n_splits + 1)

    for i in range(1, n_splits + 1):
        test_start = i * block
        # The last fold also takes any remainder, so no dates are dropped.
        test_end = m if i == n_splits else (i + 1) * block

        train_end = test_start - lookahead_gap - embargo_n
        train_start = 0 if expanding else max(0, train_end - block)
        if train_end <= train_start:
            continue

        train_idx = np.flatnonzero((date_pos >= train_start) & (date_pos < train_end))
        test_idx = np.flatnonzero((date_pos >= test_start) & (date_pos < test_end))
        yield train_idx, test_idx
