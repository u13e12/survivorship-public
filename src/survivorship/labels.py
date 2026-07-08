"""Triple-barrier labeling for event-based equity outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_triple_barrier_labels(
    prices: pd.Series,
    take_profit: float,
    stop_loss: float,
    max_hold: int,
    direction: str = "long",
) -> pd.Series:
    """Label each bar with the first barrier hit: profit, loss, or time.

    Parameters
    ----------
    prices : pd.Series
        Price series indexed by bar number or timestamp. Must be point-in-time
        at the bar the prediction is made.
    take_profit : float
        Relative return that triggers the profit barrier (e.g., 0.10 for 10%).
    stop_loss : float
        Relative return that triggers the loss barrier (e.g., 0.05 for 5%).
    max_hold : int
        Maximum number of bars to hold before the time barrier triggers.
    direction : {"long", "short"}, default "long"
        Direction of the trade. Short flips the sign of returns.

    Returns
    -------
    pd.Series
        1 if take-profit is hit first, 0 otherwise (stop-loss or time limit).
    """
    if prices.empty:
        return pd.Series(dtype=float)

    if direction not in {"long", "short"}:
        raise ValueError("direction must be 'long' or 'short'")

    multiplier = -1.0 if direction == "short" else 1.0
    labels: list[float] = []

    for i in range(len(prices)):
        entry = prices.iloc[i]
        horizon = prices.iloc[i + 1 : i + 1 + max_hold]

        if horizon.empty:
            labels.append(0.0)
            continue

        returns = multiplier * (horizon / entry - 1.0)

        # Find the first bar where any barrier is touched.
        profit_mask = returns >= take_profit
        loss_mask = returns <= -stop_loss

        first_profit = profit_mask.idxmax() if profit_mask.any() else None
        first_loss = loss_mask.idxmax() if loss_mask.any() else None

        label = 0.0
        if first_profit is not None and first_loss is not None:
            label = 1.0 if first_profit <= first_loss else 0.0
        elif first_profit is not None:
            label = 1.0
        elif first_loss is not None:
            label = 0.0

        labels.append(label)

    return pd.Series(labels, index=prices.index, dtype=float)
