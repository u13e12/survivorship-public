"""Model evaluation helpers."""

from __future__ import annotations

import numpy as np
from sklearn import metrics


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute standard binary classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auc": metrics.roc_auc_score(y_true, y_prob),
        "log_loss": metrics.log_loss(y_true, np.clip(y_prob, 1e-15, 1 - 1e-15)),
        "precision": metrics.precision_score(y_true, y_pred, zero_division=0),
        "recall": metrics.recall_score(y_true, y_pred, zero_division=0),
        "f1": metrics.f1_score(y_true, y_pred, zero_division=0),
        "accuracy": metrics.accuracy_score(y_true, y_pred),
    }


def deflated_sharpe(
    sharpe: float,
    n_trials: int,
    skewness: float,
    kurtosis: float,
    target_sr: float = 0.0,
) -> float:
    """Approximate deflated Sharpe ratio correction for multiple trials.

    This is a simplified implementation for illustration. Production systems use
    more precise estimators and account for cross-correlation of trials.
    """
    if n_trials <= 1:
        return sharpe

    # Approximate variance of the max Sharpe under the null.
    variance = (
        1
        + sharpe * skewness
        + (sharpe ** 2) * (kurtosis - 1) / 4
    ) / (n_trials - 1)

    if variance <= 0:
        return sharpe

    ds = (sharpe - target_sr) / np.sqrt(variance)
    return float(ds)
