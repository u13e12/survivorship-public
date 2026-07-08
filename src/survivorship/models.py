"""Model training harness with multi-seed ensemble support.

This module wraps LightGBM training, early stopping, and seed averaging in a
single interface. It is a sanitized version of the operational training harness;
real configs, feature sets, and hyperparameters remain private.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin


class LightGbmEnsemble(BaseEstimator, ClassifierMixin):
    """Multi-seed LightGBM ensemble classifier.

    Parameters
    ----------
    model_params : dict[str, Any]
        Base parameters passed to ``LGBMClassifier``.
    n_seeds : int, default 3
        Number of seeds to train and average.
    random_state : int, default 42
        Base random seed. Each ensemble member uses ``random_state + i``.
    """

    def __init__(
        self,
        model_params: dict[str, Any] | None = None,
        n_seeds: int = 3,
        random_state: int = 42,
    ) -> None:
        self.model_params = model_params or {}
        self.n_seeds = n_seeds
        self.random_state = random_state

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> "LightGbmEnsemble":
        """Fit the ensemble and store out-of-fold probabilities if applicable."""
        self.models_: list[LGBMClassifier] = []
        self.classes_ = np.unique(y)

        # Copy parameters so we do not mutate the caller's dict.
        base_params = dict(self.model_params)
        early_stopping_rounds = base_params.pop("early_stopping_rounds", None)

        for i in range(self.n_seeds):
            params = {
                **base_params,
                "random_state": self.random_state + i,
                "n_estimators": base_params.get("n_estimators", 500),
            }
            model = LGBMClassifier(**params)

            fit_kwargs: dict[str, Any] = {}
            if eval_set is not None:
                fit_kwargs["eval_set"] = [eval_set]
                if early_stopping_rounds is not None:
                    fit_kwargs["callbacks"] = [
                        lgb.early_stopping(early_stopping_rounds, verbose=False)
                    ]

            model.fit(X, y, **fit_kwargs)
            self.models_.append(model)

        self.feature_importance_ = self._aggregate_feature_importance()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary labels using a 0.5 threshold."""
        return (self.predict_proba(X) >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return averaged positive-class probabilities."""
        if not hasattr(self, "models_"):
            raise ValueError("Model has not been fitted.")
        probs = np.stack([m.predict_proba(X)[:, 1] for m in self.models_], axis=0)
        return probs.mean(axis=0)

    def _aggregate_feature_importance(self) -> dict[str, float]:
        """Average feature importance across seeds."""
        if not self.models_:
            return {}

        importances: dict[str, list[float]] = {}
        for model in self.models_:
            values = getattr(model, "feature_importances_", None)
            if values is None:
                continue

            names = getattr(
                model, "feature_name_", [f"f{i}" for i in range(len(values))]
            )
            for name, value in zip(names, values):
                importances.setdefault(name, []).append(float(value))

        return {name: float(np.mean(vals)) for name, vals in importances.items()}
