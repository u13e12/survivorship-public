"""Tests for the model training harness."""

from __future__ import annotations

import numpy as np

from survivorship.models import LightGbmEnsemble


def test_ensemble_fits_and_predicts():
    np.random.seed(42)
    X = np.random.randn(200, 5)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    model = LightGbmEnsemble(
        model_params={"n_estimators": 50, "verbose": -1},
        n_seeds=2,
        random_state=42,
    )
    model.fit(X, y)

    probas = model.predict_proba(X)
    assert len(probas) == len(y)
    assert 0.0 <= probas.min() <= probas.max() <= 1.0

    preds = model.predict(X)
    assert set(preds).issubset({0, 1})
