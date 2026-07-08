"""Tests for the feature registry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from survivorship.registry import FeatureDefinition, FeatureRegistry, simple_moving_average


def test_register_and_build_features():
    registry = FeatureRegistry()
    registry.register(
        FeatureDefinition(
            name="sma_5",
            builder=simple_moving_average("close", 5),
            category="price",
            required_columns=["close"],
        )
    )

    df = pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    features = registry.build_features(df)
    assert "sma_5" in features.columns
    assert features["sma_5"].iloc[-1] == pytest.approx(4.0)


def test_feature_hash_stable():
    registry = FeatureRegistry()
    registry.register(
        FeatureDefinition(
            name="sma_5",
            builder=simple_moving_average("close", 5),
            category="price",
            required_columns=["close"],
        )
    )
    h1 = registry.compute_hash()
    h2 = registry.compute_hash()
    assert h1 == h2


def test_validate_scoring_frame():
    registry = FeatureRegistry()
    registry.register(
        FeatureDefinition(
            name="sma_5",
            builder=simple_moving_average("close", 5),
            category="price",
            required_columns=["close"],
        )
    )
    df = pd.DataFrame({"sma_5": [1.0, 2.0]})
    registry.validate_scoring_frame(df)  # should not raise

    df_missing = pd.DataFrame({"other": [1.0]})
    with pytest.raises(ValueError):
        registry.validate_scoring_frame(df_missing)


def test_dropped_features_tracked():
    registry = FeatureRegistry()
    registry.register(
        FeatureDefinition(
            name="needs_volume",
            builder=lambda df: df["volume"],
            category="volume",
            required_columns=["volume"],
        )
    )
    df = pd.DataFrame({"close": [1.0, 2.0]})
    features = registry.build_features(df)
    assert features.attrs["dropped_features"] == ["needs_volume"]
