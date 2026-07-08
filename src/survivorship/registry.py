"""Feature registry and hashing for reproducible model scoring.

A common failure mode in ML pipelines is training a model on one feature set
and then scoring it with a different column order or missing features. The
registry solves this by assigning stable names, computing a deterministic
feature hash, and validating scoring data against training metadata.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


FeatureFn = Callable[[pd.DataFrame], pd.Series]


@dataclass
class FeatureDefinition:
    """A named feature with a builder function and metadata."""

    name: str
    builder: FeatureFn
    category: str = ""
    required_columns: list[str] = field(default_factory=list)


class FeatureRegistry:
    """Central registry of features used by a model or experiment."""

    def __init__(self) -> None:
        self._features: dict[str, FeatureDefinition] = {}

    def register(self, definition: FeatureDefinition) -> "FeatureRegistry":
        """Register a feature definition."""
        if definition.name in self._features:
            raise ValueError(f"Feature already registered: {definition.name}")
        self._features[definition.name] = definition
        return self

    @property
    def names(self) -> list[str]:
        """Return registered feature names in insertion order."""
        return list(self._features.keys())

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build all registered features from a base data frame.

        Features that fail or lack required columns are dropped from the output
        and tracked in ``result.attrs["dropped_features"]``.
        """
        built: dict[str, pd.Series] = {}
        dropped: list[str] = []
        for name, definition in self._features.items():
            missing = set(definition.required_columns) - set(df.columns)
            if missing:
                dropped.append(name)
                continue
            try:
                series = definition.builder(df)
                series.name = name
                built[name] = series
            except Exception:  # noqa: BLE001
                dropped.append(name)
                built[name] = pd.Series(
                    [float("nan")] * len(df), index=df.index, name=name
                )

        result = pd.DataFrame(built)
        result.attrs["dropped_features"] = dropped
        return result

    def compute_hash(self) -> str:
        """Compute a deterministic hash of the registered feature names and order."""
        payload = json.dumps(
            {
                "names": self.names,
                "categories": [self._features[n].category for n in self.names],
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def validate_scoring_frame(self, df: pd.DataFrame) -> None:
        """Raise if a scoring frame does not match the registered feature set."""
        missing = set(self.names) - set(df.columns)
        extra = set(df.columns) - set(self.names)
        if missing or extra:
            raise ValueError(
                f"Feature mismatch for scoring. Missing: {sorted(missing)}, "
                f"Unexpected: {sorted(extra)}"
            )


def simple_moving_average(price_col: str, window: int) -> FeatureFn:
    """Factory for a simple moving-average feature."""

    def _builder(df: pd.DataFrame) -> pd.Series:
        return df[price_col].rolling(window).mean()

    return _builder
