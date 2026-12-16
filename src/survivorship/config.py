"""Config loading and validation for experiment designs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a config is missing required fields or has invalid values."""


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated, immutable experiment configuration.

    This is a sanitized, framework-level version of the operational config.
    Real configs contain strategy-specific parameters and remain private.
    """

    name: str
    random_state: int
    n_seeds: int
    data: dict[str, Any]
    features: dict[str, Any]
    label: dict[str, Any]
    cv: dict[str, Any]
    model: dict[str, Any]
    hpo: dict[str, Any]
    output: dict[str, Any]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        """Build a validated config from a raw dictionary."""
        required_top = {"experiment", "data", "features", "label", "cv", "model", "output"}
        missing = required_top - set(raw.keys())
        if missing:
            raise ConfigError(f"Missing top-level sections: {sorted(missing)}")

        exp = raw["experiment"]
        if "name" not in exp:
            raise ConfigError("experiment.name is required")

        # A label that looks max_hold dates ahead must not reach into the test
        # block, so the gap before each test block has to cover the horizon.
        max_hold = raw["label"].get("max_hold")
        gap = raw["cv"].get("lookahead_gap")
        if max_hold is not None and gap is not None and gap < max_hold:
            raise ConfigError(
                f"cv.lookahead_gap ({gap}) must be at least label.max_hold "
                f"({max_hold}) or training labels overlap the test period"
            )

        return cls(
            name=exp["name"],
            random_state=exp.get("random_state", 42),
            n_seeds=exp.get("n_seeds", 1),
            data=raw["data"],
            features=raw["features"],
            label=raw["label"],
            cv=raw["cv"],
            model=raw["model"],
            hpo=raw.get("hpo", {"enabled": False}),
            output=raw["output"],
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        """Load a config from a JSON file."""
        path = Path(path)
        if not path.exists():
            raise ConfigError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        """Serialize back to a dictionary for logging or hashing."""
        return {
            "experiment": {
                "name": self.name,
                "random_state": self.random_state,
                "n_seeds": self.n_seeds,
            },
            "data": self.data,
            "features": self.features,
            "label": self.label,
            "cv": self.cv,
            "model": self.model,
            "hpo": self.hpo,
            "output": self.output,
        }


def load_config(path: str | Path) -> ExperimentConfig:
    """Convenience wrapper around ``ExperimentConfig.from_json``."""
    return ExperimentConfig.from_json(path)
