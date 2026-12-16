"""Tests for config loading and validation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from survivorship.config import ConfigError, ExperimentConfig, load_config


def _minimal_config() -> dict:
    return {
        "experiment": {"name": "test_exp", "random_state": 42, "n_seeds": 3},
        "data": {"start_date": "2020-01-01", "end_date": "2020-12-31"},
        "features": {"lookback_windows": [5, 10]},
        "label": {"method": "triple_barrier"},
        "cv": {"n_splits": 3},
        "model": {"type": "lightgbm"},
        "output": {"destination": "stdout"},
    }


def test_load_valid_config():
    cfg = ExperimentConfig.from_dict(_minimal_config())
    assert cfg.name == "test_exp"
    assert cfg.n_seeds == 3


def test_missing_section_raises():
    raw = _minimal_config()
    del raw["model"]
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(raw)


def test_missing_name_raises():
    raw = _minimal_config()
    raw["experiment"] = {"random_state": 1}
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(raw)


def test_load_from_json_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "config.json"
        path.write_text(json.dumps(_minimal_config()))
        cfg = load_config(path)
        assert cfg.name == "test_exp"


def test_load_missing_file_raises():
    with pytest.raises(ConfigError):
        load_config("/nonexistent/path/config.json")


def test_lookahead_gap_shorter_than_label_horizon_raises():
    raw = _minimal_config()
    raw["label"]["max_hold"] = 20
    raw["cv"]["lookahead_gap"] = 5
    with pytest.raises(ConfigError):
        ExperimentConfig.from_dict(raw)
    raw["cv"]["lookahead_gap"] = 20
    ExperimentConfig.from_dict(raw)


def test_example_config_loads():
    path = Path(__file__).resolve().parents[1] / "configs" / "example.json"
    cfg = load_config(path)
    assert cfg.cv["lookahead_gap"] >= cfg.label["max_hold"]
