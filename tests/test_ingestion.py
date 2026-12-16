"""Tests for the abstract data ingestion framework."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from survivorship.data.ingestion import (
    CsvDataSource,
    SyntheticMarketDataSource,
    build_ohlcv_schema,
)


def test_build_ohlcv_schema():
    schema = build_ohlcv_schema()
    assert schema.name == "ohlcv"
    assert "close" in schema.required_columns


def test_csv_data_source(tmp_path: Path):
    schema = build_ohlcv_schema()
    path = tmp_path / "market.csv"
    path.write_text(
        "date,ticker,open,high,low,close,volume\n"
        "2020-01-02,A,100,101,99,100,1000\n"
        "2020-01-03,A,101,102,100,101,1100\n"
    )
    source = CsvDataSource(path, schema)
    df = source.load()
    assert len(df) == 2
    assert list(df.columns) == schema.required_columns


def test_csv_data_source_missing_file():
    schema = build_ohlcv_schema()
    source = CsvDataSource("/nonexistent/file.csv", schema)
    with pytest.raises(FileNotFoundError):
        source.load()


def test_csv_data_source_missing_column(tmp_path: Path):
    schema = build_ohlcv_schema()
    path = tmp_path / "bad.csv"
    path.write_text("date,ticker\n2020-01-02,A\n")
    source = CsvDataSource(path, schema)
    with pytest.raises(ValueError):
        source.load()


def test_synthetic_data_source():
    schema = build_ohlcv_schema()
    source = SyntheticMarketDataSource(schema, n_days=50, n_tickers=3)
    df = source.load()
    assert len(df) == 50 * 3
    assert set(df.columns) == set(schema.required_columns)


def test_synthetic_data_is_seeded_and_valid():
    schema = build_ohlcv_schema()
    a = SyntheticMarketDataSource(schema, n_days=30, n_tickers=2, seed=7).load()
    b = SyntheticMarketDataSource(schema, n_days=30, n_tickers=2, seed=7).load()
    c = SyntheticMarketDataSource(schema, n_days=30, n_tickers=2, seed=8).load()
    pd.testing.assert_frame_equal(a, b)
    assert not a["close"].equals(c["close"])
    assert (a[["open", "high", "low", "close", "volume"]] > 0).all().all()
    assert (a["high"] >= a[["open", "close"]].max(axis=1)).all()
    assert (a["low"] <= a[["open", "close"]].min(axis=1)).all()
    assert not a.duplicated(["date", "ticker"]).any()
