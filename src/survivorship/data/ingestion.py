"""Data-source interface with CSV and synthetic reference loaders.

Every source returns a pandas frame with the columns named by its
``DataSchema``, in that order. Real vendor loaders are not part of this
public sample; the synthetic source lets the examples and tests run
without any external data or credentials.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DataSchema:
    """Column contract for a data source."""

    name: str
    required_columns: list[str]
    key_columns: list[str] = field(default_factory=list)
    date_column: str = "date"
    price_columns: list[str] = field(default_factory=list)

    def validate(self, df: pd.DataFrame) -> None:
        """Raise ``ValueError`` if any required column is missing."""
        missing = [c for c in self.required_columns if c not in df.columns]
        if missing:
            raise ValueError(f"{self.name}: missing required columns {missing}")


def build_ohlcv_schema() -> DataSchema:
    """Return the schema for daily open/high/low/close/volume bars."""
    return DataSchema(
        name="ohlcv",
        required_columns=["date", "ticker", "open", "high", "low", "close", "volume"],
        key_columns=["date", "ticker"],
        date_column="date",
        price_columns=["open", "high", "low", "close"],
    )


class DataSource(ABC):
    """Anything that can load a frame matching a ``DataSchema``."""

    def __init__(self, schema: DataSchema) -> None:
        self.schema = schema

    @abstractmethod
    def _load_raw(self) -> pd.DataFrame:
        """Return the raw frame. Subclasses implement this."""

    def load(self) -> pd.DataFrame:
        """Load, validate against the schema, and return schema columns in order."""
        df = self._load_raw()
        self.schema.validate(df)
        df = df[self.schema.required_columns].copy()
        date_col = self.schema.date_column
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])
        return df


class CsvDataSource(DataSource):
    """Load a frame from a CSV file."""

    def __init__(self, path: str | Path, schema: DataSchema) -> None:
        super().__init__(schema)
        self.path = Path(path)

    def _load_raw(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"CSV not found: {self.path}")
        return pd.read_csv(self.path)


class SyntheticMarketDataSource(DataSource):
    """Seeded random-walk OHLCV bars for demos and tests.

    Prices follow a geometric random walk per ticker on business days. The
    output has one row per (date, ticker), grouped by ticker: all of the first
    ticker's history, then the next ticker's, and so on. That is the shape a
    per-ticker download produces, and it is deliberately not sorted by date.
    """

    def __init__(
        self,
        schema: DataSchema,
        n_days: int = 252,
        n_tickers: int = 10,
        start_date: str = "2020-01-01",
        seed: int = 42,
        annual_drift: float = 0.05,
        annual_vol: float = 0.30,
    ) -> None:
        super().__init__(schema)
        if n_days < 1 or n_tickers < 1:
            raise ValueError("n_days and n_tickers must be positive")
        self.n_days = n_days
        self.n_tickers = n_tickers
        self.start_date = start_date
        self.seed = seed
        self.annual_drift = annual_drift
        self.annual_vol = annual_vol

    def _load_raw(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        dates = pd.bdate_range(self.start_date, periods=self.n_days)
        mu = self.annual_drift / 252
        sigma = self.annual_vol / np.sqrt(252)

        frames = []
        for i in range(self.n_tickers):
            start_price = rng.uniform(10, 200)
            log_ret = rng.normal(mu - 0.5 * sigma**2, sigma, self.n_days)
            close = start_price * np.exp(np.cumsum(log_ret))
            open_ = np.concatenate([[start_price], close[:-1]]) * np.exp(
                rng.normal(0, sigma / 4, self.n_days)
            )
            wick = np.abs(rng.normal(0, sigma / 2, (2, self.n_days)))
            high = np.maximum(open_, close) * (1 + wick[0])
            low = np.minimum(open_, close) * (1 - np.minimum(wick[1], 0.5))
            volume = rng.lognormal(mean=13, sigma=0.5, size=self.n_days).round()
            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "ticker": f"SYN{i:03d}",
                        "open": open_,
                        "high": high,
                        "low": low,
                        "close": close,
                        "volume": volume,
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)
