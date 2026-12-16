"""Data ingestion and data-quality checks.

``ingestion`` defines a small data-source interface with CSV and seeded
synthetic loaders. ``quality`` defines preflight checks that run before
training or scoring.
"""

from survivorship.data.ingestion import (
    CsvDataSource,
    DataSchema,
    DataSource,
    SyntheticMarketDataSource,
    build_ohlcv_schema,
)
from survivorship.data.quality import (
    CheckResult,
    DataDoctor,
    DoctorReport,
    date_gap_check,
    missingness_check,
    no_duplicate_keys,
    positive_prices_check,
    price_jump_check,
    require_columns,
    staleness_check,
)

__all__ = [
    "CheckResult",
    "CsvDataSource",
    "DataDoctor",
    "DataSchema",
    "DataSource",
    "DoctorReport",
    "SyntheticMarketDataSource",
    "build_ohlcv_schema",
    "date_gap_check",
    "missingness_check",
    "no_duplicate_keys",
    "positive_prices_check",
    "price_jump_check",
    "require_columns",
    "staleness_check",
]
