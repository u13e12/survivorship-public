"""Tests for data-quality doctor checks."""

from __future__ import annotations

import pandas as pd

from survivorship.data.quality import (
    DataDoctor,
    missingness_check,
    no_duplicate_keys,
    require_columns,
    staleness_check,
)


def test_required_columns_pass():
    df = pd.DataFrame({"date": ["2020-01-01"], "ticker": ["A"], "close": [100.0]})
    doctor = DataDoctor().add_check(require_columns(["date", "ticker"]))
    report = doctor.run(df)
    assert report.passed


def test_required_columns_fail():
    df = pd.DataFrame({"date": ["2020-01-01"]})
    doctor = DataDoctor().add_check(require_columns(["date", "ticker"]))
    report = doctor.run(df)
    assert not report.passed
    assert report.errors[0].name == "required_columns"


def test_no_duplicates():
    df = pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-01"],
            "ticker": ["A", "A"],
            "close": [100.0, 101.0],
        }
    )
    doctor = DataDoctor().add_check(no_duplicate_keys(["date", "ticker"]))
    report = doctor.run(df)
    assert not report.passed


def test_staleness_check():
    df = pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-02"],
            "ticker": ["A", "A"],
            "close": [100.0, 101.0],
        }
    )
    doctor = DataDoctor().add_check(
        staleness_check("date", max_age_days=10, reference_date=pd.Timestamp("2020-01-05"))
    )
    report = doctor.run(df)
    assert report.passed


def test_missingness_check():
    df = pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-02"],
            "close": [100.0, None],
        }
    )
    doctor = DataDoctor().add_check(missingness_check(["close"], max_missing=0.6))
    report = doctor.run(df)
    assert report.passed

    doctor2 = DataDoctor().add_check(missingness_check(["close"], max_missing=0.3))
    report2 = doctor2.run(df)
    assert not report2.passed


from survivorship.data.quality import (  # noqa: E402
    date_gap_check,
    positive_prices_check,
    price_jump_check,
)


def _bars(closes, dates=None):
    dates = dates or pd.bdate_range("2021-01-04", periods=len(closes))
    return pd.DataFrame({"date": dates, "ticker": "A", "close": closes})


def test_positive_prices_check():
    assert DataDoctor().add_check(positive_prices_check(["close"])).run(_bars([1.0, 2.0])).passed
    report = DataDoctor().add_check(positive_prices_check(["close"])).run(_bars([1.0, 0.0]))
    assert not report.passed
    assert report.errors[0].name == "positive_prices"


def test_date_gap_check():
    assert DataDoctor().add_check(date_gap_check()).run(_bars([1.0, 1.0, 1.0])).passed
    gappy = _bars(
        [1.0, 1.0, 1.0],
        dates=list(pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-20"])),
    )
    assert not DataDoctor().add_check(date_gap_check(max_gap_days=5)).run(gappy).passed


def test_price_jump_check_is_a_warning_by_default():
    report = DataDoctor().add_check(price_jump_check()).run(_bars([10.0, 10.5, 30.0]))
    assert report.passed
    assert report.warnings[0].name == "price_jumps"
    strict = DataDoctor().add_check(price_jump_check(severity="error"))
    assert not strict.run(_bars([10.0, 10.5, 30.0])).passed


def test_raise_on_errors():
    import pytest

    report = DataDoctor().add_check(require_columns(["missing"])).run(_bars([1.0]))
    with pytest.raises(ValueError):
        report.raise_on_errors()
