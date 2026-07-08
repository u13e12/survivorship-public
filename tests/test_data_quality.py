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
