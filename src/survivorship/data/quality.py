"""Preflight data-quality ("doctor") checks.

A ``DataDoctor`` holds a list of checks. Each check is a function that takes a
frame and returns a ``CheckResult``. Running the doctor returns a
``DoctorReport``; a failed check with severity ``"error"`` fails the report,
while a failed ``"warning"`` check is reported but does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

Check = Callable[[pd.DataFrame], "CheckResult"]


@dataclass
class CheckResult:
    """Outcome of a single check."""

    name: str
    passed: bool
    message: str = ""
    severity: str = "error"


@dataclass
class DoctorReport:
    """All check outcomes from one doctor run."""

    results: list[CheckResult] = field(default_factory=list)

    @property
    def errors(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed and r.severity == "error"]

    @property
    def warnings(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed and r.severity != "error"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def raise_on_errors(self) -> None:
        """Raise ``ValueError`` listing every failed error-level check."""
        if self.errors:
            details = "; ".join(f"{r.name}: {r.message}" for r in self.errors)
            raise ValueError(f"Data-quality checks failed: {details}")


class DataDoctor:
    """Run a configurable list of checks against a frame."""

    def __init__(self) -> None:
        self.checks: list[Check] = []

    def add_check(self, check: Check) -> "DataDoctor":
        self.checks.append(check)
        return self

    def run(self, df: pd.DataFrame) -> DoctorReport:
        return DoctorReport(results=[check(df) for check in self.checks])


def require_columns(columns: list[str]) -> Check:
    """Fail if any of ``columns`` is missing."""

    def check(df: pd.DataFrame) -> CheckResult:
        missing = [c for c in columns if c not in df.columns]
        return CheckResult(
            "required_columns",
            not missing,
            f"missing columns {missing}" if missing else "all present",
        )

    return check


def no_duplicate_keys(keys: list[str]) -> Check:
    """Fail if any row repeats the same key (for example date and ticker)."""

    def check(df: pd.DataFrame) -> CheckResult:
        n_dup = int(df.duplicated(subset=keys).sum())
        return CheckResult(
            "no_duplicate_keys",
            n_dup == 0,
            f"{n_dup} duplicate rows on {keys}" if n_dup else "no duplicates",
        )

    return check


def missingness_check(columns: list[str], max_missing: float = 0.05) -> Check:
    """Fail if any column's share of missing values exceeds ``max_missing``."""

    def check(df: pd.DataFrame) -> CheckResult:
        present = [c for c in columns if c in df.columns]
        if df.empty or not present:
            return CheckResult("missingness", True, "nothing to check")
        rates = df[present].isna().mean()
        bad = rates[rates > max_missing]
        return CheckResult(
            "missingness",
            bad.empty,
            f"too many missing values: {bad.round(3).to_dict()}"
            if not bad.empty
            else f"all columns at or below {max_missing:.0%} missing",
        )

    return check


def staleness_check(
    date_col: str,
    max_age_days: int,
    reference_date: pd.Timestamp | None = None,
) -> Check:
    """Fail if the newest date is more than ``max_age_days`` before the reference."""

    def check(df: pd.DataFrame) -> CheckResult:
        if df.empty:
            return CheckResult("staleness", False, "no rows")
        ref = pd.Timestamp(reference_date) if reference_date is not None else pd.Timestamp.today()
        latest = pd.to_datetime(df[date_col]).max()
        age = (ref.normalize() - latest.normalize()).days
        return CheckResult(
            "staleness",
            age <= max_age_days,
            f"latest date {latest.date()} is {age} days old (limit {max_age_days})",
        )

    return check


def positive_prices_check(price_columns: list[str]) -> Check:
    """Fail if any price is zero or negative."""

    def check(df: pd.DataFrame) -> CheckResult:
        present = [c for c in price_columns if c in df.columns]
        n_bad = int((df[present] <= 0).sum().sum()) if present else 0
        return CheckResult(
            "positive_prices",
            n_bad == 0,
            f"{n_bad} non-positive prices" if n_bad else "all prices positive",
        )

    return check


def date_gap_check(
    date_col: str = "date",
    group_col: str | None = "ticker",
    max_gap_days: int = 5,
) -> Check:
    """Fail if consecutive dates (per group) are more than ``max_gap_days`` apart.

    The default of 5 calendar days allows weekends and a holiday next to a
    weekend; anything longer usually means missing data.
    """

    def check(df: pd.DataFrame) -> CheckResult:
        dates = pd.to_datetime(df[date_col])
        if group_col is not None and group_col in df.columns:
            ordered = pd.DataFrame({"g": df[group_col].values, "d": dates.values})
            ordered = ordered.sort_values(["g", "d"])
            gaps = ordered.groupby("g")["d"].diff().dt.days
        else:
            gaps = pd.Series(dates.sort_values().unique()).diff().dt.days
        worst = gaps.max()
        if pd.isna(worst):
            return CheckResult("date_gaps", True, "not enough dates to check")
        n_bad = int((gaps > max_gap_days).sum())
        return CheckResult(
            "date_gaps",
            n_bad == 0,
            f"{n_bad} gaps longer than {max_gap_days} days (longest {int(worst)})"
            if n_bad
            else f"longest gap {int(worst)} days",
        )

    return check


def price_jump_check(
    price_col: str = "close",
    date_col: str = "date",
    group_col: str | None = "ticker",
    max_abs_return: float = 0.5,
    severity: str = "warning",
) -> Check:
    """Flag one-day moves larger than ``max_abs_return`` (50% by default).

    Large jumps are often unadjusted splits or bad prints. This is a warning
    by default because real prices do sometimes move that much.
    """

    def check(df: pd.DataFrame) -> CheckResult:
        frame = df.assign(_d=pd.to_datetime(df[date_col]))
        if group_col is not None and group_col in frame.columns:
            frame = frame.sort_values([group_col, "_d"])
            rets = frame.groupby(group_col)[price_col].pct_change()
        else:
            frame = frame.sort_values("_d")
            rets = frame[price_col].pct_change()
        n_bad = int((rets.abs() > max_abs_return).sum())
        return CheckResult(
            "price_jumps",
            n_bad == 0,
            f"{n_bad} one-day moves above {max_abs_return:.0%}"
            if n_bad
            else "no extreme one-day moves",
            severity=severity,
        )

    return check
