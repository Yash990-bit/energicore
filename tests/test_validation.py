"""Tests for data quality validation checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energicore.data.validation import validate_dataset
from energicore.quality.checks import CheckStatus


def _make_valid_df(rows: int = 8) -> pd.DataFrame:
    ts = pd.date_range("2011-01-01 00:15:00", periods=rows, freq="15min")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "MT_001": np.linspace(10.0, 20.0, rows),
            "MT_002": np.linspace(5.0, 15.0, rows),
        }
    )


def test_validation_passes_on_clean_data() -> None:
    df = _make_valid_df()
    report = validate_dataset(df, expected_consumers=2, expected_frequency="15min")
    assert report.overall_status == CheckStatus.PASS
    assert report.status_counts["FAIL"] == 0
    assert len(report.consumer_stats) == 2


def test_validation_detects_missing_and_duplicate_timestamps() -> None:
    df = _make_valid_df(8)
    # Drop row 3 (creates 30-min gap) and duplicate row 1
    df = pd.concat([df.iloc[[0, 1, 1, 2, 4, 5, 6, 7]]], ignore_index=True)
    report = validate_dataset(df, expected_consumers=2, expected_frequency="15min")
    assert report.overall_status == CheckStatus.FAIL
    checks_by_name = {c.name: c for c in report.checks}
    assert checks_by_name["timestamp_uniqueness_and_ordering"].status == CheckStatus.FAIL
    assert checks_by_name["temporal_continuity_and_spacing"].status == CheckStatus.WARNING
    assert checks_by_name["temporal_continuity_and_spacing"].metrics["missing_timestamp_count"] == 1


def test_validation_detects_infinities_nans_and_negatives() -> None:
    df = _make_valid_df(6)
    df.loc[1, "MT_001"] = np.inf
    df.loc[2, "MT_001"] = np.nan
    df.loc[3, "MT_002"] = -5.0

    report = validate_dataset(df, expected_consumers=2)
    checks_by_name = {c.name: c for c in report.checks}
    assert checks_by_name["missing_and_infinite_values"].status == CheckStatus.FAIL
    assert checks_by_name["negative_readings"].status == CheckStatus.FAIL


def test_validation_flags_leading_zeros_as_warning() -> None:
    df = _make_valid_df(6)
    df.loc[0:2, "MT_001"] = 0.0
    report = validate_dataset(df, expected_consumers=2)
    checks_by_name = {c.name: c for c in report.checks}
    assert checks_by_name["zeros_and_leading_onboarding"].status == CheckStatus.WARNING
    assert checks_by_name["zeros_and_leading_onboarding"].metrics["leading_zero_count"] == 3
