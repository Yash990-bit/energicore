"""Tests for external dataset validation, timezone normalization, missingness, and resampling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energicore.data.external.validation import (
    normalize_hourly_series,
    resample_to_hourly,
    validate_canonical_dataset,
)


def test_normalize_hourly_series_exposes_gaps_duplicates_and_invalid_values() -> None:
    df = pd.DataFrame(
        {
            "ts": [
                "2023-01-01T00:00:00Z",
                "2023-01-01T00:00:00Z",  # duplicate
                "2023-01-01T01:00:00Z",
                # 02:00 missing!
                "2023-01-01T03:00:00Z",
                "2023-01-01T04:00:00Z",
            ],
            "val": [100.0, 999.0, -5.0, np.inf, 120.0],
        }
    )

    canonical, stats = normalize_hourly_series(
        df,
        timestamp_col="ts",
        value_col="val",
        series_id="TEST",
        unit="MW",
        source="unit_test",
        allow_negative=False,
    )

    assert len(canonical) == 5
    assert stats["duplicate_count"] == 1
    assert stats["missing_timestamp_count"] == 1
    # -5.0 masked as NaN, inf masked as NaN, 02:00 missing -> 3 NaNs
    assert stats["missing_value_count"] == 3
    assert canonical["demand"].iloc[0] == 100.0
    assert pd.isna(canonical["demand"].iloc[1])  # negative masked
    assert pd.isna(canonical["demand"].iloc[2])  # missing hour NOT silently interpolated
    assert pd.isna(canonical["demand"].iloc[3])  # inf masked
    assert canonical["demand"].iloc[4] == 120.0

    q_report = validate_canonical_dataset(canonical, expected_frequency="1h", expected_unit="MW")
    assert q_report["valid"] is True
    assert q_report["n_missing"] == 3


def test_resample_to_hourly_power_mean_vs_energy_sum() -> None:
    df = pd.DataFrame(
        {
            "ts": [
                "2023-01-01T00:00:00Z",
                "2023-01-01T00:30:00Z",
                "2023-01-01T01:00:00Z",
            ],
            "val": [10.0, 20.0, 30.0],
        }
    )
    res_mean = resample_to_hourly(df, "ts", "val", method="mean")
    assert res_mean["val"].tolist() == [15.0, 30.0]

    res_sum = resample_to_hourly(df, "ts", "val", method="sum")
    assert res_sum["val"].tolist() == [30.0, 30.0]

    with pytest.raises(ValueError):
        resample_to_hourly(df, "ts", "val", method="median")


def test_validate_canonical_dataset_rejects_bad_schema_and_negatives() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_canonical_dataset(pd.DataFrame({"timestamp": ["2023-01-01"]}))

    bad_neg = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-01-01", periods=2, freq="1h"),
            "series_id": ["S", "S"],
            "demand": [10.0, -1.0],
            "frequency": ["1h", "1h"],
            "unit": ["MW", "MW"],
            "source": ["test", "test"],
        }
    )
    with pytest.raises(ValueError, match="negative finite demand"):
        validate_canonical_dataset(bad_neg, allow_negative=False)
