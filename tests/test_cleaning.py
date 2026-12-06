"""Tests for transparent data cleaning and anomaly flagging."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energicore.data.cleaning import clean_dataset


def test_cleaning_sorts_deduplicates_replaces_inf_and_preserves_values() -> None:
    ts = pd.to_datetime(
        [
            "2011-01-01 00:30:00",
            "2011-01-01 00:15:00",
            "2011-01-01 00:30:00",  # duplicate
            "2011-01-01 00:45:00",
            "2011-01-01 01:00:00",
        ]
    )
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "MT_001": [10.0, 0.0, 10.0, np.inf, 12.0],
        }
    )
    raw_copy = df.copy()

    res = clean_dataset(df, outlier_enabled=False)
    assert res.cleaned_df["timestamp"].is_monotonic_increasing
    assert len(res.cleaned_df) == 4
    assert res.summary["removed_duplicate_timestamp_rows"] == 1
    assert res.summary["infinities_replaced_with_nan"] == 1
    assert pd.isna(res.cleaned_df.loc[2, "MT_001"])  # 00:45 had inf -> NaN
    # Leading zero at 00:15 flagged, not modified
    assert bool(res.leading_zero_mask.loc[0, "MT_001"]) is True
    assert res.cleaned_df.loc[0, "MT_001"] == 0.0
    # Original df untouched
    pd.testing.assert_frame_equal(df, raw_copy)


def test_cleaning_outlier_flagging_preserves_spike_value() -> None:
    n = 120
    ts = pd.date_range("2011-01-01 00:15:00", periods=n, freq="15min")
    rng = np.random.default_rng(42)
    vals = 100.0 + rng.normal(0, 2.0, size=n)
    vals[100] = 5000.0  # clear spike

    df = pd.DataFrame({"timestamp": ts, "MT_001": vals})
    res = clean_dataset(df, rolling_window_steps=24, iqr_multiplier=3.0, rolling_z_threshold=5.0)
    assert bool(res.outlier_mask.loc[100, "MT_001"]) is True
    # Value is preserved, not deleted or clipped
    assert res.cleaned_df.loc[100, "MT_001"] == 5000.0
    assert res.summary["combined_outlier_cells"] >= 1
