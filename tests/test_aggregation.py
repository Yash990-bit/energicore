"""Tests for hourly aggregation and wide/tidy conversion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energicore.data.aggregation import aggregate_to_hourly, to_wide_format


def test_hourly_aggregation_semantics_and_incomplete_windows() -> None:
    # 2 hours (8 x 15-min intervals): hour 1 complete, hour 2 has 1 NaN for MT_001
    ts = pd.date_range("2011-01-01 00:15:00", periods=8, freq="15min")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "MT_001": [10.0, 20.0, 30.0, 40.0, 100.0, np.nan, 100.0, 100.0],
            "MT_002": [0.0, 0.0, 0.0, 0.0, 8.0, 12.0, 16.0, 24.0],
        }
    )
    lz_mask = pd.DataFrame(
        {
            "MT_001": [False] * 8,
            "MT_002": [True, True, True, True, False, False, False, False],
        }
    )

    res = aggregate_to_hourly(df, leading_zero_mask=lz_mask, method="mean")
    tidy = res.hourly_tidy_df

    assert len(tidy) == 4  # 2 hours x 2 consumers
    # MT_001 Hour 00:00 -> mean([10,20,30,40]) = 25.0 kW (= 25.0 kWh)
    row_m1_h1 = tidy[(tidy["consumer_id"] == "MT_001") & (tidy["timestamp"] == pd.Timestamp("2011-01-01 00:00:00"))].iloc[0]
    assert row_m1_h1["consumption"] == pytest.approx(25.0)
    assert row_m1_h1["observation_count"] == 4
    assert bool(row_m1_h1["is_complete"]) is True
    assert row_m1_h1["quality_flag"] == "VALID"

    # MT_001 Hour 01:00 -> 3 valid obs, incomplete window, NOT treated as zero
    row_m1_h2 = tidy[(tidy["consumer_id"] == "MT_001") & (tidy["timestamp"] == pd.Timestamp("2011-01-01 01:00:00"))].iloc[0]
    assert row_m1_h2["consumption"] == pytest.approx(100.0)
    assert row_m1_h2["observation_count"] == 3
    assert bool(row_m1_h2["is_complete"]) is False
    assert row_m1_h2["quality_flag"] == "INCOMPLETE_WINDOW"

    # MT_002 Hour 00:00 -> NOT_YET_ACTIVE
    row_m2_h1 = tidy[(tidy["consumer_id"] == "MT_002") & (tidy["timestamp"] == pd.Timestamp("2011-01-01 00:00:00"))].iloc[0]
    assert row_m2_h1["quality_flag"] == "NOT_YET_ACTIVE"

    # Aggregate total series
    total = res.hourly_total_df
    assert len(total) == 2
    assert total["total_consumption"].iloc[0] == pytest.approx(25.0)
    assert total["active_consumer_count"].iloc[0] == 1  # MT_002 not yet active
    assert total["active_consumer_count"].iloc[1] == 2

    # Wide format conversion
    wide = to_wide_format(tidy)
    assert list(wide.columns) == ["timestamp", "MT_001", "MT_002"]
    assert len(wide) == 2
