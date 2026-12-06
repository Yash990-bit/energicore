"""Tests for lag feature alignment and zero-leakage guarantees."""

from __future__ import annotations

import pandas as pd
import pytest

from energicore.features.lag_features import build_lag_features


def test_lag_alignment_and_no_future_leakage() -> None:
    idx = pd.date_range("2014-01-01 00:00:00", periods=10, freq="1h")
    s = pd.Series(range(100, 110), index=idx, dtype="float64")
    lags_df = build_lag_features(s, lags=[1, 2, 5], include_origin_value=True)

    # At index 5 (value=105): origin_value=105, lag_1=104, lag_2=103, lag_5=100
    row = lags_df.iloc[5]
    assert row["origin_value"] == 105.0
    assert row["lag_1"] == 104.0
    assert row["lag_2"] == 103.0
    assert row["lag_5"] == 100.0
    assert pd.isna(lags_df.iloc[4]["lag_5"])


def test_non_positive_lag_raises() -> None:
    s = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        build_lag_features(s, lags=[0, 1])
