"""Tests for causal rolling window features."""

from __future__ import annotations

import pandas as pd
import pytest

from energicore.features.rolling_features import build_rolling_features


def test_rolling_features_strictly_causal() -> None:
    idx = pd.date_range("2014-01-01 00:00:00", periods=8, freq="1h")
    s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0], index=idx)
    roll = build_rolling_features(s, windows=[3], stats=["mean", "min", "max", "std"])

    # At index 2 (t=02:00, values=[10, 20, 30]): mean=20, min=10, max=30 (never sees 40+)
    assert roll.iloc[2]["roll_mean_3"] == pytest.approx(20.0)
    assert roll.iloc[2]["roll_min_3"] == pytest.approx(10.0)
    assert roll.iloc[2]["roll_max_3"] == pytest.approx(30.0)
    assert pd.isna(roll.iloc[1]["roll_mean_3"])


def test_invalid_rolling_stat_or_window_raises() -> None:
    s = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        build_rolling_features(s, windows=[2], stats=["median"])
    with pytest.raises(ValueError):
        build_rolling_features(s, windows=[1], stats=["mean"])
