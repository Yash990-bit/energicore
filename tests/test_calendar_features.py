"""Tests for calendar and cyclical feature generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energicore.features.calendar_features import build_calendar_features


def test_calendar_and_cyclical_encodings() -> None:
    ts = pd.to_datetime(["2014-06-07 00:00:00", "2014-06-09 12:00:00"])  # Sat 00:00, Mon 12:00
    df = build_calendar_features(ts, prefix="target_", include_cyclical=True, include_annual_cyclical=True)

    assert df.loc[0, "target_hour"] == 0
    assert df.loc[0, "target_is_weekend"] == 1
    assert df.loc[0, "target_is_weekday"] == 0
    assert df.loc[0, "target_hour_sin"] == pytest.approx(0.0, abs=1e-7)
    assert df.loc[0, "target_hour_cos"] == pytest.approx(1.0, abs=1e-7)

    assert df.loc[1, "target_hour"] == 12
    assert df.loc[1, "target_is_weekend"] == 0
    assert df.loc[1, "target_is_weekday"] == 1
    assert df.loc[1, "target_hour_sin"] == pytest.approx(0.0, abs=1e-7)
    assert df.loc[1, "target_hour_cos"] == pytest.approx(-1.0, abs=1e-7)
    assert np.all(np.isfinite(df.to_numpy()))
