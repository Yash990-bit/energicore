"""Calendar and cyclical time features for electricity demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_calendar_features(
    timestamps: pd.Series | pd.DatetimeIndex,
    prefix: str = "target_",
    include_cyclical: bool = True,
    include_annual_cyclical: bool = True,
) -> pd.DataFrame:
    """Compute deterministic calendar features from timestamps (known in advance for any horizon)."""
    ts = pd.to_datetime(timestamps)
    dt = ts.dt if isinstance(ts, pd.Series) else ts

    hour = dt.hour.to_numpy(dtype=np.int16)
    dayofweek = dt.dayofweek.to_numpy(dtype=np.int16)
    dayofmonth = dt.day.to_numpy(dtype=np.int16)
    month = dt.month.to_numpy(dtype=np.int16)
    quarter = dt.quarter.to_numpy(dtype=np.int16)
    dayofyear = dt.dayofyear.to_numpy(dtype=np.int16)
    is_weekend = (dayofweek >= 5).astype(np.int8)
    is_weekday = (dayofweek < 5).astype(np.int8)

    data: dict[str, np.ndarray] = {
        f"{prefix}hour": hour,
        f"{prefix}dayofweek": dayofweek,
        f"{prefix}dayofmonth": dayofmonth,
        f"{prefix}month": month,
        f"{prefix}quarter": quarter,
        f"{prefix}dayofyear": dayofyear,
        f"{prefix}is_weekend": is_weekend,
        f"{prefix}is_weekday": is_weekday,
    }

    if include_cyclical:
        data[f"{prefix}hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        data[f"{prefix}hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        data[f"{prefix}dow_sin"] = np.sin(2.0 * np.pi * dayofweek / 7.0)
        data[f"{prefix}dow_cos"] = np.cos(2.0 * np.pi * dayofweek / 7.0)

    if include_annual_cyclical:
        data[f"{prefix}doy_sin"] = np.sin(2.0 * np.pi * dayofyear / 365.25)
        data[f"{prefix}doy_cos"] = np.cos(2.0 * np.pi * dayofyear / 365.25)

    index = timestamps.index if isinstance(timestamps, pd.Series) else None
    return pd.DataFrame(data, index=index)
