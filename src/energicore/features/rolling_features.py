"""Rolling window statistics strictly computed on observations <= forecast origin t."""

from __future__ import annotations

import pandas as pd


DEFAULT_WINDOWS: tuple[int, ...] = (6, 12, 24, 48, 168)
DEFAULT_STATS: tuple[str, ...] = ("mean", "std", "min", "max")


def build_rolling_features(
    series: pd.Series,
    windows: list[int] | tuple[int, ...] = DEFAULT_WINDOWS,
    stats: list[str] | tuple[str, ...] = DEFAULT_STATS,
) -> pd.DataFrame:
    """Compute causal rolling statistics over [t - window + 1, t] at each origin t.

    Because forecast targets are t + 1 .. t + H, using observations up to t
    includes zero future target information.
    """
    valid_stats = {"mean", "std", "min", "max"}
    unknown = set(stats) - valid_stats
    if unknown:
        raise ValueError(f"Unsupported rolling stats: {sorted(unknown)}")
    if any(w <= 1 for w in windows):
        raise ValueError(f"Rolling windows must be > 1, got {windows}.")

    s = series.astype("float64")
    cols: dict[str, pd.Series] = {}

    for w in sorted(set(windows)):
        roller = s.rolling(window=w, min_periods=w)
        for stat in stats:
            col_name = f"roll_{stat}_{w}"
            if stat == "mean":
                cols[col_name] = roller.mean()
            elif stat == "std":
                cols[col_name] = roller.std()
            elif stat == "min":
                cols[col_name] = roller.min()
            elif stat == "max":
                cols[col_name] = roller.max()

    return pd.DataFrame(cols, index=series.index)
