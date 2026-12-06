"""Weather data quality validation, physical bounds checking, and vintage verification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from energicore.quality.checks import (
    CheckStatus,
    QualityCheckResult,
    overall_validation_status,
    summarize_check_statuses,
)
from energicore.weather.weather_schema import PHYSICAL_BOUNDS, PRIMARY_WEATHER_VARIABLES


@dataclass
class WeatherValidationReport:
    """Validation report for processed weather DataFrames."""

    overall_status: CheckStatus
    status_counts: dict[str, int]
    checks: list[QualityCheckResult]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status.value,
            "status_counts": self.status_counts,
            "metrics": self.metrics,
            "checks": [c.to_dict() for c in self.checks],
        }

    def save(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        return out_path


def validate_weather_df(
    df: pd.DataFrame,
    expected_variables: tuple[str, ...] = PRIMARY_WEATHER_VARIABLES,
) -> WeatherValidationReport:
    """Run structural, temporal, and physical-bound validation checks on processed weather data."""
    checks: list[QualityCheckResult] = []

    if df.empty:
        raise ValueError("Cannot validate an empty weather DataFrame.")

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    null_ts = int(ts.isna().sum())
    dup_ts = int(df.duplicated(subset=["location_id", "timestamp"]).sum())
    checks.append(
        QualityCheckResult(
            name="weather_timestamp_uniqueness",
            category="structural",
            status=CheckStatus.PASS if (null_ts == 0 and dup_ts == 0) else CheckStatus.FAIL,
            message=f"Null timestamps={null_ts}, duplicate (location_id, timestamp)={dup_ts}.",
            metrics={"null_timestamps": null_ts, "duplicate_location_timestamps": dup_ts},
        )
    )

    sorted_ts = ts.dropna().drop_duplicates().sort_values()
    missing_hours = 0
    if len(sorted_ts) >= 2:
        grid = pd.date_range(sorted_ts.iloc[0], sorted_ts.iloc[-1], freq="1h")
        missing_hours = int(len(grid.difference(sorted_ts)))
    checks.append(
        QualityCheckResult(
            name="weather_hourly_continuity",
            category="temporal",
            status=CheckStatus.PASS if missing_hours == 0 else CheckStatus.WARNING,
            message=f"Missing hourly timestamps={missing_hours}.",
            metrics={"missing_hourly_timestamps": missing_hours},
        )
    )

    tz_count = int(df["timezone"].nunique()) if "timezone" in df.columns else 0
    checks.append(
        QualityCheckResult(
            name="weather_timezone_consistency",
            category="temporal",
            status=CheckStatus.PASS if tz_count == 1 else CheckStatus.FAIL,
            message=f"Distinct timezones={tz_count}.",
            metrics={"distinct_timezones": tz_count},
        )
    )

    out_of_bounds: dict[str, int] = {}
    null_counts: dict[str, int] = {}
    inf_counts: dict[str, int] = {}
    for var in expected_variables:
        if var not in df.columns:
            null_counts[var] = len(df)
            continue
        arr = df[var].to_numpy(dtype=np.float64, copy=False)
        null_counts[var] = int(np.isnan(arr).sum())
        inf_counts[var] = int(np.isinf(arr).sum())
        if var in PHYSICAL_BOUNDS:
            lo, hi = PHYSICAL_BOUNDS[var]
            finite = arr[np.isfinite(arr)]
            oob = int(((finite < lo) | (finite > hi)).sum())
            if oob > 0:
                out_of_bounds[var] = oob

    total_inf = sum(inf_counts.values())
    total_oob = sum(out_of_bounds.values())
    total_null = sum(null_counts.values())
    checks.append(
        QualityCheckResult(
            name="weather_physical_bounds_and_finiteness",
            category="value",
            status=(
                CheckStatus.FAIL
                if (total_inf > 0 or total_oob > 0)
                else (CheckStatus.WARNING if total_null > 0 else CheckStatus.PASS)
            ),
            message=f"Infinities={total_inf}, out_of_bounds={total_oob}, nulls={total_null}.",
            metrics={
                "total_infinities": total_inf,
                "out_of_bounds": out_of_bounds,
                "total_nulls": total_null,
            },
        )
    )

    overall = overall_validation_status(checks)
    return WeatherValidationReport(
        overall_status=overall,
        status_counts=summarize_check_statuses(checks),
        checks=checks,
        metrics={
            "row_count": int(len(df)),
            "location_count": int(df["location_id"].nunique()),
            "datetime_min": sorted_ts.min().isoformat() if not sorted_ts.empty else None,
            "datetime_max": sorted_ts.max().isoformat() if not sorted_ts.empty else None,
            "null_counts_by_variable": null_counts,
        },
    )


def validate_forecast_vintage_availability(
    weather_available_at: pd.Series | pd.Timestamp,
    electricity_forecast_origin: pd.Timestamp,
) -> None:
    """Enforce `weather_available_at <= electricity_forecast_origin` to prevent operational leakage."""
    origin = pd.Timestamp(electricity_forecast_origin)
    if origin.tzinfo is not None:
        origin = origin.tz_localize(None)

    if isinstance(weather_available_at, pd.Series):
        avail = pd.to_datetime(weather_available_at)
        if avail.dt.tz is not None:
            avail = avail.dt.tz_convert("UTC").dt.tz_localize(None)
        if (avail > origin).any():
            bad = avail[avail > origin].iloc[0]
            raise ValueError(
                f"Weather vintage leakage detected: forecast available at {bad} > electricity origin {origin}."
            )
    else:
        avail_ts = pd.Timestamp(weather_available_at)
        if avail_ts.tzinfo is not None:
            avail_ts = avail_ts.tz_convert("UTC").tz_localize(None)
        if avail_ts > origin:
            raise ValueError(
                f"Weather vintage leakage detected: forecast available at {avail_ts} > electricity origin {origin}."
            )
