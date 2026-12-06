"""UTC timestamp alignment, DST handling, resampling, and data-quality reporting."""

from __future__ import annotations

import pandas as pd

from energicore.telemetry.schemas import SUPPORTED_FREQUENCIES, TelemetryQualityReport


def align_telemetry_timestamps(
    df: pd.DataFrame,
    facility_id: str,
    timestamp_col: str = "timestamp",
    source_timezone: str = "UTC",
    target_frequency: str = "1h",
    agg_method: str = "mean",
) -> tuple[pd.DataFrame, TelemetryQualityReport]:
    """Align telemetry to canonical UTC-naive intervals without future leakage or silent imputation."""
    if target_frequency not in SUPPORTED_FREQUENCIES:
        raise ValueError(
            f"Unsupported frequency {target_frequency!r}; supported: {SUPPORTED_FREQUENCIES}."
        )
    if agg_method not in {"mean", "sum"}:
        raise ValueError(f"Unsupported agg_method {agg_method!r}; expected 'mean' or 'sum'.")
    if df.empty:
        raise ValueError("Cannot align empty telemetry DataFrame.")

    work = df.copy()
    parsed = pd.to_datetime(work[timestamp_col], errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"Found {int(parsed.isna().sum())} unparseable timestamps during alignment.")

    if parsed.dt.tz is None:
        out_of_order = not parsed.is_monotonic_increasing
        # Stable sort preserves arrival order of repeated fall-back local timestamps
        # before ambiguous="infer" resolves DST -> UTC.
        work["_parsed_ts"] = parsed
        work = work.sort_values("_parsed_ts", kind="mergesort").reset_index(drop=True)
        sorted_parsed = work.pop("_parsed_ts")
        if source_timezone.upper() == "UTC":
            utc_ts = sorted_parsed.dt.tz_localize("UTC")
        else:
            try:
                utc_ts = sorted_parsed.dt.tz_localize(
                    source_timezone,
                    ambiguous="infer",
                    nonexistent="shift_forward",
                ).dt.tz_convert("UTC")
            except Exception as exc:
                raise ValueError(
                    f"Ambiguous or invalid DST timestamp(s) for timezone {source_timezone!r}: {exc}"
                ) from exc
        work[timestamp_col] = utc_ts.dt.tz_localize(None)
    else:
        utc_ts = parsed.dt.tz_convert("UTC")
        work[timestamp_col] = utc_ts.dt.tz_localize(None)
        out_of_order = not work[timestamp_col].is_monotonic_increasing
        work = work.sort_values(timestamp_col, kind="mergesort")

    dup_count = int(work[timestamp_col].duplicated(keep="first").sum())
    if dup_count > 0:
        work = work.drop_duplicates(subset=[timestamp_col], keep="first")

    numeric_cols = [c for c in work.columns if c not in {timestamp_col, "facility_id", "source", "source_timezone", "power_unit", "schema_version"} and pd.api.types.is_numeric_dtype(work[c])]
    non_finite_count = int(sum((~pd.Series(work[c]).map(pd.notna)).sum() for c in numeric_cols))

    indexed = work.set_index(timestamp_col)
    if agg_method == "mean":
        resampled = indexed[numeric_cols].resample(target_frequency).mean()
    else:
        resampled = indexed[numeric_cols].resample(target_frequency).sum(min_count=1)

    full_idx = pd.date_range(resampled.index.min(), resampled.index.max(), freq=target_frequency)
    aligned = resampled.reindex(full_idx).rename_axis(timestamp_col).reset_index()

    # Explicitly distinguish observed vs missing intervals (never interpolate!)
    primary_col = "facility_power_kw" if "facility_power_kw" in aligned.columns else numeric_cols[0]
    aligned["is_observed"] = aligned[primary_col].notna()
    aligned["facility_id"] = facility_id

    n_expected = int(len(aligned))
    n_observed = int(aligned["is_observed"].sum())
    n_missing = n_expected - n_observed
    completeness = round((n_observed / n_expected * 100.0) if n_expected > 0 else 0.0, 4)

    q_report = TelemetryQualityReport(
        facility_id=facility_id,
        target_frequency=target_frequency,
        source_timezone=source_timezone,
        canonical_timezone="UTC",
        n_expected_intervals=n_expected,
        n_observed_intervals=n_observed,
        n_missing_intervals=n_missing,
        completeness_pct=completeness,
        duplicate_timestamps_resolved=dup_count,
        out_of_order_input=out_of_order,
        non_finite_count=non_finite_count,
        imputation_applied=False,
    )
    return aligned, q_report
