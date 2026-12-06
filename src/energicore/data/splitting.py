"""Chronological train/validation/test splitting with zero temporal leakage."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from energicore.utils.logging_config import get_logger

logger = get_logger("data.splitting")


@dataclass(frozen=True)
class SplitMetadata:
    """Recorded chronological boundaries and row counts for train, val, and test splits."""

    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    train_timestamps: int
    val_timestamps: int
    test_timestamps: int
    train_rows: int
    val_rows: int
    test_rows: int
    train_ratio_actual: float
    val_ratio_actual: float
    test_ratio_actual: float
    consumer_count: int
    temporal_leakage_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "train": {
                "start": self.train_start,
                "end": self.train_end,
                "unique_timestamps": self.train_timestamps,
                "rows": self.train_rows,
                "actual_ratio": self.train_ratio_actual,
            },
            "validation": {
                "start": self.val_start,
                "end": self.val_end,
                "unique_timestamps": self.val_timestamps,
                "rows": self.val_rows,
                "actual_ratio": self.val_ratio_actual,
            },
            "test": {
                "start": self.test_start,
                "end": self.test_end,
                "unique_timestamps": self.test_timestamps,
                "rows": self.test_rows,
                "actual_ratio": self.test_ratio_actual,
            },
            "consumer_count": self.consumer_count,
            "temporal_leakage_verified": self.temporal_leakage_verified,
        }


def compute_chronological_splits(
    df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[dict[str, pd.DataFrame], SplitMetadata]:
    """Split a time-series DataFrame chronologically by unique timestamps without leakage."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")
    if timestamp_column not in df.columns:
        raise KeyError(f"Timestamp column {timestamp_column!r} not found.")

    unique_ts = pd.DatetimeIndex(pd.to_datetime(df[timestamp_column]).unique()).sort_values()
    n_ts = len(unique_ts)
    if n_ts < 3:
        raise ValueError(f"Need at least 3 unique timestamps to split, got {n_ts}.")

    train_end_idx = max(1, int(n_ts * train_ratio))
    val_end_idx = max(train_end_idx + 1, int(n_ts * (train_ratio + val_ratio)))
    if val_end_idx >= n_ts:
        val_end_idx = n_ts - 1
        train_end_idx = min(train_end_idx, val_end_idx - 1)

    train_ts = unique_ts[:train_end_idx]
    val_ts = unique_ts[train_end_idx:val_end_idx]
    test_ts = unique_ts[val_end_idx:]

    train_start, train_end = train_ts[0], train_ts[-1]
    val_start, val_end = val_ts[0], val_ts[-1]
    test_start, test_end = test_ts[0], test_ts[-1]

    # Verify strict chronological separation with zero overlap
    assert train_end < val_start, "Temporal leakage: train_end >= val_start"
    assert val_end < test_start, "Temporal leakage: val_end >= test_start"

    ts_series = pd.to_datetime(df[timestamp_column])
    train_df = df[ts_series <= train_end].copy()
    val_df = df[(ts_series >= val_start) & (ts_series <= val_end)].copy()
    test_df = df[ts_series >= test_start].copy()

    consumer_count = (
        int(df["consumer_id"].nunique()) if "consumer_id" in df.columns else 1
    )

    metadata = SplitMetadata(
        train_start=train_start.isoformat(),
        train_end=train_end.isoformat(),
        val_start=val_start.isoformat(),
        val_end=val_end.isoformat(),
        test_start=test_start.isoformat(),
        test_end=test_end.isoformat(),
        train_timestamps=int(len(train_ts)),
        val_timestamps=int(len(val_ts)),
        test_timestamps=int(len(test_ts)),
        train_rows=int(len(train_df)),
        val_rows=int(len(val_df)),
        test_rows=int(len(test_df)),
        train_ratio_actual=round(len(train_ts) / n_ts, 4),
        val_ratio_actual=round(len(val_ts) / n_ts, 4),
        test_ratio_actual=round(len(test_ts) / n_ts, 4),
        consumer_count=consumer_count,
        temporal_leakage_verified=True,
    )

    logger.info(
        "Chronological splits: train=[%s .. %s] (%d ts), val=[%s .. %s] (%d ts), test=[%s .. %s] (%d ts)",
        metadata.train_start,
        metadata.train_end,
        metadata.train_timestamps,
        metadata.val_start,
        metadata.val_end,
        metadata.val_timestamps,
        metadata.test_start,
        metadata.test_end,
        metadata.test_timestamps,
    )

    return {"train": train_df, "validation": val_df, "test": test_df}, metadata


def save_split_metadata(metadata: SplitMetadata, processed_dir: Path) -> Path:
    """Save split boundaries and counts to data/processed/split_metadata.json."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "split_metadata.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata.to_dict(), fh, indent=2)
    logger.info("Saved split metadata to %s", out_path)
    return out_path
