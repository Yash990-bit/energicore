"""Tests for chronological train/validation/test splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from energicore.data.splitting import compute_chronological_splits, save_split_metadata


def test_chronological_splits_no_leakage_and_proportions(tmp_path: Path) -> None:
    ts = pd.date_range("2011-01-01 00:00:00", periods=100, freq="1h")
    df = pd.DataFrame(
        {
            "timestamp": ts.repeat(2),
            "consumer_id": ["MT_001", "MT_002"] * 100,
            "consumption": range(200),
        }
    )

    splits, meta = compute_chronological_splits(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    assert meta.temporal_leakage_verified is True
    assert meta.train_timestamps == 70
    assert meta.val_timestamps == 15
    assert meta.test_timestamps == 15
    assert meta.consumer_count == 2

    train_max = splits["train"]["timestamp"].max()
    val_min = splits["validation"]["timestamp"].min()
    val_max = splits["validation"]["timestamp"].max()
    test_min = splits["test"]["timestamp"].min()

    assert train_max < val_min
    assert val_max < test_min

    meta_path = save_split_metadata(meta, tmp_path)
    assert meta_path.exists()
