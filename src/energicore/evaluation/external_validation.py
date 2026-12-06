"""Cross-dataset chronological splitting, scale-free metrics (MASE/RMSSE), and block bootstrap."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_chronological_splits(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    train_ratio: float = 0.60,
    validation_ratio: float = 0.15,
    calibration_ratio: float = 0.10,
    test_ratio: float = 0.15,
    horizon_gap_hours: int = 24,
) -> dict[str, dict[str, Any]]:
    """Construct strictly non-overlapping 4-way chronological splits (Train -> Val -> Cal -> Test)."""
    total_ratio = train_ratio + validation_ratio + calibration_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}")

    ts = pd.to_datetime(df[timestamp_col]).sort_values().reset_index(drop=True)
    n = len(ts)
    if n < 400:
        raise ValueError(f"Dataset too short ({n} rows) for 4-way chronological split.")

    i_train_end = int(n * train_ratio) - 1
    i_val_start = i_train_end + 1 + horizon_gap_hours
    i_val_end = int(n * (train_ratio + validation_ratio)) - 1
    i_cal_start = i_val_end + 1 + horizon_gap_hours
    i_cal_end = int(n * (train_ratio + validation_ratio + calibration_ratio)) - 1
    i_test_start = i_cal_end + 1 + horizon_gap_hours
    i_test_end = n - 1

    if not (0 < i_train_end < i_val_start < i_val_end < i_cal_start < i_cal_end < i_test_start < i_test_end):
        raise ValueError("Dataset length insufficient to maintain horizon gaps between splits.")

    return {
        "train": {
            "start": str(ts.iloc[0]),
            "end": str(ts.iloc[i_train_end]),
            "rows": int(i_train_end + 1),
        },
        "validation": {
            "start": str(ts.iloc[i_val_start]),
            "end": str(ts.iloc[i_val_end]),
            "rows": int(i_val_end - i_val_start + 1),
        },
        "calibration": {
            "start": str(ts.iloc[i_cal_start]),
            "end": str(ts.iloc[i_cal_end]),
            "rows": int(i_cal_end - i_cal_start + 1),
        },
        "test": {
            "start": str(ts.iloc[i_test_start]),
            "end": str(ts.iloc[i_test_end]),
            "rows": int(i_test_end - i_test_start + 1),
        },
        "horizon_gap_hours": horizon_gap_hours,
        "temporal_leakage_verified": True,
    }


def compute_mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    insample_series: np.ndarray,
    seasonality: int = 24,
) -> float | None:
    """Mean Absolute Scaled Error relative to in-sample seasonal naive baseline."""
    ins = np.asarray(insample_series, dtype=np.float64)
    ins = ins[np.isfinite(ins)]
    if ins.size <= seasonality:
        return None
    naive_diffs = np.abs(ins[seasonality:] - ins[:-seasonality])
    scale = float(np.mean(naive_diffs))
    if scale <= 1e-12:
        return None
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(yt - yp)) / scale)


def compute_rmsse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    insample_series: np.ndarray,
    seasonality: int = 24,
) -> float | None:
    """Root Mean Squared Scaled Error relative to in-sample seasonal naive baseline."""
    ins = np.asarray(insample_series, dtype=np.float64)
    ins = ins[np.isfinite(ins)]
    if ins.size <= seasonality:
        return None
    naive_sq = (ins[seasonality:] - ins[:-seasonality]) ** 2
    scale = float(np.mean(naive_sq))
    if scale <= 1e-12:
        return None
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((yt - yp) ** 2) / scale))


def paired_block_bootstrap(
    abs_err_a: np.ndarray,
    abs_err_b: np.ndarray,
    block_size: int = 24,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Time-aware circular block bootstrap for paired difference (MAE_A - MAE_B)."""
    a = np.asarray(abs_err_a, dtype=np.float64)
    b = np.asarray(abs_err_b, dtype=np.float64)
    if a.shape != b.shape or a.size < block_size:
        return {
            "status": "INSUFFICIENT_DATA",
            "n_samples": int(min(a.size, b.size)),
        }
    diff = a - b
    n = diff.size
    n_blocks = max(1, int(np.ceil(n / block_size)))
    rng = np.random.default_rng(seed)

    boot_means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block_size) % n) for s in starts])[:n]
        boot_means[i] = float(np.mean(diff[idx]))

    return {
        "status": "OK",
        "n_samples": int(n),
        "block_size": int(block_size),
        "n_boot": int(n_boot),
        "mean_mae_diff_a_minus_b": round(float(np.mean(diff)), 4),
        "ci_95_low": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci_95_high": round(float(np.percentile(boot_means, 97.5)), 4),
        "a_better_than_b_strictly": bool(np.percentile(boot_means, 97.5) < 0.0),
        "b_better_than_a_strictly": bool(np.percentile(boot_means, 2.5) > 0.0),
    }


def compute_regime_and_time_breakdowns(
    forecasts_df: pd.DataFrame,
    train_q25: float,
    train_q75: float,
    train_q90: float,
) -> dict[str, Any]:
    """Compute error breakdowns by hour, day of week, season, and training-derived demand regime."""
    work = forecasts_df.copy()
    ts = pd.to_datetime(work["target_timestamp"])
    work["abs_err"] = np.abs(work["actual_demand"] - work["predicted_demand"])
    work["hour"] = ts.dt.hour
    work["dow"] = ts.dt.dayofweek
    month = ts.dt.month
    work["season"] = np.where(
        month.isin([12, 1, 2]),
        "winter",
        np.where(month.isin([3, 4, 5]), "spring", np.where(month.isin([6, 7, 8]), "summer", "autumn")),
    )
    work["regime"] = np.where(
        work["actual_demand"] >= train_q90,
        "EXTREME",
        np.where(
            work["actual_demand"] >= train_q75,
            "HIGH",
            np.where(work["actual_demand"] <= train_q25, "LOW", "NORMAL"),
        ),
    )

    def _agg(col: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for key, grp in work.groupby(col, sort=True):
            denom = float(np.sum(np.abs(grp["actual_demand"])))
            mae = float(grp["abs_err"].mean())
            wape = float(grp["abs_err"].sum() / denom * 100.0) if denom > 1e-9 else None
            out[str(key)] = {
                "n_samples": int(len(grp)),
                "mae": round(mae, 4),
                "wape_pct": round(wape, 4) if wape is not None else None,
            }
        return out

    return {
        "by_demand_regime": _agg("regime"),
        "by_season": _agg("season"),
        "by_day_of_week": _agg("dow"),
        "by_hour_of_day": _agg("hour"),
    }
