"""Causal statistical, residual, and IsolationForest energy anomaly detection."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


@dataclass(frozen=True)
class AnomalyRecord:
    """Standardized anomaly event record with full evidence and provenance."""

    anomaly_id: str
    timestamp: str
    observed_value: float
    expected_value: float | None
    residual: float | None
    anomaly_score: float
    anomaly_type: str
    severity: str
    detection_method: str
    explanation: str
    detection_timestamp: str
    source_data_reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _make_anomaly_id(method: str, ts_str: str, anomaly_type: str) -> str:
    raw = f"{method}|{ts_str}|{anomaly_type}".encode("utf-8")
    return f"anom_{hashlib.sha256(raw).hexdigest()[:12]}"


def _severity_from_z(abs_z: float, threshold: float) -> str:
    if abs_z >= threshold * 2.0:
        return "CRITICAL"
    if abs_z >= threshold * 1.5:
        return "HIGH"
    if abs_z >= threshold:
        return "MODERATE"
    return "LOW"


def detect_statistical_anomalies(
    df: pd.DataFrame,
    window_hours: int = 168,
    z_threshold: float = 3.5,
    persistent_consecutive_hours: int = 3,
    timestamp_column: str = "timestamp",
    target_column: str = "total_consumption",
    source_ref: str = "hourly_aggregate_total.parquet",
) -> list[AnomalyRecord]:
    """Detect spikes, drops, and persistent anomalies using past-only rolling median and MAD."""
    work = df[[timestamp_column, target_column]].copy()
    work[timestamp_column] = pd.to_datetime(work[timestamp_column])
    work = work.sort_values(timestamp_column).reset_index(drop=True)

    y = work[target_column].astype("float64")
    # Shift by 1 so observation at t is evaluated strictly against [t - window, t - 1]
    y_past = y.shift(1)
    roll_med = y_past.rolling(window=window_hours, min_periods=max(24, window_hours // 4)).median()
    roll_mad = (y_past - roll_med).abs().rolling(
        window=window_hours, min_periods=max(24, window_hours // 4)
    ).median()
    scaled_mad = (roll_mad * 1.4826).replace(0.0, np.nan)
    z_scores = (y - roll_med) / scaled_mad

    det_ts = datetime.now(timezone.utc).isoformat()
    is_anom = z_scores.abs() >= z_threshold

    # Identify consecutive runs for persistent anomalies
    run_len = np.zeros(len(work), dtype=int)
    cur = 0
    for i, flag in enumerate(is_anom.fillna(False)):
        cur = cur + 1 if flag else 0
        run_len[i] = cur

    records: list[AnomalyRecord] = []
    for i in np.where(is_anom.fillna(False))[0]:
        ts_iso = work.loc[i, timestamp_column].isoformat()
        obs = float(y.iloc[i])
        exp = float(roll_med.iloc[i])
        res = obs - exp
        z_val = float(z_scores.iloc[i])

        if run_len[i] >= persistent_consecutive_hours:
            atype = "PERSISTENT_ANOMALY"
        elif z_val > 0:
            atype = "SPIKE"
        else:
            atype = "DROP"

        sev = _severity_from_z(abs(z_val), z_threshold)
        records.append(
            AnomalyRecord(
                anomaly_id=_make_anomaly_id("rolling_mad", ts_iso, atype),
                timestamp=ts_iso,
                observed_value=round(obs, 4),
                expected_value=round(exp, 4),
                residual=round(res, 4),
                anomaly_score=round(abs(z_val), 4),
                anomaly_type=atype,
                severity=sev,
                detection_method="rolling_median_mad",
                explanation=(
                    f"Observed demand ({obs:,.1f} kWh) deviated by {z_val:+.2f} robust std "
                    f"from trailing {window_hours}h rolling median ({exp:,.1f} kWh)."
                ),
                detection_timestamp=det_ts,
                source_data_reference=source_ref,
            )
        )
    return records


def detect_residual_anomalies(
    forecasts_df: pd.DataFrame,
    reference_residuals: pd.Series | np.ndarray,
    z_threshold: float = 3.0,
    source_ref: str = "forecasts_parquet",
) -> list[AnomalyRecord]:
    """Detect forecast-vs-actual residual anomalies using a reference residual distribution."""
    ref = np.asarray(reference_residuals, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        raise ValueError("Reference residuals must contain at least one finite value.")

    ref_med = float(np.median(ref))
    ref_mad = float(np.median(np.abs(ref - ref_med))) * 1.4826
    scale = ref_mad if ref_mad > 1e-9 else float(np.std(ref))
    if scale <= 1e-9:
        return []

    det_ts = datetime.now(timezone.utc).isoformat()
    records: list[AnomalyRecord] = []
    for _, row in forecasts_df.iterrows():
        obs = float(row["actual_demand"])
        exp = float(row["predicted_demand"])
        res = obs - exp
        z_val = (res - ref_med) / scale
        if abs(z_val) >= z_threshold:
            ts_iso = pd.Timestamp(row["target_timestamp"]).isoformat()
            atype = "RESIDUAL_SPIKE" if z_val > 0 else "RESIDUAL_DROP"
            records.append(
                AnomalyRecord(
                    anomaly_id=_make_anomaly_id("forecast_residual", ts_iso, atype),
                    timestamp=ts_iso,
                    observed_value=round(obs, 4),
                    expected_value=round(exp, 4),
                    residual=round(res, 4),
                    anomaly_score=round(abs(z_val), 4),
                    anomaly_type=atype,
                    severity=_severity_from_z(abs(z_val), z_threshold),
                    detection_method="forecast_residual_mad",
                    explanation=(
                        f"Actual ({obs:,.1f} kWh) vs forecast ({exp:,.1f} kWh) residual "
                        f"{res:+,.1f} kWh (z={z_val:+.2f} vs reference residual scale)."
                    ),
                    detection_timestamp=det_ts,
                    source_data_reference=source_ref,
                )
            )
    return records


class IsolationForestAnomalyDetector:
    """Lightweight IsolationForest fitted strictly on training demand + calendar features."""

    def __init__(self, contamination: float = 0.01, n_estimators: int = 100, random_seed: int = 42) -> None:
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_seed = random_seed
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_seed,
            n_jobs=2,
        )
        self.fitted = False

    def _build_features(self, df: pd.DataFrame, timestamp_column: str, target_column: str) -> pd.DataFrame:
        work = df[[timestamp_column, target_column]].copy()
        work[timestamp_column] = pd.to_datetime(work[timestamp_column])
        work = work.sort_values(timestamp_column).reset_index(drop=True)
        ts = work[timestamp_column]
        y = work[target_column].astype("float64")
        feats = pd.DataFrame(
            {
                "demand": y,
                "diff_1h": y.diff(1).fillna(0.0),
                "diff_24h": y.diff(24).fillna(0.0),
                "hour_sin": np.sin(2.0 * np.pi * ts.dt.hour / 24.0),
                "hour_cos": np.cos(2.0 * np.pi * ts.dt.hour / 24.0),
                "is_weekend": (ts.dt.dayofweek >= 5).astype("float64"),
            }
        )
        return feats

    def fit(
        self,
        train_df: pd.DataFrame,
        timestamp_column: str = "timestamp",
        target_column: str = "total_consumption",
    ) -> "IsolationForestAnomalyDetector":
        X = self._build_features(train_df, timestamp_column, target_column)
        self.model.fit(X)
        self.fitted = True
        return self

    def detect(
        self,
        df: pd.DataFrame,
        timestamp_column: str = "timestamp",
        target_column: str = "total_consumption",
        source_ref: str = "hourly_aggregate_total.parquet",
    ) -> list[AnomalyRecord]:
        if not self.fitted:
            raise RuntimeError("IsolationForestAnomalyDetector must be fitted on training data first.")
        work = df[[timestamp_column, target_column]].copy()
        work[timestamp_column] = pd.to_datetime(work[timestamp_column])
        work = work.sort_values(timestamp_column).reset_index(drop=True)

        X = self._build_features(work, timestamp_column, target_column)
        preds = self.model.predict(X)  # -1 for outlier, 1 for inlier
        scores = -self.model.decision_function(X)  # higher = more anomalous

        det_ts = datetime.now(timezone.utc).isoformat()
        records: list[AnomalyRecord] = []
        for i in np.where(preds == -1)[0]:
            ts_iso = work.loc[i, timestamp_column].isoformat()
            obs = float(work.loc[i, target_column])
            sc = float(scores[i])
            records.append(
                AnomalyRecord(
                    anomaly_id=_make_anomaly_id("isolation_forest", ts_iso, "ISOLATION_OUTLIER"),
                    timestamp=ts_iso,
                    observed_value=round(obs, 4),
                    expected_value=None,
                    residual=None,
                    anomaly_score=round(sc, 4),
                    anomaly_type="ISOLATION_OUTLIER",
                    severity="HIGH" if sc > 0.1 else "MODERATE",
                    detection_method="isolation_forest",
                    explanation=(
                        f"Multivariate IsolationForest flagged demand={obs:,.1f} kWh "
                        f"(anomaly_score={sc:.4f}) relative to training demand/calendar distribution."
                    ),
                    detection_timestamp=det_ts,
                    source_data_reference=source_ref,
                )
            )
        return records


def summarize_anomalies(records: list[AnomalyRecord]) -> dict[str, Any]:
    """Compute descriptive statistics for detected anomalies (no fabricated supervised metrics)."""
    if not records:
        return {"total_anomalies": 0, "by_type": {}, "by_severity": {}, "by_method": {}}
    df = pd.DataFrame([r.to_dict() for r in records])
    return {
        "total_anomalies": int(len(df)),
        "by_type": {str(k): int(v) for k, v in df["anomaly_type"].value_counts().items()},
        "by_severity": {str(k): int(v) for k, v in df["severity"].value_counts().items()},
        "by_method": {str(k): int(v) for k, v in df["detection_method"].value_counts().items()},
        "note": "Descriptive counts only; UCI dataset has no ground-truth anomaly labels.",
    }
