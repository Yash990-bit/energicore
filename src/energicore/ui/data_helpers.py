"""Pure Python KPI, synthetic-demo, and chart-preparation helpers for EnergiCore UI."""

from __future__ import annotations

from typing import Any

import pandas as pd

from energicore.forecasting.naive import NaiveForecaster
from energicore.forecasting.seasonal_naive import SeasonalNaiveForecaster
from energicore.telemetry.adapters.synthetic_adapter import SyntheticTelemetryAdapter
from energicore.telemetry.features import compute_safe_pue


def _label_workload_regime(df: pd.DataFrame) -> pd.Series:
    """Assign a human-readable workload regime label per telemetry row."""
    cpu = pd.to_numeric(df.get("cpu_utilization", 0.0), errors="coerce").fillna(0.0)
    gpu = pd.to_numeric(df.get("gpu_utilization", 0.0), errors="coerce").fillna(0.0)
    cool_share = (
        pd.to_numeric(df.get("cooling_power_kw", 0.0), errors="coerce").fillna(0.0)
        / pd.to_numeric(df["facility_power_kw"], errors="coerce").replace(0.0, float("nan"))
    ).fillna(0.0)
    labels: list[str] = []
    for c, g, cs in zip(cpu, gpu, cool_share):
        if g >= 65.0:
            labels.append("gpu_intensive")
        elif cs >= 0.30:
            labels.append("cooling_intensive")
        elif c >= 70.0:
            labels.append("high")
        elif c <= 30.0:
            labels.append("low")
        else:
            labels.append("medium")
    return pd.Series(labels, index=df.index)


def load_synthetic_demo_telemetry(
    facility_id: str = "SYNTHETIC_DC_DEV",
    periods: int = 168,
    base_it_kw: float = 2500.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate explicitly-labelled synthetic facility telemetry for local UI preview."""
    adapter = SyntheticTelemetryAdapter()
    df, ing_rep, q_rep = adapter.generate(
        facility_id=facility_id,
        periods=periods,
        base_it_kw=base_it_kw,
        seed=seed,
    )
    df = df.copy()
    df["pue_computed"] = compute_safe_pue(df["facility_power_kw"], df["it_power_kw"])
    df["workload_regime"] = _label_workload_regime(df)
    meta = {
        "is_synthetic": True,
        "ingestion_report": ing_rep.to_dict(),
        "quality_report": q_rep.to_dict(),
    }
    return df, meta


def compute_local_forecast(
    df: pd.DataFrame,
    model_id: str = "seasonal_naive_24h",
    horizon: int = 24,
) -> pd.DataFrame:
    """Run fast local baseline forecast when the FastAPI backend is offline."""
    work = df.sort_values("timestamp").copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True).dt.tz_convert(None)
    origin_ts = work["timestamp"].iloc[-1]
    forecaster = (
        NaiveForecaster(target_unit="kW")
        if model_id == "naive"
        else SeasonalNaiveForecaster(season_length=24, target_unit="kW")
    )
    return forecaster.predict_horizon(
        history_df=work,
        origin_timestamp=origin_ts,
        horizon=horizon,
        timestamp_column="timestamp",
        target_column="facility_power_kw",
    )


def summarize_kpis(df: pd.DataFrame, fc_df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-row KPI values, 24h deltas, and sparkline series."""
    work = df.sort_values("timestamp").reset_index(drop=True)
    latest = work.iloc[-1]
    prev_idx = max(0, len(work) - 25)
    prev = work.iloc[prev_idx]

    latest_power = float(latest["facility_power_kw"])
    prev_power = float(prev["facility_power_kw"])
    power_delta = round(latest_power - prev_power, 1)

    latest_pue = float(latest.get("pue_computed", compute_safe_pue(work["facility_power_kw"], work["it_power_kw"]).iloc[-1]))
    prev_pue = float(prev.get("pue_computed", compute_safe_pue(work["facility_power_kw"], work["it_power_kw"]).iloc[prev_idx]))
    pue_delta = round(latest_pue - prev_pue, 3)

    latest_it = float(latest.get("it_power_kw", 0.0))
    fc_peak = float(fc_df["predicted_demand"].max()) if not fc_df.empty else latest_power
    peak_delta = round(fc_peak - latest_power, 1)

    regime = str(latest.get("workload_regime", "medium"))
    spark_tail = work.tail(24)

    return {
        "latest_power_kw": round(latest_power, 1),
        "power_delta_kw": power_delta,
        "power_sparkline": [round(float(x), 1) for x in spark_tail["facility_power_kw"].tolist()],
        "latest_pue": round(latest_pue, 3),
        "pue_delta": pue_delta,
        "pue_sparkline": [
            round(float(x), 3)
            for x in (
                spark_tail["pue_computed"].tolist()
                if "pue_computed" in spark_tail
                else [latest_pue] * len(spark_tail)
            )
        ],
        "latest_it_kw": round(latest_it, 1),
        "forecast_peak_kw": round(fc_peak, 1),
        "peak_delta_kw": peak_delta,
        "forecast_sparkline": [round(float(x), 1) for x in fc_df["predicted_demand"].tolist()] if not fc_df.empty else [],
        "workload_regime": regime,
    }


def attach_forecast_uncertainty_band(
    df: pd.DataFrame,
    fc_df: pd.DataFrame,
    z_score: float = 1.645,
) -> pd.DataFrame:
    """Attach empirical 90% spread bounds (lower_bound, upper_bound) based on historical volatility."""
    out = fc_df.copy()
    if out.empty:
        out["lower_bound"] = pd.Series(dtype="float64")
        out["upper_bound"] = pd.Series(dtype="float64")
        return out

    diffs = pd.to_numeric(df["facility_power_kw"], errors="coerce").diff().dropna()
    sigma = float(diffs.std()) if len(diffs) >= 2 else float(pd.to_numeric(df["facility_power_kw"], errors="coerce").std() or 1.0)
    sigma = max(sigma, 1.0)

    horizons = pd.to_numeric(out.get("horizon", pd.Series(range(1, len(out) + 1), index=out.index)), errors="coerce").fillna(1.0)
    half_width = z_score * sigma * (horizons.clip(lower=1.0) ** 0.5)
    preds = pd.to_numeric(out["predicted_demand"], errors="coerce")
    out["lower_bound"] = (preds - half_width).clip(lower=0.0).round(2)
    out["upper_bound"] = (preds + half_width).round(2)
    return out
