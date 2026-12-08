"""Pure Python KPI, synthetic-demo, and chart-preparation helpers for EnergiCore UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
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


def apply_workload_scenario(df: pd.DataFrame, scenario: str = "Normal") -> pd.DataFrame:
    """Apply an explicit what-if workload scenario to the recent telemetry window."""
    if scenario != "+25% GPU Surge" or df.empty:
        return df
    out = df.copy()
    tail_n = min(24, len(out))
    idx = out.index[-tail_n:]
    out.loc[idx, "gpu_utilization"] = (
        pd.to_numeric(out.loc[idx, "gpu_utilization"], errors="coerce") * 1.25
    ).clip(upper=99.0)
    out.loc[idx, "it_power_kw"] = pd.to_numeric(out.loc[idx, "it_power_kw"], errors="coerce") * 1.25
    out.loc[idx, "cooling_power_kw"] = pd.to_numeric(out.loc[idx, "cooling_power_kw"], errors="coerce") * 1.32
    out.loc[idx, "facility_power_kw"] = out.loc[idx, "it_power_kw"] + out.loc[idx, "cooling_power_kw"]
    out["pue_computed"] = compute_safe_pue(out["facility_power_kw"], out["it_power_kw"])
    out["workload_regime"] = _label_workload_regime(out)
    return out


def assess_peak_risk(
    baseline_df: pd.DataFrame,
    fc_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate forecast peak and 90% upper bound against baseline facility capacity threshold."""
    p95 = float(pd.to_numeric(baseline_df["facility_power_kw"], errors="coerce").quantile(0.95))
    capacity_limit_kw = round(p95 * 1.06, 1)

    if fc_df.empty:
        return {
            "capacity_limit_kw": capacity_limit_kw,
            "max_upper_kw": 0.0,
            "forecast_peak_kw": 0.0,
            "peak_timestamp": "",
            "breach_kw": 0.0,
            "risk_level": "NOMINAL",
            "headline": "No forecast horizon loaded",
            "recommended_action": "Run a forecast to evaluate peak-load risk.",
        }

    peak_idx = fc_df["predicted_demand"].idxmax()
    forecast_peak_kw = round(float(fc_df.loc[peak_idx, "predicted_demand"]), 1)
    max_upper_kw = round(float(fc_df["upper_bound"].max()), 1) if "upper_bound" in fc_df else forecast_peak_kw
    peak_ts = str(fc_df.loc[peak_idx, "target_timestamp"])
    breach_kw = round(max_upper_kw - capacity_limit_kw, 1)

    if forecast_peak_kw > capacity_limit_kw:
        risk_level = "HIGH"
        headline = f"Peak overload risk: forecast {forecast_peak_kw:,.1f} kW exceeds {capacity_limit_kw:,.1f} kW limit at {peak_ts}"
        recommended_action = "Defer non-urgent GPU batch jobs out of peak window and pre-cool chiller loop."
    elif max_upper_kw > capacity_limit_kw:
        risk_level = "ELEVATED"
        headline = f"Elevated peak risk: 90% upper bound ({max_upper_kw:,.1f} kW) breaches {capacity_limit_kw:,.1f} kW limit (+{breach_kw:,.1f} kW)"
        recommended_action = "Hold spinning cooling reserve and monitor GPU cluster power ramp."
    else:
        headroom = round(capacity_limit_kw - max_upper_kw, 1)
        risk_level = "NOMINAL"
        headline = f"Within safe envelope: {headroom:,.1f} kW headroom below {capacity_limit_kw:,.1f} kW capacity limit"
        recommended_action = "Normal dispatch; no peak-shaving intervention required."

    return {
        "capacity_limit_kw": capacity_limit_kw,
        "max_upper_kw": max_upper_kw,
        "forecast_peak_kw": forecast_peak_kw,
        "peak_timestamp": peak_ts,
        "breach_kw": breach_kw,
        "risk_level": risk_level,
        "headline": headline,
        "recommended_action": recommended_action,
    }


def load_uci_real_grid_telemetry(
    project_root: Path | None = None,
    periods: int = 168,
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Load real processed UCI system-total hourly demand if available locally."""
    root = project_root or Path(__file__).resolve().parents[3]
    pq_path = root / "data" / "processed" / "hourly_aggregate_total.parquet"
    if not pq_path.exists():
        return None
    raw = pd.read_parquet(pq_path).sort_values("timestamp").tail(periods).reset_index(drop=True)
    power = pd.to_numeric(raw["total_consumption"], errors="coerce")
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw["timestamp"], utc=True).astype(str),
            "facility_id": "UCI_REAL_GRID",
            "facility_power_kw": power,
            "it_power_kw": power * 0.78,
            "cooling_power_kw": power * 0.22,
            "cpu_utilization": 50.0,
            "gpu_utilization": 0.0,
        }
    )
    df["pue_computed"] = 1.0
    df["workload_regime"] = "real_grid"
    meta = {
        "is_synthetic": False,
        "ingestion_report": {
            "source_identifier": "UCI LD2011_2014 (hourly_aggregate_total.parquet)",
            "is_synthetic": False,
            "record_count": int(len(df)),
            "unit": "kWh/h (kW equivalent)",
            "note": "IT/cooling split not present in grid-level dataset; facility_power_kw is actual UCI total_consumption.",
        },
    }
    return df, meta


def load_real_benchmark_summary(project_root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load verified Phase 2 (UCI) and Phase 7 (OPSD, EIA-930) benchmark & uncertainty results from reports/."""
    root = project_root or Path(__file__).resolve().parents[3]
    rows: list[dict[str, Any]] = []

    uci_csv = root / "reports" / "model_comparison" / "model_comparison.csv"
    if uci_csv.exists():
        uci_df = pd.read_csv(uci_csv)
        test_sub = uci_df[uci_df["split"] == "test"]
        for _, r in test_sub.iterrows():
            m_name = str(r["model_name"])
            if m_name in {"timesfm_2p5_200m", "lightgbm_direct", "seasonal_naive_24h", "seasonal_naive_168h", "naive"}:
                rows.append(
                    {
                        "Dataset": "UCI LD2011_2014",
                        "Model": m_name,
                        "Mode": "Zero-Shot" if "timesfm" in m_name else ("Trained" if "lightgbm" in m_name else "Baseline"),
                        "Samples": int(r["n_samples"]),
                        "MAE": round(float(r["mae"]), 2),
                        "Unit": str(r["unit"]),
                        "WAPE (%)": round(float(r["wape_pct"]), 2),
                        "MASE (24h)": None,
                    }
                )

    cross_json = root / "reports" / "phase_7" / "cross_dataset_benchmark.json"
    if cross_json.exists():
        cross = json.loads(cross_json.read_text(encoding="utf-8")).get("datasets", {})
        label_map = {
            "opsd_de_load": "OPSD Germany",
            "eia930_erco_load": "EIA-930 ERCOT",
        }
        for ds_key, ds_label in label_map.items():
            ds_obj = cross.get(ds_key, {})
            for m_name, m_obj in ds_obj.get("models", {}).items():
                tm = m_obj.get("test_metrics", {})
                if not tm:
                    continue
                rows.append(
                    {
                        "Dataset": ds_label,
                        "Model": m_name,
                        "Mode": str(m_obj.get("evaluation_mode", "")),
                        "Samples": int(tm.get("n_samples", 0)),
                        "MAE": round(float(tm.get("mae", 0.0)), 2),
                        "Unit": str(tm.get("unit", "MW")),
                        "WAPE (%)": round(float(tm.get("wape_pct", 0.0)), 2),
                        "MASE (24h)": round(float(tm["mase_24h"]), 4) if tm.get("mase_24h") is not None else None,
                    }
                )

    bench_df = pd.DataFrame(rows)
    if not bench_df.empty:
        bench_df = bench_df.sort_values(["Dataset", "WAPE (%)"]).reset_index(drop=True)

    unc_rows: list[dict[str, Any]] = []
    ext_unc = root / "reports" / "phase_7" / "external_uncertainty_evaluation.json"
    if ext_unc.exists():
        ds_unc = json.loads(ext_unc.read_text(encoding="utf-8")).get("datasets", {})
        for ds_key, models_dict in ds_unc.items():
            for m_name, m_obj in models_dict.items():
                for cov_str, cov_metrics in m_obj.get("overall_by_coverage", {}).items():
                    unc_rows.append(
                        {
                            "Dataset": ds_key,
                            "Model": m_name,
                            "Nominal": cov_str,
                            "PICP": round(float(cov_metrics.get("picp", 0.0)), 4),
                            "Cal Error": round(float(cov_metrics.get("calibration_error", 0.0)), 4),
                            "MPIW": round(float(cov_metrics.get("mpiw", 0.0)), 2),
                            "Unit": str(cov_metrics.get("unit", "MW")),
                        }
                    )

    unc_df = pd.DataFrame(unc_rows)
    return bench_df, unc_df


def compute_live_backtest_comparison(df: pd.DataFrame, horizon: int = 24) -> pd.DataFrame:
    """Run a live holdout backtest on the active telemetry slice across baseline models."""
    work = df.sort_values("timestamp").reset_index(drop=True)
    if len(work) < horizon + 24:
        return pd.DataFrame()

    context = work.iloc[:-horizon].copy()
    actual = work["facility_power_kw"].iloc[-horizon:].to_numpy(dtype=float)
    denom = max(float(np.abs(actual).sum()), 1e-6)

    preds_by_model: dict[str, np.ndarray] = {
        "seasonal_naive_24h": compute_local_forecast(context, model_id="seasonal_naive_24h", horizon=horizon)["predicted_demand"].to_numpy(dtype=float),
        "moving_average_24h": np.full(horizon, float(context["facility_power_kw"].tail(24).mean()), dtype=float),
        "naive": compute_local_forecast(context, model_id="naive", horizon=horizon)["predicted_demand"].to_numpy(dtype=float),
    }

    rows: list[dict[str, Any]] = []
    for model_name, pred in preds_by_model.items():
        err = actual - pred
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        wape = float(100.0 * np.sum(np.abs(err)) / denom)
        rows.append(
            {
                "Model": model_name,
                "MAE (kW)": round(mae, 2),
                "RMSE (kW)": round(rmse, 2),
                "WAPE (%)": round(wape, 2),
                "wape_pct": round(wape, 2),
            }
        )

    return pd.DataFrame(rows).sort_values("wape_pct").reset_index(drop=True)
