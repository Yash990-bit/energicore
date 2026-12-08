"""EnergiCore Operator Dashboard (Streamlit) — Clean Neutral Graphite & Energy Teal UI."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import energicore.ui.data_helpers as _ui_data_helpers  # noqa: E402
from energicore.telemetry.validators import validate_telemetry_dataframe  # noqa: E402
from energicore.ui.api_client import EnergiCoreAPIClient  # noqa: E402

importlib.reload(_ui_data_helpers)
apply_workload_scenario = _ui_data_helpers.apply_workload_scenario
assess_peak_risk = _ui_data_helpers.assess_peak_risk
attach_forecast_uncertainty_band = _ui_data_helpers.attach_forecast_uncertainty_band
compute_local_forecast = _ui_data_helpers.compute_local_forecast
load_real_benchmark_summary = _ui_data_helpers.load_real_benchmark_summary
load_synthetic_demo_telemetry = _ui_data_helpers.load_synthetic_demo_telemetry
load_uci_real_grid_telemetry = _ui_data_helpers.load_uci_real_grid_telemetry
summarize_kpis = _ui_data_helpers.summarize_kpis

st.set_page_config(
    page_title="EnergiCore · Facility Energy Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Black canvas (#09090B) with dark charcoal cards (#141417) and Orange/Yellow accents
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1360px; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #141417;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-radius: 12px !important;
    }
    .ec-header-title {
        font-size: 1.5rem; font-weight: 600; color: #F4F4F5;
        letter-spacing: -0.02em; line-height: 1.25; margin: 0;
    }
    .ec-header-sub {
        font-size: 0.85rem; color: #A1A1AA; margin-top: 0.25rem;
    }
    .ec-status {
        display: inline-flex; align-items: center; gap: 6px; white-space: nowrap;
        padding: 5px 12px; border-radius: 999px; font-size: 0.76rem; font-weight: 500;
        background: #141417; color: #E4E4E7; border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .ec-dot-live { width: 7px; height: 7px; border-radius: 50%; background: #F97316; display: inline-block; }
    .ec-dot-demo { width: 7px; height: 7px; border-radius: 50%; background: #FACC15; display: inline-block; }
    .ec-card-lbl { font-size: 0.82rem; font-weight: 500; color: #A1A1AA; margin-bottom: 0.25rem; }
    .ec-decision {
        padding: 12px 16px; border-radius: 10px; background: #141417;
        border: 1px solid rgba(255, 255, 255, 0.08); margin: 4px 0 12px 0;
    }
    .ec-decision-high { border-left: 4px solid #EF4444; }
    .ec-decision-elevated { border-left: 4px solid #F97316; }
    .ec-decision-nominal { border-left: 4px solid #10B981; }
    .ec-dec-title { font-size: 0.9rem; font-weight: 600; color: #F4F4F5; }
    .ec-dec-sub { font-size: 0.82rem; color: #A1A1AA; margin-top: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)

_FACILITY_LABELS = {
    "Dev facility": "SYNTHETIC_DC_DEV",
    "GPU cluster": "SYNTHETIC_GPU_CLUSTER",
}
if (Path(__file__).resolve().parents[1] / "data" / "processed" / "hourly_aggregate_total.parquet").exists():
    _FACILITY_LABELS["UCI real grid"] = "UCI_REAL_GRID"
_FACILITY_REVERSE = {v: k for k, v in _FACILITY_LABELS.items()}

_MODEL_LABELS = {
    "Seasonal 24h": "seasonal_naive_24h",
    "Naive": "naive",
}
_MODEL_REVERSE = {v: k for k, v in _MODEL_LABELS.items()}


@st.cache_data(ttl=120, show_spinner=False)
def _cached_telemetry(facility_id: str, sim_tick: int = 0) -> tuple[pd.DataFrame, dict]:
    if facility_id == "UCI_REAL_GRID":
        loaded = load_uci_real_grid_telemetry(periods=168)
        if loaded is not None:
            return loaded
    base_seed = 42 if facility_id == "SYNTHETIC_DC_DEV" else 99
    base_kw = 2500.0 if facility_id == "SYNTHETIC_DC_DEV" else 4200.0
    return load_synthetic_demo_telemetry(
        facility_id=facility_id,
        periods=168,
        base_it_kw=base_kw,
        seed=base_seed + sim_tick,
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_benchmarks() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_real_benchmark_summary()


@st.cache_data(ttl=120, show_spinner=False)
def _cached_local_forecast(facility_id: str, model_id: str, horizon: int, sim_tick: int = 0) -> pd.DataFrame:
    df, _ = _cached_telemetry(facility_id, sim_tick=sim_tick)
    return compute_local_forecast(df, model_id=model_id, horizon=horizon)


@st.cache_data(ttl=15, show_spinner=False)
def _cached_health(api_url: str, api_key: str) -> dict:
    return EnergiCoreAPIClient(base_url=api_url, api_key=api_key or None, timeout_seconds=1.5).get_health_detailed()


# Initialize widget session_state once from URL query params (prevents segmented_control flicker)
qp = st.query_params
default_facility = qp.get("facility_id", "SYNTHETIC_DC_DEV")
if default_facility not in _FACILITY_REVERSE:
    default_facility = "SYNTHETIC_DC_DEV"
default_model = qp.get("model_id", "seasonal_naive_24h")
if default_model not in _MODEL_REVERSE:
    default_model = "seasonal_naive_24h"
default_horizon = int(qp.get("horizon", "24")) if str(qp.get("horizon", "24")).isdigit() else 24
if default_horizon not in {6, 12, 24}:
    default_horizon = 24
default_window = qp.get("window", "96h")
if default_window not in {"48h", "96h", "168h"}:
    default_window = "96h"
default_scenario = qp.get("scenario", "Normal")
if default_scenario not in {"Normal", "+25% GPU Surge"}:
    default_scenario = "Normal"

st.session_state.setdefault("ctrl_facility", _FACILITY_REVERSE[default_facility])
st.session_state.setdefault("ctrl_model", _MODEL_REVERSE[default_model])
st.session_state.setdefault("ctrl_scenario", default_scenario)
st.session_state.setdefault("ctrl_horizon", f"{default_horizon}h")
st.session_state.setdefault("ctrl_window", default_window)

if "api_url" not in st.session_state:
    st.session_state["api_url"] = os.environ.get("ENERGICORE_API_URL", "http://127.0.0.1:8001")
if "api_key" not in st.session_state:
    st.session_state["api_key"] = ""
if "sim_tick" not in st.session_state:
    st.session_state["sim_tick"] = 0

# Quiet Executive Header
h_left, h_right = st.columns([2.7, 2.3], vertical_alignment="center")
with h_left:
    st.markdown('<h1 class="ec-header-title">EnergiCore</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ec-header-sub">Facility energy intelligence · Synthetic benchmark (600 MW target application)</div>',
        unsafe_allow_html=True,
    )
with h_right:
    c_stat, c_sim, c_ask, c_cfg = st.columns([1.35, 0.8, 0.85, 0.65], vertical_alignment="center")
    with c_sim:
        if st.button("Refresh", use_container_width=True):
            st.session_state["sim_tick"] += 1
    with c_ask:
        ask_clicked = st.button("Insights", use_container_width=True)
    with c_cfg:
        with st.popover("API", use_container_width=True):
            st.session_state["api_url"] = st.text_input("FastAPI URL", value=st.session_state["api_url"])
            st.session_state["api_key"] = st.text_input("API key", value=st.session_state["api_key"], type="password")

client = EnergiCoreAPIClient(
    base_url=st.session_state["api_url"],
    api_key=st.session_state["api_key"] or None,
)
health_res = _cached_health(st.session_state["api_url"], st.session_state["api_key"])

with h_right:
    with c_stat:
        if health_res["ok"]:
            badge = '<span class="ec-status"><span class="ec-dot-live"></span>API connected</span>'
        else:
            badge = '<span class="ec-status"><span class="ec-dot-demo"></span>Local synthetic</span>'
        st.markdown(f'<div style="text-align:right;">{badge}</div>', unsafe_allow_html=True)

# Sleek single-row filter bar with stable widget keys (prevents click glitch/flicker)
with st.container(border=True):
    f1, f2, f3, f4, f5 = st.columns([1.3, 1.1, 1.3, 1.1, 1.2])
    with f1:
        fac_label = st.selectbox(
            "Facility",
            options=list(_FACILITY_LABELS.keys()),
            key="ctrl_facility",
        )
        facility_id = _FACILITY_LABELS[fac_label]
    with f2:
        mod_label = st.selectbox(
            "Model",
            options=list(_MODEL_LABELS.keys()),
            key="ctrl_model",
        )
        model_id = _MODEL_LABELS[mod_label]
    with f3:
        scenario = st.selectbox(
            "Scenario",
            options=["Normal", "+25% GPU Surge"],
            key="ctrl_scenario",
        )
    with f4:
        horizon_str = st.segmented_control(
            "Horizon",
            options=["6h", "12h", "24h"],
            key="ctrl_horizon",
        ) or "24h"
        horizon = int(horizon_str.rstrip("h"))
    with f5:
        history_window = st.segmented_control(
            "Window",
            options=["48h", "96h", "168h"],
            key="ctrl_window",
        ) or "96h"

for _qp_k, _qp_v in (
    ("facility_id", facility_id),
    ("model_id", model_id),
    ("horizon", str(horizon)),
    ("window", history_window),
    ("scenario", scenario),
):
    if st.query_params.get(_qp_k) != _qp_v:
        st.query_params[_qp_k] = _qp_v

# Load cached telemetry, apply what-if scenario, & compute forecast
window_hours = int(history_window.rstrip("h"))
sim_tick = int(st.session_state["sim_tick"])
base_tel_df, tel_meta = _cached_telemetry(facility_id, sim_tick=sim_tick)
tel_df = apply_workload_scenario(base_tel_df, scenario=scenario)

if health_res["ok"]:
    records_payload = [
        {
            "timestamp": str(row["timestamp"]),
            "facility_id": str(row["facility_id"]),
            "facility_power_kw": float(row["facility_power_kw"]),
            "it_power_kw": float(row["it_power_kw"]),
            "cooling_power_kw": float(row["cooling_power_kw"]),
            "cpu_utilization": float(row["cpu_utilization"]),
            "gpu_utilization": float(row["gpu_utilization"]),
            "declared_power_unit": "kW",
        }
        for _, row in tel_df.tail(72).iterrows()
    ]
    api_fc = client.run_telemetry_forecast(
        {
            "facility_id": facility_id,
            "forecast_origin": str(tel_df["timestamp"].iloc[-1]),
            "horizon": horizon,
            "model_id": model_id,
            "declared_power_unit": "kW",
            "records": records_payload,
        }
    )
    fc_df = pd.DataFrame(api_fc["data"]["forecasts"]) if api_fc["ok"] else compute_local_forecast(tel_df, model_id=model_id, horizon=horizon)
else:
    fc_df = (
        _cached_local_forecast(facility_id, model_id, horizon, sim_tick=sim_tick)
        if scenario == "Normal"
        else compute_local_forecast(tel_df, model_id=model_id, horizon=horizon)
    )

fc_df = attach_forecast_uncertainty_band(tel_df, fc_df)
kpis = summarize_kpis(tel_df, fc_df)
risk = assess_peak_risk(base_tel_df, fc_df)


@st.dialog("Operational Energy Advisor", width="large")
def _open_insights() -> None:
    latest_row = tel_df.iloc[-1]
    cool_kw = float(latest_row.get("cooling_power_kw", 0.0))
    cool_share = (cool_kw / max(kpis["latest_power_kw"], 1.0)) * 100.0
    gpu_pct = float(latest_row.get("gpu_utilization", 0.0))

    st.markdown(
        f"- **Latest facility load:** `{kpis['latest_power_kw']:,.1f} kW` (`{kpis['power_delta_kw']:+.1f} kW` vs 24h ago)\n"
        f"- **PUE / Cooling share:** `{kpis['latest_pue']:.3f}` (`{cool_share:.1f}%` cooling overhead)\n"
        f"- **Forecast peak ({horizon}h):** `{kpis['forecast_peak_kw']:,.1f} kW` using `{mod_label}`\n"
        f"- **Workload regime:** `{kpis['workload_regime']}` (GPU `{gpu_pct:.1f}%`, `is_synthetic=True`)"
    )

    recommendations: list[str] = []
    if kpis["latest_pue"] >= 1.35:
        recommendations.append(
            f"**Cooling optimization:** PUE is `{kpis['latest_pue']:.3f}` (`{cool_share:.1f}%` cooling share). Review chiller staging, economizer damper thresholds, and hot-aisle containment."
        )
    else:
        recommendations.append(
            f"**Cooling efficiency healthy:** PUE `{kpis['latest_pue']:.3f}` is within efficient operating range (`{cool_share:.1f}%` cooling overhead)."
        )
    if kpis["peak_delta_kw"] > 0:
        recommendations.append(
            f"**Peak-load preparation:** Next {horizon}h peak (`{kpis['forecast_peak_kw']:,.1f} kW`) is `+{kpis['peak_delta_kw']:,.1f} kW` above current load. Consider shifting deferrable batch jobs off-peak."
        )
    if gpu_pct >= 65.0:
        recommendations.append(
            f"**High GPU density (`{gpu_pct:.1f}%`):** Monitor rack-level thermal headroom and verify liquid/CRAC cooling reserve."
        )
    st.markdown("**Actionable Recommendations**")
    for rec in recommendations:
        st.info(rec)

    prompt = st.text_input("Ask about current telemetry", placeholder="Ask about PUE, cooling, peak forecast, or GPU load")
    if prompt:
        q = prompt.lower()
        if "pue" in q or "cool" in q:
            st.success(f"PUE is {kpis['latest_pue']:.3f} with {cool_share:.1f}% ({cool_kw:,.1f} kW) cooling overhead.")
        elif "peak" in q or "forecast" in q:
            st.success(f"Predicted {horizon}h peak demand is {kpis['forecast_peak_kw']:,.1f} kW ({kpis['peak_delta_kw']:+.1f} kW vs current).")
        else:
            st.success(f"{fac_label} is in {kpis['workload_regime']} regime at {kpis['latest_power_kw']:,.1f} kW (GPU {gpu_pct:.1f}%).")


if ask_clicked:
    _open_insights()

tab_overview, tab_predict, tab_bench, tab_ingest, tab_ops = st.tabs(
    ["Overview", "Custom Predict", "Model Benchmarks", "Telemetry validation", "Operations"]
)

with tab_overview:
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.markdown('<div class="ec-card-lbl">Facility power</div>', unsafe_allow_html=True)
            st.metric(
                label="Facility power",
                value=f"{kpis['latest_power_kw']:,.1f} kW",
                delta=f"{kpis['power_delta_kw']:+.1f} kW vs 24h",
                chart_data=kpis["power_sparkline"],
                chart_type="area",
                label_visibility="collapsed",
            )
    with k2:
        with st.container(border=True):
            st.markdown('<div class="ec-card-lbl">Power usage effectiveness</div>', unsafe_allow_html=True)
            st.metric(
                label="PUE",
                value=f"{kpis['latest_pue']:.3f}",
                delta=f"{kpis['pue_delta']:+.3f} vs 24h",
                delta_color="inverse",
                chart_data=kpis["pue_sparkline"],
                chart_type="line",
                label_visibility="collapsed",
            )
    with k3:
        with st.container(border=True):
            st.markdown(f'<div class="ec-card-lbl">{horizon}h forecast peak</div>', unsafe_allow_html=True)
            st.metric(
                label="Forecast peak",
                value=f"{kpis['forecast_peak_kw']:,.1f} kW",
                delta=f"{kpis['peak_delta_kw']:+.1f} kW vs now",
                chart_data=kpis["forecast_sparkline"],
                chart_type="line",
                label_visibility="collapsed",
            )
    with k4:
        with st.container(border=True):
            st.markdown('<div class="ec-card-lbl">IT load & regime</div>', unsafe_allow_html=True)
            st.metric(
                label="IT load",
                value=f"{kpis['latest_it_kw']:,.1f} kW",
                delta=f"Regime: {kpis['workload_regime']}",
                delta_color="off",
                label_visibility="collapsed",
            )

    risk_cls = {
        "HIGH": "ec-decision-high",
        "ELEVATED": "ec-decision-elevated",
    }.get(risk["risk_level"], "ec-decision-nominal")
    st.markdown(
        f'<div class="ec-decision {risk_cls}">'
        f'<div class="ec-dec-title">[{risk["risk_level"]}] {risk["headline"]}</div>'
        f'<div class="ec-dec-sub">Recommended action: {risk["recommended_action"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns([2, 1])
    with c_left:
        with st.container(border=True):
            ch_hdr, ch_pop = st.columns([4, 1], vertical_alignment="center")
            ch_hdr.markdown("#### Load & horizon forecast")
            with ch_pop:
                with st.popover("Provenance", use_container_width=True):
                    st.json(tel_meta["ingestion_report"])
            hist_view = tel_df.tail(window_hours).copy()
            hist_view["ts"] = pd.to_datetime(hist_view["timestamp"], utc=True)
            hist_melt = hist_view[["ts", "facility_power_kw", "it_power_kw"]].melt(
                id_vars="ts", var_name="Series", value_name="Power_kW"
            )
            hist_melt["Series"] = hist_melt["Series"].map(
                {"facility_power_kw": "Facility power", "it_power_kw": "IT power"}
            )
            fc_plot = fc_df.copy()
            fc_plot["ts"] = pd.to_datetime(fc_plot["target_timestamp"], utc=True)
            fc_band = fc_plot[["ts", "lower_bound", "upper_bound", "predicted_demand"]].copy()
            fc_plot["Series"] = f"Forecast ({mod_label})"
            fc_plot = fc_plot.rename(columns={"predicted_demand": "Power_kW"})[["ts", "Series", "Power_kW"]]
            combined = pd.concat([hist_melt, fc_plot], ignore_index=True)

            band_layer = (
                alt.Chart(fc_band)
                .mark_area(opacity=0.22, color="#FACC15")
                .encode(
                    x=alt.X("ts:T", title=None),
                    y=alt.Y("lower_bound:Q", title="Power (kW)"),
                    y2="upper_bound:Q",
                    tooltip=[
                        "ts:T",
                        alt.Tooltip("lower_bound:Q", title="90% Lower (kW)", format=",.1f"),
                        alt.Tooltip("predicted_demand:Q", title="Forecast (kW)", format=",.1f"),
                        alt.Tooltip("upper_bound:Q", title="90% Upper (kW)", format=",.1f"),
                    ],
                )
            )
            line_layer = (
                alt.Chart(combined)
                .mark_line(strokeWidth=2.2)
                .encode(
                    x=alt.X("ts:T", title=None, axis=alt.Axis(grid=False, domainColor="#27272A", labelColor="#A1A1AA")),
                    y=alt.Y("Power_kW:Q", title="Power (kW)", scale=alt.Scale(zero=False), axis=alt.Axis(gridColor="#27272A", domainColor="#27272A", labelColor="#A1A1AA", titleColor="#D4D4D8")),
                    color=alt.Color(
                        "Series:N",
                        scale=alt.Scale(
                            domain=["Facility power", "IT power", f"Forecast ({mod_label})"],
                            range=["#F97316", "#94A3B8", "#FACC15"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None, labelColor="#E4E4E7"),
                    ),
                    tooltip=["ts:T", "Series:N", alt.Tooltip("Power_kW:Q", format=",.1f")],
                )
            )
            cap_df = pd.DataFrame([{"limit_kw": risk["capacity_limit_kw"], "label": f"Capacity limit ({risk['capacity_limit_kw']:,.0f} kW)"}])
            limit_layer = (
                alt.Chart(cap_df)
                .mark_rule(color="#EF4444", strokeDash=[6, 4], strokeWidth=1.6)
                .encode(
                    y=alt.Y("limit_kw:Q"),
                    tooltip=[alt.Tooltip("label:N", title="Threshold")],
                )
            )
            chart = (band_layer + line_layer + limit_layer).properties(height=320).configure_view(strokeWidth=0)
            st.altair_chart(chart, use_container_width=True)

    with c_right:
        with st.container(border=True):
            st.markdown("#### Workload utilization")
            util_view = tel_df.tail(window_hours).copy()
            util_view["ts"] = pd.to_datetime(util_view["timestamp"], utc=True)
            util_melt = util_view[["ts", "cpu_utilization", "gpu_utilization"]].melt(
                id_vars="ts", var_name="Resource", value_name="Pct"
            )
            util_melt["Resource"] = util_melt["Resource"].map({"cpu_utilization": "CPU %", "gpu_utilization": "GPU %"})
            util_chart = (
                alt.Chart(util_melt)
                .mark_area(opacity=0.22, line={"strokeWidth": 2})
                .encode(
                    x=alt.X("ts:T", title=None, axis=alt.Axis(grid=False, domainColor="#27272A", labelColor="#A1A1AA")),
                    y=alt.Y("Pct:Q", title="Utilization %", scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(gridColor="#27272A", domainColor="#27272A", labelColor="#A1A1AA", titleColor="#D4D4D8")),
                    color=alt.Color(
                        "Resource:N",
                        scale=alt.Scale(domain=["CPU %", "GPU %"], range=["#FACC15", "#F97316"]),
                        legend=alt.Legend(orient="bottom", title=None, labelColor="#E4E4E7"),
                    ),
                    tooltip=["ts:T", "Resource:N", alt.Tooltip("Pct:Q", format=".1f")],
                )
                .properties(height=320)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(util_chart, use_container_width=True)

with tab_predict:
    with st.container(border=True):
        st.markdown("#### Interactive Facility Load Predictor")
        st.caption("Configure your facility parameters and click Run Prediction to forecast next 6–24h demand and peak-overload risk.")
        p1, p2, p3 = st.columns(3)
        with p1:
            pred_it_kw = st.number_input("IT Load (kW)", min_value=100.0, max_value=600000.0, value=2500.0, step=100.0)
            pred_pue = st.slider("Target PUE", min_value=1.05, max_value=2.00, value=1.28, step=0.01)
        with p2:
            pred_cpu = st.slider("CPU Utilization (%)", min_value=0, max_value=100, value=55)
            pred_gpu = st.slider("GPU Utilization (%)", min_value=0, max_value=100, value=65)
        with p3:
            pred_cap_kw = st.number_input("Capacity Limit (kW)", min_value=100.0, max_value=700000.0, value=3800.0, step=100.0)
            pred_model = st.segmented_control("Predictor Model", options=["Seasonal 24h", "Naive"], default="Seasonal 24h") or "Seasonal 24h"
            pred_horizon_str = st.segmented_control("Predict Horizon", options=["6h", "12h", "24h"], default="24h") or "24h"
            pred_horizon = int(pred_horizon_str.rstrip("h"))

        run_pred_btn = st.button("Run Prediction", type="primary")

    if run_pred_btn or "custom_pred_fc" in st.session_state:
        if run_pred_btn:
            custom_df, _ = load_synthetic_demo_telemetry(
                facility_id="CUSTOM_FACILITY",
                periods=72,
                base_it_kw=float(pred_it_kw),
                seed=7,
            )
            # Scale recent telemetry to match user's exact IT load, PUE, CPU & GPU inputs
            scale_factor = float(pred_it_kw) / max(float(custom_df["it_power_kw"].iloc[-1]), 1.0)
            custom_df["it_power_kw"] = custom_df["it_power_kw"] * scale_factor
            custom_df["facility_power_kw"] = custom_df["it_power_kw"] * float(pred_pue)
            custom_df["cooling_power_kw"] = custom_df["facility_power_kw"] - custom_df["it_power_kw"]
            custom_df["cpu_utilization"] = float(pred_cpu)
            custom_df["gpu_utilization"] = float(pred_gpu)
            m_key = _MODEL_LABELS.get(pred_model, "seasonal_naive_24h")
            c_fc = compute_local_forecast(custom_df, model_id=m_key, horizon=pred_horizon)
            c_fc = attach_forecast_uncertainty_band(custom_df, c_fc)
            st.session_state["custom_pred_hist"] = custom_df
            st.session_state["custom_pred_fc"] = c_fc
            st.session_state["custom_pred_cap"] = float(pred_cap_kw)
            st.session_state["custom_pred_model"] = pred_model

        c_hist = st.session_state["custom_pred_hist"]
        c_fc = st.session_state["custom_pred_fc"]
        c_cap = st.session_state["custom_pred_cap"]
        c_mod = st.session_state["custom_pred_model"]

        c_peak = float(c_fc["predicted_demand"].max())
        c_upper = float(c_fc["upper_bound"].max())
        c_now = float(c_hist["facility_power_kw"].iloc[-1])

        if c_peak > c_cap:
            st.error(f"[HIGH RISK] Predicted peak {c_peak:,.1f} kW exceeds your {c_cap:,.1f} kW capacity limit. Defer batch jobs or increase cooling reserve.")
        elif c_upper > c_cap:
            st.warning(f"[ELEVATED RISK] 90% upper bound ({c_upper:,.1f} kW) exceeds {c_cap:,.1f} kW limit. Monitor GPU power ramp.")
        else:
            st.success(f"[NOMINAL] Predicted peak {c_peak:,.1f} kW is safely below {c_cap:,.1f} kW limit ({c_cap - c_upper:,.1f} kW headroom).")

        pm1, pm2, pm3 = st.columns(3)
        pm1.metric("Current Facility Load", f"{c_now:,.1f} kW")
        pm2.metric("Predicted Peak", f"{c_peak:,.1f} kW", f"{c_peak - c_now:+.1f} kW")
        pm3.metric("90% Upper Bound", f"{c_upper:,.1f} kW", f"Limit: {c_cap:,.0f} kW")

        with st.container(border=True):
            st.markdown(f"#### Custom Prediction ({c_mod})")
            p_plot = c_fc.copy()
            p_plot["ts"] = pd.to_datetime(p_plot["target_timestamp"], utc=True)
            p_band = alt.Chart(p_plot).mark_area(opacity=0.22, color="#FACC15").encode(
                x=alt.X("ts:T", title="UTC Timestamp"),
                y=alt.Y("lower_bound:Q", title="Power (kW)"),
                y2="upper_bound:Q",
            )
            p_line = alt.Chart(p_plot).mark_line(color="#F97316", strokeWidth=2.4).encode(
                x=alt.X("ts:T", title=None, axis=alt.Axis(grid=False, domainColor="#27272A", labelColor="#A1A1AA")),
                y=alt.Y("predicted_demand:Q", title="Predicted Power (kW)", scale=alt.Scale(zero=False), axis=alt.Axis(gridColor="#27272A", domainColor="#27272A", labelColor="#A1A1AA", titleColor="#D4D4D8")),
                tooltip=["ts:T", alt.Tooltip("predicted_demand:Q", title="Forecast (kW)", format=",.1f"), alt.Tooltip("upper_bound:Q", title="90% Upper", format=",.1f")],
            )
            p_rule = alt.Chart(pd.DataFrame([{"cap": c_cap}])).mark_rule(color="#EF4444", strokeDash=[6, 4], strokeWidth=1.6).encode(y="cap:Q")
            st.altair_chart((p_band + p_line + p_rule).properties(height=280).configure_view(strokeWidth=0), use_container_width=True)
            st.dataframe(c_fc[["target_timestamp", "horizon", "predicted_demand", "lower_bound", "upper_bound"]], use_container_width=True, hide_index=True)

with tab_bench:
    bench_df, unc_df = _cached_benchmarks()
    if bench_df.empty:
        st.info("No saved benchmark reports found under `reports/`.")
    else:
        st.markdown("#### Verified Cross-Dataset Forecasting Benchmarks (Real Public Grids)")
        st.caption("Evaluated with chronological splits, 24h horizon gaps, and isolated TimesFM 2.5 subprocess execution.")

        b1, b2, b3 = st.columns(3)
        uci_best = bench_df[bench_df["Dataset"] == "UCI LD2011_2014"].head(1)
        opsd_best = bench_df[bench_df["Dataset"] == "OPSD Germany"].head(1)
        erco_best = bench_df[bench_df["Dataset"] == "EIA-930 ERCOT"].head(1)
        with b1:
            with st.container(border=True):
                st.markdown('<div class="ec-card-lbl">UCI LD2011_2014 (5,256 test hrs)</div>', unsafe_allow_html=True)
                if not uci_best.empty:
                    st.metric("Best WAPE", f"{uci_best['WAPE (%)'].iloc[0]:.2f}%", f"{uci_best['Model'].iloc[0]}")
        with b2:
            with st.container(border=True):
                st.markdown('<div class="ec-card-lbl">OPSD Germany (7,536 test hrs)</div>', unsafe_allow_html=True)
                if not opsd_best.empty:
                    st.metric("Best WAPE", f"{opsd_best['WAPE (%)'].iloc[0]:.2f}%", f"{opsd_best['Model'].iloc[0]}")
        with b3:
            with st.container(border=True):
                st.markdown('<div class="ec-card-lbl">EIA-930 ERCOT (2,592 test hrs)</div>', unsafe_allow_html=True)
                if not erco_best.empty:
                    st.metric("Best WAPE", f"{erco_best['WAPE (%)'].iloc[0]:.2f}%", f"{erco_best['Model'].iloc[0]}")

        with st.container(border=True):
            st.markdown("#### WAPE (%) Comparison Across Models & Real Datasets (Lower is Better)")
            bar_df = bench_df[bench_df["Model"].isin(["lightgbm_direct", "timesfm_2p5_200m", "seasonal_naive_24h", "seasonal_naive_168h"])].copy()
            bar_chart = (
                alt.Chart(bar_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("WAPE (%):Q", title="WAPE (%)", axis=alt.Axis(gridColor="#27272A", domainColor="#27272A", labelColor="#A1A1AA", titleColor="#D4D4D8")),
                    y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelColor="#E4E4E7", domainColor="#27272A")),
                    color=alt.Color(
                        "Dataset:N",
                        scale=alt.Scale(
                            domain=["UCI LD2011_2014", "OPSD Germany", "EIA-930 ERCOT"],
                            range=["#F97316", "#FACC15", "#94A3B8"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None, labelColor="#E4E4E7"),
                    ),
                    yOffset="Dataset:N",
                    tooltip=["Dataset:N", "Model:N", "Mode:N", "MAE:Q", "Unit:N", "WAPE (%):Q", "MASE (24h):Q"],
                )
                .properties(height=260)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(bar_chart, use_container_width=True)

        bc1, bc2 = st.columns([1.3, 1.0])
        with bc1:
            with st.container(border=True):
                st.markdown("**Full Benchmark Results (`reports/`)**")
                st.dataframe(bench_df, use_container_width=True, hide_index=True)
        with bc2:
            with st.container(border=True):
                st.markdown("**Conformal Uncertainty Calibration**")
                if not unc_df.empty:
                    st.dataframe(unc_df, use_container_width=True, hide_index=True)
                else:
                    st.caption("No external uncertainty report found.")

with tab_ingest:
    with st.container(border=True):
        st.markdown("#### Validate facility telemetry CSV")
        c_u1, c_u2, c_u3 = st.columns(3)
        with c_u1:
            val_mode = st.segmented_control("Validation mode", options=["strict", "permissive"], default="strict") or "strict"
        with c_u2:
            declared_unit = st.segmented_control("Declared unit", options=["kW", "MW"], default="kW") or "kW"
        with c_u3:
            tz_choice = st.selectbox(
                "Source timezone",
                options=["UTC", "Europe/Berlin", "America/Chicago", "America/New_York", "Asia/Kolkata", "Asia/Tokyo", "Custom..."],
                index=0,
            )
            src_tz = st.text_input("Custom IANA timezone", value="UTC") if tz_choice == "Custom..." else tz_choice

        uploaded = st.file_uploader("Upload telemetry CSV", type=["csv"])
        if uploaded is not None:
            raw_csv = pd.read_csv(uploaded)
            st.write(f"Loaded **{len(raw_csv)}** rows from `{uploaded.name}`.")
            if health_res["ok"]:
                records = raw_csv.head(10000).to_dict(orient="records")
                val_res = client.validate_telemetry(
                    {
                        "facility_id": facility_id,
                        "declared_power_unit": declared_unit,
                        "expected_power_unit": "kW",
                        "source_timezone": src_tz,
                        "mode": val_mode,
                        "records": records,
                    }
                )
                if val_res["ok"]:
                    st.success("Validated via FastAPI /telemetry/validate.")
                    st.json(val_res["data"])
                else:
                    st.error(f"Validation failed ({val_res['status_code']}): {val_res['error']}")
            else:
                try:
                    acc, rej, warns, errs = validate_telemetry_dataframe(
                        raw_csv,
                        expected_power_unit="kW",
                        declared_power_unit=declared_unit,
                        mode=val_mode,
                    )
                    st.success(f"Local validation complete: {len(acc)} accepted, {len(rej)} rejected.")
                    if warns:
                        st.warning("; ".join(warns))
                    if errs:
                        st.error("; ".join(errs))
                    if len(acc) >= 2 and st.button("Predict on uploaded CSV"):
                        up_fc = compute_local_forecast(
                            acc.rename(columns={"facility_power_kw": "facility_power_kw"}),
                            model_id=model_id,
                            horizon=horizon,
                        )
                        up_fc = attach_forecast_uncertainty_band(acc, up_fc)
                        st.dataframe(up_fc, use_container_width=True, hide_index=True)
                except ValueError as exc:
                    st.error(f"Validation error: {exc}")

with tab_ops:
    if not health_res["ok"]:
        st.info("Start FastAPI (`uvicorn energicore.api.app:app --port 8001`) to inspect live /ops/forecasts/runs, /energy/alerts, /ops/drift/events, and /ops/decisions/history.")
    else:
        act_c1, act_c2 = st.columns([1.2, 3.8], vertical_alignment="center")
        with act_c1:
            if st.button("Trigger live grid forecast", use_container_width=True):
                trigger_res = client.run_ops_forecast({"model_id": model_id, "horizon": horizon, "trigger_mode": "manual"})
                if trigger_res["ok"]:
                    st.success(f"Run completed: {trigger_res['data']['run']['run_id']}")
                else:
                    st.error(f"{trigger_res['status_code']}: {trigger_res['error']}")
        with act_c2:
            st.caption("Triggers POST /ops/forecasts/run on the real UCI hourly dataset and records provenance in forecast_runs.json.")

        r_col, a_col = st.columns(2)
        with r_col:
            with st.container(border=True):
                st.markdown("**Recent forecast runs**")
                runs_res = client.list_runs(limit=15)
                if runs_res["ok"]:
                    runs_list = runs_res["data"] if isinstance(runs_res["data"], list) else runs_res["data"].get("runs", [])
                    st.dataframe(pd.DataFrame(runs_list), use_container_width=True, hide_index=True)
                else:
                    st.error(str(runs_res["error"]))
        with a_col:
            with st.container(border=True):
                st.markdown("**Active alerts & drift**")
                alerts_res = client.list_alerts(limit=15)
                drift_res = client.list_drift(limit=15)
                if alerts_res["ok"]:
                    alerts_list = alerts_res["data"] if isinstance(alerts_res["data"], list) else alerts_res["data"].get("alerts", [])
                    st.dataframe(pd.DataFrame(alerts_list), use_container_width=True, hide_index=True)
                else:
                    st.caption(f"Alerts unavailable: {alerts_res['error']}")
                if drift_res["ok"]:
                    drift_list = drift_res["data"] if isinstance(drift_res["data"], list) else drift_res["data"].get("events", [])
                    st.dataframe(pd.DataFrame(drift_list), use_container_width=True, hide_index=True)
                else:
                    st.caption(f"Drift unavailable: {drift_res['error']}")

        with st.container(border=True):
            st.markdown("**Decision reviews**")
            rev_res = client.list_reviews(limit=15)
            if rev_res["ok"]:
                reviews = rev_res["data"] if isinstance(rev_res["data"], list) else rev_res["data"].get("reviews", [])
                st.dataframe(pd.DataFrame(reviews), use_container_width=True, hide_index=True)
                if reviews:
                    rev_ids = [r["review_id"] for r in reviews if isinstance(r, dict) and "review_id" in r]
                    if rev_ids:
                        with st.form("review_action_form"):
                            sel_id = st.selectbox("Review ID", options=rev_ids)
                            action = st.selectbox("Action", options=["approve", "reject"])
                            op_id = st.text_input("Operator ID", value="operator_ui")
                            notes = st.text_input("Notes", value="")
                            if st.form_submit_button("Submit review action"):
                                act_res = client.submit_review_action(sel_id, action, op_id, notes)
                                if act_res["ok"]:
                                    st.success("Review updated.")
                                else:
                                    st.error(str(act_res["error"]))
            else:
                st.caption(f"Reviews unavailable: {rev_res['error']}")
