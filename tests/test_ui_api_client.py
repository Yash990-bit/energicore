"""Unit tests for the EnergiCore Streamlit UI API client."""

from __future__ import annotations

import json

import requests

from energicore.ui.api_client import EnergiCoreAPIClient
from energicore.ui.data_helpers import (
    apply_workload_scenario,
    assess_peak_risk,
    attach_forecast_uncertainty_band,
    compute_live_backtest_comparison,
    compute_local_forecast,
    load_real_benchmark_summary,
    load_synthetic_demo_telemetry,
    summarize_kpis,
)


class _Resp:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> object:
        return self._payload


class _Sess:
    def __init__(self, result: object) -> None:
        self._result = result
        self.last_headers: dict[str, str] = {}
        self.last_url: str = ""

    def request(self, method: str, url: str, headers=None, timeout=None, **kwargs):  # type: ignore[no-untyped-def]
        self.last_headers = dict(headers or {})
        self.last_url = url
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def test_api_client_success_and_auth_header() -> None:
    sess = _Sess(_Resp(200, {"status": "healthy"}))
    client = EnergiCoreAPIClient(base_url="http://localhost:8001/", api_key="demo-key", session=sess)  # type: ignore[arg-type]
    res = client.get_health_detailed()
    assert res["ok"] is True
    assert res["data"]["status"] == "healthy"
    assert sess.last_url == "http://localhost:8001/health/detailed"
    assert sess.last_headers["X-API-Key"] == "demo-key"


def test_api_client_error_and_unreachable() -> None:
    sess_401 = _Sess(_Resp(401, {"detail": "Unauthorized."}))
    client_401 = EnergiCoreAPIClient(base_url="http://localhost:8001", session=sess_401)  # type: ignore[arg-type]
    res_401 = client_401.list_runs()
    assert res_401["ok"] is False
    assert res_401["status_code"] == 401
    assert res_401["error"] == "Unauthorized."

    sess_down = _Sess(requests.ConnectionError("refused"))
    client_down = EnergiCoreAPIClient(base_url="http://localhost:8001", session=sess_down)  # type: ignore[arg-type]
    res_down = client_down.get_health_detailed()
    assert res_down["ok"] is False
    assert res_down["status_code"] == 0
    assert "ConnectionError" in res_down["error"]


def test_ui_data_helpers_synthetic_forecast_and_kpis() -> None:
    df, meta = load_synthetic_demo_telemetry(facility_id="SYNTH_TEST", periods=72)
    assert meta["is_synthetic"] is True
    assert len(df) == 72
    assert "pue_computed" in df.columns
    assert "workload_regime" in df.columns

    fc = compute_local_forecast(df, model_id="seasonal_naive_24h", horizon=12)
    fc_band = attach_forecast_uncertainty_band(df, fc)
    assert len(fc_band) == 12
    assert (fc_band["lower_bound"] >= 0).all()
    assert (fc_band["lower_bound"] <= fc_band["predicted_demand"]).all()
    assert (fc_band["predicted_demand"] <= fc_band["upper_bound"]).all()

    kpis = summarize_kpis(df, fc)
    assert kpis["latest_power_kw"] > 0
    assert kpis["latest_pue"] >= 1.0
    assert len(kpis["power_sparkline"]) == 24
    assert len(kpis["forecast_sparkline"]) == 12

    # Scenario surge increases recent load and triggers elevated/high peak risk
    surged = apply_workload_scenario(df, scenario="+25% GPU Surge")
    assert float(surged["facility_power_kw"].iloc[-1]) > float(df["facility_power_kw"].iloc[-1])
    fc_surge = attach_forecast_uncertainty_band(surged, compute_local_forecast(surged, model_id="seasonal_naive_24h", horizon=12))
    risk = assess_peak_risk(df, fc_surge)
    assert risk["risk_level"] in {"ELEVATED", "HIGH"}
    assert risk["capacity_limit_kw"] > 0

    bench_df, unc_df = load_real_benchmark_summary()
    assert not bench_df.empty
    assert {"UCI LD2011_2014", "OPSD Germany", "EIA-930 ERCOT"}.issubset(set(bench_df["Dataset"]))
    assert not unc_df.empty

    live_bt = compute_live_backtest_comparison(df, horizon=12)
    assert len(live_bt) == 3
    assert set(live_bt["Model"]) == {"seasonal_naive_24h", "moving_average_24h", "naive"}
    assert (live_bt["WAPE (%)"] >= 0).all()


def test_streamlit_app_renders_cleanly_in_offline_synthetic_mode() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4
    assert len(at.tabs) == 4
