"""Lightweight HTTP client connecting the EnergiCore Streamlit UI to the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import requests


class EnergiCoreAPIClient:
    """Typed REST client for EnergiCore FastAPI endpoints with safe error handling."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 15.0,
        session: requests.Session | None = None,
    ) -> None:
        raw_url = base_url or os.environ.get("ENERGICORE_API_URL", "http://127.0.0.1:8000")
        self.base_url = raw_url.rstrip("/")
        self.api_key = (api_key or os.environ.get("ENERGICORE_API_KEY", "")).strip() or None
        self.timeout_seconds = float(timeout_seconds)
        self._session = session

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        owns_session = self._session is None
        sess = requests.Session() if owns_session else self._session
        assert sess is not None
        try:
            resp = sess.request(
                method,
                url,
                headers=self._headers(),
                timeout=self.timeout_seconds,
                **kwargs,
            )
            try:
                body = resp.json()
            except ValueError:
                body = {"detail": resp.text[:300]}
            if resp.status_code >= 400:
                return {"ok": False, "status_code": resp.status_code, "error": body.get("detail", body)}
            return {"ok": True, "status_code": resp.status_code, "data": body}
        except requests.RequestException as exc:
            return {"ok": False, "status_code": 0, "error": f"API unreachable: {type(exc).__name__}"}
        finally:
            if owns_session:
                sess.close()

    def get_health_detailed(self) -> dict[str, Any]:
        return self._request("GET", "/health/detailed")

    def validate_telemetry(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/telemetry/validate", json=payload)

    def run_telemetry_forecast(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/telemetry/forecast", json=payload)

    def list_runs(self, limit: int = 25) -> dict[str, Any]:
        return self._request("GET", "/ops/forecasts/runs", params={"limit": limit})

    def run_ops_forecast(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/ops/forecasts/run", json=payload)

    def get_energy_intelligence(self, horizon: int = 24) -> dict[str, Any]:
        return self._request("GET", "/energy/intelligence", params={"horizon": horizon})

    def list_alerts(self, limit: int = 25) -> dict[str, Any]:
        return self._request("GET", "/energy/alerts", params={"limit": limit})

    def list_drift(self, limit: int = 25) -> dict[str, Any]:
        return self._request("GET", "/ops/drift/events", params={"limit": limit})

    def list_reviews(self, limit: int = 25) -> dict[str, Any]:
        return self._request("GET", "/ops/decisions/history", params={"limit": limit})

    def submit_review_action(self, review_id: str, action: str, operator_id: str, notes: str = "") -> dict[str, Any]:
        return self._request(
            "POST",
            f"/ops/decisions/{review_id}/action",
            json={"action": action, "operator_id": operator_id, "notes": notes},
        )
