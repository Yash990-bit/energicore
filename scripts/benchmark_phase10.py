"""Phase 10 repeatable synthetic performance & load benchmark script.

Measures:
- Synthetic telemetry validation + UTC alignment throughput
- /telemetry/forecast synchronous API latency (sequential + concurrent)
- Peak Python memory allocation via tracemalloc

All workloads are explicitly synthetic and do NOT represent a 600 MW facility.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import platform
import statistics
import time
import tracemalloc
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from energicore.api.app import create_app
from energicore.telemetry.adapters.synthetic_adapter import SyntheticTelemetryAdapter


def _build_api_records(n_hours: int = 72) -> list[dict[str, object]]:
    base = datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
    return [
        {
            "timestamp": (base + timedelta(hours=i)).isoformat(),
            "facility_id": "dc-bench-01",
            "facility_power_kw": 50000.0 + (i % 24) * 500.0,
            "it_power_kw": 38000.0 + (i % 24) * 350.0,
            "cooling_power_kw": 8000.0,
            "cpu_utilization": 0.65,
            "gpu_utilization": 0.45,
            "declared_power_unit": "kW",
        }
        for i in range(n_hours)
    ]


def run_benchmark() -> dict[str, object]:
    os.environ.setdefault("ENERGICORE_ENV", "testing")
    tracemalloc.start()

    # 1. Synthetic telemetry ingestion throughput (1,000 hourly rows)
    adapter = SyntheticTelemetryAdapter()
    t0 = time.perf_counter()
    df_1k, ing_rep, _ = adapter.generate(facility_id="dc-bench-01", periods=1000, seed=42)
    ingest_s = time.perf_counter() - t0
    throughput_rps = round(len(df_1k) / max(ingest_s, 1e-9), 2)

    # 2. Explicit warm-up request (excluded from measured latency stats)
    app = create_app()
    client = TestClient(app)
    records = _build_api_records(72)
    origin = str(records[-1]["timestamp"])

    warmup_payload = {
        "facility_id": "dc-warmup-01",
        "forecast_origin": origin,
        "horizon": 24,
        "model_id": "naive",
        "declared_power_unit": "kW",
        "records": records,
    }
    t_warm = time.perf_counter()
    warm_resp = client.post("/telemetry/forecast", json=warmup_payload)
    assert warm_resp.status_code == 200, f"Warmup failed: {warm_resp.text}"
    warmup_ms = (time.perf_counter() - t_warm) * 1000.0

    # 3. Sequential API latency (5 iterations, 72h history -> 24h horizon, naive)
    latencies_ms: list[float] = []
    for i in range(5):
        payload = {
            "facility_id": f"dc-bench-{i}",
            "forecast_origin": origin,
            "horizon": 24,
            "model_id": "naive",
            "declared_power_unit": "kW",
            "records": records,
        }
        t_req = time.perf_counter()
        resp = client.post("/telemetry/forecast", json=payload)
        latencies_ms.append((time.perf_counter() - t_req) * 1000.0)
        assert resp.status_code == 200, f"Unexpected status {resp.status_code}: {resp.text}"

    # 4. Comparable concurrent requests (4 workers, 72h history -> 24h horizon, naive)
    def _call(idx: int) -> float:
        payload = {
            "facility_id": f"dc-conc-{idx}",
            "forecast_origin": origin,
            "horizon": 24,
            "model_id": "naive",
            "declared_power_unit": "kW",
            "records": records,
        }
        t_c = time.perf_counter()
        r = client.post("/telemetry/forecast", json=payload)
        assert r.status_code == 200
        return (time.perf_counter() - t_c) * 1000.0

    t_conc = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        conc_ms = list(pool.map(_call, range(4)))
    conc_wall_ms = (time.perf_counter() - t_conc) * 1000.0

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "is_synthetic": True,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "ingestion_1000_rows": {
            "duration_seconds": round(ingest_s, 4),
            "throughput_records_per_sec": throughput_rps,
            "accepted_records": ing_rep.accepted_record_count,
        },
        "api_forecast_warmup_ms": round(warmup_ms, 2),
        "api_forecast_sequential_5_iters": {
            "model_id": "naive",
            "mean_ms": round(statistics.mean(latencies_ms), 2),
            "max_ms": round(max(latencies_ms), 2),
        },
        "api_forecast_concurrent_4_workers": {
            "model_id": "naive",
            "workers": 4,
            "wall_ms": round(conc_wall_ms, 2),
            "mean_request_ms": round(statistics.mean(conc_ms), 2),
        },
        "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
