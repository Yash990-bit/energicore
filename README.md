# EnergiCore

**EnergiCore** is an end-to-end energy intelligence, electricity demand forecasting, and operational decision-support platform designed for **power grid operators** and **large-scale AI data-center infrastructure** (targeting up to 600 MW-class workloads).

---

## 1. Problem & Solution

- **The Problem:** AI data centers and electricity grids experience sharp peak-load spikes driven by GPU/CPU workload surges and cooling overhead (**PUE**). Traditional meters and demand-only baselines fail to anticipate workload-driven peaks, provide no calibrated risk bounds, and break on real-world telemetry issues (DST transitions, missing intervals, mixed units, and model timeouts).
- **The Solution:**
  - **Leakage-Safe Forecasting:** Chronological 4-way splits (`Train -> 24h Gap -> Val -> Cal -> Test`) across baselines, **LightGBM**, **TimesFM 2.5 (zero-shot, subprocess-isolated)**, and **Workload-Aware LightGBM** (`it_power_kw`, `cooling_power_kw`, `pue_computed`, CPU/GPU utilization).
  - **Calibrated Risk & Peak Decisions:** Conformal uncertainty intervals and proactive `[NOMINAL / ELEVATED / HIGH]` peak-overload alerts with actionable mitigation recommendations.
  - **Production Reliability & Security:** Atomic `flock`-locked state persistence, isolated worker-pool timeouts (`IsolatedForecastWorkerPool`), SSRF IP-pinning (`HTTPTelemetryAdapter`), streaming ASGI body-size & rate-limit guards, and Prometheus + OpenTelemetry observability.

---

## 2. System Architecture

```text
Telemetry Sources (CSV · HTTP API · UCI / OPSD / EIA-930 · Synthetic Fixture)
        │
        ▼
Validation & UTC Alignment (Strict/Permissive, DST-safe, Batch Idempotency)
        │
        ▼
Causal Feature Engineering (Lags, Rolling Stats, PUE, Workload Regimes)
        │
        ▼
Forecasting & Uncertainty (LightGBM · TimesFM 2.5 Subprocess · Conformal Intervals)
        │
        ▼
FastAPI Ops Platform (/telemetry/* · /ops/* · /energy/* · /health/* · /observability/metrics)
        │
        ├──► Prometheus + Grafana (Monitoring & Alerting)
        └──► Streamlit Operator Dashboard (ui/app.py)
```

---

## 3. Verified Cross-Dataset Benchmarks

Evaluated chronologically on **three independent real public electricity datasets** (`reports/model_comparison/model_comparison.csv`, `reports/phase_7/cross_dataset_benchmark.json`):

| Dataset | Model | Mode | Test Samples | MAE | WAPE (%) | MASE (24h) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **UCI LD2011_2014** (`kWh`) | `timesfm_2p5_200m` | Zero-Shot | 5,256 | **7,540.68** | **3.14%** | — |
| **UCI LD2011_2014** (`kWh`) | `lightgbm_direct` | Trained | 5,256 | 7,922.17 | 3.29% | — |
| **UCI LD2011_2014** (`kWh`) | `seasonal_naive_24h` | Baseline | 5,256 | 8,799.64 | 3.66% | — |
| **OPSD Germany** (`MW`) | `lightgbm_direct` | Mode B | 7,536 | **1,493.07** | **2.79%** | **0.3307** |
| **OPSD Germany** (`MW`) | `timesfm_2p5_200m` | Zero-Shot | 7,536 | 3,020.98 | 5.65% | 0.6691 |
| **OPSD Germany** (`MW`) | `seasonal_naive_24h` | Baseline | 7,536 | 4,057.12 | 7.58% | 0.8986 |
| **EIA-930 ERCOT** (`MW`) | `timesfm_2p5_200m` | Zero-Shot | 2,592 | **1,883.14** | **3.73%** | **0.7777** |
| **EIA-930 ERCOT** (`MW`) | `seasonal_naive_24h` | Baseline | 2,592 | 1,938.99 | 3.84% | 0.8008 |

---

## 4. Key API Endpoints

- **Health & Observability:** `GET /health/live`, `GET /health/ready`, `GET /health/detailed`, `GET /observability/metrics`
- **Telemetry & Forecasting:** `POST /telemetry/validate`, `POST /telemetry/forecast`, `GET /energy/intelligence`, `GET /energy/forecast/uncertainty`, `GET /energy/alerts`
- **Operations & Governance:** `POST /ops/forecasts/run`, `GET /ops/forecasts/runs`, `GET /ops/drift/events`, `GET /ops/decisions/history`, `POST /ops/decisions/{review_id}/action`

---

## 5. Repository Structure

```text
energicore/
├── .streamlit/config.toml        # Streamlit dark theme (black/orange/yellow)
├── configs/                      # Pipeline, forecasting, operations, weather, deployment YAML configs
├── monitoring/                   # Prometheus scrape config & Grafana dashboard provisioning
├── reports/                      # Saved data quality, model comparison, uncertainty & Phase 7 benchmarks
├── scripts/                      # Pipeline, external validation & Phase 10 synthetic benchmark scripts
├── src/energicore/
│   ├── api/                      # FastAPI app, Pydantic schemas & ASGI security middleware
│   ├── config/                   # Settings & validated RuntimeConfig
│   ├── data/                     # Ingestion, cleaning, aggregation, splitting & external adapters
│   ├── evaluation/               # Metrics, rolling backtesting, robustness & cross-dataset evaluation
│   ├── features/                 # Causal lag, rolling, calendar & weather features
│   ├── forecasting/              # Baselines, LightGBM & subprocess-isolated TimesFM 2.5
│   ├── observability/            # Prometheus metrics, OpenTelemetry tracing & structured JSON logs
│   ├── operations/               # ForecastOrchestrator, IsolatedForecastWorkerPool, drift, fallback, reviews
│   ├── telemetry/                # DC schemas, validators, DST alignment, HTTP/CSV/synthetic adapters
│   ├── ui/                       # Streamlit API client & KPI/benchmark helpers
│   ├── uncertainty/              # Conformal prediction intervals & risk assessment
│   └── weather/                  # Open-Meteo client & caching
├── tests/                        # 143 unit, integration, concurrency, security & UI tests
├── ui/app.py                     # Streamlit Operator Dashboard
├── Dockerfile                    # Non-root production container with libgomp1 & healthcheck
├── docker-compose.yml            # FastAPI + Prometheus + Grafana stack
└── .env.example                  # Documented environment variable template
```

---

## 6. Quickstart

### Local Setup & Full Test Suite
```bash
git clone https://github.com/Yash990-bit/energicore.git
cd energicore

uv venv .venv && source .venv/bin/activate
uv pip install --python .venv/bin/python -e ".[dev]" -r requirements.txt

PYTHONPATH=src .venv/bin/pytest --cov=energicore --cov-report=term-missing
```
Verified test suite: **143 passed, 0 failed**, **88% coverage** (`6,770` statements).

### Launch Operator Dashboard (Streamlit)
```bash
.venv/bin/streamlit run ui/app.py
```

### Launch Full Stack (Docker Compose: FastAPI + Prometheus + Grafana)
```bash
cp .env.example .env
docker compose up -d --build --wait
```

---

## 7. Scope & Limitations

- **600 MW Target Application:** EnergiCore is architected for large-scale (up to 600 MW) data-center workloads, **not** yet live-validated on a private 600 MW facility meter feed. Facility simulations in `ui/app.py` use explicitly labelled `SyntheticTelemetryAdapter` fixtures (`is_synthetic=True`), while cross-dataset accuracy benchmarks use real public grid datasets (UCI, OPSD, EIA-930).
- **Single-Node State Persistence:** File-backed operational state uses `RLock` + `flock` + atomic JSON writes designed for single-host deployments.
