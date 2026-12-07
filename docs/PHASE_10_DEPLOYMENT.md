# EnergiCore Phase 10 — Deployment & Configuration Guide

## 1. Environment Configuration

Copy `.env.example` to `.env` before starting services. Never commit `.env` or real credentials.

Key variables validated at startup by `src/energicore/config/runtime.py` (`load_runtime_config`):

| Variable | Dev Default | Production Requirement |
| :--- | :--- | :--- |
| `ENERGICORE_ENV` | `development` | `production` |
| `ENERGICORE_REQUIRE_API_KEY` | `false` | `true` (default in `production`) |
| `ENERGICORE_API_KEY` | unset | Required non-empty when `ENERGICORE_REQUIRE_API_KEY=true` |
| `ENERGICORE_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Explicit origins; `*` is rejected |
| `ENERGICORE_MAX_REQUEST_BYTES` | `10485760` (10 MB) | Integer `>= 1024` |
| `ENERGICORE_RATE_LIMIT_RPM` | `0` (disabled) | `120` (default in `production`) |
| `ENERGICORE_FORECAST_TIMEOUT_SECONDS` | `120` | Integer `>= 1` |
| `ENERGICORE_FORECAST_MAX_RETRIES` | `1` | Integer `>= 0` |
| `ENERGICORE_STALE_RUN_TIMEOUT_SECONDS` | `300` | Integer `>= 1` |
| `ENERGICORE_STATE_DIR` | `data/operations` | `/app/data/operations` in Compose |

## 2. Container Hardening (`Dockerfile` & `docker-compose.yml`)

- Non-root user `energicore` owns `/app`, `/app/data/operations`, and `/app/logs`.
- `libgomp1` installed for LightGBM runtime support.
- `uvicorn` runs with `--timeout-graceful-shutdown 15` and Compose `stop_grace_period: 20s`.
- All services (`energicore-api`, `prometheus`, `grafana`) define `healthcheck`, `no-new-privileges:true`, and loopback port bindings (`127.0.0.1:8000`, `127.0.0.1:9090`, `127.0.0.1:3000`).
- Persistent named volumes: `energicore_operations`, `prometheus_data`, `grafana_data`.

## 3. Compose Commands

```bash
# Validate configuration
docker compose config -q

# Build and start with healthcheck wait
docker compose up -d --build --wait

# Check service status & health
docker compose ps
curl -fsS http://127.0.0.1:8000/health/live
curl -fsS http://127.0.0.1:8000/health/ready

# View logs / restart / stop
docker compose logs -f energicore-api
docker compose restart energicore-api
docker compose down

# Run tests inside local venv
.venv/bin/pytest --cov=energicore --cov-report=term-missing
```

## 4. Verification Status

- `docker compose config -q`: **PASS** (exit `0`, Docker `29.10.1`).
- Static Dockerfile/Compose/env checks (`tests/test_phase10_deployment_and_config.py`): **PASS**.
- Live `docker compose up -d --build --wait` (verified with `ENERGICORE_API_PORT=8001`): **PASS** — `energicore-api` (`12.4s`), `energicore-prometheus` (`6.5s`), and `energicore-grafana` (`5.2s`) all reached `Healthy`.
- Health & Metrics Endpoints: `/health/live` (`200`), `/health/ready` (`200`), `/observability/metrics` (`200`), Prometheus `/-/healthy` (`200`), and Grafana `/api/health` (`200`) all passed.
- Persistent Volume & Restart: `POST /telemetry/forecast` persisted `run_6d000dedd8e3` to `/app/data/operations/forecast_runs.json` on `energicore_operations`, and the record survived `docker compose restart energicore-api`.
- Graceful Shutdown: `docker compose down` stopped and removed all 3 containers and network cleanly (`exit 0` in `0.9s`).
