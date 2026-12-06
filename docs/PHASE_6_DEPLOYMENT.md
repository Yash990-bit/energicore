# EnergiCore Phase 6 Deployment Guide

## Environment Profiles

Defined in `configs/deployment_config.yaml` and loaded via `load_deployment_profile()`:

| Profile | Host | Port | Log Level | Request Timeout (s) | Subprocess Timeout (s) |
| --- | --- | --- | --- | --- | --- |
| `development` | `127.0.0.1` | `8000` | `INFO` | `60` | `120` |
| `testing` | `127.0.0.1` | `8000` | `WARNING` | `30` | `60` |
| `production` | `0.0.0.0` | `8000` | `INFO` | `30` | `120` |

## Health Probes

- `GET /health/live`: Fast process liveness probe (`{"status": "alive", "service": "energicore-api"}`).
- `GET /health/ready`: Verifies `forecasting_config`, `target_dataset`, `split_metadata`, and `lightgbm_model` exist; returns HTTP `200` when ready or `503` when any required artifact is missing.
- `GET /health/detailed`: Aggregates liveness, readiness, calibration artifact count, observability config presence, and weather provider status.

## Containerization & Monitoring Stack

- **API Image:** `Dockerfile` uses `python:3.12-slim`, installs package dependencies via `pip install --no-cache-dir -e .`, copies `pyproject.toml`, `requirements.txt`, `README.md`, `src/`, and `configs/`, runs as non-root user `energicore`, and exposes port `8000` with a `/health/live` `HEALTHCHECK`.
- **Compose Stack:** `docker-compose.yml` defines `energicore-api` (`:8000`), `prometheus` (`:9090`, scraping `/observability/metrics`), and `grafana` (`:3000`, provisioned with `monitoring/grafana/provisioning/datasources/prometheus.yml` and `monitoring/grafana/dashboards/energicore_overview.json`). Runtime artifacts (`./data/processed`, `./models`, and `./reports`) are mounted into `energicore-api` as read-only Docker Compose volumes (`:ro`) rather than copied into the image.
- **Validation Status:** Deployment YAML/JSON configuration syntax is validated; Docker image build and Compose runtime execution remain deferred (not yet tested in a live Docker daemon).

## Local Verification Commands

```bash
# Run observability & monitoring report generation
.venv/bin/python scripts/run_observability_experiments.py

# Run full Phase 1-6 regression test suite
.venv/bin/pytest --cov=energicore --cov-report=term-missing

# Start API locally
.venv/bin/uvicorn energicore.api.app:app --host 127.0.0.1 --port 8000
```
