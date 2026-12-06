# EnergiCore Phase 8 Deployment & CI/CD

- **CI Pipeline (`.github/workflows/ci.yml`):** Automates YAML/JSON/Docker config validation, full `pytest --cov=energicore --cov-report=term-missing`, and `git diff --check` on push/PR to `main`.
- **Docker & Compose:** `Dockerfile` (`python:3.12-slim`, non-root `energicore`, `/health/live` `HEALTHCHECK`) and `docker-compose.yml` (`energicore-api`, `prometheus`, `grafana`) remain statically validated; live Docker Compose runtime remains `DEFERRED` locally due to unavailable `docker compose` CLI/daemon.
- **Security Posture:** Typed Pydantic validation on all write endpoints, no raw filesystem path exposure, `data/operations/*` gitignored, and zero autonomous grid control.
