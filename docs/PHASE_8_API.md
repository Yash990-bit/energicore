# EnergiCore Phase 8 Operational API

Implemented in `src/energicore/api/schemas.py` and `src/energicore/api/app.py` (preserving all Phase 1–7 `/energy/*`, `/health/*`, `/observability/*`, `/monitoring/*`, and `/validation/*` routes).

| Method & Route | Purpose |
| --- | --- |
| `POST /ops/ingestion/validate` | Validate incoming demand records & update ingestion ledger/freshness metrics |
| `GET /ops/ingestion/status` | Paginated ingestion ledger history |
| `POST /ops/forecasts/run` | Queue and execute forecast run with fallback policy & provenance |
| `GET /ops/forecasts/runs` | Paginated forecast run history (`status`, `limit`, `offset`) |
| `GET /ops/forecasts/runs/{run_id}` | Single forecast run provenance record |
| `POST /ops/models/register` | Register new `EXPERIMENTAL` model version |
| `POST /ops/models/promote` | Promote model version (requires `approved_by` + `validation_evidence` for `ACTIVE`/`PRODUCTION_CANDIDATE`) |
| `GET /ops/models` | List registered model versions |
| `GET /ops/drift/events` | Paginated production drift events |
| `GET /ops/fallbacks/events` | Paginated fallback & safe-failure events |
| `POST /ops/decisions/review` | Create operator review item (rejects invalid/non-finite forecasts) |
| `POST /ops/decisions/{review_id}/action` | Record auditable operator `ACKNOWLEDGED`/`APPROVED`/`REJECTED` action |
| `GET /ops/decisions/history` | Paginated operator decision audit history |
