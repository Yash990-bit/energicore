# EnergiCore Phase 10 — Testing, Performance & Failure Recovery

## 1. Failure Recovery & Process Isolation Mechanisms

- **Warm Isolated Worker Pool (`IsolatedForecastWorkerPool` in `src/energicore/operations/orchestration.py`):**
  - Uses `multiprocessing.get_context("spawn")` across macOS, Linux, and Windows for consistent behavior without `fork` deadlocks.
  - Reuses long-lived single-occupancy worker processes (`max_workers=2` in FastAPI `app.state.forecast_worker_pool`), eliminating per-request Python/NumPy/Pandas startup overhead while keeping hard process-level timeout termination (`terminate()` -> `join()` -> `kill()` -> `join()`).
  - **Orphan & Pipe Cleanup:** Workers run with `daemon=True` and exit cleanly on `EOFError`/`OSError` if the parent pipe closes unexpectedly. `lifespan` shutdown calls `pool.shutdown()`.
  - **PID-Reuse & State Guards:** `complete_with_forecast` and `mark_failed` verify `status == RUNNING` inside `locked_state_file` (`InvalidStateTransitionError` on terminal states). `recover_stale_running_runs` treats an expired `lease_expires_at` as authoritative even if `worker_pid` matches a live OS PID (preventing PID-reuse false negatives).

## 2. Synthetic Performance Benchmark (`scripts/benchmark_phase10.py`)

Executed in `.venv` (`Python 3.14.2`, `macOS-27.0.1-arm64-arm-64bit-Mach-O`) on **explicitly synthetic** data (`is_synthetic=True`):

- **Ingestion Throughput (1,000 synthetic hourly rows):** `0.0473s` (`21,144.95` records/sec, `1,000` accepted).
- **Warm-up Request (`naive`, 72h -> 24h):** `3,421.48 ms` (one-time `spawn` worker startup).
- **`/telemetry/forecast` Sequential (5 iterations, `naive`):** mean `62.28 ms`, max `67.23 ms`.
- **`/telemetry/forecast` Concurrent (4 workers, `naive`):** wall `231.83 ms`, mean request `218.08 ms`.
- **Peak Traced Memory (parent process `tracemalloc`):** `3.86 MB`.

## 3. Test Suite Results

- **Baseline (pre-Phase 10):** `123 passed, 0 failed` (`89%` coverage, `5,787` statements).
- **Full Regression Suite (`PYTHONPATH=src .venv/bin/pytest --cov=energicore --cov-report=term-missing`):** `139 passed, 0 failed` in `155.09s`, **88%** total coverage (`6,562` statements, `796` missed; spawned child-process lines execute in child processes). All 123 Phase 1–9 tests passed with zero regressions.
