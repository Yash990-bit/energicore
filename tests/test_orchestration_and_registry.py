"""Tests for Phase 8.2 forecast orchestration and Phase 8.3 model registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energicore.forecasting.seasonal_naive import SeasonalNaiveForecaster
from energicore.operations.model_registry import ModelRegistryStore, ModelStatus
from energicore.operations.orchestration import DuplicateRunError, ForecastOrchestrator, RunStatus


def test_orchestrator_lifecycle_duplicate_protection_and_failure(tmp_path: Path) -> None:
    orch = ForecastOrchestrator(state_dir=tmp_path)
    ts = pd.date_range("2025-01-01", periods=72, freq="1h")
    df = pd.DataFrame({"timestamp": ts, "demand": np.full(72, 42000.0)})
    origin = str(ts[-1])

    run1 = orch.queue_run(
        dataset_id="opsd_de_load",
        model_id="seasonal_naive_24h",
        model_version="1.0.0",
        data_snapshot_id="snap_001",
        forecast_origin=origin,
        horizon=24,
        config={"horizon": 24},
    )
    assert run1.status == RunStatus.QUEUED.value

    # Duplicate QUEUED run for same identity must be rejected
    with pytest.raises(DuplicateRunError):
        orch.queue_run(
            dataset_id="opsd_de_load",
            model_id="seasonal_naive_24h",
            model_version="1.0.0",
            data_snapshot_id="snap_001",
            forecast_origin=origin,
            horizon=24,
            config={"horizon": 24},
        )

    model = SeasonalNaiveForecaster(season_length=24, target_unit="MW")
    completed, fc_df = orch.execute_run(run1.run_id, model, df)
    assert completed.status == RunStatus.COMPLETED.value
    assert fc_df is not None and len(fc_df) == 24
    assert completed.output_artifact_path == f"{run1.run_id}.json"

    # Cancellation of a QUEUED run
    run2 = orch.queue_run(
        dataset_id="opsd_de_load",
        model_id="seasonal_naive_24h",
        model_version="1.0.0",
        data_snapshot_id="snap_002",
        forecast_origin=origin,
        horizon=24,
        config={"horizon": 24},
    )
    cancelled = orch.cancel_run(run2.run_id)
    assert cancelled.status == RunStatus.CANCELLED.value

    # Failed run (insufficient history) is clearly marked FAILED
    run3 = orch.queue_run(
        dataset_id="opsd_de_load",
        model_id="seasonal_naive_24h",
        model_version="1.0.0",
        data_snapshot_id="snap_003",
        forecast_origin=origin,
        horizon=24,
        config={"horizon": 24},
    )
    failed, fc_none = orch.execute_run(run3.run_id, model, df.iloc[-5:])
    assert failed.status == RunStatus.FAILED.value
    assert fc_none is None
    assert failed.failure_reason is not None


def test_model_registry_requires_human_approval_and_validation_evidence(tmp_path: Path) -> None:
    reg = ModelRegistryStore(tmp_path / "model_registry.json")
    v1 = reg.register_model(
        model_id="lightgbm_direct",
        version="1.0.0",
        model_config={"horizon": 24},
        training_dataset="opsd_de_load",
        dataset_version="2020-10-06",
        trained_at="2026-12-07T00:00:00Z",
    )
    assert v1.status == ModelStatus.EXPERIMENTAL.value

    # Cannot promote to ACTIVE without approved_by and validation_evidence
    with pytest.raises(ValueError, match="approved_by"):
        reg.promote_model("lightgbm_direct", "1.0.0", ModelStatus.ACTIVE, validation_evidence={"wape": 2.79})
    with pytest.raises(ValueError, match="validation_evidence"):
        reg.promote_model("lightgbm_direct", "1.0.0", ModelStatus.ACTIVE, approved_by="operator_alice")

    active_v1 = reg.promote_model(
        "lightgbm_direct",
        "1.0.0",
        ModelStatus.ACTIVE,
        approved_by="operator_alice",
        validation_evidence={"wape_pct": 2.79},
        notes="Passed external OPSD validation",
    )
    assert active_v1.status == ModelStatus.ACTIVE.value
    assert reg.get_active_model("lightgbm_direct").version == "1.0.0"

    # Promoting v2 to ACTIVE deprecates v1
    reg.register_model(
        model_id="lightgbm_direct",
        version="2.0.0",
        model_config={"horizon": 24},
        training_dataset="opsd_de_load",
        dataset_version="2020-10-06",
        trained_at="2026-12-07T01:00:00Z",
    )
    reg.promote_model(
        "lightgbm_direct",
        "2.0.0",
        ModelStatus.ACTIVE,
        approved_by="operator_bob",
        validation_evidence={"wape_pct": 2.65},
    )
    assert reg.get_model("lightgbm_direct", "1.0.0").status == ModelStatus.DEPRECATED.value
    assert reg.get_active_model("lightgbm_direct").version == "2.0.0"
