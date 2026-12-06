"""Phase 8.3 Model versioning, lifecycle state machine, and human-approved promotion registry."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from energicore.operations.state_store import (
    atomic_write_json,
    locked_state_file,
    read_json_list,
)


class ModelStatus(str, Enum):
    EXPERIMENTAL = "EXPERIMENTAL"
    VALIDATED = "VALIDATED"
    PRODUCTION_CANDIDATE = "PRODUCTION_CANDIDATE"
    ACTIVE = "ACTIVE"
    DEPRECATED = "DEPRECATED"
    DISABLED = "DISABLED"


@dataclass
class ModelVersionRecord:
    model_id: str
    version: str
    status: str
    model_config: dict[str, Any]
    training_dataset: str
    dataset_version: str
    trained_at: str
    validation_metrics: dict[str, Any] = field(default_factory=dict)
    approved_by: str | None = None
    approved_at: str | None = None
    approval_notes: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelRegistryStore:
    """Lightweight JSON-backed model registry with controlled, human-approved promotion."""

    def __init__(self, registry_path: Path) -> None:
        self.registry_path = registry_path

    def _load(self) -> list[dict[str, Any]]:
        return read_json_list(self.registry_path)

    def _save(self, records: list[dict[str, Any]]) -> None:
        atomic_write_json(self.registry_path, records)

    def register_model(
        self,
        model_id: str,
        version: str,
        model_config: dict[str, Any],
        training_dataset: str,
        dataset_version: str,
        trained_at: str,
        validation_metrics: dict[str, Any] | None = None,
    ) -> ModelVersionRecord:
        """Register a new model version (always starts as EXPERIMENTAL, never ACTIVE)."""
        with locked_state_file(self.registry_path):
            records = self._load()
            for r in records:
                if r["model_id"] == model_id and r["version"] == version:
                    raise ValueError(f"Model {model_id!r} version {version!r} is already registered.")

            rec = ModelVersionRecord(
                model_id=model_id,
                version=version,
                status=ModelStatus.EXPERIMENTAL.value,
                model_config=model_config,
                training_dataset=training_dataset,
                dataset_version=dataset_version,
                trained_at=trained_at,
                validation_metrics=validation_metrics or {},
            )
            records.append(rec.to_dict())
            self._save(records)
            return rec

    def promote_model(
        self,
        model_id: str,
        version: str,
        target_status: ModelStatus,
        approved_by: str | None = None,
        validation_evidence: dict[str, Any] | None = None,
        notes: str | None = None,
    ) -> ModelVersionRecord:
        """Promote or transition a model version; ACTIVE/PRODUCTION_CANDIDATE require approval + evidence."""
        if target_status in {ModelStatus.PRODUCTION_CANDIDATE, ModelStatus.ACTIVE}:
            if not approved_by or not approved_by.strip():
                raise ValueError(
                    f"Promoting to {target_status.value} requires explicit human approval (`approved_by`)."
                )
            if not validation_evidence:
                raise ValueError(
                    f"Promoting to {target_status.value} requires explicit `validation_evidence`."
                )

        with locked_state_file(self.registry_path):
            records = self._load()
            target_rec: dict[str, Any] | None = None
            for r in records:
                if r["model_id"] == model_id and r["version"] == version:
                    target_rec = r
                    break
            if target_rec is None:
                raise KeyError(f"Model {model_id!r} version {version!r} not found.")

            if target_status == ModelStatus.ACTIVE:
                for r in records:
                    if r["model_id"] == model_id and r["version"] != version and r["status"] == ModelStatus.ACTIVE.value:
                        r["status"] = ModelStatus.DEPRECATED.value

            target_rec["status"] = target_status.value
            if validation_evidence:
                target_rec["validation_metrics"].update(validation_evidence)
            if approved_by:
                target_rec["approved_by"] = approved_by.strip()
                target_rec["approved_at"] = datetime.now(timezone.utc).isoformat()
            if notes:
                target_rec["approval_notes"] = notes

            self._save(records)
            return ModelVersionRecord(**target_rec)

    def get_active_model(self, model_id: str) -> ModelVersionRecord | None:
        for r in self._load():
            if r["model_id"] == model_id and r["status"] == ModelStatus.ACTIVE.value:
                return ModelVersionRecord(**r)
        return None

    def get_model(self, model_id: str, version: str) -> ModelVersionRecord | None:
        for r in self._load():
            if r["model_id"] == model_id and r["version"] == version:
                return ModelVersionRecord(**r)
        return None

    def list_models(self, model_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        out = self._load()
        if model_id is not None:
            out = [r for r in out if r["model_id"] == model_id]
        if status is not None:
            out = [r for r in out if r["status"] == status]
        return out
