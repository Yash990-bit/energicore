"""Reproducible experiment manifest schema for Phase 7 evaluations."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_git_commit(project_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


@dataclass(frozen=True)
class ExperimentManifest:
    """Complete provenance record for a Phase 7 experiment run."""

    experiment_id: str
    timestamp: str
    git_commit: str
    dataset_id: str
    dataset_checksum: str | None
    configuration: dict[str, Any]
    model_name: str
    model_params: dict[str, Any]
    feature_config: str
    horizon: int
    evaluation_origins: int
    train_period: dict[str, Any]
    validation_period: dict[str, Any]
    calibration_period: dict[str, Any]
    test_period: dict[str, Any]
    metrics: dict[str, Any]
    sample_counts: dict[str, int]
    status: str
    warnings: list[str] = field(default_factory=list)
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path


def create_experiment_id(prefix: str, dataset_id: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{dataset_id}_{ts}"
