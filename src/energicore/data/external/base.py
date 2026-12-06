"""Base classes, canonical schema, and manifest definitions for external datasets."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

CANONICAL_COLUMNS = [
    "timestamp",
    "series_id",
    "demand",
    "frequency",
    "unit",
    "source",
]


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a local file without loading it fully into RAM."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class DatasetManifest:
    """Machine-readable provenance and quality manifest for an external dataset."""

    dataset_id: str
    series_id: str
    source_url: str
    publisher: str
    license: str
    download_timestamp: str
    observation_start: str
    observation_end: str
    sampling_frequency: str
    measurement_unit: str
    timezone: str
    aggregation_level: str
    geography: str
    n_observations: int
    n_finite_observations: int
    missing_value_count: int
    missing_timestamp_count: int
    duplicate_count: int
    invalid_value_count: int
    cleaning_operations: list[str]
    checksum_sha256: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return output_path


class BaseExternalAdapter(ABC):
    """Abstract adapter converting an external energy dataset into EnergiCore's canonical schema."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.dataset_id = str(config["dataset_id"])
        self.series_id = str(config["series_id"])

    @abstractmethod
    def acquire(self, raw_dir: Path, force: bool = False) -> list[Path]:
        """Ensure raw files exist locally (download if missing or use local placement)."""

    @abstractmethod
    def load_canonical(
        self,
        raw_paths: list[Path],
    ) -> tuple[pd.DataFrame, DatasetManifest]:
        """Load raw files into canonical schema and construct the provenance manifest."""
