"""External dataset adapters, canonical schema, validation, and manifests."""

from energicore.data.external.base import (
    CANONICAL_COLUMNS,
    BaseExternalAdapter,
    DatasetManifest,
    compute_file_sha256,
)
from energicore.data.external.registry import (
    get_external_adapter,
    load_external_datasets_config,
)
from energicore.data.external.validation import (
    normalize_hourly_series,
    resample_to_hourly,
    validate_canonical_dataset,
)

__all__ = [
    "CANONICAL_COLUMNS",
    "BaseExternalAdapter",
    "DatasetManifest",
    "compute_file_sha256",
    "get_external_adapter",
    "load_external_datasets_config",
    "normalize_hourly_series",
    "resample_to_hourly",
    "validate_canonical_dataset",
]
