"""Registry and config loader for Phase 7 external datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from energicore.config.settings import get_project_root
from energicore.data.external.base import BaseExternalAdapter
from energicore.data.external.eia930 import EIA930Adapter
from energicore.data.external.opsd import OPSDAdapter

ADAPTER_CLASSES: dict[str, type[BaseExternalAdapter]] = {
    "opsd": OPSDAdapter,
    "eia930": EIA930Adapter,
}


def load_external_datasets_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load configs/external_datasets.yaml."""
    root = Path(project_root).resolve() if project_root else get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "external_datasets.yaml"
    if not cfg_file.is_absolute():
        cfg_file = (root / cfg_file).resolve()
    if not cfg_file.exists():
        raise FileNotFoundError(f"External datasets config not found: {cfg_file}")
    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    return dict(raw["external_datasets"])


def get_external_adapter(
    dataset_id: str,
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> BaseExternalAdapter:
    """Instantiate the registered adapter for `dataset_id`."""
    configs = load_external_datasets_config(config_path=config_path, project_root=project_root)
    if dataset_id not in configs:
        raise KeyError(
            f"Unknown external dataset {dataset_id!r}; expected one of {sorted(configs.keys())}."
        )
    ds_cfg = configs[dataset_id]
    adapter_name = str(ds_cfg["adapter"])
    if adapter_name not in ADAPTER_CLASSES:
        raise ValueError(f"Unsupported adapter {adapter_name!r} for dataset {dataset_id!r}.")
    return ADAPTER_CLASSES[adapter_name](ds_cfg)
