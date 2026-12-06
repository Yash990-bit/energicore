"""Centralized logging configuration and stage timing utilities for EnergiCore."""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from typing import Iterator

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def setup_logging(
    level: str = "INFO",
    log_format: str = DEFAULT_LOG_FORMAT,
    log_file: str | None = None,
) -> logging.Logger:
    """Configure root logger for EnergiCore with console (and optional file) handlers."""
    normalized_level = level.upper()
    if normalized_level not in VALID_LOG_LEVELS:
        raise ValueError(
            f"Invalid log level '{level}'. Expected one of {sorted(VALID_LOG_LEVELS)}."
        )

    root_logger = logging.getLogger("energicore")
    root_logger.setLevel(getattr(logging, normalized_level))
    root_logger.handlers.clear()
    root_logger.propagate = False

    formatter = logging.Formatter(log_format, datefmt="%Y-%m-%d %H:%M:%S")

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, normalized_level))
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(getattr(logging, normalized_level))
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under the energicore hierarchy."""
    if name.startswith("energicore"):
        return logging.getLogger(name)
    return logging.getLogger(f"energicore.{name}")


@contextmanager
def log_stage(stage_name: str, logger: logging.Logger | None = None) -> Iterator[None]:
    """Context manager that logs pipeline stage start, duration, and any failures."""
    log = logger or get_logger("pipeline")
    log.info("=== [STAGE START] %s ===", stage_name)
    start = time.perf_counter()
    try:
        yield
    except Exception:
        elapsed = time.perf_counter() - start
        log.exception("=== [STAGE FAILED] %s (%.2fs) ===", stage_name, elapsed)
        raise
    else:
        elapsed = time.perf_counter() - start
        log.info("=== [STAGE COMPLETE] %s (%.2fs) ===", stage_name, elapsed)
