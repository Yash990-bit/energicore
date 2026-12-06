"""Archive extraction module that preserves original raw files."""

from __future__ import annotations

import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

from energicore.utils.logging_config import get_logger

logger = get_logger("data.extraction")


@dataclass(frozen=True)
class ExtractionResult:
    """Metadata produced by archive extraction."""

    archive_path: Path
    extracted_path: Path
    size_bytes: int
    skipped: bool

    def to_dict(self) -> dict[str, str | int | bool]:
        data = asdict(self)
        data["archive_path"] = str(self.archive_path)
        data["extracted_path"] = str(self.extracted_path)
        return data


def extract_dataset(
    archive_path: Path,
    dest_dir: Path,
    expected_filename: str,
    force: bool = False,
) -> ExtractionResult:
    """Extract the target file from a ZIP archive into dest_dir without modifying archive_path."""
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted_path = dest_dir / expected_filename

    if extracted_path.exists() and not force:
        size_bytes = extracted_path.stat().st_size
        if size_bytes > 0:
            logger.info(
                "Extracted file already exists at %s (%d bytes). Skipping extraction.",
                extracted_path,
                size_bytes,
            )
            return ExtractionResult(
                archive_path=archive_path,
                extracted_path=extracted_path,
                size_bytes=size_bytes,
                skipped=True,
            )
        logger.warning("Existing extracted file %s is empty; re-extracting.", extracted_path)

    if not zipfile.is_zipfile(archive_path):
        raise zipfile.BadZipFile(f"Invalid ZIP archive: {archive_path}")

    logger.info("Extracting %s -> %s", archive_path, dest_dir)
    with zipfile.ZipFile(archive_path, "r") as zf:
        members = zf.namelist()
        if expected_filename not in members:
            raise FileNotFoundError(
                f"Expected member '{expected_filename}' not found in archive. "
                f"Available members: {members}"
            )
        temp_path = dest_dir / f"{expected_filename}.part"
        if temp_path.exists():
            temp_path.unlink()
        try:
            with zf.open(expected_filename, "r") as src, temp_path.open("wb") as dst:
                while chunk := src.read(1048576):
                    dst.write(chunk)
            size_bytes = temp_path.stat().st_size
            if size_bytes == 0:
                raise ValueError(f"Extracted file '{expected_filename}' is empty (0 bytes).")
            temp_path.replace(extracted_path)
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise

    logger.info(
        "Extraction complete: %s (%d bytes, %.2f MB). Original archive preserved at %s.",
        extracted_path,
        size_bytes,
        size_bytes / (1024 * 1024),
        archive_path,
    )
    return ExtractionResult(
        archive_path=archive_path,
        extracted_path=extracted_path,
        size_bytes=size_bytes,
        skipped=False,
    )
