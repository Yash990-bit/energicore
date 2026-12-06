"""Reliable dataset download module with streaming, validation, and SHA-256 checksums."""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

from energicore.utils.logging_config import get_logger

logger = get_logger("data.download")


@dataclass(frozen=True)
class DownloadResult:
    """Metadata produced by a dataset download operation."""

    url: str
    file_path: Path
    size_bytes: int
    sha256: str
    skipped: bool
    retrieval_timestamp: str

    def to_dict(self) -> dict[str, str | int | bool]:
        data = asdict(self)
        data["file_path"] = str(self.file_path)
        return data


def compute_sha256(file_path: Path, chunk_size: int = 1048576) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_archive(file_path: Path, min_expected_bytes: int = 0) -> None:
    """Verify archive exists, meets minimum size, and is a valid ZIP file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Downloaded file does not exist: {file_path}")
    size = file_path.stat().st_size
    if size == 0:
        raise ValueError(f"Downloaded file is empty (0 bytes): {file_path}")
    if size < min_expected_bytes:
        raise ValueError(
            f"Downloaded file size ({size} bytes) is below minimum expected "
            f"({min_expected_bytes} bytes): {file_path}"
        )
    if not zipfile.is_zipfile(file_path):
        raise ValueError(f"File is not a valid ZIP archive: {file_path}")


def download_dataset(
    url: str,
    dest_dir: Path,
    filename: str,
    timeout_seconds: int = 60,
    chunk_size_bytes: int = 1048576,
    min_expected_bytes: int = 0,
    force: bool = False,
) -> DownloadResult:
    """Download the dataset archive from the official source with streaming and integrity checks."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target_path = dest_dir / filename
    temp_path = dest_dir / f"{filename}.part"

    if target_path.exists() and not force:
        try:
            validate_archive(target_path, min_expected_bytes=min_expected_bytes)
            sha256 = compute_sha256(target_path, chunk_size=chunk_size_bytes)
            size_bytes = target_path.stat().st_size
            logger.info(
                "Valid archive already exists at %s (%d bytes, sha256=%s). Skipping download.",
                target_path,
                size_bytes,
                sha256[:12],
            )
            return DownloadResult(
                url=url,
                file_path=target_path,
                size_bytes=size_bytes,
                sha256=sha256,
                skipped=True,
                retrieval_timestamp=datetime.now(timezone.utc).isoformat(),
            )
        except ValueError as exc:
            logger.warning(
                "Existing file %s failed validation (%s); re-downloading.",
                target_path,
                exc,
            )

    logger.info("Starting download from %s -> %s", url, target_path)
    if temp_path.exists():
        temp_path.unlink()

    bytes_downloaded = 0
    try:
        with requests.get(url, stream=True, timeout=timeout_seconds) as response:
            response.raise_for_status()
            content_length_hdr = response.headers.get("Content-Length")
            expected_length = int(content_length_hdr) if content_length_hdr else None

            if expected_length is not None:
                logger.info("Remote Content-Length: %d bytes (%.2f MB)", expected_length, expected_length / (1024 * 1024))

            hasher = hashlib.sha256()
            next_log_mb = 5
            with temp_path.open("wb") as out_file:
                for chunk in response.iter_content(chunk_size=chunk_size_bytes):
                    if not chunk:
                        continue
                    out_file.write(chunk)
                    hasher.update(chunk)
                    bytes_downloaded += len(chunk)
                    downloaded_mb = bytes_downloaded / (1024 * 1024)
                    if downloaded_mb >= next_log_mb:
                        logger.info("Downloaded %.1f MB...", downloaded_mb)
                        next_log_mb += 5

            if expected_length is not None and bytes_downloaded != expected_length:
                raise IOError(
                    f"Incomplete download: received {bytes_downloaded} bytes, "
                    f"expected {expected_length} bytes."
                )

        validate_archive(temp_path, min_expected_bytes=min_expected_bytes)
        temp_path.replace(target_path)
        sha256 = hasher.hexdigest()
        logger.info(
            "Download completed: %s (%d bytes, sha256=%s)",
            target_path,
            bytes_downloaded,
            sha256,
        )
        return DownloadResult(
            url=url,
            file_path=target_path,
            size_bytes=bytes_downloaded,
            sha256=sha256,
            skipped=False,
            retrieval_timestamp=datetime.now(timezone.utc).isoformat(),
        )
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
