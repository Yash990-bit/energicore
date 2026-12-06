"""Tests for dataset download and extraction modules."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from energicore.data.download import compute_sha256, download_dataset, validate_archive
from energicore.data.extraction import extract_dataset


def _make_zip_bytes(filename: str = "LD2011_2014.txt", content: bytes = b"a;b\n1;2\n") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, content)
    return buf.getvalue()


def test_download_success_and_skip_existing(tmp_path: Path) -> None:
    zip_bytes = _make_zip_bytes()
    mock_resp = MagicMock()
    mock_resp.headers = {"Content-Length": str(len(zip_bytes))}
    mock_resp.iter_content.return_value = [zip_bytes]
    mock_resp.raise_for_status.return_value = None
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("energicore.data.download.requests.get", return_value=mock_resp) as mock_get:
        res1 = download_dataset(
            url="https://example.com/data.zip",
            dest_dir=tmp_path,
            filename="data.zip",
            min_expected_bytes=10,
        )
        assert res1.skipped is False
        assert res1.file_path.exists()
        assert res1.size_bytes == len(zip_bytes)
        assert res1.sha256 == compute_sha256(res1.file_path)
        assert mock_get.call_count == 1

        # Second call should skip downloading existing valid file
        res2 = download_dataset(
            url="https://example.com/data.zip",
            dest_dir=tmp_path,
            filename="data.zip",
            min_expected_bytes=10,
        )
        assert res2.skipped is True
        assert res2.sha256 == res1.sha256
        assert mock_get.call_count == 1


def test_download_network_failure(tmp_path: Path) -> None:
    with patch(
        "energicore.data.download.requests.get",
        side_effect=requests.ConnectionError("Network unreachable"),
    ):
        with pytest.raises(requests.ConnectionError):
            download_dataset(
                url="https://example.com/data.zip",
                dest_dir=tmp_path,
                filename="data.zip",
            )
    assert not (tmp_path / "data.zip").exists()
    assert not (tmp_path / "data.zip.part").exists()


def test_download_http_error(tmp_path: Path) -> None:
    mock_resp = MagicMock()
    mock_resp.raise_for_status.side_effect = requests.HTTPError("404 Not Found")
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("energicore.data.download.requests.get", return_value=mock_resp):
        with pytest.raises(requests.HTTPError):
            download_dataset(
                url="https://example.com/missing.zip",
                dest_dir=tmp_path,
                filename="missing.zip",
            )


def test_download_incomplete(tmp_path: Path) -> None:
    zip_bytes = _make_zip_bytes()
    mock_resp = MagicMock()
    mock_resp.headers = {"Content-Length": str(len(zip_bytes) + 500)}
    mock_resp.iter_content.return_value = [zip_bytes]
    mock_resp.raise_for_status.return_value = None
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("energicore.data.download.requests.get", return_value=mock_resp):
        with pytest.raises(IOError, match="Incomplete download"):
            download_dataset(
                url="https://example.com/data.zip",
                dest_dir=tmp_path,
                filename="data.zip",
            )
    assert not (tmp_path / "data.zip.part").exists()


def test_validate_archive_rejects_non_zip(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.zip"
    bad_file.write_bytes(b"not a zip archive at all")
    with pytest.raises(ValueError, match="not a valid ZIP"):
        validate_archive(bad_file, min_expected_bytes=5)


def test_extract_dataset_and_skip_duplicate(tmp_path: Path) -> None:
    archive_path = tmp_path / "raw" / "test.zip"
    archive_path.parent.mkdir(parents=True)
    archive_path.write_bytes(_make_zip_bytes("sample.txt", b'"";"MT_001"\n"2011-01-01 00:15:00";1,5\n'))

    interim_dir = tmp_path / "interim"
    ex1 = extract_dataset(archive_path, interim_dir, "sample.txt")
    assert ex1.skipped is False
    assert ex1.extracted_path.exists()
    assert archive_path.exists()  # raw archive preserved

    ex2 = extract_dataset(archive_path, interim_dir, "sample.txt")
    assert ex2.skipped is True


def test_extract_missing_member_raises(tmp_path: Path) -> None:
    archive_path = tmp_path / "test.zip"
    archive_path.write_bytes(_make_zip_bytes("other.txt", b"hello"))
    with pytest.raises(FileNotFoundError, match="not found in archive"):
        extract_dataset(archive_path, tmp_path / "out", "expected.txt")
