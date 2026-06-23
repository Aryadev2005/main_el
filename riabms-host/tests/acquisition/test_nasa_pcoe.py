"""Tests for acquisition/nasa_pcoe.py — all network calls mocked."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from riabms_host.acquisition.nasa_pcoe import NASAPCoEAcquirer, _ARCHIVE_NAME


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_streaming_response(chunks: list[bytes], content_length: int | None = None) -> MagicMock:
    """Build a mock streaming requests.Response."""
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.headers = {"content-length": str(content_length)} if content_length else {}
    resp.iter_content.return_value = iter(chunks)
    return resp


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestNASAPCoEAcquirer:
    def test_download_writes_chunks_to_archive(self, tmp_path: Path) -> None:
        chunks = [b"chunk_one_", b"chunk_two_"]
        resp = _make_streaming_response(chunks, content_length=20)

        with patch("riabms_host.acquisition.base.requests.get", return_value=resp):
            archive = NASAPCoEAcquirer().download(tmp_path)

        assert archive == tmp_path / _ARCHIVE_NAME
        assert archive.read_bytes() == b"chunk_one_chunk_two_"

    def test_download_returns_correct_path(self, tmp_path: Path) -> None:
        resp = _make_streaming_response([b"data"])

        with patch("riabms_host.acquisition.base.requests.get", return_value=resp):
            result = NASAPCoEAcquirer().download(tmp_path)

        assert result.name == _ARCHIVE_NAME
        assert result.parent == tmp_path

    def test_download_skips_if_archive_exists(self, tmp_path: Path) -> None:
        existing = tmp_path / _ARCHIVE_NAME
        existing.write_bytes(b"cached")

        with patch("riabms_host.acquisition.base.requests.get") as mock_get:
            result = NASAPCoEAcquirer().download(tmp_path)

        mock_get.assert_not_called()
        assert result == existing

    def test_download_creates_dest_dir_if_absent(self, tmp_path: Path) -> None:
        nested = tmp_path / "deep" / "raw"
        resp = _make_streaming_response([b"x"])

        with patch("riabms_host.acquisition.base.requests.get", return_value=resp):
            NASAPCoEAcquirer().download(nested)

        assert nested.exists()

    def test_download_handles_missing_content_length(self, tmp_path: Path) -> None:
        """tqdm must handle total=None when the server omits Content-Length."""
        resp = _make_streaming_response([b"abc"])  # no content_length

        with patch("riabms_host.acquisition.base.requests.get", return_value=resp):
            archive = NASAPCoEAcquirer().download(tmp_path)

        assert archive.read_bytes() == b"abc"

    def test_download_uses_dataset_url_attribute(self, tmp_path: Path) -> None:
        """dataset_url attribute is forwarded to requests.get."""
        resp = _make_streaming_response([b"ok"])

        acquirer = NASAPCoEAcquirer()
        acquirer.dataset_url = "http://mock.local/nasa.zip"

        with patch("riabms_host.acquisition.base.requests.get", return_value=resp) as mock_get:
            NASAPCoEAcquirer().download(tmp_path)

        called_url = mock_get.call_args.args[0]
        assert "NASA" in called_url or "phm-datasets" in called_url
