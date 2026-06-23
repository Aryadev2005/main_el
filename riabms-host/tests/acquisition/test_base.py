"""Tests for acquisition/base.py: retry decorator, checksum, extract, _get."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from riabms_host.acquisition.base import DatasetAcquirer, retry_on_error
from riabms_host.acquisition.exceptions import DatasetCorruptError, DatasetDownloadError


# ---------------------------------------------------------------------------
# Concrete stub – lets us test the base-class concrete methods.
# ---------------------------------------------------------------------------


class _StubAcquirer(DatasetAcquirer):
    """Minimal concrete implementation used only in tests."""

    def download(self, dest_dir: Path) -> Path:  # pragma: no cover
        return dest_dir / "stub.zip"


# ---------------------------------------------------------------------------
# retry_on_error decorator
# ---------------------------------------------------------------------------


class TestRetryOnError:
    def test_succeeds_on_first_attempt(self) -> None:
        calls: list[int] = []

        @retry_on_error(max_attempts=3, backoff_base=0.0)
        def func() -> str:
            calls.append(1)
            return "ok"

        with patch("riabms_host.acquisition.base.time.sleep"):
            assert func() == "ok"
        assert len(calls) == 1

    def test_retries_after_transient_failure_then_succeeds(self) -> None:
        calls: list[int] = []

        @retry_on_error(max_attempts=3, backoff_base=1.0)
        def func() -> str:
            calls.append(1)
            if len(calls) < 3:
                raise DatasetDownloadError("transient")
            return "recovered"

        with patch("riabms_host.acquisition.base.time.sleep") as mock_sleep:
            result = func()

        assert result == "recovered"
        assert len(calls) == 3
        assert mock_sleep.call_count == 2

    def test_raises_after_all_attempts_exhausted(self) -> None:
        @retry_on_error(max_attempts=3, backoff_base=1.0)
        def always_fails() -> None:
            raise DatasetDownloadError("permanent failure")

        with patch("riabms_host.acquisition.base.time.sleep"):
            with pytest.raises(DatasetDownloadError, match="permanent failure"):
                always_fails()

    def test_does_not_catch_corrupt_error(self) -> None:
        """DatasetCorruptError must NOT be swallowed by the retry decorator."""
        calls: list[int] = []

        @retry_on_error(max_attempts=3, backoff_base=1.0)
        def func() -> None:
            calls.append(1)
            raise DatasetCorruptError("bad checksum")

        with patch("riabms_host.acquisition.base.time.sleep"):
            with pytest.raises(DatasetCorruptError):
                func()

        assert len(calls) == 1  # not retried

    def test_exponential_backoff_sleep_values(self) -> None:
        @retry_on_error(max_attempts=3, backoff_base=2.0)
        def always_fails() -> None:
            raise DatasetDownloadError("x")

        with patch("riabms_host.acquisition.base.time.sleep") as mock_sleep:
            with pytest.raises(DatasetDownloadError):
                always_fails()

        sleep_args = [call.args[0] for call in mock_sleep.call_args_list]
        assert sleep_args == [2.0, 4.0]  # 2**0*2.0, 2**1*2.0


# ---------------------------------------------------------------------------
# verify_checksum
# ---------------------------------------------------------------------------


class TestVerifyChecksum:
    def test_returns_true_when_checksum_is_none(self, tmp_path: Path) -> None:
        f = tmp_path / "data.bin"
        f.write_bytes(b"anything")
        assert _StubAcquirer().verify_checksum(f, None) is True

    def test_returns_true_for_correct_digest(self, tmp_path: Path) -> None:
        content = b"battery telemetry"
        f = tmp_path / "data.bin"
        f.write_bytes(content)
        expected = hashlib.sha256(content).hexdigest()
        assert _StubAcquirer().verify_checksum(f, expected) is True

    def test_raises_corrupt_error_on_mismatch(self, tmp_path: Path) -> None:
        f = tmp_path / "data.bin"
        f.write_bytes(b"real content")
        bad_hash = "a" * 64  # plausible hex, definitely wrong
        with pytest.raises(DatasetCorruptError, match="Checksum mismatch"):
            _StubAcquirer().verify_checksum(f, bad_hash)

    def test_error_message_includes_filename(self, tmp_path: Path) -> None:
        f = tmp_path / "important.bin"
        f.write_bytes(b"x")
        with pytest.raises(DatasetCorruptError, match="important.bin"):
            _StubAcquirer().verify_checksum(f, "b" * 64)

    def test_accepts_uppercase_expected_digest(self, tmp_path: Path) -> None:
        content = b"case test"
        f = tmp_path / "data.bin"
        f.write_bytes(content)
        expected_upper = hashlib.sha256(content).hexdigest().upper()
        assert _StubAcquirer().verify_checksum(f, expected_upper) is True


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------


class TestExtract:
    def test_extracts_valid_zip(self, tmp_path: Path) -> None:
        archive = tmp_path / "test.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("hello.txt", "world")

        out_dir = tmp_path / "out"
        result = _StubAcquirer().extract(archive, out_dir)

        assert result == out_dir
        assert (out_dir / "hello.txt").read_text() == "world"

    def test_creates_dest_dir_if_absent(self, tmp_path: Path) -> None:
        archive = tmp_path / "test.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("a.txt", "")

        nested = tmp_path / "deep" / "nested"
        _StubAcquirer().extract(archive, nested)
        assert nested.exists()

    def test_raises_corrupt_error_on_bad_zip(self, tmp_path: Path) -> None:
        archive = tmp_path / "bad.zip"
        archive.write_bytes(b"not a zip file at all")

        with pytest.raises(DatasetCorruptError, match="Corrupt"):
            _StubAcquirer().extract(archive, tmp_path / "out")

    def test_raises_download_error_on_unknown_format(self, tmp_path: Path) -> None:
        archive = tmp_path / "data.rar"
        archive.write_bytes(b"Rar!")

        with pytest.raises(DatasetDownloadError, match="Unsupported archive format"):
            _StubAcquirer().extract(archive, tmp_path / "out")


# ---------------------------------------------------------------------------
# _get (network helper with retry)
# ---------------------------------------------------------------------------


class TestGetMethod:
    """Tests for DatasetAcquirer._get — all network calls mocked."""

    def test_returns_response_on_success(self) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None

        with patch("riabms_host.acquisition.base.requests.get", return_value=mock_resp):
            resp = _StubAcquirer()._get("http://example.com")

        assert resp is mock_resp

    def test_raises_download_error_on_http_error(self) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_resp.raise_for_status.side_effect = requests.HTTPError(
            response=mock_resp
        )

        with (
            patch("riabms_host.acquisition.base.requests.get", return_value=mock_resp),
            patch("riabms_host.acquisition.base.time.sleep"),
            pytest.raises(DatasetDownloadError, match="HTTP"),
        ):
            _StubAcquirer()._get("http://example.com/missing")

    def test_raises_download_error_on_connection_error(self) -> None:
        with (
            patch(
                "riabms_host.acquisition.base.requests.get",
                side_effect=requests.ConnectionError("refused"),
            ),
            patch("riabms_host.acquisition.base.time.sleep"),
            pytest.raises(DatasetDownloadError, match="Network error"),
        ):
            _StubAcquirer()._get("http://unreachable.local")

    def test_retries_on_connection_error_then_succeeds(self) -> None:
        good_resp = MagicMock()
        good_resp.raise_for_status.return_value = None

        with (
            patch(
                "riabms_host.acquisition.base.requests.get",
                side_effect=[
                    requests.ConnectionError("timeout"),
                    requests.ConnectionError("timeout"),
                    good_resp,
                ],
            ) as mock_get,
            patch("riabms_host.acquisition.base.time.sleep") as mock_sleep,
        ):
            resp = _StubAcquirer()._get("http://example.com")

        assert resp is good_resp
        assert mock_get.call_count == 3
        assert mock_sleep.call_count == 2

    def test_passes_stream_kwarg_to_requests(self) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None

        with patch(
            "riabms_host.acquisition.base.requests.get", return_value=mock_resp
        ) as mock_get:
            _StubAcquirer()._get("http://example.com", stream=True)

        _, kwargs = mock_get.call_args
        assert kwargs.get("stream") is True

    def test_enforces_30s_timeout(self) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None

        with patch(
            "riabms_host.acquisition.base.requests.get", return_value=mock_resp
        ) as mock_get:
            _StubAcquirer()._get("http://example.com")

        _, kwargs = mock_get.call_args
        assert kwargs.get("timeout") == 30
