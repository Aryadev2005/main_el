"""Tests for acquisition/oxford_battery.py — all network calls mocked."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from riabms_host.acquisition.exceptions import DatasetDownloadError
from riabms_host.acquisition.oxford_battery import OxfordBatteryAcquirer, _ARCHIVE_NAME


# ---------------------------------------------------------------------------
# Shared HTML fixtures
# ---------------------------------------------------------------------------

_HTML_WITH_ZIP_LINK = """
<html><body>
  <h1>Oxford Battery Degradation Dataset</h1>
  <a href="https://databank.ora.ox.ac.uk/files/oxford_battery.zip">Dataset files</a>
</body></html>
"""

_HTML_WITH_RELATIVE_LINK = """
<html><body>
  <a href="/downloads/oxford_data.zip">Oxford data</a>
</body></html>
"""

_HTML_WITH_DOWNLOAD_TEXT = """
<html><body>
  <a href="https://example.com/data_v2.mat">Download dataset</a>
</body></html>
"""

_HTML_NO_LINKS = """
<html><body>
  <p>No download links here.</p>
  <a href="https://example.com/about">About</a>
</body></html>
"""


# ---------------------------------------------------------------------------
# _resolve_download_url
# ---------------------------------------------------------------------------


class TestResolveDownloadUrl:
    def test_finds_link_by_zip_extension(self) -> None:
        url = OxfordBatteryAcquirer()._resolve_download_url(_HTML_WITH_ZIP_LINK)
        assert url == "https://databank.ora.ox.ac.uk/files/oxford_battery.zip"

    def test_makes_relative_href_absolute(self) -> None:
        url = OxfordBatteryAcquirer()._resolve_download_url(_HTML_WITH_RELATIVE_LINK)
        assert url.startswith("https://ora.ox.ac.uk")
        assert url.endswith("/downloads/oxford_data.zip")

    def test_falls_back_to_download_text_heuristic(self) -> None:
        url = OxfordBatteryAcquirer()._resolve_download_url(_HTML_WITH_DOWNLOAD_TEXT)
        assert "data_v2.mat" in url

    def test_raises_when_no_link_found(self) -> None:
        with pytest.raises(DatasetDownloadError) as exc_info:
            OxfordBatteryAcquirer()._resolve_download_url(_HTML_NO_LINKS)
        msg = str(exc_info.value)
        assert "manually" in msg.lower()
        assert "data/raw/oxford" in msg

    def test_error_message_includes_ora_url(self) -> None:
        with pytest.raises(DatasetDownloadError) as exc_info:
            OxfordBatteryAcquirer()._resolve_download_url(_HTML_NO_LINKS)
        assert "ora.ox.ac.uk" in str(exc_info.value)

    @pytest.mark.parametrize("ext", [".zip", ".mat", ".tar.gz", ".csv"])
    def test_accepts_various_extensions(self, ext: str) -> None:
        html = f'<a href="https://example.com/data{ext}">link</a>'
        url = OxfordBatteryAcquirer()._resolve_download_url(html)
        assert url.endswith(ext)


# ---------------------------------------------------------------------------
# download()
# ---------------------------------------------------------------------------


def _make_response(
    text: str = "",
    chunks: list[bytes] | None = None,
    content_length: int | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.text = text
    resp.headers = {"content-length": str(content_length)} if content_length else {}
    resp.iter_content.return_value = iter(chunks or [])
    return resp


class TestOxfordDownload:
    def test_download_two_step_get_then_stream(self, tmp_path: Path) -> None:
        """First _get fetches the page; second _get streams the archive."""
        page_resp = _make_response(text=_HTML_WITH_ZIP_LINK)
        file_resp = _make_response(chunks=[b"zip_bytes"], content_length=9)

        with patch(
            "riabms_host.acquisition.base.requests.get",
            side_effect=[page_resp, file_resp],
        ) as mock_get:
            archive = OxfordBatteryAcquirer().download(tmp_path)

        assert mock_get.call_count == 2
        assert archive.read_bytes() == b"zip_bytes"

    def test_download_skips_if_archive_exists(self, tmp_path: Path) -> None:
        existing = tmp_path / _ARCHIVE_NAME
        existing.write_bytes(b"cached")

        with patch("riabms_host.acquisition.base.requests.get") as mock_get:
            result = OxfordBatteryAcquirer().download(tmp_path)

        mock_get.assert_not_called()
        assert result == existing

    def test_download_raises_when_no_link_on_page(self, tmp_path: Path) -> None:
        page_resp = _make_response(text=_HTML_NO_LINKS)

        with (
            patch(
                "riabms_host.acquisition.base.requests.get",
                return_value=page_resp,
            ),
            pytest.raises(DatasetDownloadError, match="manually"),
        ):
            OxfordBatteryAcquirer().download(tmp_path)

    def test_archive_written_correctly(self, tmp_path: Path) -> None:
        payload = b"oxford_data_payload"
        page_resp = _make_response(text=_HTML_WITH_ZIP_LINK)
        file_resp = _make_response(chunks=[payload])

        with patch(
            "riabms_host.acquisition.base.requests.get",
            side_effect=[page_resp, file_resp],
        ):
            archive = OxfordBatteryAcquirer().download(tmp_path)

        assert archive.name == _ARCHIVE_NAME
        assert archive.read_bytes() == payload
