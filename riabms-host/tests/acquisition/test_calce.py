"""Tests for acquisition/calce.py — manual-download stub."""

from __future__ import annotations

from pathlib import Path

import pytest

from riabms_host.acquisition.calce import CALCEAcquirer, _ACCESS_URL, _MANUAL_DEST


class TestCALCEAcquirer:
    def test_download_raises_not_implemented(self, tmp_path: Path) -> None:
        with pytest.raises(NotImplementedError):
            CALCEAcquirer().download(tmp_path)

    def test_error_message_mentions_calce_website(self, tmp_path: Path) -> None:
        with pytest.raises(NotImplementedError) as exc_info:
            CALCEAcquirer().download(tmp_path)
        assert "calce.umd.edu" in str(exc_info.value)

    def test_error_message_references_manual_dest(self, tmp_path: Path) -> None:
        with pytest.raises(NotImplementedError) as exc_info:
            CALCEAcquirer().download(tmp_path)
        assert _MANUAL_DEST in str(exc_info.value)

    def test_error_message_is_deliberate_not_a_bug(self, tmp_path: Path) -> None:
        with pytest.raises(NotImplementedError) as exc_info:
            CALCEAcquirer().download(tmp_path)
        msg = str(exc_info.value).lower()
        assert "deliberate" in msg or "intentional" in msg or "not a bug" in msg

    def test_access_url_constant_points_to_calce(self) -> None:
        assert "calce" in _ACCESS_URL.lower()
        assert _ACCESS_URL.startswith("https://")

    def test_manual_dest_constant_is_under_data_raw(self) -> None:
        assert _MANUAL_DEST.startswith("data/raw/")
