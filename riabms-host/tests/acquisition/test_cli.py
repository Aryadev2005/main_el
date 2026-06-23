"""Tests for acquisition/cli.py — acquirer classes mocked to avoid network.

The module-level ``_ACQUIRERS`` dict in cli.py is populated at import time,
so patching individual class names would not affect it.  We use
``unittest.mock.patch.dict`` on ``riabms_host.acquisition.cli._ACQUIRERS``
to replace entries with mock callables that return pre-configured instances.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from riabms_host.acquisition.cli import main
from riabms_host.acquisition.exceptions import DatasetCorruptError, DatasetDownloadError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_acquirer_instance(archive_name: str = "mock.zip") -> MagicMock:
    """Return a mock acquirer instance whose download/extract succeed."""
    inst = MagicMock()
    inst.download.side_effect = lambda dest: dest / archive_name
    inst.extract.side_effect = lambda archive, dest: dest
    return inst


def _acquirer_entry(inst: MagicMock) -> MagicMock:
    """Wrap *inst* in a callable mock so ``_ACQUIRERS[name]()`` returns it."""
    return MagicMock(return_value=inst)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCLIMain:
    def test_nasa_pcoe_exits_zero_on_success(self, tmp_path: Path) -> None:
        inst = _mock_acquirer_instance("nasa_pcoe.zip")
        overrides = {"nasa_pcoe": _acquirer_entry(inst)}

        with patch.dict("riabms_host.acquisition.cli._ACQUIRERS", overrides):
            code = main(["--dataset", "nasa_pcoe", "--dest", str(tmp_path)])

        assert code == 0
        inst.download.assert_called_once_with(tmp_path)
        inst.extract.assert_called_once()

    def test_oxford_exits_zero_on_success(self, tmp_path: Path) -> None:
        inst = _mock_acquirer_instance("oxford_battery.zip")
        overrides = {"oxford": _acquirer_entry(inst)}

        with patch.dict("riabms_host.acquisition.cli._ACQUIRERS", overrides):
            code = main(["--dataset", "oxford", "--dest", str(tmp_path)])

        assert code == 0

    def test_calce_exits_zero_and_logs_warning(self, tmp_path: Path) -> None:
        """CALCE NotImplementedError must produce a warning, not exit code 1."""
        inst = MagicMock()
        inst.download.side_effect = NotImplementedError("manual steps required")
        overrides = {"calce": _acquirer_entry(inst)}

        with patch.dict("riabms_host.acquisition.cli._ACQUIRERS", overrides):
            code = main(["--dataset", "calce", "--dest", str(tmp_path)])

        assert code == 0

    def test_download_error_exits_one(self, tmp_path: Path) -> None:
        inst = MagicMock()
        inst.download.side_effect = DatasetDownloadError("connection refused")
        overrides = {"nasa_pcoe": _acquirer_entry(inst)}

        with patch.dict("riabms_host.acquisition.cli._ACQUIRERS", overrides):
            code = main(["--dataset", "nasa_pcoe", "--dest", str(tmp_path)])

        assert code == 1

    def test_corrupt_error_from_extract_exits_one(self, tmp_path: Path) -> None:
        inst = _mock_acquirer_instance()
        inst.extract.side_effect = DatasetCorruptError("bad zip")
        overrides = {"nasa_pcoe": _acquirer_entry(inst)}

        with patch.dict("riabms_host.acquisition.cli._ACQUIRERS", overrides):
            code = main(["--dataset", "nasa_pcoe", "--dest", str(tmp_path)])

        assert code == 1

    def test_no_extract_flag_skips_extract(self, tmp_path: Path) -> None:
        inst = _mock_acquirer_instance()
        overrides = {"nasa_pcoe": _acquirer_entry(inst)}

        with patch.dict("riabms_host.acquisition.cli._ACQUIRERS", overrides):
            code = main(
                ["--dataset", "nasa_pcoe", "--dest", str(tmp_path), "--no-extract"]
            )

        assert code == 0
        inst.extract.assert_not_called()

    def test_all_runs_every_acquirer_key(self, tmp_path: Path) -> None:
        nasa_inst = _mock_acquirer_instance("nasa_pcoe.zip")
        oxford_inst = _mock_acquirer_instance("oxford_battery.zip")
        calce_inst = MagicMock()
        calce_inst.download.side_effect = NotImplementedError("manual")

        overrides = {
            "nasa_pcoe": _acquirer_entry(nasa_inst),
            "oxford": _acquirer_entry(oxford_inst),
            "calce": _acquirer_entry(calce_inst),
        }

        with patch.dict("riabms_host.acquisition.cli._ACQUIRERS", overrides):
            code = main(["--dataset", "all", "--dest", str(tmp_path)])

        assert code == 0
        nasa_inst.download.assert_called_once()
        oxford_inst.download.assert_called_once()
        calce_inst.download.assert_called_once()

    def test_all_returns_one_if_any_dataset_hard_fails(self, tmp_path: Path) -> None:
        nasa_inst = MagicMock()
        nasa_inst.download.side_effect = DatasetDownloadError("timeout")
        oxford_inst = _mock_acquirer_instance()
        calce_inst = MagicMock()
        calce_inst.download.side_effect = NotImplementedError("manual")

        overrides = {
            "nasa_pcoe": _acquirer_entry(nasa_inst),
            "oxford": _acquirer_entry(oxford_inst),
            "calce": _acquirer_entry(calce_inst),
        }

        with patch.dict("riabms_host.acquisition.cli._ACQUIRERS", overrides):
            code = main(["--dataset", "all", "--dest", str(tmp_path)])

        assert code == 1

    def test_invalid_dataset_choice_raises_system_exit(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(SystemExit):
            main(["--dataset", "unknown_dataset", "--dest", str(tmp_path)])

    def test_dest_dir_is_created_if_absent(self, tmp_path: Path) -> None:
        nested = tmp_path / "new" / "dir"
        inst = _mock_acquirer_instance()
        overrides = {"nasa_pcoe": _acquirer_entry(inst)}

        with patch.dict("riabms_host.acquisition.cli._ACQUIRERS", overrides):
            main(["--dataset", "nasa_pcoe", "--dest", str(nested)])

        assert nested.exists()
