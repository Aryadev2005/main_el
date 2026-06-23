"""Tests for parsing/oxford_parser.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from riabms_host.parsing.oxford_parser import OxfordBatteryParser


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _make_cell_data_release_a(voltage: float = 4.0) -> dict:
    """Release-A naming: Ch / D sub-structs."""
    time = np.array([0.0, 1.0, 2.0])
    return {
        "Ch": {
            "V": np.array([voltage - 0.1, voltage, voltage + 0.05]),
            "I": np.array([0.74, 0.74, 0.74]),
            "T": np.array([40.0, 40.1, 40.2]),
            "t": time,
            "Ah": np.array([0.0, 0.37, 0.74]),
        },
        "D": {
            "V": np.array([voltage, voltage - 0.05, voltage - 0.2]),
            "I": np.array([-0.74, -0.74, -0.74]),
            "T": np.array([40.0, 40.2, 40.4]),
            "t": time,
            "Ah": np.array([0.0, 0.37, 0.68]),
        },
    }


def _make_cell_data_release_b(cell_n: int = 1) -> dict:
    """Release-B naming: C{n}ch / C{n}dc sub-structs."""
    return {
        f"C{cell_n}ch": {
            "V": np.array([3.9, 4.0, 4.1]),
            "I": np.array([0.74, 0.74, 0.74]),
            "t": np.array([0.0, 1.0, 2.0]),
            "Ah": np.array([0.0, 0.37, 0.74]),
        },
        f"C{cell_n}dc": {
            "V": np.array([4.0, 3.8, 3.5]),
            "I": np.array([-0.74, -0.74, -0.74]),
            "t": np.array([0.0, 1.0, 2.0]),
            "Ah": np.array([0.0, 0.37, 0.68]),
        },
    }


def _make_mat_data(n_cells: int = 2, release: str = "a") -> dict:
    mat: dict = {}
    for i in range(1, n_cells + 1):
        if release == "a":
            mat[f"Cell{i}"] = _make_cell_data_release_a(voltage=3.9 + i * 0.05)
        else:
            mat[f"Cell{i}"] = _make_cell_data_release_b(cell_n=i)
    return mat


# ---------------------------------------------------------------------------
# inspect_structure
# ---------------------------------------------------------------------------


class TestInspectStructure:
    def test_returns_dict_of_keys(self, tmp_path: Path) -> None:
        mat_path = tmp_path / "oxford.mat"
        with patch(
            "riabms_host.parsing.oxford_parser.load_mat_struct",
            return_value=_make_mat_data(n_cells=2),
        ):
            structure = OxfordBatteryParser().inspect_structure(mat_path)

        assert "Cell1" in structure
        assert "Cell2" in structure
        assert isinstance(structure["Cell1"], list)


# ---------------------------------------------------------------------------
# parse_mat_file — Release A
# ---------------------------------------------------------------------------


class TestParseMathFileReleaseA:
    def _run(self, mat_data: dict, tmp_path: Path) -> pd.DataFrame:
        mat_path = tmp_path / "oxford.mat"
        with patch(
            "riabms_host.parsing.oxford_parser.load_mat_struct",
            return_value=mat_data,
        ):
            return OxfordBatteryParser().parse_mat_file(mat_path)

    def test_produces_two_rows_per_cell(self, tmp_path: Path) -> None:
        df = self._run(_make_mat_data(n_cells=1, release="a"), tmp_path)
        assert len(df) == 2  # charge + discharge

    def test_cell_ids_correct(self, tmp_path: Path) -> None:
        df = self._run(_make_mat_data(n_cells=3, release="a"), tmp_path)
        assert set(df["cell_id"].unique()) == {"Cell1", "Cell2", "Cell3"}

    def test_segment_types_present(self, tmp_path: Path) -> None:
        df = self._run(_make_mat_data(n_cells=1, release="a"), tmp_path)
        types = set(df["segment_type"].unique())
        assert "charge" in types
        assert "discharge" in types

    def test_voltage_array_in_cells(self, tmp_path: Path) -> None:
        df = self._run(_make_mat_data(n_cells=1, release="a"), tmp_path)
        charge_row = df[df["segment_type"] == "charge"].iloc[0]
        assert isinstance(charge_row["voltage_v"], np.ndarray)
        assert len(charge_row["voltage_v"]) == 3

    def test_capacity_is_final_ah_value(self, tmp_path: Path) -> None:
        df = self._run(_make_mat_data(n_cells=1, release="a"), tmp_path)
        charge_row = df[df["segment_type"] == "charge"].iloc[0]
        assert charge_row["capacity_ah"] == pytest.approx(0.74)

    def test_empty_when_no_cell_vars(self, tmp_path: Path) -> None:
        mat_path = tmp_path / "empty.mat"
        with patch(
            "riabms_host.parsing.oxford_parser.load_mat_struct",
            return_value={"some_other_var": {"x": 1}},
        ):
            df = OxfordBatteryParser().parse_mat_file(mat_path)
        assert df.empty


# ---------------------------------------------------------------------------
# parse_mat_file — Release B
# ---------------------------------------------------------------------------


class TestParseMathFileReleaseB:
    def _run(self, mat_data: dict, tmp_path: Path) -> pd.DataFrame:
        mat_path = tmp_path / "oxford.mat"
        with patch(
            "riabms_host.parsing.oxford_parser.load_mat_struct",
            return_value=mat_data,
        ):
            return OxfordBatteryParser().parse_mat_file(mat_path)

    def test_detects_release_b_naming(self, tmp_path: Path) -> None:
        df = self._run(_make_mat_data(n_cells=1, release="b"), tmp_path)
        assert len(df) == 2  # C1ch + C1dc

    def test_segment_types_from_release_b(self, tmp_path: Path) -> None:
        df = self._run(_make_mat_data(n_cells=1, release="b"), tmp_path)
        types = set(df["segment_type"].unique())
        assert "charge" in types
        assert "discharge" in types


# ---------------------------------------------------------------------------
# parse_all
# ---------------------------------------------------------------------------


class TestParseAll:
    def test_parse_all_returns_df_from_mat_files(self, tmp_path: Path) -> None:
        (tmp_path / "oxford_battery.mat").write_bytes(b"placeholder")

        with patch(
            "riabms_host.parsing.oxford_parser.load_mat_struct",
            return_value=_make_mat_data(n_cells=2),
        ):
            df = OxfordBatteryParser().parse_all(tmp_path)

        assert not df.empty
        assert {"Cell1", "Cell2"} <= set(df["cell_id"].unique())

    def test_parse_all_empty_dir(self, tmp_path: Path) -> None:
        df = OxfordBatteryParser().parse_all(tmp_path)
        assert df.empty
