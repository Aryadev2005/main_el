"""Tests for parsing/mat_loader.py.

Strategy
--------
* Use ``scipy.io.savemat`` to create small real ``.mat`` files so we exercise
  the actual loadmat round-trip for flat and one-level-nested cases.
* Use ``FakeMatStruct`` (from conftest) to test ``_mat_struct_to_dict``
  directly for complex struct-array and 0-d-array cases without needing
  the savemat → loadmat round-trip to produce those exact types.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import scipy.io

from riabms_host.acquisition.exceptions import DatasetCorruptError
from riabms_host.parsing.mat_loader import _is_mat_struct, _mat_struct_to_dict, load_mat_struct
from tests.parsing.conftest import FakeMatStruct


# ---------------------------------------------------------------------------
# _is_mat_struct
# ---------------------------------------------------------------------------


class TestIsMatStruct:
    def test_true_for_fake_mat_struct(self) -> None:
        assert _is_mat_struct(FakeMatStruct(x=1)) is True

    def test_false_for_plain_dict(self) -> None:
        assert _is_mat_struct({"x": 1}) is False

    def test_false_for_numpy_array(self) -> None:
        assert _is_mat_struct(np.array([1, 2])) is False

    def test_false_for_scalar(self) -> None:
        assert _is_mat_struct(42.0) is False


# ---------------------------------------------------------------------------
# _mat_struct_to_dict  (using FakeMatStruct — no file I/O needed)
# ---------------------------------------------------------------------------


class TestMatStructToDict:
    def test_flat_struct_to_dict(self) -> None:
        obj = FakeMatStruct(a=1.0, b="hello")
        result = _mat_struct_to_dict(obj)
        assert result == {"a": 1.0, "b": "hello"}

    def test_nested_struct(self) -> None:
        inner = FakeMatStruct(x=42.0)
        outer = FakeMatStruct(data=inner, label="test")
        result = _mat_struct_to_dict(outer)
        assert result == {"data": {"x": 42.0}, "label": "test"}

    def test_numeric_array_passes_through(self) -> None:
        arr = np.array([1.0, 2.0, 3.0])
        result = _mat_struct_to_dict(arr)
        np.testing.assert_array_equal(result, arr)

    def test_object_array_of_structs(self) -> None:
        s1 = FakeMatStruct(type="charge", value=1.0)
        s2 = FakeMatStruct(type="discharge", value=2.0)
        arr = np.array([s1, s2], dtype=object)
        result = _mat_struct_to_dict(arr)
        assert result == [
            {"type": "charge", "value": 1.0},
            {"type": "discharge", "value": 2.0},
        ]

    def test_zero_d_object_array_unwrapped(self) -> None:
        inner = FakeMatStruct(v=99.0)
        arr = np.empty((), dtype=object)
        arr[()] = inner
        result = _mat_struct_to_dict(arr)
        assert result == {"v": 99.0}

    def test_scalar_passthrough(self) -> None:
        assert _mat_struct_to_dict(3.14) == 3.14

    def test_string_passthrough(self) -> None:
        assert _mat_struct_to_dict("discharge") == "discharge"

    def test_deeply_nested_struct_array(self) -> None:
        """Mimics: battery.cycle[].data (the real NASA PCoE pattern)."""
        data_struct = FakeMatStruct(
            Voltage_measured=np.array([4.0, 3.9]),
            Capacity=np.array([0.5, 1.0]),
        )
        cycle = FakeMatStruct(type="discharge", data=data_struct)
        cycles = np.array([cycle], dtype=object)
        battery = FakeMatStruct(cycle=cycles)

        result = _mat_struct_to_dict(battery)
        assert result["cycle"][0]["type"] == "discharge"
        np.testing.assert_array_equal(
            result["cycle"][0]["data"]["Voltage_measured"], [4.0, 3.9]
        )


# ---------------------------------------------------------------------------
# load_mat_struct  (round-trip through real scipy savemat / loadmat)
# ---------------------------------------------------------------------------


class TestLoadMatStruct:
    def test_loads_flat_struct(self, tmp_path: Path) -> None:
        mat_path = tmp_path / "flat.mat"
        scipy.io.savemat(
            str(mat_path),
            {"sensor": {"voltage": 3.7, "current": -0.5}},
        )
        result = load_mat_struct(mat_path)
        assert "sensor" in result
        assert result["sensor"]["voltage"] == pytest.approx(3.7)
        assert result["sensor"]["current"] == pytest.approx(-0.5)

    def test_strips_scipy_meta_keys(self, tmp_path: Path) -> None:
        mat_path = tmp_path / "meta.mat"
        scipy.io.savemat(str(mat_path), {"x": 1.0})
        result = load_mat_struct(mat_path)
        dunder_keys = [k for k in result if k.startswith("__")]
        assert dunder_keys == []

    def test_loads_nested_struct(self, tmp_path: Path) -> None:
        mat_path = tmp_path / "nested.mat"
        scipy.io.savemat(
            str(mat_path),
            {"outer": {"inner": {"value": 99.0}}},
        )
        result = load_mat_struct(mat_path)
        assert result["outer"]["inner"]["value"] == pytest.approx(99.0)

    def test_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_mat_struct(tmp_path / "ghost.mat")

    def test_raises_corrupt_error_on_bad_file(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.mat"
        bad.write_bytes(b"not a matlab file at all")
        with pytest.raises(DatasetCorruptError):
            load_mat_struct(bad)

    def test_cycle_array_round_trip(self, tmp_path: Path) -> None:
        """Two-cycle battery: list of dicts → cell array → list of dicts."""
        mat_path = tmp_path / "B0005.mat"
        scipy.io.savemat(
            str(mat_path),
            {
                "B0005": {
                    "cycle": [
                        {
                            "type": "discharge",
                            "ambient_temperature": 24.0,
                            "time": np.array([2007.0, 5.0, 29.0, 18.0, 35.0, 14.0]),
                            "data": {
                                "Voltage_measured": np.array([4.0, 3.9, 3.8]),
                                "Current_measured": np.array([-0.5, -0.5, -0.5]),
                                "Time": np.array([0.0, 1.0, 2.0]),
                                "Capacity": np.array([0.5, 1.0, 1.5]),
                            },
                        },
                        {
                            "type": "impedance",
                            "ambient_temperature": 24.0,
                            "time": np.array([2007.0, 5.0, 30.0, 10.0, 0.0, 0.0]),
                            "data": {"Re": np.float64(0.14), "Rct": np.float64(0.05)},
                        },
                    ]
                }
            },
        )
        result = load_mat_struct(mat_path)
        cycles = result["B0005"]["cycle"]
        assert isinstance(cycles, list)
        assert len(cycles) == 2
        assert cycles[0]["type"] == "discharge"
        assert cycles[1]["type"] == "impedance"
        np.testing.assert_array_almost_equal(
            cycles[0]["data"]["Capacity"], [0.5, 1.0, 1.5]
        )
