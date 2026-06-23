"""Parser for the Oxford Battery Degradation Dataset.

Dataset context
---------------
ORA record UUID: 03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac
Published by David Howey's group (University of Oxford, ~2015).
8 Kokam 740 mAh lithium polymer pouch cells cycled at 40°C.

Known .mat layout (verified from published readme)
----------------------------------------------------
The archive ships a ``readme.txt`` — this parser reads it on first access and
logs its contents so the user can verify the field mapping.

Top-level variables inside the ``.mat`` file are named ``Cell1`` … ``Cell8``.
Each ``CellN`` is a struct. Field names vary slightly between the two release
versions known to be hosted on ORA:

  Release A (common):
    CellN.{Ch, D, ...}           — charge / discharge data
    Ch.{V, I, T, t, Ah, ...}

  Release B (alternate naming):
    CellN.{C{N}ch, C{N}dc, OCVch, OCVdc}

The parser tries both patterns and warns when neither matches.  If the
structure differs from both expected patterns the user is directed to run
:meth:`OxfordBatteryParser.inspect_structure` which dumps a full key/field
inventory.

Output schema (one row per test segment)
-----------------------------------------
cell_id        str          ``'Cell1'`` … ``'Cell8'``
segment_index  int          0-based index within the test type
segment_type   str          ``'charge'``, ``'discharge'``, ``'ocv_charge'``,
                            or ``'ocv_discharge'``
capacity_ah    float|NaN    Final cumulative Ah (from ``Ah`` or ``Q`` field)
voltage_v      ndarray|None Time-series terminal voltage
current_a      ndarray|None Time-series current (positive = charge)
temperature_c  ndarray|None Time-series cell temperature
time_s         ndarray|None Time in seconds from segment start
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from riabms_host.parsing.mat_loader import load_mat_struct
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

# --- Field-name mapping tables -------------------------------------------
# Each entry: (segment_type_label, key_in_CellN_struct)
_RELEASE_A_SEGMENTS = [
    ("charge", "Ch"),
    ("discharge", "D"),
    ("ocv_charge", "OCVch"),
    ("ocv_discharge", "OCVdc"),
]

_RELEASE_B_SEGMENTS = [
    ("charge", "C{n}ch"),
    ("discharge", "C{n}dc"),
    ("ocv_charge", "OCVch"),
    ("ocv_discharge", "OCVdc"),
]

# Possible field names for each measurement within a segment struct.
_V_KEYS = ("V", "Voltage", "voltage", "Volt")
_I_KEYS = ("I", "Current", "current")
_T_KEYS = ("T", "Temp", "Temperature", "temperature")
_t_KEYS = ("t", "Time", "time")
_Ah_KEYS = ("Ah", "Q", "Capacity", "capacity")

_CELL_NAMES = [f"Cell{n}" for n in range(1, 9)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _first_array(d: dict[str, Any], keys: tuple[str, ...]) -> np.ndarray | None:
    """Return the first key in *keys* that exists in *d* as an array, or None."""
    for key in keys:
        val = d.get(key)
        if val is not None and isinstance(val, np.ndarray) and val.size > 0:
            return val.astype(float, copy=False)
    return None


def _final_scalar(d: dict[str, Any], keys: tuple[str, ...]) -> float:
    """Return the last element of the first matching array, or NaN."""
    arr = _first_array(d, keys)
    if arr is None:
        return np.nan
    return float(arr.flat[-1])


def _resolve_segment_key(cell_n: int, template: str) -> str:
    """Substitute ``{n}`` placeholder with the cell number."""
    return template.replace("{n}", str(cell_n))


# ---------------------------------------------------------------------------
# Public parser
# ---------------------------------------------------------------------------


class OxfordBatteryParser:
    """Parse the Oxford Battery Degradation Dataset ``.mat`` file.

    Example::

        parser = OxfordBatteryParser()
        # First, inspect what's actually in the file:
        structure = parser.inspect_structure(Path("data/raw/oxford/oxford_battery.mat"))
        print(structure)

        # Then parse:
        df = parser.parse_all(Path("data/raw/oxford/"))
    """

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def inspect_structure(self, mat_path: Path) -> dict[str, Any]:
        """Dump top-level variable names and their first-level field names.

        Use this to verify the field layout before relying on the parser,
        especially if a newer dataset release has altered naming conventions.

        Args:
            mat_path: Path to the ``.mat`` file.

        Returns:
            ``{variable_name: [field1, field2, …] | type_name}``
        """
        mat_data = load_mat_struct(mat_path)
        structure: dict[str, Any] = {}
        for key, val in mat_data.items():
            if isinstance(val, dict):
                structure[key] = list(val.keys())
            elif isinstance(val, list) and val and isinstance(val[0], dict):
                structure[key] = f"list[dict] len={len(val)} fields={list(val[0].keys())}"
            else:
                structure[key] = type(val).__name__
        return structure

    def parse_mat_file(self, mat_path: Path) -> pd.DataFrame:
        """Parse one ``.mat`` file containing Cell1 … Cell8 structs.

        The method auto-detects Release A vs Release B field naming.  Any cell
        or segment that cannot be decoded is skipped with an error log.

        Args:
            mat_path: Path to the ``.mat`` file.

        Returns:
            DataFrame with one row per test segment across all cells.
        """
        self._try_log_readme(mat_path.parent)
        mat_data = load_mat_struct(mat_path)

        rows: list[dict[str, Any]] = []
        found_any_cell = False

        for cell_name in _CELL_NAMES:
            cell_data = mat_data.get(cell_name)
            if cell_data is None:
                continue
            if not isinstance(cell_data, dict):
                logger.warning(
                    "Oxford: '%s' is not a struct (got %s) — skipping.",
                    cell_name, type(cell_data).__name__,
                )
                continue

            found_any_cell = True
            cell_n = int(cell_name.replace("Cell", ""))
            cell_rows = self._parse_cell(cell_data, cell_name, cell_n)
            rows.extend(cell_rows)

        if not found_any_cell:
            logger.warning(
                "Oxford: no Cell1..Cell8 variables found in %s.  "
                "Run inspect_structure() to see available keys.",
                mat_path.name,
            )
            return self._empty_frame()

        return pd.DataFrame(rows)

    def parse_all(self, raw_dir: Path) -> pd.DataFrame:
        """Parse all ``.mat`` files in *raw_dir* and concatenate.

        Args:
            raw_dir: Directory containing extracted Oxford dataset files
                (typically ``data/raw/oxford/``).

        Returns:
            Combined DataFrame across all cells and files, sorted by
            ``cell_id`` and ``segment_index``.
        """
        mat_files = sorted(raw_dir.rglob("*.mat"))
        if not mat_files:
            logger.warning("Oxford: no .mat files found under %s", raw_dir)
            return self._empty_frame()

        parts: list[pd.DataFrame] = []
        for mat_file in mat_files:
            try:
                df = self.parse_mat_file(mat_file)
                if not df.empty:
                    parts.append(df)
            except Exception as exc:  # noqa: BLE001
                logger.error("Skipping %s — parse failed: %s", mat_file.name, exc)

        if not parts:
            return self._empty_frame()

        combined = pd.concat(parts, ignore_index=True)
        return combined.sort_values(["cell_id", "segment_index"], ignore_index=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_cell(
        self,
        cell_data: dict[str, Any],
        cell_name: str,
        cell_n: int,
    ) -> list[dict[str, Any]]:
        """Parse all segments for one CellN struct.

        Tries Release-A naming first, then Release-B.
        """
        rows: list[dict[str, Any]] = []

        # Release A: Ch / D / OCVch / OCVdc
        release_a_hit = False
        for seg_type, key in _RELEASE_A_SEGMENTS:
            seg_data = cell_data.get(key)
            if seg_data is None:
                continue
            release_a_hit = True
            rows.extend(
                self._parse_segment_data(seg_data, cell_name, seg_type)
            )

        if release_a_hit:
            return rows

        # Release B: C{n}ch / C{n}dc / OCVch / OCVdc
        for seg_type, key_template in _RELEASE_B_SEGMENTS:
            key = _resolve_segment_key(cell_n, key_template)
            seg_data = cell_data.get(key)
            if seg_data is None:
                continue
            rows.extend(
                self._parse_segment_data(seg_data, cell_name, seg_type)
            )

        if not rows:
            logger.warning(
                "Oxford: '%s' matched neither Release-A nor Release-B segment keys.  "
                "Available keys: %s",
                cell_name, list(cell_data.keys()),
            )

        return rows

    def _parse_segment_data(
        self,
        seg_data: Any,
        cell_name: str,
        seg_type: str,
    ) -> list[dict[str, Any]]:
        """Convert one segment struct (or list of structs) to row dicts."""
        if isinstance(seg_data, dict):
            return [self._build_row(seg_data, cell_name, seg_type, 0)]
        if isinstance(seg_data, list):
            return [
                self._build_row(item, cell_name, seg_type, idx)
                for idx, item in enumerate(seg_data)
                if isinstance(item, dict)
            ]
        logger.warning(
            "Oxford: %s/%s has unexpected type %s — skipping.",
            cell_name, seg_type, type(seg_data).__name__,
        )
        return []

    def _build_row(
        self,
        data: dict[str, Any],
        cell_id: str,
        segment_type: str,
        segment_index: int,
    ) -> dict[str, Any]:
        """Build one output row from a segment measurement dict."""
        return {
            "cell_id": cell_id,
            "segment_index": segment_index,
            "segment_type": segment_type,
            "capacity_ah": _final_scalar(data, _Ah_KEYS),
            "voltage_v": _first_array(data, _V_KEYS),
            "current_a": _first_array(data, _I_KEYS),
            "temperature_c": _first_array(data, _T_KEYS),
            "time_s": _first_array(data, _t_KEYS),
        }

    @staticmethod
    def _try_log_readme(directory: Path) -> None:
        """Log the dataset readme if found — aids field-name verification."""
        for candidate in ("readme.txt", "README.txt", "README.md", "readme.md"):
            p = directory / candidate
            if p.exists():
                logger.info(
                    "Oxford dataset readme found at %s:\n%s",
                    p, p.read_text(errors="replace")[:2000],
                )
                return

        # Also try readme inside a zip file.
        for zip_path in directory.glob("*.zip"):
            try:
                with zipfile.ZipFile(zip_path) as zf:
                    for name in zf.namelist():
                        if "readme" in name.lower():
                            content = zf.read(name).decode(errors="replace")
                            logger.info(
                                "Oxford readme inside %s [%s]:\n%s",
                                zip_path.name, name, content[:2000],
                            )
                            return
            except zipfile.BadZipFile:
                continue

    @staticmethod
    def _empty_frame() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "cell_id", "segment_index", "segment_type",
                "capacity_ah", "voltage_v", "current_a",
                "temperature_c", "time_s",
            ]
        )
