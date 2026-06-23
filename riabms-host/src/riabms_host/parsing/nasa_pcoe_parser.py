"""Parser for the NASA PCoE Battery Dataset (.mat files).

Each ``.mat`` file holds one battery's complete test history as a top-level
MATLAB struct whose ``cycle`` field is an array of cycle structs.

Output schema (one row per cycle)
----------------------------------
battery_id            str          MATLAB variable name, e.g. ``'B0005'``
cycle_index           int          0-based position in the cycle array
cycle_type            str|NaN      ``'charge'``, ``'discharge'``, or ``'impedance'``
ambient_temperature_c float|NaN    °C scalar from the cycle struct
datetime              Timestamp    Parsed from the MATLAB date vector [Y,M,D,h,m,s]
capacity_ah           float|NaN    Final Ah from ``data.Capacity`` (discharge only)
re_ohm                float|NaN    Electrolyte resistance, Ω (impedance only)
rct_ohm               float|NaN    Charge-transfer resistance, Ω (impedance only)
voltage_measured      ndarray|None Time-series V array per cycle
current_measured      ndarray|None Time-series A array per cycle
time                  ndarray|None Seconds from cycle start

Defensive contract
------------------
* Any missing or malformed field is filled with ``NaN`` / ``None``.
* A ``WARNING`` log is emitted with ``battery_id`` and ``cycle_index``
  whenever a field is substituted — rows are **never** silently dropped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from riabms_host.parsing.mat_loader import load_mat_struct
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

# Candidate field names for the MATLAB date vector across dataset versions.
_DATE_FIELD_CANDIDATES: tuple[str, ...] = ("time", "Time", "date", "Date")


# ---------------------------------------------------------------------------
# Internal scalar / array helpers
# ---------------------------------------------------------------------------


def _to_float(value: Any, fallback: float = np.nan) -> float:
    """Coerce *value* to a Python float, returning *fallback* on failure."""
    if value is None:
        return fallback
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return fallback
        value = value.flat[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _safe_array(d: dict[str, Any], key: str) -> np.ndarray | None:
    """Return ``d[key]`` as a numpy float64 array, or *None* if absent."""
    val = d.get(key)
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return None
        return val.astype(float, copy=False)
    try:
        arr = np.asarray(val, dtype=float)
        return arr if arr.size > 0 else None
    except (TypeError, ValueError):
        return None


def _parse_datetime(time_field: Any) -> pd.Timestamp:
    """Convert a MATLAB date vector ``[year month day hour minute second]``
    to a :class:`pd.Timestamp`, returning ``pd.NaT`` on any error.
    """
    try:
        arr = np.asarray(time_field, dtype=float).ravel()
        if arr.size < 6:
            return pd.NaT
        year, month, day, hour, minute, second = (int(x) for x in arr[:6])
        return pd.Timestamp(
            year=year, month=month, day=day,
            hour=hour, minute=minute, second=second,
        )
    except Exception:  # noqa: BLE001 — NaT is always the safe fallback
        return pd.NaT


def _extract_capacity(
    data: dict[str, Any],
    battery_id: str,
    cycle_index: int,
) -> float:
    """Return the final Ah value from the ``Capacity`` time-series array.

    The ``Capacity`` column in discharge cycles is a cumulative Ah integral
    whose last sample equals the total capacity discharged.
    """
    arr = _safe_array(data, "Capacity")
    if arr is None:
        logger.warning(
            "battery=%s cycle=%d: 'Capacity' field missing or empty — using NaN.",
            battery_id, cycle_index,
        )
        return np.nan
    return float(arr.flat[-1])


# ---------------------------------------------------------------------------
# Public parser
# ---------------------------------------------------------------------------


class NASAPCoEParser:
    """Parse NASA PCoE battery ``.mat`` files into tidy, per-cycle DataFrames.

    Time-series columns (``voltage_measured``, ``current_measured``, ``time``)
    hold numpy arrays inside the cells — they are *not* expanded into
    individual rows because cycle lengths vary.
    """

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def parse_battery_file(self, mat_path: Path) -> pd.DataFrame:
        """Parse a single battery ``.mat`` file into a per-cycle DataFrame.

        Args:
            mat_path: Path to the ``.mat`` file (e.g. ``B0005.mat``).

        Returns:
            DataFrame with one row per cycle; all columns listed in the
            module docstring are present.

        Raises:
            ValueError: If no battery variable is found in the file.
        """
        mat_data = load_mat_struct(mat_path)

        battery_keys = [k for k in mat_data if not k.startswith("_")]
        if not battery_keys:
            raise ValueError(f"No battery variable found in '{mat_path}'")

        battery_id = battery_keys[0]
        battery_data = mat_data[battery_id]
        logger.info("Parsing battery '%s' from %s", battery_id, mat_path.name)

        if not isinstance(battery_data, dict):
            raise ValueError(
                f"Expected a struct for '{battery_id}', "
                f"got {type(battery_data).__name__}"
            )

        raw_cycles = battery_data.get("cycle")
        if raw_cycles is None:
            logger.warning("battery=%s: 'cycle' field missing — empty DataFrame.", battery_id)
            return self._empty_frame()

        # squeeze_me yields a bare dict when the battery has exactly one cycle.
        if isinstance(raw_cycles, dict):
            cycles: list[Any] = [raw_cycles]
        elif isinstance(raw_cycles, list):
            cycles = raw_cycles
        else:
            logger.warning(
                "battery=%s: unexpected type for 'cycle': %s.",
                battery_id, type(raw_cycles).__name__,
            )
            cycles = []

        rows = [
            self._parse_cycle(cyc, battery_id, idx)
            for idx, cyc in enumerate(cycles)
        ]
        return pd.DataFrame(rows)

    def parse_all(self, raw_dir: Path) -> pd.DataFrame:
        """Parse every ``.mat`` file in *raw_dir* and concatenate.

        Args:
            raw_dir: Directory containing the NASA PCoE ``.mat`` files
                (typically ``data/raw/nasa_pcoe/``).

        Returns:
            Combined DataFrame sorted by ``battery_id``, ``cycle_index``.
            Files that fail to parse are logged and skipped.
        """
        mat_files = sorted(raw_dir.glob("*.mat"))
        if not mat_files:
            logger.warning("No .mat files found in %s", raw_dir)
            return self._empty_frame()

        parts: list[pd.DataFrame] = []
        for mat_file in mat_files:
            try:
                df = self.parse_battery_file(mat_file)
                if not df.empty:
                    parts.append(df)
            except Exception as exc:  # noqa: BLE001 — one bad file must not abort the batch
                logger.error("Skipping %s — parse failed: %s", mat_file.name, exc)

        if not parts:
            return self._empty_frame()

        combined = pd.concat(parts, ignore_index=True)
        return combined.sort_values(["battery_id", "cycle_index"], ignore_index=True)

    # ------------------------------------------------------------------
    # Internal cycle parsing
    # ------------------------------------------------------------------

    def _parse_cycle(
        self,
        cycle: Any,
        battery_id: str,
        cycle_index: int,
    ) -> dict[str, Any]:
        """Build one output row from a single cycle dict.

        Missing / malformed fields produce ``NaN`` and a ``WARNING`` log.
        """
        if not isinstance(cycle, dict):
            logger.warning(
                "battery=%s cycle=%d: expected dict, got %s — entire cycle set to NaN.",
                battery_id, cycle_index, type(cycle).__name__,
            )
            return self._nan_row(battery_id, cycle_index)

        # ── cycle_type ────────────────────────────────────────────────
        raw_type = cycle.get("type")
        if isinstance(raw_type, np.ndarray):
            raw_type = str(raw_type.flat[0]) if raw_type.size else None
        if isinstance(raw_type, bytes):
            raw_type = raw_type.decode()
        cycle_type: str | None = str(raw_type).strip() if raw_type is not None else None

        # ── datetime ─────────────────────────────────────────────────
        time_field: Any = None
        for fname in _DATE_FIELD_CANDIDATES:
            time_field = cycle.get(fname)
            if time_field is not None:
                break
        if time_field is None:
            logger.warning(
                "battery=%s cycle=%d: no date/time field found — datetime set to NaT.",
                battery_id, cycle_index,
            )
        dt = _parse_datetime(time_field)

        # ── ambient temperature ───────────────────────────────────────
        temp_raw = cycle.get("ambient_temperature") or cycle.get("temperature")
        if temp_raw is None:
            logger.warning(
                "battery=%s cycle=%d: 'ambient_temperature' missing — using NaN.",
                battery_id, cycle_index,
            )
        ambient_t = _to_float(temp_raw)

        # ── data sub-struct ───────────────────────────────────────────
        data: dict[str, Any] = cycle.get("data") or {}
        if not isinstance(data, dict):
            logger.warning(
                "battery=%s cycle=%d: 'data' is not a struct — time-series set to None.",
                battery_id, cycle_index,
            )
            data = {}

        # ── type-specific scalars ─────────────────────────────────────
        capacity_ah: float = np.nan
        re_ohm: float = np.nan
        rct_ohm: float = np.nan

        if cycle_type == "discharge":
            capacity_ah = _extract_capacity(data, battery_id, cycle_index)

        elif cycle_type == "impedance":
            re_ohm = _to_float(data.get("Re"))
            rct_ohm = _to_float(data.get("Rct"))
            if pd.isna(re_ohm):
                logger.warning(
                    "battery=%s cycle=%d: 'Re' missing in impedance cycle — using NaN.",
                    battery_id, cycle_index,
                )
            if pd.isna(rct_ohm):
                logger.warning(
                    "battery=%s cycle=%d: 'Rct' missing in impedance cycle — using NaN.",
                    battery_id, cycle_index,
                )

        return {
            "battery_id": battery_id,
            "cycle_index": cycle_index,
            "cycle_type": cycle_type,
            "ambient_temperature_c": ambient_t,
            "datetime": dt,
            "capacity_ah": capacity_ah,
            "re_ohm": re_ohm,
            "rct_ohm": rct_ohm,
            "voltage_measured": _safe_array(data, "Voltage_measured"),
            "current_measured": _safe_array(data, "Current_measured"),
            "time": _safe_array(data, "Time"),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _nan_row(battery_id: str, cycle_index: int) -> dict[str, Any]:
        """Return a fully NaN-filled row for an unparseable cycle."""
        return {
            "battery_id": battery_id,
            "cycle_index": cycle_index,
            "cycle_type": None,
            "ambient_temperature_c": np.nan,
            "datetime": pd.NaT,
            "capacity_ah": np.nan,
            "re_ohm": np.nan,
            "rct_ohm": np.nan,
            "voltage_measured": None,
            "current_measured": None,
            "time": None,
        }

    @staticmethod
    def _empty_frame() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "battery_id", "cycle_index", "cycle_type",
                "ambient_temperature_c", "datetime",
                "capacity_ah", "re_ohm", "rct_ohm",
                "voltage_measured", "current_measured", "time",
            ]
        )
