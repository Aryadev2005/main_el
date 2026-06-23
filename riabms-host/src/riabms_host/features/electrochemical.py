"""Electrochemical feature functions for battery SoH and RUL computation.

All functions operate on cycle-level tidy DataFrames produced by the parsing
layer.  They are intentionally pure (no I/O, no global state) so they are
easy to test and compose inside :class:`~riabms_host.features.pipeline.FeaturePipeline`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)


def compute_soh(capacity_ah: pd.Series, rated_capacity_ah: float) -> pd.Series:
    """Compute State-of-Health as a percentage of rated capacity.

    Uses the standard cycle-level SoH definition from the NASA PCoE battery
    dataset literature (Saha & Goebel, 2007): SoH is defined as the ratio
    of the measured discharge capacity to the nameplate (initial) capacity,
    expressed as a percentage.

    Assumption: ``rated_capacity_ah`` is the **nameplate** (initial / begin-of-life)
    capacity for the battery under test.  Passing any other reference value will
    produce a meaningfully different SoH scale and may cause :func:`compute_rul_labels`
    to assign wrong End-of-Life cycle indices.

    Args:
        capacity_ah: Measured discharge capacity (Ah) for each cycle.
            NaN rows are preserved as NaN in the output.
        rated_capacity_ah: Nameplate capacity (Ah) of the cell.
            Must be strictly positive.

    Returns:
        SoH in percent for each row of ``capacity_ah``.

    Raises:
        ValueError: If ``rated_capacity_ah`` is not strictly positive.
    """
    if rated_capacity_ah <= 0:
        raise ValueError(
            f"rated_capacity_ah must be > 0, got {rated_capacity_ah}"
        )
    return capacity_ah / rated_capacity_ah * 100.0


def compute_impedance_features(
    re_ohm: pd.Series,
    rct_ohm: pd.Series,
) -> dict[str, pd.Series]:
    """Compute total impedance and cumulative growth for a single battery.

    Both input Series must share the same index and cover cycles for a single
    battery sorted in ascending cycle order.  NaN values (e.g. discharge cycles
    with no impedance measurement) are propagated to the output.

    Args:
        re_ohm: Electrolyte resistance (Ω) per cycle.
        rct_ohm: Charge-transfer resistance (Ω) per cycle.

    Returns:
        dict with keys:

        * ``"total_impedance_ohm"`` — element-wise sum of ``re_ohm`` + ``rct_ohm``.
        * ``"impedance_growth_rate"`` — cumulative change from the battery's first
          non-NaN impedance measurement (positive means the impedance grew).
    """
    total = re_ohm + rct_ohm
    valid = total.dropna()
    first = valid.iloc[0] if not valid.empty else np.nan
    if valid.empty:
        logger.warning("compute_impedance_features: all impedance values are NaN — growth_rate will be all-NaN")
    return {
        "total_impedance_ohm": total,
        "impedance_growth_rate": total - first,
    }


def compute_rul_labels(
    df: pd.DataFrame,
    eol_soh_threshold: float = 80.0,
) -> pd.DataFrame:
    """Assign Remaining-Useful-Life (RUL) labels to every cycle in *df*.

    For each ``battery_id``:

    * Locate the **first** cycle where SoH drops below ``eol_soh_threshold``
      (End-of-Life cycle index).
    * RUL for every cycle up to and including EOL = ``eol_cycle_index -
      current_cycle_index`` (clamped to 0 for cycles after EOL).
    * If a battery **never** crosses the threshold in the available data, all
      of its rows are **right-censored**: the ``censored`` column is set to
      ``True`` and ``rul`` remains ``NaN``.  Censored rows must **not** be
      silently dropped or assigned a guessed RUL value — they require special
      handling (e.g. survival analysis loss) during model training.

    Args:
        df: Cycle-level DataFrame containing at least ``battery_id``,
            ``cycle_index``, and ``soh`` columns.  Typically produced by
            chaining :func:`compute_soh` first.
        eol_soh_threshold: SoH percentage below which the battery is
            considered to have reached End-of-Life.  Defaults to 80 %,
            the conventional threshold used in NASA PCoE studies.

    Returns:
        A copy of *df* with two additional columns:

        * ``"rul"`` (float): cycles remaining until EOL, or NaN for censored rows.
        * ``"censored"`` (bool): True when the battery's EOL was not observed.

    Raises:
        KeyError: If ``battery_id``, ``cycle_index``, or ``soh`` are absent.
    """
    required = {"battery_id", "cycle_index", "soh"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"compute_rul_labels: missing required columns {missing}")

    df = df.copy()
    df["rul"] = np.nan
    df["censored"] = False

    for battery_id, group in df.groupby("battery_id", sort=False):
        sorted_group = group.sort_values("cycle_index")
        below = sorted_group["soh"] < eol_soh_threshold

        if not below.any():
            logger.debug(
                "Battery %s: SoH never crossed %.1f%% — marking all rows as right-censored",
                battery_id,
                eol_soh_threshold,
            )
            df.loc[sorted_group.index, "censored"] = True
        else:
            eol_pos = int(below.values.argmax())
            eol_cycle = int(sorted_group["cycle_index"].iloc[eol_pos])
            rul = (eol_cycle - sorted_group["cycle_index"]).clip(lower=0)
            df.loc[sorted_group.index, "rul"] = rul.values

    return df
