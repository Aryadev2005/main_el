"""Pandera schemas for validated battery cycle DataFrames.

Design choices
--------------
* Uses ``import pandera.pandas as pa`` (required for pandera >= 0.20).
* ``strict=False`` — array-valued columns (``voltage_measured`` etc.) are
  stored as dtype ``object`` and are intentionally not range-checked here.
* ``coerce=True`` — string / numeric coercion happens so ``battery_id`` and
  ``cycle_index`` survive round-trips through CSV / Parquet.
* Validation is WARN-only by default: out-of-range values are logged as
  data-quality issues, not exceptions, because public datasets contain real
  anomalies that should be visible rather than hidden.
"""

from __future__ import annotations

import os

import pandas as pd

# Suppress pandera's deprecation warning about top-level import.
os.environ.setdefault("DISABLE_PANDERA_IMPORT_WARNING", "True")
import pandera.pandas as pa  # noqa: E402  (env var must be set first)

from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# NASA PCoE cycle schema
# ---------------------------------------------------------------------------

NASA_CYCLE_SCHEMA = pa.DataFrameSchema(
    columns={
        "battery_id": pa.Column(str, nullable=False),
        "cycle_index": pa.Column(int, pa.Check.ge(0), nullable=False),
        "cycle_type": pa.Column(
            str,
            pa.Check.isin(["charge", "discharge", "impedance"]),
            nullable=True,
        ),
        "ambient_temperature_c": pa.Column(
            float,
            checks=[pa.Check.ge(-20.0), pa.Check.le(60.0)],
            nullable=True,
        ),
        "capacity_ah": pa.Column(float, pa.Check.ge(0.0), nullable=True),
        "re_ohm": pa.Column(float, pa.Check.ge(0.0), nullable=True),
        "rct_ohm": pa.Column(float, pa.Check.ge(0.0), nullable=True),
    },
    coerce=True,
    strict=False,  # allow voltage_measured / current_measured / time object columns
)

# ---------------------------------------------------------------------------
# Oxford segment schema
# ---------------------------------------------------------------------------

OXFORD_SEGMENT_SCHEMA = pa.DataFrameSchema(
    columns={
        "cell_id": pa.Column(str, nullable=False),
        "segment_index": pa.Column(int, pa.Check.ge(0), nullable=False),
        "segment_type": pa.Column(
            str,
            pa.Check.isin(["charge", "discharge", "ocv_charge", "ocv_discharge"]),
            nullable=True,
        ),
        "capacity_ah": pa.Column(float, pa.Check.ge(0.0), nullable=True),
    },
    coerce=True,
    strict=False,
)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def validate_nasa_df(
    df: pd.DataFrame,
    *,
    battery_id: str = "",
    raise_on_error: bool = False,
) -> pd.DataFrame:
    """Validate *df* against :data:`NASA_CYCLE_SCHEMA`.

    Out-of-range values trigger a ``WARNING`` log, not an exception, so that
    downstream code receives every row — anomalies should be visible.

    Args:
        df: DataFrame produced by :class:`~riabms_host.parsing.nasa_pcoe_parser.NASAPCoEParser`.
        battery_id: Used in warning messages.
        raise_on_error: If *True*, re-raise :class:`pa.errors.SchemaErrors`
            instead of logging and returning the unmodified DataFrame.

    Returns:
        Pandera-coerced DataFrame (same rows, dtypes normalised).
    """
    return _validate(df, NASA_CYCLE_SCHEMA, context=battery_id or "nasa", raise_on_error=raise_on_error)


def validate_oxford_df(
    df: pd.DataFrame,
    *,
    context: str = "oxford",
    raise_on_error: bool = False,
) -> pd.DataFrame:
    """Validate *df* against :data:`OXFORD_SEGMENT_SCHEMA`.

    Args:
        df: DataFrame produced by :class:`~riabms_host.parsing.oxford_parser.OxfordBatteryParser`.
        context: Label used in warning messages.
        raise_on_error: Re-raise instead of logging.

    Returns:
        Pandera-coerced DataFrame.
    """
    return _validate(df, OXFORD_SEGMENT_SCHEMA, context=context, raise_on_error=raise_on_error)


def _validate(
    df: pd.DataFrame,
    schema: pa.DataFrameSchema,
    *,
    context: str,
    raise_on_error: bool,
) -> pd.DataFrame:
    """Shared validation runner.  Logs failures lazily, never silently drops rows."""
    if df.empty:
        return df
    try:
        return schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        n_failures = len(exc.failure_cases)
        logger.warning(
            "Data-quality issues in '%s' (%d failure case(s)):\n%s",
            context,
            n_failures,
            exc.failure_cases.to_string(index=False),
        )
        if raise_on_error:
            raise
        return df
