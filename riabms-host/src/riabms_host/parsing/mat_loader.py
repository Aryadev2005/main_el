"""Low-level MATLAB .mat file loader with recursive struct-to-dict conversion.

Why this exists
---------------
``scipy.io.loadmat`` returns MATLAB struct objects as opaque ``mat_struct``
instances whose fields are accessed via ``getattr``, not ``dict['key']``.
Arrays of structs come back as numpy object arrays of these ``mat_struct``
objects.  This makes downstream code brittle and forces it to import scipy
internals.

``_mat_struct_to_dict`` converts the entire tree to plain Python dicts / lists
so that every parser in this package works with ordinary dict access and never
needs to know about scipy's internal type system.

NASA PCoE quirks
----------------
* Each battery's ``cycle`` field is an array of structs — each struct tagged
  with ``type ∈ {charge, discharge, impedance}``.
* With ``squeeze_me=True`` a battery that has only **one** cycle returns its
  ``cycle`` field as a single ``mat_struct``, not a 1-element array.
* The ``data`` sub-struct in an impedance cycle contains scalars (``Re``,
  ``Rct``) rather than time-series arrays.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import scipy.io

from riabms_host.acquisition.exceptions import DatasetCorruptError
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _is_mat_struct(obj: object) -> bool:
    """Return *True* if *obj* is a scipy MATLAB struct proxy.

    We detect by duck-typing (``._fieldnames`` attribute) rather than
    importing scipy's private ``mat_struct`` class, which has moved between
    scipy versions.
    """
    return hasattr(obj, "_fieldnames")


def _mat_struct_to_dict(obj: Any) -> Any:
    """Recursively convert scipy MATLAB struct objects to plain Python types.

    Conversion rules:

    ==================  ==================================
    Input type          Output type
    ==================  ==================================
    ``mat_struct``      ``dict`` (fieldnames → values)
    object ndarray      ``list`` of recursively converted items
    0-d object ndarray  single converted item (unwrapped)
    numeric ndarray     returned as-is (efficient pass-through)
    scalar / string     returned as-is
    ==================  ==================================

    Args:
        obj: Any value returned by ``scipy.io.loadmat``.

    Returns:
        Plain Python dict, list, numpy numeric array, or scalar.
    """
    if _is_mat_struct(obj):
        return {
            field: _mat_struct_to_dict(getattr(obj, field))
            for field in obj._fieldnames
        }

    if isinstance(obj, np.ndarray):
        if obj.dtype != object:
            # Numeric / string arrays pass through unchanged.
            return obj
        if obj.ndim == 0:
            # 0-d object array: unwrap the single wrapped element.
            return _mat_struct_to_dict(obj.item())
        # N-d object array (most common: 1-d struct/cell arrays).
        return [_mat_struct_to_dict(item) for item in obj.flat]

    return obj


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_mat_struct(path: Path) -> dict[str, Any]:
    """Load a ``.mat`` file and return its variables as plain Python dicts.

    Calls ``scipy.io.loadmat`` with ``struct_as_record=False, squeeze_me=True``
    then walks the result with :func:`_mat_struct_to_dict`.  Scipy meta-keys
    (``__header__``, ``__version__``, ``__globals__``) are stripped.

    Args:
        path: Path to the ``.mat`` file.  Must exist.

    Returns:
        Mapping of MATLAB variable name → converted Python value.

    Raises:
        FileNotFoundError: If *path* does not exist.
        DatasetCorruptError: If scipy raises while reading the file.
    """
    if not path.exists():
        raise FileNotFoundError(f"MAT file not found: {path}")

    logger.debug("Loading %s", path)
    try:
        raw = scipy.io.loadmat(
            str(path),
            struct_as_record=False,
            squeeze_me=True,
        )
    except (ValueError, NotImplementedError, OSError, IndexError) as exc:
        raise DatasetCorruptError(
            f"scipy could not read '{path.name}': {exc}"
        ) from exc

    return {
        key: _mat_struct_to_dict(value)
        for key, value in raw.items()
        if not key.startswith("__")
    }
