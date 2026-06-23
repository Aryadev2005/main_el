"""CALCE Battery Research Center dataset stub.

CALCE (Center for Advanced Life Cycle Engineering at the University of Maryland)
does **not** provide a public, scriptable download endpoint. Access requires
submitting a manual request form on their website.

This module provides a :class:`CALCEAcquirer` class so that the CLI and
pipeline code can reference CALCE uniformly alongside the automatable datasets.
Calling :meth:`CALCEAcquirer.download` raises :class:`NotImplementedError`
with step-by-step instructions — this is intentional, not a bug.
"""

from __future__ import annotations

from pathlib import Path

from riabms_host.acquisition.base import DatasetAcquirer
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

_ACCESS_URL = "https://calce.umd.edu/battery-data"
_MANUAL_DEST = "data/raw/calce/"


class CALCEAcquirer(DatasetAcquirer):
    """Dataset stub for the CALCE Battery Research Center dataset.

    Automatic download is deliberately not implemented because CALCE gates
    data access behind a manual request form.  Calling :meth:`download`
    raises :class:`NotImplementedError` with instructions.

    Manual access steps
    -------------------
    1. Visit https://calce.umd.edu/battery-data
    2. Complete the data-access request form.
    3. After approval, download the provided files.
    4. Place them in ``data/raw/calce/`` within this project.
    """

    def download(self, dest_dir: Path) -> Path:
        """Not implemented — CALCE requires a manual access request.

        Args:
            dest_dir: Ignored; included only for interface compatibility.

        Raises:
            NotImplementedError: Always.  The exception message contains
                the manual download instructions.
        """
        raise NotImplementedError(
            "CALCE battery data cannot be downloaded automatically.\n\n"
            "To obtain the dataset:\n"
            f"  1. Visit {_ACCESS_URL}\n"
            "  2. Complete the data-access request form and await approval.\n"
            f"  3. Place the received files in  {_MANUAL_DEST}\n\n"
            "Automatic download has been deliberately omitted to respect "
            "the CALCE data-access gate. This is not a bug."
        )
