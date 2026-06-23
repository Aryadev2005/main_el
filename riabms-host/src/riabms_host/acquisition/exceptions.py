"""Custom exceptions for the dataset acquisition sub-package.

All public acquisition errors inherit from :class:`AcquisitionError` so
callers can catch either the broad base or the specific subtype.
"""

from __future__ import annotations


class AcquisitionError(Exception):
    """Base class for all acquisition-layer errors."""


class DatasetDownloadError(AcquisitionError):
    """Raised when a network or HTTP error prevents a dataset from downloading.

    Never let a raw ``requests`` exception escape the acquisition layer —
    always catch and re-raise as this type with a human-readable message.
    """


class DatasetCorruptError(AcquisitionError):
    """Raised when a downloaded file fails integrity verification.

    Covers both checksum mismatches and archive extraction failures (bad ZIP,
    truncated tar, etc.).  Retrying the download is unlikely to help when
    this error is raised.
    """
