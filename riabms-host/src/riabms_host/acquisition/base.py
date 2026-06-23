"""Abstract base class and shared infrastructure for dataset acquisition.

Key design decisions
--------------------
* ``retry_on_error`` is a hand-rolled decorator (no third-party retry lib).
  It only catches :class:`DatasetDownloadError` — a
  :class:`DatasetCorruptError` from a bad checksum is not retryable.
* All ``requests`` calls are funnelled through :meth:`DatasetAcquirer._get`,
  which enforces ``timeout=30`` and converts every
  ``requests.RequestException`` into a :class:`DatasetDownloadError` before
  it exits the acquisition layer.
* ``time.sleep`` is called by the module-level name so tests can patch it
  at ``riabms_host.acquisition.base.time.sleep`` without sleeping.
"""

from __future__ import annotations

import functools
import hashlib
import sys
import tarfile
import time
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import requests

from riabms_host.acquisition.exceptions import DatasetCorruptError, DatasetDownloadError
from riabms_host.utils.logger import get_logger

_F = TypeVar("_F", bound=Callable[..., object])
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Retry decorator
# ---------------------------------------------------------------------------


def retry_on_error(
    max_attempts: int = 3,
    backoff_base: float = 1.0,
) -> Callable[[_F], _F]:
    """Return a decorator that retries *func* on :class:`DatasetDownloadError`.

    Waits ``backoff_base * 2 ** attempt`` seconds between retries
    (exponential back-off).  :class:`DatasetCorruptError` is **not** caught
    because re-downloading a corrupt file rarely helps.

    Args:
        max_attempts: Total number of attempts (including the first).
        backoff_base: Multiplier for the exponential wait in seconds.

    Returns:
        Decorator that wraps the target function with retry logic.

    Example::

        @retry_on_error(max_attempts=3, backoff_base=1.0)
        def _get(self, url: str) -> requests.Response: ...
    """

    def decorator(func: _F) -> _F:
        @functools.wraps(func)
        def wrapper(*args: object, **kwargs: object) -> object:
            last_exc: DatasetDownloadError | None = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except DatasetDownloadError as exc:
                    last_exc = exc
                    if attempt < max_attempts - 1:
                        wait = backoff_base * (2**attempt)
                        logger.warning(
                            "Attempt %d/%d failed (%s). Retrying in %.1f s…",
                            attempt + 1,
                            max_attempts,
                            exc,
                            wait,
                        )
                        time.sleep(wait)
            # max_attempts >= 1 is assumed; last_exc is always set here.
            raise last_exc  # type: ignore[misc]

        return wrapper  # type: ignore[return-value]

    return decorator  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Abstract base acquirer
# ---------------------------------------------------------------------------


class DatasetAcquirer(ABC):
    """Abstract base for all public battery dataset acquirers.

    Subclasses implement :meth:`download`.  :meth:`verify_checksum` and
    :meth:`extract` are concrete helpers available to all subclasses.
    Network access is centralised in :meth:`_get`.
    """

    @abstractmethod
    def download(self, dest_dir: Path) -> Path:
        """Download the dataset archive to *dest_dir*.

        Args:
            dest_dir: Directory in which to save the downloaded archive.

        Returns:
            Path to the downloaded archive file.

        Raises:
            DatasetDownloadError: On any network or HTTP failure.
            NotImplementedError: When the dataset requires manual retrieval.
        """

    # ------------------------------------------------------------------
    # Concrete helpers
    # ------------------------------------------------------------------

    def verify_checksum(
        self,
        file_path: Path,
        expected_sha256: str | None,
    ) -> bool:
        """Verify the SHA-256 digest of *file_path*.

        Args:
            file_path: File to inspect.
            expected_sha256: Expected lowercase hex digest, or *None* to skip.

        Returns:
            *True* when the digest matches or *expected_sha256* is *None*.

        Raises:
            DatasetCorruptError: When the computed digest differs from expected.
        """
        if expected_sha256 is None:
            return True

        sha256 = hashlib.sha256()
        with file_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65_536), b""):
                sha256.update(chunk)

        actual = sha256.hexdigest()
        if actual != expected_sha256.lower():
            raise DatasetCorruptError(
                f"Checksum mismatch for '{file_path.name}': "
                f"expected {expected_sha256!r}, got {actual!r}"
            )
        return True

    def extract(self, archive_path: Path, dest_dir: Path) -> Path:
        """Extract *archive_path* into *dest_dir*.

        Supports ``.zip``, ``.tar``, ``.tar.gz`` / ``.tgz``, ``.tar.bz2``,
        and ``.tar.xz``.

        Args:
            archive_path: Local path to the archive file.
            dest_dir: Directory into which contents are extracted.

        Returns:
            *dest_dir* after extraction completes.

        Raises:
            DatasetDownloadError: If the archive format is unrecognised.
            DatasetCorruptError: If the archive is malformed or truncated.
        """
        dest_dir.mkdir(parents=True, exist_ok=True)
        name_lower = archive_path.name.lower()

        try:
            if name_lower.endswith(".zip"):
                with zipfile.ZipFile(archive_path, "r") as zf:
                    zf.extractall(dest_dir)

            elif any(
                name_lower.endswith(ext)
                for ext in (".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")
            ):
                with tarfile.open(archive_path, "r:*") as tf:
                    # filter='data' (Python 3.12+) prevents path-traversal
                    # attacks in untrusted archives.
                    if sys.version_info >= (3, 12):
                        tf.extractall(dest_dir, filter="data")
                    else:
                        tf.extractall(dest_dir)

            else:
                raise DatasetDownloadError(
                    f"Unsupported archive format: '{archive_path.name}'. "
                    "Expected .zip, .tar.gz, .tgz, .tar.bz2, or .tar.xz."
                )

        except zipfile.BadZipFile as exc:
            raise DatasetCorruptError(
                f"Corrupt or incomplete ZIP archive: {archive_path}"
            ) from exc
        except tarfile.TarError as exc:
            raise DatasetCorruptError(
                f"Corrupt or incomplete TAR archive: {archive_path}"
            ) from exc

        logger.info("Extracted '%s' → %s", archive_path.name, dest_dir)
        return dest_dir

    # ------------------------------------------------------------------
    # Internal network helper (retry-wrapped)
    # ------------------------------------------------------------------

    @retry_on_error(max_attempts=3, backoff_base=1.0)
    def _get(self, url: str, *, stream: bool = False) -> requests.Response:
        """Issue a GET request, enforcing timeout and wrapping all exceptions.

        The ``@retry_on_error`` decorator retries up to three times with
        exponential back-off on :class:`DatasetDownloadError`.

        Args:
            url: Target URL.
            stream: If *True*, the response body is not consumed immediately
                (caller must iterate ``response.iter_content``).

        Returns:
            :class:`requests.Response` with a successful status code.

        Raises:
            DatasetDownloadError: On any network or HTTP-level error.
        """
        try:
            resp = requests.get(url, stream=stream, timeout=30)
            resp.raise_for_status()
            return resp
        except requests.HTTPError as exc:
            raise DatasetDownloadError(
                f"HTTP {exc.response.status_code} from {url}: {exc}"
            ) from exc
        except requests.RequestException as exc:
            raise DatasetDownloadError(
                f"Network error fetching {url}: {exc}"
            ) from exc
