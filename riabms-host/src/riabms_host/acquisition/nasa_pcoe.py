"""NASA PCoE Battery Dataset acquirer.

This is the **primary** pre-training source for RIABMS. The dataset contains
real Electrochemical Impedance Spectroscopy (EIS) sweeps from 0.1 Hz to 5 kHz
alongside full charge/discharge cycle data for 18650 Li-ion cells — the
closest public analog to the hardware's 1 kHz Goertzel measurement.

Phase 2 note
------------
Files inside the archive are MATLAB ``.mat`` structs.  Phase 2 parsing **must**
use ``scipy.io.loadmat``; do **not** assume CSV.

Source
------
https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip
"""

from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from riabms_host.acquisition.base import DatasetAcquirer
from riabms_host.acquisition.exceptions import DatasetDownloadError
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

_DATASET_URL = "https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip"
_ARCHIVE_NAME = "nasa_pcoe.zip"


class NASAPCoEAcquirer(DatasetAcquirer):
    """Acquirer for the NASA Prognostics Center of Excellence Battery Dataset.

    Downloads a single ZIP archive (~150 MB) via HTTP streaming so the entire
    file is never loaded into memory at once.  A ``tqdm`` progress bar shows
    byte-level transfer progress.

    If the archive already exists at the target path, the download is skipped
    and the existing path is returned immediately.
    """

    #: Override in tests to point at a local/mock URL.
    dataset_url: str = _DATASET_URL

    def download(self, dest_dir: Path) -> Path:
        """Stream-download the NASA PCoE ZIP archive with a progress bar.

        Args:
            dest_dir: Root raw-data directory (e.g. ``data/raw``).
                The archive is written as ``nasa_pcoe.zip`` directly inside
                this directory.

        Returns:
            Path to the downloaded ``nasa_pcoe.zip`` file.

        Raises:
            DatasetDownloadError: On any network, HTTP, or I/O failure.
        """
        dest_dir.mkdir(parents=True, exist_ok=True)
        archive_path = dest_dir / _ARCHIVE_NAME

        if archive_path.exists():
            logger.info(
                "NASA PCoE archive already present at '%s' — skipping download.",
                archive_path,
            )
            return archive_path

        logger.info("Downloading NASA PCoE dataset from %s", self.dataset_url)
        resp = self._get(self.dataset_url, stream=True)
        total_bytes = int(resp.headers.get("content-length", 0)) or None

        try:
            with (
                archive_path.open("wb") as fh,
                tqdm(
                    total=total_bytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc="NASA PCoE",
                    leave=True,
                ) as pbar,
            ):
                for chunk in resp.iter_content(chunk_size=8_192):
                    fh.write(chunk)
                    pbar.update(len(chunk))
        except OSError as exc:
            archive_path.unlink(missing_ok=True)
            raise DatasetDownloadError(
                f"Failed to write NASA PCoE archive to '{archive_path}': {exc}"
            ) from exc

        size_mb = archive_path.stat().st_size / 1_000_000
        logger.info("Downloaded '%s' (%.1f MB).", archive_path.name, size_mb)
        return archive_path
