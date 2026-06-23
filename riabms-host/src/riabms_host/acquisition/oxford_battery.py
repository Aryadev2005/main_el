"""Oxford Battery Degradation Dataset acquirer.

The dataset is hosted on the Oxford University Research Archive (ORA).
Rather than hard-coding a static download URL (which would break silently if
ORA reorganises its file storage), this acquirer:

1. GETs the ORA object page.
2. Parses the HTML with BeautifulSoup to resolve the actual file link.
3. Streams the resolved URL to disk.

If no download link can be identified the user is directed to download
manually and place files in ``data/raw/oxford/``.

Phase 2 note
------------
Files are MATLAB ``.mat`` structs.  Phase 2 parsing must use
``scipy.io.loadmat``; do not assume CSV.

Source
------
https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from tqdm import tqdm

from riabms_host.acquisition.base import DatasetAcquirer
from riabms_host.acquisition.exceptions import DatasetDownloadError
from riabms_host.utils.logger import get_logger

logger = get_logger(__name__)

_ORA_PAGE_URL = (
    "https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac"
)
_ARCHIVE_NAME = "oxford_battery.zip"

# File extensions that indicate a dataset download link.
_DOWNLOAD_EXTENSIONS: frozenset[str] = frozenset(
    {".zip", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".mat", ".csv", ".gz"}
)


class OxfordBatteryAcquirer(DatasetAcquirer):
    """Acquirer for the Oxford Battery Degradation Dataset (ORA record).

    Resolves the actual download URL dynamically by scraping the ORA metadata
    page so that URL changes on the repository side do not silently produce
    corrupt downloads.
    """

    #: Override in tests to point at a local/mock page URL.
    ora_page_url: str = _ORA_PAGE_URL

    # ------------------------------------------------------------------
    # HTML parsing helper
    # ------------------------------------------------------------------

    def _resolve_download_url(self, page_html: str) -> str:
        """Parse *page_html* and return the first plausible download URL.

        Search strategy (highest priority first):

        1. ``<a href="…">`` whose path ends with a known archive/data extension.
        2. ``<a href="…">`` whose visible text contains "download".

        Args:
            page_html: Raw HTML text of the ORA object page.

        Returns:
            Absolute download URL.

        Raises:
            DatasetDownloadError: If no suitable link can be found, with a
                message instructing the user to download manually.
        """
        soup = BeautifulSoup(page_html, "html.parser")
        candidates: list[str] = []

        # Pass 1: extension-based heuristic (most reliable).
        for tag in soup.find_all("a", href=True):
            href: str = tag["href"].strip()
            path_lower = urlparse(href).path.lower()
            if any(path_lower.endswith(ext) for ext in _DOWNLOAD_EXTENSIONS):
                candidates.append(href)

        # Pass 2: link-text heuristic (fallback).
        if not candidates:
            for tag in soup.find_all("a", href=True):
                if "download" in tag.get_text(strip=True).lower():
                    candidates.append(tag["href"].strip())

        if not candidates:
            raise DatasetDownloadError(
                "Could not locate a download link on the ORA page for the Oxford "
                "Battery Degradation Dataset. The repository layout may have changed.\n"
                "Please download the dataset manually from:\n"
                f"  {_ORA_PAGE_URL}\n"
                "and place the file(s) in  data/raw/oxford/"
            )

        raw_url = candidates[0]
        # Make the URL absolute if ORA served a relative href.
        if raw_url.startswith("http"):
            return raw_url
        return urljoin(_ORA_PAGE_URL, raw_url)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def download(self, dest_dir: Path) -> Path:
        """Resolve the ORA page, then stream-download the dataset archive.

        Args:
            dest_dir: Root raw-data directory (e.g. ``data/raw``).

        Returns:
            Path to the downloaded archive file.

        Raises:
            DatasetDownloadError: On page-parse failure, network error, or
                I/O failure.
        """
        dest_dir.mkdir(parents=True, exist_ok=True)
        archive_path = dest_dir / _ARCHIVE_NAME

        if archive_path.exists():
            logger.info(
                "Oxford Battery archive already present at '%s' — skipping download.",
                archive_path,
            )
            return archive_path

        logger.info("Fetching ORA metadata page: %s", self.ora_page_url)
        page_resp = self._get(self.ora_page_url)
        download_url = self._resolve_download_url(page_resp.text)

        logger.info("Resolved download URL: %s", download_url)
        resp = self._get(download_url, stream=True)
        total_bytes = int(resp.headers.get("content-length", 0)) or None

        try:
            with (
                archive_path.open("wb") as fh,
                tqdm(
                    total=total_bytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc="Oxford Battery",
                    leave=True,
                ) as pbar,
            ):
                for chunk in resp.iter_content(chunk_size=8_192):
                    fh.write(chunk)
                    pbar.update(len(chunk))
        except OSError as exc:
            archive_path.unlink(missing_ok=True)
            raise DatasetDownloadError(
                f"Failed to write Oxford Battery archive to '{archive_path}': {exc}"
            ) from exc

        size_mb = archive_path.stat().st_size / 1_000_000
        logger.info("Downloaded '%s' (%.1f MB).", archive_path.name, size_mb)
        return archive_path
