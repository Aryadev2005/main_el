"""Command-line interface for dataset acquisition.

Usage
-----
Download a single dataset::

    python -m riabms_host.acquisition.cli --dataset nasa_pcoe

Download all available datasets (CALCE warns about manual steps)::

    python -m riabms_host.acquisition.cli --dataset all

Download without extracting::

    python -m riabms_host.acquisition.cli --dataset nasa_pcoe --no-extract

Override the destination directory::

    python -m riabms_host.acquisition.cli --dataset oxford --dest /tmp/battery

Exit codes
----------
0 — all requested datasets succeeded (or CALCE warning logged).
1 — at least one dataset failed with a download or corruption error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from riabms_host.acquisition.calce import CALCEAcquirer
from riabms_host.acquisition.exceptions import DatasetCorruptError, DatasetDownloadError
from riabms_host.acquisition.nasa_pcoe import NASAPCoEAcquirer
from riabms_host.acquisition.oxford_battery import OxfordBatteryAcquirer
from riabms_host.utils.config import get_settings
from riabms_host.utils.logger import configure_root, get_logger

logger = get_logger(__name__)

_ACQUIRERS: dict[str, type] = {
    "nasa_pcoe": NASAPCoEAcquirer,
    "oxford": OxfordBatteryAcquirer,
    "calce": CALCEAcquirer,
}

_DATASET_CHOICES = [*_ACQUIRERS, "all"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m riabms_host.acquisition.cli",
        description=(
            "Download public battery aging datasets for RIABMS pre-training.\n"
            "Network requests are retried up to 3× with exponential back-off.\n"
            "CALCE requires manual download — a warning is logged, not an error."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        choices=_DATASET_CHOICES,
        required=True,
        metavar="{" + ",".join(_DATASET_CHOICES) + "}",
        help="Dataset key, or 'all' to attempt every dataset.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Root directory for downloaded archives "
            "(default: DATA_DIR/raw from settings / .env)."
        ),
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Download the archive only; skip extraction.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the dataset acquisition CLI.

    Args:
        argv: Argument list passed to argparse (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code: 0 on success, 1 if any dataset raised a hard error.
    """
    configure_root()
    args = _build_parser().parse_args(argv)

    settings = get_settings()
    dest_dir: Path = args.dest if args.dest is not None else settings.raw_data_dir
    dest_dir.mkdir(parents=True, exist_ok=True)

    targets = list(_ACQUIRERS) if args.dataset == "all" else [args.dataset]
    exit_code = 0

    for name in targets:
        acquirer = _ACQUIRERS[name]()
        logger.info("─── %s ───", name)
        try:
            archive = acquirer.download(dest_dir)
            if not args.no_extract:
                extracted = acquirer.extract(archive, dest_dir / name)
                logger.info("Extracted → %s", extracted)
            else:
                logger.info("Archive saved to %s (extraction skipped).", archive)

        except NotImplementedError as exc:
            logger.warning(
                "%s requires manual access:\n%s", name, exc
            )

        except (DatasetDownloadError, DatasetCorruptError) as exc:
            logger.error("Failed to acquire '%s': %s", name, exc)
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
