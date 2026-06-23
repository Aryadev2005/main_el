"""Centralised logging configuration for riabms-host.

All modules obtain their logger via ``get_logger(__name__)`` — never via
``print`` or direct ``logging.basicConfig`` calls.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path


_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    level: int = logging.INFO,
    log_file: Path | None = None,
) -> logging.Logger:
    """Return a named logger, configuring handlers on first call.

    Subsequent calls with the same *name* return the already-configured
    logger without adding duplicate handlers.

    Args:
        name: Logger name, conventionally ``__name__`` of the caller.
        level: Logging level (e.g. ``logging.DEBUG``).  Defaults to INFO.
        log_file: Optional path to write a rotating file log alongside
            the stream handler.  Parent directories are created if absent.

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def configure_root(level: int = logging.WARNING) -> None:
    """Set the root logger level to suppress noisy third-party libraries.

    Args:
        level: Minimum level for the root logger.  Third-party loggers that
            do not call ``get_logger`` will inherit this threshold.
    """
    logging.basicConfig(
        level=level,
        format=_LOG_FORMAT,
        datefmt=_DATE_FORMAT,
        stream=sys.stdout,
    )
