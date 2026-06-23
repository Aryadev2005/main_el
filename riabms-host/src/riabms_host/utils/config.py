"""Application settings loaded from environment variables and an optional .env file.

Usage::

    from riabms_host.utils.config import get_settings

    settings = get_settings()
    print(settings.serial_port)

``get_settings()`` is cached so the .env file is only parsed once per process.
Override any field at runtime by setting the corresponding environment variable
(e.g. ``SERIAL_PORT=/dev/ttyACM0 python -m riabms_host ...``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration for riabms-host.

    Values are resolved in this priority order:
    1. Environment variables (highest priority)
    2. Values in ``.env`` file
    3. Field defaults (lowest priority)
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # Serial / USART
    # ------------------------------------------------------------------ #
    serial_port: str = Field(
        default="/dev/ttyUSB0",
        description="OS device path for the STM32 USART connection.",
    )
    baud_rate: int = Field(
        default=115200,
        description="USART baud rate (must match firmware setting).",
    )

    # ------------------------------------------------------------------ #
    # Filesystem paths
    # ------------------------------------------------------------------ #
    data_dir: Path = Field(
        default=Path("data"),
        description="Root directory for all data sub-directories.",
    )
    model_dir: Path = Field(
        default=Path("models"),
        description="Root directory for pretrained and finetuned models.",
    )
    log_dir: Path = Field(
        default=Path("logs"),
        description="Directory for rotating log files.",
    )

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #
    log_level: str = Field(
        default="INFO",
        description="Python logging level name (DEBUG, INFO, WARNING, ERROR).",
    )

    # ------------------------------------------------------------------ #
    # Streamlit dashboard
    # ------------------------------------------------------------------ #
    dashboard_host: str = Field(
        default="localhost",
        description="Network interface for the Streamlit server.",
    )
    dashboard_port: int = Field(
        default=8501,
        description="TCP port for the Streamlit server.",
    )

    # ------------------------------------------------------------------ #
    # Derived path helpers (not settable from env)
    # ------------------------------------------------------------------ #
    @property
    def raw_data_dir(self) -> Path:
        """Absolute path to ``data/raw/``."""
        return self.data_dir / "raw"

    @property
    def interim_data_dir(self) -> Path:
        """Absolute path to ``data/interim/``."""
        return self.data_dir / "interim"

    @property
    def processed_data_dir(self) -> Path:
        """Absolute path to ``data/processed/``."""
        return self.data_dir / "processed"

    @property
    def pretrained_model_dir(self) -> Path:
        """Absolute path to ``models/pretrained/``."""
        return self.model_dir / "pretrained"

    @property
    def finetuned_model_dir(self) -> Path:
        """Absolute path to ``models/finetuned/``."""
        return self.model_dir / "finetuned"

    # ------------------------------------------------------------------ #
    # Validators
    # ------------------------------------------------------------------ #
    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level must be one of {valid}, got {v!r}")
        return upper

    @field_validator("baud_rate")
    @classmethod
    def _validate_baud_rate(cls, v: int) -> int:
        standard = {9600, 19200, 38400, 57600, 115200, 230400, 460800, 921600}
        if v not in standard:
            raise ValueError(f"baud_rate {v} is not a standard UART rate")
        return v

    @field_validator("dashboard_port")
    @classmethod
    def _validate_port(cls, v: int) -> int:
        if not (1024 <= v <= 65535):
            raise ValueError(f"dashboard_port must be 1024–65535, got {v}")
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton :class:`Settings` instance.

    Returns:
        Application settings loaded from the environment and .env file.
    """
    return Settings()
