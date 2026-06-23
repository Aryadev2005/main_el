"""Smoke tests for riabms_host.utils (logger and config)."""

import logging
from pathlib import Path

import pytest

from riabms_host.utils.logger import get_logger
from riabms_host.utils.config import Settings, get_settings


class TestGetLogger:
    def test_returns_logger_instance(self) -> None:
        logger = get_logger("test.smoke")
        assert isinstance(logger, logging.Logger)

    def test_no_duplicate_handlers_on_repeated_call(self) -> None:
        get_logger("test.dedup")
        get_logger("test.dedup")
        logger = get_logger("test.dedup")
        assert len(logger.handlers) == 1

    def test_propagation_disabled(self) -> None:
        logger = get_logger("test.propagate")
        assert logger.propagate is False

    def test_file_handler_added_when_log_file_given(self, tmp_path: Path) -> None:
        log_file = tmp_path / "sub" / "test.log"
        logger = get_logger("test.file_handler", log_file=log_file)
        handler_types = [type(h) for h in logger.handlers]
        assert logging.FileHandler in handler_types
        assert log_file.parent.exists()


class TestSettings:
    def test_defaults_are_valid(self) -> None:
        s = Settings()
        assert s.baud_rate == 115200
        assert s.log_level == "INFO"
        assert s.dashboard_port == 8501

    def test_derived_path_properties(self) -> None:
        s = Settings(data_dir=Path("data"), model_dir=Path("models"))
        assert s.raw_data_dir == Path("data/raw")
        assert s.interim_data_dir == Path("data/interim")
        assert s.processed_data_dir == Path("data/processed")
        assert s.pretrained_model_dir == Path("models/pretrained")
        assert s.finetuned_model_dir == Path("models/finetuned")

    def test_invalid_log_level_raises(self) -> None:
        with pytest.raises(Exception):
            Settings(log_level="VERBOSE")

    def test_invalid_baud_rate_raises(self) -> None:
        with pytest.raises(Exception):
            Settings(baud_rate=12345)

    def test_invalid_dashboard_port_raises(self) -> None:
        with pytest.raises(Exception):
            Settings(dashboard_port=80)

    def test_get_settings_returns_singleton(self) -> None:
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2
