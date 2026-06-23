"""Live USART telemetry ingestion sub-package.

Public classes
--------------
TelemetryPacket       — Pydantic model for one validated STM32 frame
SerialTelemetryReader — pyserial wrapper; reads / streams TelemetryPackets
MockTelemetryEmitter  — virtual pty emitter for dev / CI (no hardware needed)
TelemetryLogger       — Parquet-backed packet logger with flush batching
"""

from riabms_host.ingestion.logger import TelemetryLogger
from riabms_host.ingestion.mock_emitter import MockTelemetryEmitter
from riabms_host.ingestion.packet_schema import TelemetryPacket
from riabms_host.ingestion.serial_reader import SerialTelemetryReader

__all__ = [
    "TelemetryPacket",
    "SerialTelemetryReader",
    "MockTelemetryEmitter",
    "TelemetryLogger",
]
