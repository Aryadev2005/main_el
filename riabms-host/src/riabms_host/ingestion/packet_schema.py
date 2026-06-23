"""Pydantic model for a single STM32 USART telemetry frame.

Field order and physical ranges are specified in config/packet_spec.yaml.
Validators enforce sane hardware limits; a frame with any out-of-range field
is considered malformed and should be discarded by the caller.
"""

from __future__ import annotations

from pydantic import BaseModel, field_validator


class TelemetryPacket(BaseModel):
    """One telemetry frame streamed from the STM32 at ~10 Hz per cell.

    Fields follow the index order in packet_spec.yaml.  The ``checksum``
    field stores the raw XOR byte received from the wire; it is verified by
    :class:`~riabms_host.ingestion.serial_reader.SerialTelemetryReader`
    before this model is constructed.
    """

    timestamp: int
    """Firmware uptime in milliseconds; uint32, rolls over at ~49.7 days."""

    cell_id: int
    """Cell index within the 3S1P pack: 0, 1, or 2."""

    impedance_magnitude_ohm: float
    """|Z| at 1 kHz from the Goertzel algorithm (Ω)."""

    impedance_phase_deg: float
    """Phase angle of Z at 1 kHz; negative values indicate capacitive behaviour."""

    voltage_v: float
    """Cell terminal voltage (V)."""

    current_a: float
    """Cell current; positive = charge, negative = discharge (A)."""

    temperature_c: float
    """Cell surface temperature from NTC thermistor (°C)."""

    soc_percent: float
    """State-of-Charge estimated by the on-chip EKF (%)."""

    cycle_count: int
    """Full charge–discharge cycle counter; uint16."""

    checksum: int
    """XOR checksum byte over fields 0–8 as received; uint8."""

    # ------------------------------------------------------------------
    # Field validators
    # ------------------------------------------------------------------

    @field_validator("timestamp")
    @classmethod
    def _timestamp_range(cls, v: int) -> int:
        if not (0 <= v <= 0xFFFF_FFFF):
            raise ValueError(f"timestamp {v} outside uint32 range [0, 4294967295] ms")
        return v

    @field_validator("cell_id")
    @classmethod
    def _cell_id_range(cls, v: int) -> int:
        if v not in (0, 1, 2):
            raise ValueError(f"cell_id {v} must be 0, 1, or 2 for a 3S1P pack")
        return v

    @field_validator("impedance_magnitude_ohm")
    @classmethod
    def _impedance_magnitude_range(cls, v: float) -> float:
        if not (0.0 <= v <= 2.0):
            raise ValueError(
                f"impedance_magnitude_ohm {v} Ω outside physical range [0.0, 2.0]"
            )
        return v

    @field_validator("impedance_phase_deg")
    @classmethod
    def _impedance_phase_range(cls, v: float) -> float:
        if not (-90.0 <= v <= 90.0):
            raise ValueError(
                f"impedance_phase_deg {v}° outside [-90, 90] degrees"
            )
        return v

    @field_validator("voltage_v")
    @classmethod
    def _voltage_range(cls, v: float) -> float:
        if not (2.5 <= v <= 4.2):
            raise ValueError(
                f"voltage_v {v} V outside valid 18650 range [2.5, 4.2]"
            )
        return v

    @field_validator("current_a")
    @classmethod
    def _current_range(cls, v: float) -> float:
        if not (-5.0 <= v <= 5.0):
            raise ValueError(f"current_a {v} A outside [-5.0, 5.0]")
        return v

    @field_validator("temperature_c")
    @classmethod
    def _temperature_range(cls, v: float) -> float:
        if not (-20.0 <= v <= 80.0):
            raise ValueError(f"temperature_c {v} °C outside [-20, 80]")
        return v

    @field_validator("soc_percent")
    @classmethod
    def _soc_range(cls, v: float) -> float:
        if not (0.0 <= v <= 100.0):
            raise ValueError(f"soc_percent {v} outside [0, 100]")
        return v

    @field_validator("cycle_count")
    @classmethod
    def _cycle_count_range(cls, v: int) -> int:
        if not (0 <= v <= 65535):
            raise ValueError(f"cycle_count {v} outside uint16 range [0, 65535]")
        return v

    @field_validator("checksum")
    @classmethod
    def _checksum_range(cls, v: int) -> int:
        if not (0 <= v <= 255):
            raise ValueError(f"checksum {v} outside uint8 range [0, 255]")
        return v
