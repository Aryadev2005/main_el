# riabms-host

Laptop-side host application for the **Real-Time Impedance-Based Adaptive Battery Management System (RIABMS)**.

The STM32F407VET6 firmware handles signal injection, Goertzel-based impedance measurement, and EKF-based SoC estimation, then streams a 10-field USART packet at ~10 Hz. This repo handles everything on the receiving end.

---

## Folder Structure

```
riabms-host/
├── config/                  # Static configuration (packet schema YAML, etc.)
├── data/
│   ├── raw/                 # Untouched downloaded public datasets (git-ignored)
│   ├── interim/             # Parsed but not yet feature-engineered
│   └── processed/           # ML-ready feature matrices
├── models/
│   ├── pretrained/          # Trained exclusively on public datasets
│   └── finetuned/           # Updated with live hardware telemetry
├── src/riabms_host/
│   ├── acquisition/         # Phase 1 — public dataset download & caching
│   ├── parsing/             # Phase 2 — USART packet deserialisation
│   ├── features/            # Phase 3 — impedance feature engineering
│   ├── models/              # Phase 4 — SoH / RUL training & inference
│   ├── ingestion/           # Phase 5 — live serial reader
│   ├── dashboard/           # Phase 6 — Streamlit + Nyquist dashboard
│   └── utils/               # Logging, settings, shared helpers
├── tests/                   # Mirrors src/ structure; one module → one test file
└── research/                # EDA notebooks (never imported by src/)
```

---

## Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv && source .venv/bin/activate

# 2. Install the package with dev dependencies
pip install -e ".[dev]"

# 3. Copy the environment template and edit as needed
cp .env.example .env

# 4. Run tests
pytest
```

---

## Environment Variables

Copy `.env.example` to `.env` and set values for your environment.
See `src/riabms_host/utils/config.py` for the full schema.

| Variable          | Default          | Description                    |
|-------------------|------------------|--------------------------------|
| `SERIAL_PORT`     | `/dev/ttyUSB0`   | USART device path              |
| `BAUD_RATE`       | `115200`         | USART baud rate                |
| `DATA_DIR`        | `data`           | Root directory for all data    |
| `MODEL_DIR`       | `models`         | Root directory for all models  |
| `LOG_LEVEL`       | `INFO`           | Python logging level           |

---

## USART Packet Schema

```
[timestamp, cell_id, impedance_magnitude_ohm, impedance_phase_deg,
 voltage_v, current_a, temperature_c, soc_percent, cycle_count, checksum]
```

Full schema definition: `config/packet_spec.yaml`
