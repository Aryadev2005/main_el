"""RIABMS Streamlit dashboard — live telemetry + SoH model prediction.

Run with:
    streamlit run src/riabms_host/dashboard/app.py

Two data sources are selectable in the sidebar:
- Demo Mode   — drives MockTelemetryEmitter; all data is synthetic
- Live Hardware — drives SerialTelemetryReader against the STM32 USART port
"""
from __future__ import annotations

import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from riabms_host.dashboard.plots import (
    make_nyquist_plot,
    make_prediction_panel,
    make_soc_gauge,
    make_timeseries_chart,
    nyquist_coords,
)
from riabms_host.ingestion import MockTelemetryEmitter, SerialTelemetryReader, TelemetryPacket
from riabms_host.models.soh_model import SoHRegressor

# ── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="RIABMS Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ──────────────────────────────────────────────────────────────
_BUFFER_SIZE = 50
_REFRESH_S = 0.5
_RATED_CAPACITY_AH = 2.0        # nominal 18650 cell capacity
_FEATURE_WINDOW = 5             # minimum packets per cell to run inference
_MODEL_PATH = (
    Path(__file__).parents[3] / "models" / "pretrained" / "soh_nasa_pcoe.joblib"
)

_SOH_FEATURE_NAMES = [
    "capacity_ah",
    "re_ohm",
    "rct_ohm",
    "total_impedance_ohm",
    "impedance_growth_cumulative",
    "capacity_ah_rolling_mean",
    "capacity_ah_rolling_std",
    "capacity_ah_rolling_slope",
    "total_impedance_ohm_rolling_mean",
    "total_impedance_ohm_rolling_std",
    "total_impedance_ohm_rolling_slope",
    "capacity_fade_rate",
    "impedance_growth_rate",
]


# ── Model loader ───────────────────────────────────────────────────────────

@st.cache_resource
def _load_soh_model() -> SoHRegressor | None:
    """Load the pretrained SoH model once and cache it for the process lifetime."""
    if not _MODEL_PATH.exists():
        return None
    try:
        return SoHRegressor.load(_MODEL_PATH)
    except Exception:
        return None


# ── Feature extraction ─────────────────────────────────────────────────────

def _extract_features(buffer: list[dict], cell_id: int) -> pd.DataFrame | None:
    """Build a single-row feature DataFrame for SoH inference from the packet buffer.

    Maps live telemetry fields to the cycle-level features expected by the
    pretrained model:
      - re_ohm       ← Re(Z) = |Z|·cos(θ)
      - rct_ohm      ← |Im(Z)| = |Z|·|sin(θ)|  (charge-transfer resistance proxy)
      - capacity_ah  ← SoC(%) / 100 × rated capacity (2 Ah nominal 18650)
      - rolling stats computed over the last _FEATURE_WINDOW packets for this cell

    This is an approximation: the model was trained on EIS spectra with explicit
    Re and Rct from a Nyquist semicircle fit.  In demo/live mode, Rct is
    approximated from the single-frequency Goertzel measurement.

    Returns None when fewer than _FEATURE_WINDOW packets are available for the
    requested cell_id.
    """
    cell_rows = [r for r in buffer if r["cell_id"] == cell_id]
    if len(cell_rows) < _FEATURE_WINDOW:
        return None

    recent = cell_rows[-_FEATURE_WINDOW:]
    xs = np.arange(len(recent), dtype=float)

    re_vals = [
        r["impedance_magnitude_ohm"] * math.cos(math.radians(r["impedance_phase_deg"]))
        for r in recent
    ]
    rct_vals = [
        abs(r["impedance_magnitude_ohm"] * math.sin(math.radians(r["impedance_phase_deg"])))
        for r in recent
    ]
    cap_vals = [r["soc_percent"] / 100.0 * _RATED_CAPACITY_AH for r in recent]
    total_imp_vals = [re + rct for re, rct in zip(re_vals, rct_vals)]

    cap_slope = float(np.polyfit(xs, cap_vals, 1)[0])
    imp_slope = float(np.polyfit(xs, total_imp_vals, 1)[0])
    imp_growth_cumulative = float(
        sum(max(0.0, b - a) for a, b in zip(total_imp_vals, total_imp_vals[1:]))
    )

    return pd.DataFrame(
        [
            {
                "capacity_ah": cap_vals[-1],
                "re_ohm": re_vals[-1],
                "rct_ohm": rct_vals[-1],
                "total_impedance_ohm": total_imp_vals[-1],
                "impedance_growth_cumulative": imp_growth_cumulative,
                "capacity_ah_rolling_mean": float(np.mean(cap_vals)),
                "capacity_ah_rolling_std": float(np.std(cap_vals)),
                "capacity_ah_rolling_slope": cap_slope,
                "total_impedance_ohm_rolling_mean": float(np.mean(total_imp_vals)),
                "total_impedance_ohm_rolling_std": float(np.std(total_imp_vals)),
                "total_impedance_ohm_rolling_slope": imp_slope,
                "capacity_fade_rate": cap_slope,
                "impedance_growth_rate": imp_slope,
            }
        ]
    )


# ── Background ingestion threads ───────────────────────────────────────────

def _demo_loop(
    emitter: MockTelemetryEmitter,
    pkt_queue: "queue.Queue[TelemetryPacket]",
    stop_event: threading.Event,
) -> None:
    """Call emit_one() in a tight loop and push packets into the shared queue."""
    while not stop_event.is_set():
        pkt = emitter.emit_one()
        try:
            pkt_queue.put_nowait(pkt)
        except queue.Full:
            pass
        time.sleep(0.1)


def _live_loop(
    reader: SerialTelemetryReader,
    pkt_queue: "queue.Queue[TelemetryPacket]",
) -> None:
    """Stream packets from SerialTelemetryReader into the shared queue."""

    def _cb(pkt: TelemetryPacket) -> None:
        try:
            pkt_queue.put_nowait(pkt)
        except queue.Full:
            pass

    try:
        reader.stream(_cb)
    finally:
        reader.close()


def _stop_running_thread() -> None:
    """Signal and join any currently running ingestion thread."""
    if st.session_state.get("_stop_event") is not None:
        st.session_state["_stop_event"].set()

    reader: SerialTelemetryReader | None = st.session_state.get("_reader")
    if reader is not None:
        reader.stop()

    thread: threading.Thread | None = st.session_state.get("_thread")
    if thread is not None and thread.is_alive():
        thread.join(timeout=2.0)

    emitter: MockTelemetryEmitter | None = st.session_state.get("_emitter")
    if emitter is not None:
        emitter.stop()

    st.session_state["_thread"] = None
    st.session_state["_emitter"] = None
    st.session_state["_reader"] = None


def _start_demo_thread() -> None:
    """Start the Demo Mode ingestion thread."""
    pkt_queue: queue.Queue[TelemetryPacket] = queue.Queue(maxsize=500)
    stop_event = threading.Event()
    emitter = MockTelemetryEmitter(interval_s=0.1)

    thread = threading.Thread(
        target=_demo_loop,
        args=(emitter, pkt_queue, stop_event),
        daemon=True,
        name="riabms-demo",
    )
    thread.start()

    st.session_state["_pkt_queue"] = pkt_queue
    st.session_state["_stop_event"] = stop_event
    st.session_state["_emitter"] = emitter
    st.session_state["_thread"] = thread
    st.session_state["_reader"] = None


def _start_live_thread(port: str) -> None:
    """Start the Live Hardware ingestion thread for *port*."""
    pkt_queue: queue.Queue[TelemetryPacket] = queue.Queue(maxsize=500)
    stop_event = threading.Event()
    reader = SerialTelemetryReader(port)
    reader.__enter__()

    thread = threading.Thread(
        target=_live_loop,
        args=(reader, pkt_queue),
        daemon=True,
        name="riabms-live",
    )
    thread.start()

    st.session_state["_pkt_queue"] = pkt_queue
    st.session_state["_stop_event"] = stop_event
    st.session_state["_reader"] = reader
    st.session_state["_thread"] = thread
    st.session_state["_emitter"] = None


# ── Session-state initialisation ───────────────────────────────────────────

def _init_session_state() -> None:
    defaults: dict = {
        "_buffer": [],               # list[dict] — rolling window of raw packet dicts
        "_pkt_queue": queue.Queue(maxsize=500),
        "_thread": None,
        "_stop_event": None,
        "_emitter": None,
        "_reader": None,
        "_active_mode": None,        # mode string currently wired to the thread
        "_active_port": None,        # serial port currently wired to the thread
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ── Sidebar ────────────────────────────────────────────────────────────────

def _render_sidebar() -> tuple[str, str]:
    """Render sidebar controls and return (mode, serial_port)."""
    st.sidebar.title("RIABMS Controls")

    mode = st.sidebar.radio(
        "Data source",
        ["Demo Mode", "Live Hardware"],
        index=0,
        help=(
            "Demo Mode uses synthetic data from MockTelemetryEmitter.\n"
            "Live Hardware reads the STM32 via USART."
        ),
    )

    serial_port = ""
    if mode == "Live Hardware":
        serial_port = st.sidebar.text_input(
            "Serial port",
            value="/dev/ttyUSB0",
            help="e.g. /dev/ttyUSB0 on Linux, /dev/tty.usbserial-* on macOS, COM3 on Windows",
        )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"**Buffer:** {len(st.session_state['_buffer'])} / {_BUFFER_SIZE} packets"
    )

    model = _load_soh_model()
    if model is not None:
        meta = model.metadata
        st.sidebar.markdown(
            f"**SoH model:** {meta.get('model_class', 'SoHRegressor')}  \n"
            f"Trained: {meta.get('training_date', 'unknown')[:10]}  \n"
            f"Sources: {', '.join(meta.get('training_data_sources', []))}"
        )
    else:
        st.sidebar.warning("SoH model not found — predictions unavailable.")

    return mode, serial_port


# ── Thread lifecycle management ────────────────────────────────────────────

def _maybe_restart_thread(mode: str, serial_port: str) -> None:
    """Restart the ingestion thread only when mode or port has changed."""
    thread: threading.Thread | None = st.session_state["_thread"]
    thread_alive = thread is not None and thread.is_alive()

    mode_changed = mode != st.session_state["_active_mode"]
    port_changed = (
        mode == "Live Hardware"
        and serial_port != st.session_state["_active_port"]
    )

    if not thread_alive or mode_changed or port_changed:
        _stop_running_thread()
        st.session_state["_buffer"] = []

        if mode == "Demo Mode":
            _start_demo_thread()
        else:
            if serial_port:
                try:
                    _start_live_thread(serial_port)
                except Exception as exc:
                    st.error(f"Cannot open serial port {serial_port!r}: {exc}")
                    return

        st.session_state["_active_mode"] = mode
        st.session_state["_active_port"] = serial_port if mode == "Live Hardware" else None


# ── Packet drain ───────────────────────────────────────────────────────────

def _drain_queue() -> None:
    """Drain all pending packets from the queue into the rolling buffer."""
    pkt_queue: queue.Queue[TelemetryPacket] = st.session_state["_pkt_queue"]
    while not pkt_queue.empty():
        try:
            pkt = pkt_queue.get_nowait()
        except queue.Empty:
            break
        st.session_state["_buffer"].append(pkt.model_dump())

    # Keep only the last _BUFFER_SIZE entries
    if len(st.session_state["_buffer"]) > _BUFFER_SIZE:
        st.session_state["_buffer"] = st.session_state["_buffer"][-_BUFFER_SIZE:]


# ── Main render ────────────────────────────────────────────────────────────

def _render_main(mode: str) -> None:
    """Render all dashboard panels."""
    # ── Header + demo badge ─────────────────────────────────────────────
    st.title("RIABMS — Battery Management Dashboard")
    if mode == "Demo Mode":
        st.warning(
            "⚠️ **DEMO MODE** — All data shown below is **simulated** and does not "
            "reflect any real battery.  Switch to *Live Hardware* in the sidebar to "
            "connect to the STM32.",
            icon="🔬",
        )

    buffer = st.session_state["_buffer"]
    df = pd.DataFrame(buffer) if buffer else pd.DataFrame()

    # ── Nyquist data: compute Re/-Im for each buffered packet ───────────
    nyquist_rows: list[dict] = []
    for row in buffer:
        re_z, neg_im_z = nyquist_coords(
            row["impedance_magnitude_ohm"], row["impedance_phase_deg"]
        )
        nyquist_rows.append({"re_z": re_z, "neg_im_z": neg_im_z, "cell_id": row["cell_id"]})
    nyquist_df = pd.DataFrame(nyquist_rows)

    # ── SoC: average latest reading across all cells ────────────────────
    latest_soc = 50.0
    if not df.empty:
        latest_per_cell = df.groupby("cell_id")["soc_percent"].last()
        latest_soc = float(latest_per_cell.mean())

    # ── SoH model prediction: predict for each cell, show mean ─────────
    soh_model = _load_soh_model()
    soh_pred: float | None = None
    if soh_model is not None and buffer:
        cell_preds: list[float] = []
        for cell_id in range(3):
            feat_df = _extract_features(buffer, cell_id)
            if feat_df is not None:
                try:
                    pred = float(soh_model.predict(feat_df)[0])
                    cell_preds.append(pred)
                except Exception:
                    pass
        if cell_preds:
            soh_pred = float(np.mean(cell_preds))

    # ── Row 1: Nyquist (wide) + SoC gauge ──────────────────────────────
    col_nyquist, col_soc = st.columns([3, 1])
    with col_nyquist:
        st.plotly_chart(
            make_nyquist_plot(nyquist_df),
            use_container_width=True,
        )
    with col_soc:
        st.plotly_chart(
            make_soc_gauge(latest_soc),
            use_container_width=True,
        )

    # ── Row 2: SoH prediction + time-series charts ──────────────────────
    col_pred, col_ts = st.columns([1, 2])
    with col_pred:
        st.plotly_chart(
            make_prediction_panel(soh_pred),
            use_container_width=True,
        )
        if soh_pred is not None:
            st.caption(
                "Prediction from pretrained RandomForest (nasa_pcoe). "
                "Features derived from live impedance + SoC telemetry — "
                "not a direct hardware measurement."
            )

    with col_ts:
        ts_col1, ts_col2, ts_col3 = st.columns(3)
        with ts_col1:
            st.plotly_chart(
                make_timeseries_chart(df, "voltage_v", "Voltage", "V"),
                use_container_width=True,
            )
        with ts_col2:
            st.plotly_chart(
                make_timeseries_chart(df, "current_a", "Current", "A"),
                use_container_width=True,
            )
        with ts_col3:
            st.plotly_chart(
                make_timeseries_chart(df, "temperature_c", "Temperature", "°C"),
                use_container_width=True,
            )


# ── Entry point ────────────────────────────────────────────────────────────

def main() -> None:
    _init_session_state()
    mode, serial_port = _render_sidebar()
    _maybe_restart_thread(mode, serial_port)
    _drain_queue()
    _render_main(mode)

    # Auto-refresh: sleep briefly then rerun so the dashboard updates without
    # user interaction.  Streamlit restarts the script from the top on each
    # st.rerun() call, so this does not create an infinite recursion.
    time.sleep(_REFRESH_S)
    st.rerun()


main()
