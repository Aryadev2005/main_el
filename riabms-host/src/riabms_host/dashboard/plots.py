"""Pure Plotly figure constructors for the RIABMS dashboard.

All functions take plain data arguments and return go.Figure objects with no
Streamlit imports, so they are unit-testable without a running Streamlit server.
"""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------


def nyquist_coords(
    impedance_magnitude_ohm: float, impedance_phase_deg: float
) -> tuple[float, float]:
    """Convert polar impedance to Nyquist (Re, -Im) Cartesian coordinates.

    Uses the standard EIS Nyquist convention:
        Re(Z)  =  |Z| · cos(θ)
        -Im(Z) = -|Z| · sin(θ)

    For capacitive behaviour (θ < 0), -Im(Z) is positive, placing the arc in
    the upper half-plane as expected in a Nyquist plot.

    Args:
        impedance_magnitude_ohm: |Z| in Ω.
        impedance_phase_deg: Phase angle θ in degrees (negative = capacitive).

    Returns:
        Tuple ``(re_z, neg_im_z)`` both in Ω.
    """
    phase_rad = math.radians(impedance_phase_deg)
    re_z = impedance_magnitude_ohm * math.cos(phase_rad)
    neg_im_z = -impedance_magnitude_ohm * math.sin(phase_rad)
    return re_z, neg_im_z


# ---------------------------------------------------------------------------
# Figure constructors
# ---------------------------------------------------------------------------


def make_nyquist_plot(df: pd.DataFrame) -> go.Figure:
    """Build a Nyquist impedance plot from a rolling-buffer DataFrame.

    Args:
        df: Must contain columns ``re_z`` (Ω), ``neg_im_z`` (Ω),
            and ``cell_id`` (int).  Each row is one impedance sample.
            Pass an empty DataFrame to get a placeholder figure.

    Returns:
        Plotly Figure with one ``markers+lines`` trace per unique cell_id.
    """
    fig = go.Figure()

    if df.empty:
        fig.update_layout(
            title="Nyquist Plot — waiting for data…",
            xaxis_title="Re(Z) (Ω)",
            yaxis_title="-Im(Z) (Ω)",
        )
        return fig

    for cell_id in sorted(df["cell_id"].unique()):
        cell_df = df[df["cell_id"] == cell_id]
        fig.add_trace(
            go.Scatter(
                x=cell_df["re_z"],
                y=cell_df["neg_im_z"],
                mode="markers+lines",
                name=f"Cell {int(cell_id)}",
                marker={"size": 5},
            )
        )

    fig.update_layout(
        title="Nyquist Plot",
        xaxis_title="Re(Z) (Ω)",
        yaxis_title="-Im(Z) (Ω)",
        yaxis={"scaleanchor": "x", "scaleratio": 1},
        legend={"orientation": "h", "y": -0.2},
        margin={"t": 50, "b": 60, "l": 50, "r": 20},
    )
    return fig


def make_soc_gauge(value: float) -> go.Figure:
    """Build a SoC indicator gauge.

    Args:
        value: State-of-Charge in percent [0, 100].

    Returns:
        Plotly Figure with a ``gauge+number`` indicator.
    """
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(value, 1),
            title={"text": "State of Charge"},
            number={"suffix": "%", "font": {"size": 36}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": "#2ca02c"},
                "steps": [
                    {"range": [0, 20], "color": "#d62728"},
                    {"range": [20, 50], "color": "#ff7f0e"},
                    {"range": [50, 100], "color": "#aec7e8"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": 20,
                },
            },
        )
    )
    fig.update_layout(margin={"t": 60, "b": 20, "l": 20, "r": 20})
    return fig


def make_prediction_panel(soh_pred: float | None) -> go.Figure:
    """Build a SoH model-prediction indicator panel.

    Explicitly labeled as a model prediction so viewers never confuse it with
    a direct hardware measurement.

    Args:
        soh_pred: Predicted SoH in percent, or ``None`` when the feature
            window is too short to run inference.

    Returns:
        Plotly Figure with a ``gauge+number`` indicator, or a placeholder
        annotation when *soh_pred* is None.
    """
    if soh_pred is None:
        fig = go.Figure()
        fig.add_annotation(
            text="Collecting data…<br>Prediction available after first feature window",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 13, "color": "gray"},
        )
        fig.update_layout(
            title="Model Prediction — SoH (%)",
            margin={"t": 60, "b": 20},
        )
        return fig

    colour = (
        "#2ca02c" if soh_pred >= 80 else ("#ff7f0e" if soh_pred >= 60 else "#d62728")
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=round(soh_pred, 1),
            title={"text": "Model Prediction — SoH (%)"},
            number={"suffix": "%", "font": {"size": 36, "color": colour}},
            delta={"reference": 100, "suffix": "%", "decreasing": {"color": "#d62728"}},
            gauge={
                "axis": {"range": [50, 100], "ticksuffix": "%"},
                "bar": {"color": colour},
                "steps": [
                    {"range": [50, 60], "color": "#d62728"},
                    {"range": [60, 80], "color": "#ff7f0e"},
                    {"range": [80, 100], "color": "#aec7e8"},
                ],
            },
        )
    )
    fig.update_layout(margin={"t": 80, "b": 20, "l": 20, "r": 20})
    return fig


def make_timeseries_chart(
    df: pd.DataFrame,
    column: str,
    title: str,
    yaxis_title: str,
) -> go.Figure:
    """Build a per-cell line chart for a single telemetry column over time.

    Args:
        df: Must contain ``timestamp`` (ms), ``cell_id``, and *column*.
        column: Name of the column to plot.
        title: Plot title.
        yaxis_title: Y-axis label.

    Returns:
        Plotly Figure with one line trace per cell_id.
    """
    fig = go.Figure()

    if df.empty or column not in df.columns:
        fig.update_layout(title=f"{title} — waiting for data…")
        return fig

    for cell_id in sorted(df["cell_id"].unique()):
        cell_df = df[df["cell_id"] == cell_id].sort_values("timestamp")
        fig.add_trace(
            go.Scatter(
                x=cell_df["timestamp"],
                y=cell_df[column],
                mode="lines",
                name=f"Cell {int(cell_id)}",
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Timestamp (ms)",
        yaxis_title=yaxis_title,
        legend={"orientation": "h", "y": -0.3},
        margin={"t": 40, "b": 60, "l": 50, "r": 20},
    )
    return fig
