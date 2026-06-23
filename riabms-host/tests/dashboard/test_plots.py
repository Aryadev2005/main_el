"""Tests for dashboard/plots.py — Plotly figure constructors and math helpers.

All tests run without a Streamlit server; plots.py has no Streamlit imports.
"""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import pytest

from riabms_host.dashboard.plots import (
    make_nyquist_plot,
    make_prediction_panel,
    make_soc_gauge,
    make_timeseries_chart,
    nyquist_coords,
)


# ---------------------------------------------------------------------------
# nyquist_coords — Re/-Im conversion math
# ---------------------------------------------------------------------------


class TestNyquistCoords:
    """Verify the Re(Z) / -Im(Z) coordinate conversion against hand-calculated values."""

    def test_zero_phase_gives_full_real_part(self) -> None:
        # θ = 0° → Re = |Z|, Im = 0 → -Im = 0
        re_z, neg_im_z = nyquist_coords(impedance_magnitude_ohm=0.1, impedance_phase_deg=0.0)
        assert re_z == pytest.approx(0.1, rel=1e-9)
        assert neg_im_z == pytest.approx(0.0, abs=1e-12)

    def test_minus_90_deg_phase_gives_full_imaginary(self) -> None:
        # θ = -90° → Re = |Z|·cos(-π/2) = 0, -Im = -|Z|·sin(-π/2) = |Z|
        re_z, neg_im_z = nyquist_coords(impedance_magnitude_ohm=0.2, impedance_phase_deg=-90.0)
        assert re_z == pytest.approx(0.0, abs=1e-12)
        assert neg_im_z == pytest.approx(0.2, rel=1e-9)

    def test_minus_45_deg_gives_equal_real_and_neg_imag(self) -> None:
        # θ = -45° → Re = |Z|/√2, -Im = |Z|/√2
        mag = 1.0
        re_z, neg_im_z = nyquist_coords(impedance_magnitude_ohm=mag, impedance_phase_deg=-45.0)
        expected = mag / math.sqrt(2)
        assert re_z == pytest.approx(expected, rel=1e-9)
        assert neg_im_z == pytest.approx(expected, rel=1e-9)

    def test_plus_90_deg_gives_negative_neg_imag(self) -> None:
        # θ = +90° (inductive) → -Im = -|Z| (below real axis in Nyquist convention)
        re_z, neg_im_z = nyquist_coords(impedance_magnitude_ohm=0.5, impedance_phase_deg=90.0)
        assert re_z == pytest.approx(0.0, abs=1e-12)
        assert neg_im_z == pytest.approx(-0.5, rel=1e-9)

    def test_specific_magnitude_and_phase(self) -> None:
        # |Z| = 0.12 Ω, θ = -10°  (typical Goertzel output for 18650)
        # Re  = 0.12 · cos(-10°)  = 0.12 · 0.98481 ≈ 0.118177
        # -Im = 0.12 · sin(10°)   = 0.12 · 0.17365 ≈ 0.020838
        mag, phase = 0.12, -10.0
        expected_re = mag * math.cos(math.radians(phase))
        expected_neg_im = -mag * math.sin(math.radians(phase))
        re_z, neg_im_z = nyquist_coords(mag, phase)
        assert re_z == pytest.approx(expected_re, rel=1e-9)
        assert neg_im_z == pytest.approx(expected_neg_im, rel=1e-9)

    def test_magnitude_preserved(self) -> None:
        # Re² + Im² must equal |Z|² regardless of phase.
        for phase in [-90, -45, -10, 0, 30, 90]:
            re_z, neg_im_z = nyquist_coords(0.15, phase)
            reconstructed_mag = math.sqrt(re_z**2 + neg_im_z**2)
            assert reconstructed_mag == pytest.approx(0.15, rel=1e-9), (
                f"Magnitude not preserved at phase={phase}°"
            )


# ---------------------------------------------------------------------------
# make_nyquist_plot — trace count and structure
# ---------------------------------------------------------------------------


class TestMakeNyquistPlot:
    def _make_df(self, n_per_cell: int = 10, n_cells: int = 3) -> pd.DataFrame:
        """Build a synthetic Nyquist DataFrame with *n_per_cell* points per cell."""
        rows = []
        for cell_id in range(n_cells):
            for i in range(n_per_cell):
                mag = 0.1 + 0.001 * i
                phase = -10.0 - 0.1 * i
                re_z, neg_im_z = nyquist_coords(mag, phase)
                rows.append({"re_z": re_z, "neg_im_z": neg_im_z, "cell_id": cell_id})
        return pd.DataFrame(rows)

    def test_returns_figure(self) -> None:
        fig = make_nyquist_plot(self._make_df())
        assert isinstance(fig, go.Figure)

    def test_one_trace_per_cell(self) -> None:
        fig = make_nyquist_plot(self._make_df(n_cells=3))
        assert len(fig.data) == 3

    def test_trace_point_count_matches_input(self) -> None:
        n_per_cell = 17
        df = self._make_df(n_per_cell=n_per_cell, n_cells=1)
        fig = make_nyquist_plot(df)
        assert len(fig.data) == 1
        assert len(fig.data[0].x) == n_per_cell

    def test_empty_dataframe_returns_placeholder(self) -> None:
        fig = make_nyquist_plot(pd.DataFrame())
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 0

    def test_trace_names_contain_cell_id(self) -> None:
        fig = make_nyquist_plot(self._make_df(n_cells=3))
        names = [t.name for t in fig.data]
        assert "Cell 0" in names
        assert "Cell 1" in names
        assert "Cell 2" in names

    def test_x_values_are_re_z_column(self) -> None:
        """Traces must use re_z as x and neg_im_z as y — not transposed."""
        df = self._make_df(n_per_cell=5, n_cells=1)
        fig = make_nyquist_plot(df)
        assert list(fig.data[0].x) == pytest.approx(list(df["re_z"]), rel=1e-9)
        assert list(fig.data[0].y) == pytest.approx(list(df["neg_im_z"]), rel=1e-9)

    def test_single_cell_data(self) -> None:
        df = self._make_df(n_per_cell=50, n_cells=1)
        fig = make_nyquist_plot(df)
        assert len(fig.data) == 1
        assert len(fig.data[0].x) == 50


# ---------------------------------------------------------------------------
# make_soc_gauge
# ---------------------------------------------------------------------------


class TestMakeSocGauge:
    def test_returns_figure(self) -> None:
        fig = make_soc_gauge(75.0)
        assert isinstance(fig, go.Figure)

    def test_indicator_value_matches_input(self) -> None:
        fig = make_soc_gauge(62.3)
        assert fig.data[0].value == pytest.approx(62.3, rel=1e-6)

    def test_extremes_do_not_raise(self) -> None:
        make_soc_gauge(0.0)
        make_soc_gauge(100.0)


# ---------------------------------------------------------------------------
# make_prediction_panel
# ---------------------------------------------------------------------------


class TestMakePredictionPanel:
    def test_none_returns_placeholder_figure(self) -> None:
        fig = make_prediction_panel(None)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 0
        assert len(fig.layout.annotations) == 1

    def test_value_appears_in_indicator(self) -> None:
        fig = make_prediction_panel(88.5)
        assert isinstance(fig.data[0], go.Indicator)
        assert fig.data[0].value == pytest.approx(88.5, rel=1e-6)

    def test_low_soh_does_not_raise(self) -> None:
        fig = make_prediction_panel(55.0)
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# make_timeseries_chart
# ---------------------------------------------------------------------------


class TestMakeTimeseriesChart:
    def _make_df(self, n: int = 20) -> pd.DataFrame:
        rows = []
        for cell_id in range(3):
            for i in range(n):
                rows.append({
                    "timestamp": i * 100 + cell_id * 33,
                    "cell_id": cell_id,
                    "voltage_v": 3.5 + 0.001 * i,
                    "current_a": -1.0,
                    "temperature_c": 25.0 + 0.05 * i,
                })
        return pd.DataFrame(rows)

    def test_returns_figure(self) -> None:
        fig = make_timeseries_chart(self._make_df(), "voltage_v", "Voltage", "V")
        assert isinstance(fig, go.Figure)

    def test_one_trace_per_cell(self) -> None:
        fig = make_timeseries_chart(self._make_df(), "voltage_v", "Voltage", "V")
        assert len(fig.data) == 3

    def test_empty_df_returns_placeholder(self) -> None:
        fig = make_timeseries_chart(pd.DataFrame(), "voltage_v", "Voltage", "V")
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 0

    def test_missing_column_returns_placeholder(self) -> None:
        df = self._make_df()
        fig = make_timeseries_chart(df, "nonexistent_col", "X", "X")
        assert len(fig.data) == 0
