"""Tests for build/show plotting API."""

from __future__ import annotations

import os
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import algo_trading_engine.plotting as plotting_pkg
from algo_trading_engine.logging import configure_logger, remove_logger_sink
from algo_trading_engine.gui import JsonLinesRunObserver
from algo_trading_engine.plotting import (
    HeatmapSpec,
    PlotConfig,
    build_plot_spec,
    show_plot,
)
from algo_trading_engine.plotting._serialize import payload_to_plot_frame, plot_payload
from algo_trading_engine.plotting.spec import EQUITY_CURVE_NAME


@pytest.fixture(autouse=True)
def reset_logger():
    remove_logger_sink()
    yield
    remove_logger_sink()


def test_public_all():
    assert plotting_pkg.__all__ == [
        "PlotSpec",
        "HeatmapSpec",
        "PlotConfig",
        "build_plot_spec",
        "show_plot",
    ]


def test_build_plot_spec_does_not_import_matplotlib():
    before = "matplotlib" in sys.modules
    build_plot_spec(
        pd.DataFrame({"timestamp": pd.to_datetime(["2024-01-01"]), "Close": [1.0]}),
        name="price",
    )
    if not before:
        assert "matplotlib" not in sys.modules


def test_build_plot_spec_promotes_datetime_index_to_timestamp_column():
    frame = pd.DataFrame(
        {"Close": [1.0, 2.0]},
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-02"], name="date"),
    )
    spec = build_plot_spec(frame, name="price")
    assert list(spec.frame.columns[:1]) == ["timestamp"]
    pd.testing.assert_series_equal(
        spec.frame["timestamp"].reset_index(drop=True),
        pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"]), name="timestamp"),
    )


def test_plot_payload_equity_curve_round_trip():
    original = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01", "2024-02-01"]),
            "equity": [3000.0, 3100.0],
        }
    )
    spec = build_plot_spec(original, name=EQUITY_CURVE_NAME)
    restored = payload_to_plot_frame(plot_payload(spec))
    pd.testing.assert_frame_equal(
        original.reset_index(drop=True),
        restored.reset_index(drop=True),
    )


def test_show_plot_routes_to_observer(tmp_path):
    stream = StringIO()
    observer = JsonLinesRunObserver("run-plot", stream=stream)
    configure_logger("backtest", log_dir=str(tmp_path), observer=observer)

    frame = pd.DataFrame({"timestamp": pd.to_datetime(["2024-01-01"]), "equity": [3000.0]})
    spec = build_plot_spec(frame, name=EQUITY_CURVE_NAME)
    with patch("algo_trading_engine.plotting._matplotlib_backend.render_lines_figure") as mock_render:
        show_plot(spec, config=None)
        mock_render.assert_not_called()

    payload_line = stream.getvalue().strip().splitlines()[-1]
    payload = __import__("json").loads(payload_line)
    assert payload["type"] == "dataframe"
    assert payload["payload"]["name"] == EQUITY_CURVE_NAME


def test_show_plot_renders_single_spec_when_config_is_none():
    spec = build_plot_spec(
        pd.DataFrame({"index": [0, 1], "Close": [1.0, 2.0]}),
        name="price",
        x="index",
    )
    with patch("algo_trading_engine.plotting._matplotlib_backend.render_lines_figure") as mock_render:
        show_plot(spec, config=None)
        mock_render.assert_called_once()


def test_show_plot_opens_one_figure_per_spec_when_config_is_none():
    specs = [
        build_plot_spec(
            pd.DataFrame({"index": [0, 1], "Close": [1.0, 2.0]}),
            name="price",
            x="index",
        ),
        build_plot_spec(
            pd.DataFrame({"index": [0, 1], "Close": [2.0, 3.0]}),
            name="other",
            x="index",
        ),
    ]
    with (
        patch("algo_trading_engine.plotting._matplotlib_backend.render_lines_figure") as mock_render,
        patch("algo_trading_engine.plotting._matplotlib_backend.show_open_figures") as mock_show,
    ):
        show_plot(specs, config=None)
        assert mock_render.call_count == 2
        assert all(call.kwargs["close"] is False for call in mock_render.call_args_list)
        mock_show.assert_called_once()


def test_show_plot_skips_when_disabled():
    spec = build_plot_spec(
        pd.DataFrame({"index": [0, 1], "Close": [1.0, 2.0]}),
        name="price",
        x="index",
    )
    with patch("algo_trading_engine.plotting._matplotlib_backend.render_lines_figure") as mock_render:
        show_plot(spec, config=PlotConfig(enabled=False))
        mock_render.assert_not_called()


def test_show_plot_renders_when_enabled():
    spec = build_plot_spec(
        pd.DataFrame({"index": [0, 1], "Close": [1.0, 2.0]}),
        name="price",
        x="index",
    )
    with patch("algo_trading_engine.plotting._matplotlib_backend.render_lines_figure") as mock_render:
        show_plot(spec, config=PlotConfig(enabled=True))
        mock_render.assert_called_once()


def test_show_plot_heatmap_when_enabled():
    spec = HeatmapSpec(
        matrix=np.array([[1, 0], [0, 1]]),
        row_labels=("a", "b"),
        col_labels=("a", "b"),
        name="heatmap",
    )
    with patch("algo_trading_engine.plotting._matplotlib_backend.render_heatmap_figure") as mock_render:
        show_plot(spec, config=PlotConfig(enabled=True))
        mock_render.assert_called_once()


def test_show_plot_import_error_hint():
    spec = build_plot_spec(
        pd.DataFrame({"index": [0], "Close": [1.0]}),
        name="price",
        x="index",
    )

    def _raise_plot_install_error():
        raise ImportError("Plotting requires matplotlib. Install with: pip install algo-trading-engine[plot]")

    with patch(
        "algo_trading_engine.plotting._matplotlib_backend._import_pyplot",
        side_effect=_raise_plot_install_error,
    ):
        with pytest.raises(ImportError, match="algo-trading-engine\\[plot\\]"):
            show_plot(spec, config=PlotConfig(enabled=True))


@pytest.mark.parametrize("backend", ["agg"])
def test_backend_smoke_render_lines(tmp_path, backend):
    os.environ["MPLBACKEND"] = backend
    spec = build_plot_spec(
        pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2024-01-01", "2024-02-01"]),
                "equity": [100.0, 110.0],
            }
        ),
        name="smoke_lines",
    )
    output = tmp_path / "lines.png"
    show_plot(spec, config=PlotConfig(enabled=True), save_path=output)
    assert output.exists()


@pytest.mark.parametrize("backend", ["agg"])
def test_backend_smoke_render_grid(tmp_path, backend):
    os.environ["MPLBACKEND"] = backend
    specs = [
        build_plot_spec(
            pd.DataFrame({"epoch": [0, 1], "loss": [1.0, 0.5]}),
            name="loss",
            x="epoch",
            title="Loss",
        ),
        build_plot_spec(
            pd.DataFrame({"epoch": [0, 1], "accuracy": [0.5, 0.8]}),
            name="accuracy",
            x="epoch",
            title="Accuracy",
        ),
    ]
    output = tmp_path / "grid.png"
    show_plot(specs, config=PlotConfig(enabled=True), save_path=output)
    assert (tmp_path / "grid_loss.png").exists()
    assert (tmp_path / "grid_accuracy.png").exists()


@pytest.mark.parametrize("backend", ["agg"])
def test_backend_smoke_render_heatmap(tmp_path, backend):
    os.environ["MPLBACKEND"] = backend
    spec = HeatmapSpec(
        matrix=np.array([[1, 0], [0, 2]]),
        row_labels=("t0", "t1"),
        col_labels=("p0", "p1"),
        name="smoke_heatmap",
    )
    output = tmp_path / "heatmap.png"
    show_plot(spec, config=PlotConfig(enabled=True), save_path=output)
    assert output.exists()
