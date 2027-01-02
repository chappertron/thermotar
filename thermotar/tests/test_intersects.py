"""Tests for InterfaceFinder plotting functionality."""

import inspect

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from thermotar.intersects import InterfaceFinder


def _make_finder() -> InterfaceFinder:
    """Create a simple two-phase InterfaceFinder fixture for testing."""
    x = np.linspace(0.0, 20.0, 40)
    df_a = pd.DataFrame(
        {
            "x": x,
            "density_number": 1.0 / (1.0 + np.exp(x - 10.0)),
            "temp": 300.0 + 0.5 * x,
        }
    )
    df_b = pd.DataFrame(
        {
            "x": x,
            "density_number": 1.0 / (1.0 + np.exp(-(x - 10.0))),
            "temp": 310.0 + 0.2 * x,
        }
    )
    return InterfaceFinder([df_a, df_b], x_coord="x", y_coord="density_number")


def test_make_plots_extrap_options_default_is_none():
    """Verify extrap_options defaults to None instead of a mutable dict."""
    sig = inspect.signature(InterfaceFinder.make_plots)
    assert sig.parameters["extrap_options"].default is None


def test_make_plots_single_property_list():
    """Allow make_plots to plot a single property passed as a one-item list."""
    finder = _make_finder()
    try:
        finder.make_plots(["temp"], show_extrap=True, show_original=True)
        fig = plt.gcf()
        assert len(fig.axes) == 1
        assert fig.axes[0].get_ylabel() == "temp"
    finally:
        plt.close("all")


def test_make_plots_single_property_string():
    """Allow make_plots to plot a single property passed as a string."""
    finder = _make_finder()
    try:
        finder.make_plots("density_number")
        fig = plt.gcf()
        assert len(fig.axes) == 1
        assert fig.axes[0].get_ylabel() == "density_number"
    finally:
        plt.close("all")


def test_make_plots_multiple_properties():
    """Plot multiple properties onto separate subplots."""
    finder = _make_finder()
    try:
        finder.make_plots(["density_number", "temp"], show_extrap=True)
        fig = plt.gcf()
        assert len(fig.axes) == 2
        assert [ax.get_ylabel() for ax in fig.axes] == ["density_number", "temp"]
    finally:
        plt.close("all")


def test_make_plots_empty_y_props_raises():
    """Raise ValueError when no properties are given to plot."""
    finder = _make_finder()
    with pytest.raises(ValueError, match="at least one property"):
        finder.make_plots([])


def test_make_plots_custom_extrap_options_without_fit_range():
    """Handle custom extrap_options dict omitting fit_range."""
    finder = _make_finder()
    try:
        finder.make_plots(["temp"], show_extrap=True, extrap_options={"n": 1})
        fig = plt.gcf()
        assert len(fig.axes) == 1
    finally:
        plt.close("all")


def test_make_plots_with_supplied_axes():
    """Plot onto caller-supplied Axes and validate axes count."""
    finder = _make_finder()
    try:
        fig_single, ax_single = plt.subplots(1)
        finder.make_plots(["temp"], axs=ax_single)
        assert ax_single.get_ylabel() == "temp"

        fig_multi, axs_multi = plt.subplots(2)
        finder.make_plots(["density_number", "temp"], axs=axs_multi)
        assert [ax.get_ylabel() for ax in axs_multi] == ["density_number", "temp"]

        with pytest.raises(ValueError, match="Expected 2 axes"):
            finder.make_plots(["density_number", "temp"], axs=ax_single)
    finally:
        plt.close("all")
