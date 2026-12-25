"""Regression tests for side-effect-free package runtime behavior."""

import subprocess
import sys

import matplotlib as mpl
import matplotlib.axes
import numpy as np

from pimqc.constants import DEFAULT_RANDOM_SEED
from pimqc.plotting.payloads import AssessmentPlotPayload, snapshot_dataset
from tests.runtime_fixtures import _minimal_dataset


def test_dataset_construction_does_not_reset_numpy_global_rng() -> None:
    """Constructing the domain model must not alter application RNG state."""
    np.random.seed(DEFAULT_RANDOM_SEED)
    expected_first = np.random.random()
    expected_second = np.random.random()

    np.random.seed(DEFAULT_RANDOM_SEED)
    assert np.random.random() == expected_first
    _minimal_dataset()
    assert np.random.random() == expected_second


def test_visualizer_construction_does_not_patch_matplotlib_globals() -> None:
    """Visualizers must leave Axes construction and rcParams untouched."""
    from pimqc.plotting.assessment import AssessmentPlotter

    original_axes_init = matplotlib.axes.Axes.__init__
    original_font_type = mpl.rcParams["pdf.fonttype"]
    dataset = _minimal_dataset()
    AssessmentPlotter(
        AssessmentPlotPayload(
            data=snapshot_dataset(dataset),
            is_multi_batch=False,
        )
    )

    assert matplotlib.axes.Axes.__init__ is original_axes_init
    assert mpl.rcParams["pdf.fonttype"] == original_font_type


def test_import_does_not_replace_subprocess_popen() -> None:
    """The public package must not monkey-patch the host subprocess module."""
    import pimqc

    assert pimqc is not None
    assert subprocess.Popen.__module__ == "subprocess"


def test_import_does_not_load_optional_r_bridge() -> None:
    """Keep R and rpy2 outside the normal Python package import path."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import pimqc; print('rpy2' in sys.modules)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == "False"
