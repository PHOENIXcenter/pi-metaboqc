"""RF adapter validation and failure identity without starting embedded R."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pimqc.processing import r_backend
from tests.imputation_fixtures import rf_imputation_dataset as _dataset


def _frame():
    return pd.DataFrame([[1.0, np.nan, 3.0], [2.0, 4.0, 6.0]])


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "randomForest"},
        {"n_estimators": 1.5},
        {"n_estimators": True},
        {"max_iter": 0},
        {"n_jobs": 0},
        {"n_jobs": 1.5},
        {"n_jobs": True},
    ],
)
def test_rf_rejects_unsupported_options_before_r(monkeypatch, options):
    """Validate RF options before initializing the R interpreter."""

    def forbidden(*args, **kwargs):
        raise AssertionError("R must not be loaded for invalid parameters")

    monkeypatch.setattr(r_backend, "_load_r", forbidden)
    with pytest.raises(ValueError):
        r_backend.run_r_method("RF", _frame(), **options)


def test_rf_requires_both_original_packages_without_fallback(monkeypatch):
    """Require both missForest and ranger for the R implementation."""
    requested = []

    def missing(requirements):
        requested.append(requirements)
        raise r_backend.RBackendUnavailable("ranger unavailable")

    monkeypatch.setattr(r_backend, "require_r_functions", missing)
    with pytest.raises(
        r_backend.RBackendUnavailable, match="ranger unavailable"
    ):
        r_backend.run_r_method("RF", _frame())
    assert requested == [{"missForest": ("missForest",), "ranger": ("ranger",)}]


def test_rf_rejects_legacy_package_without_ranger_selector(monkeypatch):
    """Reject versions of missForest that cannot select ranger."""
    monkeypatch.setattr(r_backend, "require_r_functions", lambda _: {})
    monkeypatch.setattr(
        r_backend,
        "_load_r",
        lambda: SimpleNamespace(
            r=lambda _: lambda: [False],
        ),
    )
    with pytest.raises(r_backend.RBackendUnavailable, match="not substituted"):
        r_backend.run_r_method("RF", _frame())


@pytest.mark.parametrize(
    "message, expected",
    [
        (
            "No observations available for training",
            r_backend.RImputationFitError,
        ),
        ("unused argument (bad_option)", r_backend.RBackendError),
    ],
)
def test_rf_only_classifies_known_data_failures(message, expected):
    """Distinguish known training failures from invalid R calls."""
    fields = {
        "warnings": [],
        "error": [message],
        "error_call": ["ranger::ranger"],
        "unavailable": [False],
    }
    with pytest.raises(expected) as error:
        r_backend._read_r_conditions(
            SimpleNamespace(rx2=fields.__getitem__),
            "RF",
            imputation_method="RF",
        )
    assert type(error.value) is expected


def test_rf_sparse_axes_and_no_fit_are_reported(monkeypatch):
    """Record sparse axes and report when no forest can be fitted."""
    environment = {
        "packages": {
            "missForest": {"version": "1.6.1", "path": "library/missForest"},
            "ranger": {"version": "0.18.0", "path": "library/ranger"},
        }
    }
    monkeypatch.setattr(r_backend, "require_r_functions", lambda _: environment)
    monkeypatch.setattr(
        r_backend,
        "_load_r",
        lambda: SimpleNamespace(
            r=lambda _: lambda: [True],
        ),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("An unsupported block cannot train a forest")

    monkeypatch.setattr(r_backend, "run_r_function", forbidden)
    frame = pd.DataFrame([[1.0, np.nan, 3.0], [np.nan, np.nan, np.nan]])
    result, provenance = r_backend.run_r_method("RF", frame)
    pd.testing.assert_frame_equal(result, frame)
    assert provenance["diagnostics"]["fit_executed"] is False
    assert provenance["diagnostics"]["predicted_cells"] == 0
    assert (
        provenance["diagnostics"]["stopping_reason"]
        == "insufficient_observable_axes"
    )
    assert provenance["additional_packages"]["ranger"]["version"] == "0.18.0"


def test_rf_runtime_override_selects_r_and_passes_parameters(monkeypatch):
    """Pass run-time RF overrides to the requested missForest adapter."""
    from pimqc import MissingValueImputer

    seen = []

    def r_method(method, frame, *, seed, **kwargs):
        seen.append((method, kwargs))
        result = frame.apply(lambda row: row.fillna(row.mean()), axis=1)
        return result, {
            "method": method,
            "implementation": "r",
            "package": "missForest",
            "backend": "ranger",
        }

    monkeypatch.setattr("pimqc.processing.r_backend.run_r_method", r_method)
    result = MissingValueImputer(
        _dataset(), r_route_method="RF"
    ).run_imputation(
        implementation="r",
        rf_n_estimators=7,
        rf_max_iter=3,
        rf_n_jobs=2,
    )
    assert seen and all(
        m == "RF" and opts["n_estimators"] == 7 and opts["max_iter"] == 3
        for m, opts in seen
    )
    assert all(opts["n_jobs"] == 2 for _, opts in seen)
    assert result.audit.metrics["selection"]["implementation"] == "r"
