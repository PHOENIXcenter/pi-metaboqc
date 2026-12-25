"""Exercise data-driven three-QC AUTO and fixed-method configuration."""

import numpy as np
import pytest

from pimqc.config import validate_pipeline_params
from pimqc.io import load_pipeline_config
from pimqc.processing.correction import SignalCorrector
from tests.correction_fixtures import mixed_qc_dataset as _mixed_qc_dataset
from tests.datasets import correction_dataset as _supported_dataset


def test_fixed_fits_resolve_unspecified_options_to_reference_defaults():
    """Resolve omitted fit options at execution using the fixed method
    defaults.
    """
    config = validate_pipeline_params({})["SignalCorrector"]
    assert all(
        config[key] is None
        for key in ("svr_min_qc", "rfsc_min_qc", "serrf_min_qc")
    )
    fixed = SignalCorrector(
        _mixed_qc_dataset(), base_est="QC-SVR", n_jobs=1
    ).fit_full()
    defaults = fixed.audit["effective_config"]
    assert [
        defaults[key] for key in ("svr_min_qc", "rfsc_min_qc", "serrf_min_qc")
    ] == [4, 4, 4]
    assert (
        defaults["serrf_min_samples_split"] == 5
        and defaults["rf_min_samples_split"] == 6
    )
    for options in [
        {"svr_min_qc": 2},
        {"svr_min_qc": True},
        {"rfsc_min_qc": 3, "base_est": "QC-RFSC"},
        {"serrf_min_qc": 3, "base_est": "SERRF"},
    ]:
        with pytest.raises(ValueError):
            validate_pipeline_params({"SignalCorrector": options})


def test_file_defaults_allow_sparse_fits_and_respect_explicit_limits(
    tmp_path,
):
    """Apply file defaults while respecting explicit support limits."""
    path = tmp_path / "pipeline.toml"
    path.write_text(
        "[SignalCorrector]\nn_jobs = 1\nrf_n_tree = 12\nserrf_n_tree = 12\n",
        encoding="utf-8",
    )
    config = validate_pipeline_params(load_pipeline_config(path))
    engine = SignalCorrector(_mixed_qc_dataset(), pipeline_params=config)
    with pytest.warns(UserWarning, match="QC-RLSC requires at least 4"):
        selection = engine.run_signal_correction().audit.metrics["selection"]
    assert selection["selection_mode"] == "full_fallback"
    assert selection["qc_counts_by_batch"] == [6, 3]
    assert selection["effective_qc_fit_options"] == {
        "min_qc_for_correction": 3,
        "svr_min_qc": 3,
        "rfsc_min_qc": 3,
        "serrf_min_qc": 3,
        "rf_min_samples_split": 2,
        "serrf_min_samples_split": 2,
    }
    assert {r["method"] for r in selection["skipped_candidates"]} == {
        "QC-RLSC",
        "QC-RSC",
        "MetaNorm-rLOESS",
        "MetaNorm-tGAM",
        "MetaNorm-rGAM",
    }
    assert set(selection["candidate_implementations"]) == {
        "SERRF",
        "RUV-III",
        "QC-SVR",
        "QC-RFSC",
        "WaveICA 2.0",
        "TIGER",
        "Cubic spline correction",
    }
    tiger = next(
        row
        for row in selection["candidate_results"]
        if row["method"] == "TIGER"
    )
    assert tiger["status"] == "ok" and np.isfinite(tiger["auto_score"])

    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            'auto_methods = ["QC-SVR", "QC-RFSC", '
            '"SERRF"]\nrf_min_samples_split = 6\nserrf_min_qc = 4\n'
        )
    constrained = SignalCorrector(
        _mixed_qc_dataset(), pipeline_params=load_pipeline_config(path)
    )
    with pytest.warns(UserWarning, match="QC-RFSC requires at least 4"):
        selection = constrained.run_signal_correction().audit.metrics[
            "selection"
        ]
    assert set(selection["candidate_implementations"]) == {"QC-SVR"}
    with pytest.warns(UserWarning, match="QC-SVR requires at least 4"):
        with pytest.raises(ValueError, match="No correction AUTO candidates"):
            constrained.run_signal_correction(min_qc_for_correction=4)


def test_python_auto_sparse_candidate_opt_in_on_mixed_batches():
    """Evaluate the native sparse candidate pool across mixed-support
    batches.
    """
    engine = SignalCorrector(
        _mixed_qc_dataset(),
        auto_methods=["QC-SVR", "QC-RFSC", "SERRF", "QC-RLSC"],
        min_qc_for_correction=3,
        rf_n_tree=20,
        serrf_n_tree=20,
        n_jobs=1,
    )
    with pytest.warns(UserWarning, match="QC-RLSC requires at least 4"):
        result = engine.run_signal_correction(
            svr_min_qc=3,
            rfsc_min_qc=3,
            rf_min_samples_split=2,
            serrf_min_qc=3,
            serrf_min_samples_split=2,
        )
    evaluation = result.audit.metrics["selection"]
    assert evaluation["qc_counts_by_batch"] == [6, 3]
    assert evaluation["selection_mode"] == "full_fallback"
    assert [row["method"] for row in evaluation["skipped_candidates"]] == [
        "QC-RLSC"
    ]
    assert not evaluation["failed_candidates"]
    assert {row["method"] for row in evaluation["candidate_results"]} == {
        "QC-SVR",
        "QC-RFSC",
        "SERRF",
    }


@pytest.mark.parametrize(
    ("method", "options"),
    [
        ("QC-SVR", {"svr_min_qc": 3}),
        ("QC-RFSC", {"rfsc_min_qc": 3, "rf_min_samples_split": 2}),
        ("SERRF", {"serrf_min_qc": 3, "serrf_min_samples_split": 2}),
    ],
)
def test_sparse_direct_full_fit_preserves_unsupported_features(method, options):
    """Keep unsupported features unchanged in a sparse Full fit."""
    engine = SignalCorrector(
        _mixed_qc_dataset(),
        base_est=method,
        min_qc_for_correction=3,
        rf_n_tree=20,
        serrf_n_tree=20,
        n_jobs=1,
        **options,
    )
    full = engine.fit_full().frame
    sparse = full.columns.get_level_values("Batch") == "B1"
    np.testing.assert_equal(
        full.loc["F0", sparse].to_numpy(),
        engine.frame.loc["F0", sparse].to_numpy(),
    )
    assert not np.allclose(
        full.loc["F1", sparse], engine.frame.loc["F1", sparse]
    )


def test_well_supported_auto_uses_reference_defaults():
    """Apply standard AUTO limits when a batch has sufficient QC support."""
    engine = SignalCorrector(_supported_dataset(6), implementation="python")
    assert engine.support_policy.min_qc_for_correction == 4
    assert engine._qc_fit_options["svr_min_qc"] == 4
    assert engine._qc_fit_options["rf_min_samples_split"] == 6
    assert engine._qc_fit_options["serrf_min_samples_split"] == 5
