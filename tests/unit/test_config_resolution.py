"""Tests for consistent stage configuration precedence and validation."""

import pytest

from pimqc.config import resolve_stage_config, validate_pipeline_params
from pimqc.processing.correction import SignalCorrector
from pimqc.processing.filtering import SampleMissingValueFilter
from pimqc.processing.imputation import MissingValueImputer
from pimqc.processing.normalization import DataNormalizer
from tests.datasets import regression_dataset


def test_resolve_stage_config_applies_documented_precedence() -> None:
    """Apply explicit values over TOML values and defaults."""
    resolved = resolve_stage_config(
        pipeline_params={"Stage": {"shared": "toml", "from_toml": 2}},
        section_name="Stage",
        defaults={"shared": "default", "from_default": 1},
        explicit_overrides={"shared": "explicit", "ignored": None},
    )

    assert resolved == {
        "shared": "explicit",
        "from_default": 1,
        "from_toml": 2,
    }


@pytest.mark.parametrize(
    "parameters",
    [
        {"ObsoleteFilter": {"mv_qc_tol": 0.1}},
        {"FeatureFilter": {"mv_qc_tol": 0.1, "misspelled": 0.2}},
    ],
)
def test_pipeline_validation_rejects_legacy_sections_and_unknown_fields(
    parameters: dict[str, object],
) -> None:
    """Never silently replace invalid configuration with stage defaults."""
    with pytest.raises(ValueError, match="Invalid pipeline configuration"):
        validate_pipeline_params(parameters)


def test_direct_stage_resolution_rejects_unknown_pipeline_section() -> None:
    """Reject unknown sections when a processor bypasses file loading."""
    with pytest.raises(ValueError, match="Invalid pipeline configuration"):
        resolve_stage_config(
            {"ObsoleteFilter": {}},
            "FeatureFilter",
            {"mv_global_tol": 0.7},
        )


def test_dataset_configuration_can_disable_biological_groups() -> None:
    """Allow an explicit null group column for the documented fallback path."""
    resolved = validate_pipeline_params({"Dataset": {"bio_group": None}})

    assert resolved["Dataset"]["bio_group"] is None


def test_correction_auto_methods_are_ordered_and_can_be_selected() -> None:
    """Accept an explicit ordered AUTO pool and retain configured order."""
    resolved = validate_pipeline_params(
        {
            "SignalCorrector": {
                "base_est": "Auto",
                "auto_methods": [
                    "QC-SVR",
                    "SERRF",
                    "MetaNorm-tGAM",
                    "MetaNorm-rGAM",
                    "TIGER",
                    "Cubic spline correction",
                ],
            }
        }
    )

    assert resolved["SignalCorrector"]["auto_methods"] == [
        "QC-SVR",
        "SERRF",
        "MetaNorm-tGAM",
        "MetaNorm-rGAM",
        "TIGER",
        "Cubic spline correction",
    ]


@pytest.mark.parametrize(
    "methods",
    [
        [],
        ["QC-SVR", "QC-SVR"],
        ["notame-spline", "Cubic spline correction"],
        ["Unknown correction method"],
    ],
)
def test_correction_auto_methods_reject_invalid_pools(methods) -> None:
    """Reject empty, duplicate, and unsupported AUTO candidate lists."""
    with pytest.raises(ValueError, match="Invalid pipeline configuration"):
        validate_pipeline_params({"SignalCorrector": {"auto_methods": methods}})


def test_imputation_auto_pool_is_configured_in_toml(tmp_path):
    """Read the imputation candidate list from the supplied TOML
    configuration.
    """
    from importlib.resources import files

    from pimqc.io import load_pipeline_config

    demo = files("pimqc") / "resources" / "demo" / "pipeline_parameters.toml"
    assert load_pipeline_config(demo)["MissingValueImputer"][
        "auto_methods"
    ] == [
        "KNN",
        "Median",
        "LLS",
        "BPCA",
        "MinProb",
        "QRILC",
    ]
    config = tmp_path / "base.toml"
    config.write_text(
        '[MissingValueImputer]\nauto_methods = ["QRILC", "RF"]\n',
        encoding="utf-8",
    )
    assert load_pipeline_config(config)["MissingValueImputer"][
        "auto_methods"
    ] == ["QRILC", "RF"]


def test_constructor_and_runtime_validate_the_same_threshold(tmp_path):
    """Invalid runtime overrides fail before making artifact directories."""
    data = regression_dataset()
    with pytest.raises(ValueError):
        SampleMissingValueFilter(data, sample_mv_tol=-1)
    target = tmp_path / "invalid"
    with pytest.raises(ValueError):
        SampleMissingValueFilter(data).run_filter_samples_by_missingness(
            target, sample_mv_tol=-1
        )
    assert not target.exists()
    with pytest.raises(ValueError):
        DataNormalizer(data, n_jobs=0)
    with pytest.raises(ValueError):
        SignalCorrector(data, svr_gamma=-1)


def test_file_and_direct_auto_choices_have_identical_semantics():
    """AUTO casing must be accepted consistently in files and constructors."""
    from pimqc.config import validate_pipeline_params

    params = validate_pipeline_params(
        {
            "DataNormalizer": {"norm_method": "AUTO"},
            "MissingValueImputer": {"mar_method": "AUTO"},
        }
    )
    data = regression_dataset()
    assert (
        DataNormalizer(data, pipeline_params=params).config["norm_method"]
        == DataNormalizer(data, norm_method="AUTO").config["norm_method"]
    )
    assert (
        MissingValueImputer(data, pipeline_params=params).config["mar_method"]
        == MissingValueImputer(data, mar_method="AUTO").config["mar_method"]
    )
