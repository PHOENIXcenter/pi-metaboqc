"""Tests for user-facing filesystem and configuration utility output."""

from pathlib import Path

import pytest

from pimqc.io import dir_tree, load_pipeline_config, pipeline_config_paths


def test_dir_tree_uses_standard_tree_symbols(tmp_path: Path) -> None:
    """Render standard Unicode branches for nested directory entries."""
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "result.txt").write_text("ok", encoding="utf-8")
    (tmp_path / "root.txt").write_text("ok", encoding="utf-8")

    tree = dir_tree(tmp_path)

    assert "├── nested" in tree
    assert "└── root.txt" in tree
    assert "│   └── result.txt" in tree


def test_unsupported_configuration_error_lists_supported_formats(
    tmp_path: Path,
) -> None:
    """Describe JSON and TOML as the only supported configuration formats."""
    config_path = tmp_path / "pipeline_parameters.yaml"
    config_path.write_text("key: value\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Use JSON or TOML"):
        load_pipeline_config(str(config_path))


def test_named_companion_and_basic_only(tmp_path, monkeypatch):
    """Resolve relative to the primary file and select which inputs to use."""
    primary = tmp_path / "pipeline.toml"
    extra = tmp_path / "methods.toml"
    primary.write_text(
        'advanced_config = "methods.toml"\n[SignalCorrector]\ncv_folds = 5\n',
        encoding="utf-8",
    )
    extra.write_text("[SignalCorrector]\nrf_n_tree = 73\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path.parent)
    assert pipeline_config_paths(primary) == (primary, extra)
    assert pipeline_config_paths(primary, advanced_config="auto") == (
        primary,
        extra,
    )
    paired = load_pipeline_config(primary)["SignalCorrector"]
    assert paired["rf_n_tree"] == 73 and paired["cv_folds"] == 5
    extra.unlink()
    assert pipeline_config_paths(primary, use_advanced=False) == (primary,)
    basic = load_pipeline_config(primary, use_advanced=False)["SignalCorrector"]
    assert basic["rf_n_tree"] != 73 and basic["cv_folds"] == 5
    assert pipeline_config_paths(primary, advanced_config=None) == (primary,)
    assert (
        load_pipeline_config(primary, advanced_config=None)["SignalCorrector"]
        == basic
    )
    with pytest.raises(FileNotFoundError, match="methods.toml"):
        load_pipeline_config(primary)


@pytest.mark.parametrize(
    "absolute", [False, True], ids=["relative", "absolute"]
)
def test_explicit_companion_replaces_declared_file(
    tmp_path, monkeypatch, absolute
):
    """Prefer an explicit advanced TOML path over the declared companion."""
    primary = tmp_path / "pipeline.toml"
    companion = tmp_path / "methods" / "custom.toml"
    companion.parent.mkdir()
    primary.write_text(
        'advanced_config = "missing.toml"\n[SignalCorrector]\ncv_folds = 5\n',
        encoding="utf-8",
    )
    companion.write_text(
        "[SignalCorrector]\nrf_n_tree = 83\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path.parent)
    selected = companion if absolute else "methods/custom.toml"

    settings = load_pipeline_config(primary, advanced_config=selected)[
        "SignalCorrector"
    ]
    assert settings["rf_n_tree"] == 83
    assert settings["cv_folds"] == 5
    assert pipeline_config_paths(primary, advanced_config=selected) == (
        primary,
        companion,
    )


def test_explicit_companion_conflicts_with_disabled_advanced_settings(tmp_path):
    """Reject a companion path when advanced configuration is disabled."""
    primary = tmp_path / "pipeline.toml"
    primary.write_text("", encoding="utf-8")
    for loader in (load_pipeline_config, pipeline_config_paths):
        with pytest.raises(ValueError, match="use_advanced"):
            loader(primary, use_advanced=False, advanced_config="custom.toml")


def test_json_remains_a_single_file_configuration(tmp_path):
    """Load JSON as a single configuration file."""
    primary = tmp_path / "pipeline.json"
    primary.write_text('{"SignalCorrector": {"cv_folds": 5}}', encoding="utf-8")
    assert pipeline_config_paths(primary) == (primary,)
    assert (
        load_pipeline_config(primary, advanced_config=None)["SignalCorrector"][
            "cv_folds"
        ]
        == 5
    )
    with pytest.raises(ValueError, match="TOML"):
        load_pipeline_config(primary, advanced_config="custom.toml")


@pytest.mark.parametrize(
    ("basic", "advanced", "reason"),
    [
        (
            "[SignalCorrector]\ncv_folds = 3",
            "[SignalCorrector]\ncv_folds = 4",
            "SignalCorrector.cv_folds",
        ),
        (
            '[MissingValueImputer]\nmar_method = "Auto"',
            '[MissingValueImputer]\nr_route_method = "Auto"',
            "MissingValueImputer.mar_method",
        ),
        (
            "",
            'advanced_config = "third.toml"',
            "cannot declare advanced_config",
        ),
    ],
)
def test_invalid_configuration_pair(tmp_path, basic, advanced, reason):
    """Report invalid combinations of basic and advanced TOML settings."""
    primary = tmp_path / "pipeline.toml"
    primary.write_text(
        'advanced_config = "extra.toml"\n' + basic, encoding="utf-8"
    )
    (tmp_path / "extra.toml").write_text(advanced, encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        load_pipeline_config(primary)


def test_standalone_and_self_referencing_toml(tmp_path):
    """Ignore undeclared companions and reject circular TOML references."""
    primary = tmp_path / "pipeline.toml"
    (tmp_path / "pipeline_parameters.advanced.toml").write_text(
        "[SignalCorrector]\nrf_n_tree = 73\n", encoding="utf-8"
    )
    primary.write_text("[SignalCorrector]\ncv_folds = 5\n", encoding="utf-8")
    assert pipeline_config_paths(primary) == (primary,)
    assert load_pipeline_config(primary)["SignalCorrector"]["rf_n_tree"] != 73
    primary.write_text('advanced_config = "pipeline.toml"', encoding="utf-8")
    with pytest.raises(ValueError, match="separate TOML file"):
        load_pipeline_config(primary)


@pytest.mark.parametrize(
    "suffix,content",
    [
        (".toml", '[SignalCorrector]\nbase_est="Auto"\nrlsc_robust=true'),
        (
            ".json",
            '{"SignalCorrector":{"base_est":"Auto","rlsc_robust":false}}',
        ),
    ],
)
def test_removed_robust_switch_requires_user_choice(tmp_path, suffix, content):
    """Explain how to migrate a legacy file without silently changing fits."""
    path = tmp_path / ("study" + suffix)
    path.write_text(content, encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"rlsc_robust.*Auto.*QC-RLSC.*MetaNorm"
    ):
        load_pipeline_config(path)
