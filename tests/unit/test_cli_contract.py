"""Exercise CLI exit codes and input handling with the current pipeline API."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pandas as pd
import pytest


@pytest.mark.parametrize(
    "flags, expected",
    [
        ([], (None, None)),
        (["--weight-sensitivity", "--no-mask-sensitivity"], (True, False)),
        (["--no-weight-sensitivity", "--mask-sensitivity"], (False, True)),
    ],
)
def test_cli_sensitivity_overrides_are_independent(
    monkeypatch, flags, expected
):
    """Allow independent command-line overrides for mask and weight
    sensitivity.
    """
    script = Path(__file__).parents[2] / "examples" / "run_pimqc.py"
    assert not script.with_name("run_pipeline.py").exists()
    monkeypatch.setattr(
        sys, "argv", [str(script), "--base-config", "study.toml", *flags]
    )
    args = runpy.run_path(str(script))["parse_arguments"]()
    assert (args.weight_sensitivity, args.mask_sensitivity) == expected


def test_cli_requires_explicit_base_config(monkeypatch, capsys):
    """Require the base configuration even when both input tables are
    supplied.
    """
    script = Path(__file__).parents[2] / "examples" / "run_pimqc.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script), "-m", "study_meta.csv", "-i", "study_intensity.csv"],
    )
    with pytest.raises(SystemExit) as raised:
        runpy.run_path(str(script))["parse_arguments"]()
    assert raised.value.code == 2
    assert "--base-config" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--base-config", "--config", "-c"])
def test_cli_accepts_base_config_aliases(monkeypatch, flag):
    """Map each supported base configuration flag to the same argument."""
    script = Path(__file__).parents[2] / "examples" / "run_pimqc.py"
    monkeypatch.setattr(sys, "argv", [str(script), flag, "study.toml"])
    assert (
        runpy.run_path(str(script))["parse_arguments"]().config == "study.toml"
    )


@pytest.mark.parametrize("report_generated, exit_code", [(True, 0), (False, 2)])
def test_cli_distinguishes_processing_from_report_success(
    tmp_path, monkeypatch, report_generated, exit_code
):
    """Distinguish report failure from successful scientific processing."""
    script = Path(__file__).parents[2] / "examples" / "run_pimqc.py"
    main = runpy.run_path(str(script))["main"]
    namespace = main.__globals__
    args = SimpleNamespace(
        quiet=True,
        basic_only=False,
        meta="meta.csv",
        intensity="intensity.csv",
        config="parameters.toml",
        outdir=str(tmp_path / "outputs"),
    )
    monkeypatch.setitem(namespace, "parse_arguments", lambda: args)
    monkeypatch.setattr(namespace["pimqc"], "init", lambda **kwargs: None)
    monkeypatch.setitem(namespace, "load_pipeline_config", lambda **kwargs: {})
    monkeypatch.setitem(
        namespace,
        "read_project_tables",
        lambda *args, **kwargs: (pd.DataFrame(), pd.DataFrame()),
    )
    result = SimpleNamespace(
        report_generated=report_generated,
        data=SimpleNamespace(intensity=pd.DataFrame([[1.0]])),
    )
    monkeypatch.setitem(namespace, "run_pipeline", lambda **kwargs: result)
    if exit_code:
        with pytest.raises(SystemExit) as raised:
            main()
        assert raised.value.code == exit_code
    else:
        main()
    assert not Path(args.outdir).exists()


def test_cli_invalid_input_does_not_create_output_directory(
    tmp_path, monkeypatch
):
    """Leave no empty workspace behind when configuration loading fails."""
    script = Path(__file__).parents[2] / "examples" / "run_pimqc.py"
    main = runpy.run_path(str(script))["main"]
    namespace = main.__globals__
    target = tmp_path / "outputs"
    args = SimpleNamespace(
        quiet=True,
        basic_only=False,
        meta="missing.csv",
        intensity="missing.csv",
        config="missing.toml",
        outdir=str(target),
    )
    monkeypatch.setitem(namespace, "parse_arguments", lambda: args)
    monkeypatch.setattr(namespace["pimqc"], "init", lambda **kwargs: None)

    def invalid(**kwargs):
        raise ValueError("Invalid input")

    monkeypatch.setitem(namespace, "load_pipeline_config", invalid)
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == 1
    assert not target.exists()


def test_cli_enables_only_configured_sensitivity_stages(tmp_path, monkeypatch):
    """Forward the enable flag while retaining the TOML stage list and grid
    step.
    """
    script = Path(__file__).parents[2] / "examples" / "run_pimqc.py"
    main = runpy.run_path(str(script))["main"]
    namespace = main.__globals__
    config = {
        "WeightSensitivity": {
            "enabled": False,
            "stages": ["correction"],
            "step": 0.02,
        }
    }
    args = SimpleNamespace(
        quiet=True,
        meta="meta.csv",
        intensity="int.csv",
        config="params.toml",
        outdir=str(tmp_path),
        basic_only=True,
        weight_sensitivity=True,
        mask_sensitivity=True,
    )
    monkeypatch.setitem(namespace, "parse_arguments", lambda: args)
    monkeypatch.setattr(namespace["pimqc"], "init", lambda **kwargs: None)

    def load(config_path, *, use_advanced):
        assert Path(config_path).name == "params.toml"
        assert use_advanced is False
        return config

    monkeypatch.setitem(namespace, "load_pipeline_config", load)
    monkeypatch.setitem(
        namespace,
        "read_project_tables",
        lambda *args, **kwargs: (pd.DataFrame(), pd.DataFrame()),
    )

    def run(**kwargs):
        assert kwargs["weight_sensitivity"] is True
        assert kwargs["mask_sensitivity"] is True
        assert kwargs["params"]["WeightSensitivity"] == {
            "enabled": False,
            "stages": ["correction"],
            "step": 0.02,
        }
        return SimpleNamespace(
            report_generated=True,
            data=SimpleNamespace(intensity=pd.DataFrame()),
        )

    monkeypatch.setitem(namespace, "run_pipeline", run)
    main()


def test_cli_preserves_injection_and_feature_identity(tmp_path, monkeypatch):
    """Read custom sample labels and IDs through the actual CLI loader."""
    config = tmp_path / "config.toml"
    config.write_text('[Dataset]\nsample_name = "Run"\n', encoding="utf-8")
    meta = tmp_path / "meta.csv"
    meta.write_text("Run\n1\n001\n", encoding="utf-8")
    table = tmp_path / "data.csv"
    table.write_text(",001,1\n001,1,2\n1,3,4\n", encoding="utf-8")
    script = Path(__file__).parents[2] / "examples" / "run_pimqc.py"
    main = runpy.run_path(str(script))["main"]
    monkeypatch.setattr(main.__globals__["pimqc"], "init", lambda **kw: None)

    def capture(meta_df, int_df, **kwargs):
        assert meta_df["Run"].tolist() == ["1", "001"]
        assert int_df.index.tolist() == ["001", "1"]
        assert int_df.columns.tolist() == ["001", "1"]
        return SimpleNamespace(
            report_generated=True, data=SimpleNamespace(intensity=int_df)
        )

    monkeypatch.setitem(main.__globals__, "run_pipeline", capture)
    main(
        ["-c", str(config), "-m", str(meta), "-i", str(table), "-q"],
        raise_errors=True,
    )
