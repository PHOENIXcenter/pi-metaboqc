"""Contracts for pipeline-level option resolution before processing."""

import copy
import importlib
from unittest.mock import Mock

import pandas as pd
import pytest


@pytest.mark.parametrize(
    "configured, override, expected",
    [
        (False, None, False),
        (True, None, True),
        (False, True, True),
        (True, False, False),
    ],
)
def test_pipeline_weight_sensitivity_override_preserves_configuration(
    monkeypatch, configured, override, expected
):
    """Exercise the real configuration boundary without fitting any stage."""
    module = importlib.import_module("pimqc.pipeline")
    params = {
        "WeightSensitivity": {
            "enabled": configured,
            "step": 0.02,
            "stages": ["normalization"],
        },
        "SignalCorrector": {"base_est": "QC-SVR"},
    }
    original = copy.deepcopy(params)
    captured = {}

    class ReachedBuilder(Exception):
        pass

    def capture_builder(**kwargs):
        captured.update(kwargs)
        raise ReachedBuilder

    monkeypatch.setattr(module, "MetaboDatasetBuilder", capture_builder)
    with pytest.raises(ReachedBuilder):
        module.run_pipeline(
            pd.DataFrame(),
            pd.DataFrame(),
            params,
            weight_sensitivity=override,
        )
    resolved = captured["pipeline_params"]
    assert resolved["WeightSensitivity"] == {
        "enabled": expected,
        "step": 0.02,
        "stages": ["normalization"],
    }
    assert resolved["SignalCorrector"]["base_est"] == "QC-SVR"
    assert params == original


@pytest.mark.parametrize("invalid", ["true", 0, 1, {}, []])
def test_pipeline_weight_sensitivity_rejects_non_boolean_override(
    monkeypatch, invalid
):
    """Reject a nonboolean override before dispatching sensitivity analysis."""
    module = importlib.import_module("pimqc.pipeline")
    builder = Mock()
    monkeypatch.setattr(module, "MetaboDatasetBuilder", builder)
    with pytest.raises((TypeError, ValueError), match="weight_sensitivity"):
        module.run_pipeline(
            pd.DataFrame(),
            pd.DataFrame(),
            {},
            weight_sensitivity=invalid,
        )
    builder.assert_not_called()
