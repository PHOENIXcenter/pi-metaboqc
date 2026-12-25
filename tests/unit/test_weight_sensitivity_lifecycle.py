"""Pipeline scheduling and independent reweighting of completed AUTO results."""

from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from pimqc.config import resolve_stage_config, validate_pipeline_params
from pimqc.pipeline import PipelineResult
from pimqc.processing.audit import DatasetAuditPayload
from pimqc.processing.stage import StageResult, StageRunner


@pytest.mark.parametrize(
    "section",
    [
        "SignalCorrector",
        "MissingValueImputer",
        "DataNormalizer",
    ],
)
def test_global_switch_reaches_each_scoring_stage(section):
    """Resolve the same sensitivity configuration for each scoring stage."""
    resolved = resolve_stage_config(
        {"WeightSensitivity": {"enabled": True, "step": 0.25}},
        section,
        {},
    )
    assert resolved["weight_sensitivity"] == {
        "enabled": True,
        "step": 0.25,
        "stages": ["correction", "imputation", "normalization"],
    }


@pytest.mark.parametrize(
    "setting",
    [
        {"step": 0},
        {"step": 0.03},
        {"step": 0.005},
        {"resolution": 20},
        {"stages": ["correction", "correction"]},
        {"stages": ["unknown"]},
        {"enabledd": True},
    ],
)
def test_sensitivity_config_rejects_invalid_settings(setting):
    """Reject unknown keys, invalid grid steps, and repeated or unrecognized
    stages.
    """
    with pytest.raises(ValueError, match="Invalid pipeline configuration"):
        validate_pipeline_params({"WeightSensitivity": setting})


class _Runner(StageRunner):
    def compute(self):
        """Record computation and return the fixture's minimal stage result."""
        self.processor.events.append("compute")
        return StageResult("matrix", DatasetAuditPayload())

    def export(self, result):
        """Record the export event for the stage lifecycle assertion."""
        self.processor.events.append("export")

    def render(self, result):
        """Record the rendering event for the stage lifecycle assertion."""
        self.processor.events.append("render")


@pytest.mark.parametrize("files", [False, True])
def test_stage_keeps_sensitivity_for_the_workflow_to_dispatch(
    monkeypatch, tmp_path, files
):
    """Retain the stage sensitivity result for workflow-level dispatch."""
    from pimqc.statistics import sensitivity_output

    hook = Mock()
    monkeypatch.setattr(
        sensitivity_output, "run_stage_weight_sensitivity", hook
    )
    processor = SimpleNamespace(
        config={
            "weight_sensitivity": {"enabled": True, "stages": ["imputation"]}
        },
        events=[],
    )
    destination = tmp_path / "stage" if files else None
    result = _Runner(processor, destination).run()
    assert processor.events == (
        ["compute", "export", "render"] if files else ["compute"]
    )
    hook.assert_not_called()
    assert result.weight_sensitivity is None
    if not files:
        assert not list(tmp_path.iterdir())


def test_pipeline_exposes_stage_payloads_without_duplicate_storage():
    """Expose the same stage sensitivity payload through the pipeline result."""
    payload = {"status": "completed", "stage": "correction"}
    correction = StageResult("matrix", DatasetAuditPayload(), payload)
    result = PipelineResult(
        stage_tables={},
        stage_results={"signal_correction": correction},
        assessments={},
        pipeline_metrics={},
        qa_metrics={},
        report_input=None,
    )
    assert result.weight_sensitivity == {"correction": payload}
    assert (
        result.weight_sensitivity["correction"] is correction.weight_sensitivity
    )


def test_optional_weight_sweep_reuses_scorecard_and_skips_deferred_stage(
    tmp_path,
):
    """Reuse the cached scorecard and omit deferred stages from the sweep."""
    from pimqc import run_weight_sensitivity
    from pimqc.statistics.sensitivity import build_scorecard

    candidates = pd.DataFrame(
        [
            {"method": "KNN", "reconstruction": 1.0, "distribution": 0.2},
            {"method": "Median", "reconstruction": 0.3, "distribution": 1.0},
        ]
    )
    card = build_scorecard(
        candidates,
        stage="imputation",
        profile="unit",
        weights={"reconstruction": 0.5, "distribution": 0.5},
    )
    result = StageResult(
        "matrix", DatasetAuditPayload({"selection": {"scorecard": card}})
    )
    stages = {"missing_value_imputation": result, "normalization": None}
    config = {
        "enabled": False,
        "stages": ["imputation", "normalization"],
        "step": 0.5,
    }
    first = run_weight_sensitivity(stages, config=config)
    assert set(first) == {"imputation"}
    assert first["imputation"]["analysis"]["baseline"]["winner"] == "Median"
    second = run_weight_sensitivity(stages, config=config, output_dir=tmp_path)
    assert (
        second["imputation"] is result.weight_sensitivity is first["imputation"]
    )
    assert (
        tmp_path
        / "05_Imputation"
        / "Weight_Sensitivity"
        / "Imputation_Weight_Sensitivity.json"
    ).is_file()
    assert (
        run_weight_sensitivity(stages, config=config, output_dir=tmp_path)[
            "imputation"
        ]
        is result.weight_sensitivity
    )
    finer = run_weight_sensitivity(stages, config={**config, "step": 0.25})
    assert (
        finer["imputation"]["analysis"]["point_count"]
        > first["imputation"]["analysis"]["point_count"]
    )
