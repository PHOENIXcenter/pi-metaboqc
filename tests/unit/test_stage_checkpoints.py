"""Protect calculation reuse when export or a process is interrupted."""

from types import SimpleNamespace

import pandas as pd
import pytest

from pimqc import MetaboDataset
from pimqc.processing.audit import DatasetAuditPayload
from pimqc.processing.stage import StageResult, StageRunner
from pimqc.runtime.checkpoints import pipeline_checkpoints


class RecordingRunner(StageRunner):
    """Track execution counts and simulate an interrupted rendering pass."""

    calls = 0
    fail_render = False

    def compute(self):
        """Count calculations and mark the processor state for reuse checks."""
        type(self).calls += 1
        self.processor.config["computed"] = True
        return StageResult(
            self.processor.dataset, DatasetAuditPayload({"ok": True})
        )

    def export(self, result):
        """Write a matrix whose contents can be checked after recovery."""
        (self.output_dir / "matrix.csv").write_text(
            result.data.intensity.to_csv()
        )

    def render(self, result):
        """Simulate an interruption after the computation has completed."""
        if self.fail_render:
            raise RuntimeError("render interrupted")


def make_runner(tmp_path, *, value=2.0, parameter=1):
    """Create a stage runner with independently adjustable data and settings."""
    data = MetaboDataset.from_tables(
        pd.DataFrame([[value]], index=["F"], columns=["s"]),
        pd.DataFrame(
            {
                "Batch": ["B"],
                "Sample Type": ["Sample"],
                "Bio Group": ["A"],
                "Inject Order": [1],
            },
            index=["s"],
        ),
    )
    return RecordingRunner(
        SimpleNamespace(
            dataset=data, config={"parameter": parameter}, stats={}
        ),
        tmp_path / "output" / "stage",
    )


def test_render_failure_reuses_calculation_and_republishes(tmp_path):
    """Reuse cached computation and restore damaged or missing exports."""
    RecordingRunner.calls = 0
    runner = make_runner(tmp_path)
    runner.fail_render = True
    with pipeline_checkpoints(tmp_path / "cache", tmp_path / "output"):
        with pytest.raises(RuntimeError, match="interrupted"):
            runner.run()
        restarted = make_runner(tmp_path)
        restarted.run()
        assert restarted.processor.config["computed"]
        assert RecordingRunner.calls == 1
        (restarted.output_dir / "matrix.csv").write_text("damaged")
        make_runner(tmp_path).run()
        assert RecordingRunner.calls == 1
        assert (
            "damaged" not in (restarted.output_dir / "matrix.csv").read_text()
        )
        make_runner(tmp_path, value=3.0).run()
        make_runner(tmp_path, value=3.0, parameter=2).run()
        assert RecordingRunner.calls == 3
    with pipeline_checkpoints(
        tmp_path / "cache", tmp_path / "output", resume=False
    ):
        make_runner(tmp_path, value=3.0, parameter=2).run()
        assert RecordingRunner.calls == 4


def test_presentation_change_republishes_without_refitting(
    tmp_path, monkeypatch
):
    """Refresh presentation artifacts without recomputing the fitted model."""
    from pimqc.runtime import checkpoints

    RecordingRunner.calls = 0
    generation = {"value": 1}
    monkeypatch.setattr(
        checkpoints,
        "stage_source_identity",
        lambda section, presentation=False: {
            "calculation.py": "stable",
            **(
                {"plotting/view.py": str(generation["value"])}
                if presentation
                else {}
            ),
        },
    )
    with pipeline_checkpoints(tmp_path / "cache", tmp_path / "output"):
        make_runner(tmp_path).run()
        generation["value"] = 2
        changed = make_runner(tmp_path)
        changed.fail_render = True
        with pytest.raises(RuntimeError, match="interrupted"):
            changed.run()
        make_runner(tmp_path).run()
    assert RecordingRunner.calls == 1


def test_source_identity_covers_all_numerical_stages_and_scopes_stage_reuse():
    """Invalidate the full pipeline for algorithm changes in every stage."""
    from pimqc.runtime.checkpoints import stage_source_identity

    complete = stage_source_identity(None)
    correction = stage_source_identity("SignalCorrector")
    numerical_files = {
        "processing/correction/analysis.py",
        "processing/imputation/analysis.py",
        "processing/normalization/analysis.py",
        "processing/filtering/analysis.py",
    }
    assert numerical_files <= complete.keys()
    assert "processing/correction/analysis.py" in correction
    assert (
        not (numerical_files - {"processing/correction/analysis.py"})
        & correction.keys()
    )
    assert all(
        key.split("/")[0] not in {"plotting", "reporting", "templates"}
        for key in complete
    )
    presentation = stage_source_identity(None, presentation=True)
    assert "templates/report_brief.md.j2" in presentation
    assert complete.items() <= presentation.items()
