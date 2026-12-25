"""Exercise fixed and AUTO cubic spline fits and held-out QC contracts."""

import numpy as np
import pandas as pd
import pytest

from pimqc.dataset.builder import MetaboDatasetBuilder
from pimqc.io import load_pipeline_config
from pimqc.processing.correction import CubicSplineCorrector, SignalCorrector
from pimqc.processing.correction.notame_spline import NotameSplineCorrector
from tests.correction_fixtures import mixed_qc_dataset as _mixed_qc_dataset
from tests.correction_fixtures import spline_input


def test_cubic_spline_preserves_blanks_missing_and_training_only_predictions():
    """Keep Blank values and missing cells while isolating held-out QCs."""
    frame, batch, qc, order, blank = spline_input()
    frame.loc["unsupported"] = frame.iloc[0]
    frame.loc["unsupported", qc] = np.nan
    folds = np.where(qc, np.cumsum(qc) % 3, -1)
    model = CubicSplineCorrector()
    name = "Cubic spline corrected"
    full, oof = model.fit_transform(
        frame, batch, qc, order, blank_mask=blank, fold_ids=folds
    )[name]
    np.testing.assert_array_equal(full.loc[:, blank], frame.loc[:, blank])
    np.testing.assert_array_equal(full.isna(), frame.isna())
    np.testing.assert_array_equal(
        full.loc["unsupported"], frame.loc["unsupported"]
    )
    assert not np.allclose(full.iloc[:2, -1], frame.iloc[:2, -1])

    changed = frame.copy()
    changed.loc[:, folds == 0] *= 8
    altered_model = CubicSplineCorrector()
    _, altered = altered_model.fit_transform(
        changed, batch, qc, order, blank_mask=blank, fold_ids=folds
    )[name]
    np.testing.assert_allclose(
        altered.loc[:, folds == 0], oof.loc[:, folds == 0] * 8
    )
    assert (
        altered_model.diagnostics["fits"]["fold_0"]
        == model.diagnostics["fits"]["fold_0"]
    )


def test_cubic_spline_stage_uses_original_global_order_and_validated_toml(
    tmp_path,
):
    """Use original injection coordinates and validated spline settings."""
    frame, batch, qc, order, blank = spline_input()
    meta = pd.DataFrame(
        {
            "Sample Name": frame.columns,
            "Batch": batch,
            "Sample Type": np.where(
                blank, "Blank", np.where(qc, "QC", "Sample")
            ),
            "Inject Order": order,
        }
    )
    path = tmp_path / "pipeline.toml"
    path.write_text(
        '[SignalCorrector]\nbase_est = "Cubic spline correction"\ncv_folds = '
        "3\n"
        "spline_spar_range = [0.55, 1.45]\n",
        encoding="utf-8",
    )
    data = MetaboDatasetBuilder(meta, frame).run_build().data
    processor = SignalCorrector(
        data, pipeline_params=load_pipeline_config(config_path=str(path))
    )
    result = processor.run_signal_correction(output_dir=tmp_path)
    assert (tmp_path / "Cubic spline correction.csv").is_file()
    assert (
        tmp_path / "Correction_Dashboard_Cubic_spline_correction.pdf"
    ).is_file()
    name = "Cubic spline corrected"
    expected, _ = CubicSplineCorrector(spar_range=(0.55, 1.45)).fit_transform(
        data.intensity,
        batch,
        qc,
        order,
        blank_mask=blank,
    )[name]
    pd.testing.assert_frame_equal(result.data[name].intensity, expected)
    assert processor.config["coordinate_scope_by_method"] == {
        "Cubic spline correction": "observed_global"
    }
    selection = result.audit.metrics["selection"]
    assert selection["selected_method"] == "Cubic spline correction"
    assert (
        selection["implementation_provenance"][0]["parameters"]["scope"]
        == "global"
    )

    batch_result = processor.run_signal_correction(
        spline_scope="batch", spline_spar=0.75
    )
    assert not np.allclose(
        batch_result.data[name].intensity, expected, equal_nan=True
    )


def test_legacy_spline_names_resolve_to_the_same_fit(tmp_path):
    """Resolve earlier spline aliases to the same native fit and outputs."""
    frame, batch, qc, order, blank = spline_input()
    metadata = pd.DataFrame(
        {
            "Sample Name": frame.columns,
            "Batch": batch,
            "Inject Order": order,
            "Sample Type": np.where(
                blank, "Blank", np.where(qc, "QC", "Sample")
            ),
        }
    )
    dataset = MetaboDatasetBuilder(metadata, frame).run_build().data
    config = tmp_path / "legacy.toml"
    config.write_text(
        '[SignalCorrector]\nbase_est = "notame-spline"\n'
        'notame_spline_scope = "batch"\nnotame_spar_range = [0.55, 1.45]\n',
        encoding="utf-8",
    )
    params = load_pipeline_config(config_path=str(config))
    assert params["SignalCorrector"]["base_est"] == "Cubic spline correction"
    assert params["SignalCorrector"]["spline_scope"] == "batch"
    previous = SignalCorrector(
        dataset,
        pipeline_params=params,
        notame_spline_scope="global",
        notame_spar=0.8,
    )
    current = SignalCorrector(
        dataset,
        base_est="Cubic spline correction",
        spline_scope="global",
        spline_spar=0.8,
        spline_spar_range=(0.55, 1.45),
    )
    previous_full = previous.fit_full()
    current_full = current.fit_full()
    pd.testing.assert_frame_equal(previous_full.frame, current_full.frame)
    pd.testing.assert_frame_equal(
        previous_full.stages["notame-spline corrected"], current_full.frame
    )
    output = previous.run_signal_correction(notame_spline_scope="batch")
    assert list(output.data) == ["Cubic spline corrected"]
    assert (
        output.data["notame-spline corrected"]
        is output.data["Cubic spline corrected"]
    )
    assert previous.config["spline_scope"] == "batch"
    with pytest.raises(ValueError, match="Conflicting spline settings"):
        current.run_signal_correction(spline_spar=0.6, notame_spar=0.8)
    old = NotameSplineCorrector(spar=0.8).fit_transform(
        frame, batch, qc, order, blank_mask=blank
    )
    new = CubicSplineCorrector(spar=0.8).fit_transform(
        frame, batch, qc, order, blank_mask=blank
    )
    pd.testing.assert_frame_equal(
        old["notame-spline corrected"][0], new["Cubic spline corrected"][0]
    )


def test_sparse_global_auto_delivers_same_full_matrix_with_common_scoring(
    tmp_path,
):
    """Check shared scoring and Full delivery for a sparse global spline."""
    data = _mixed_qc_dataset()
    method = "Cubic spline correction"
    options = dict(spline_scope="global", spline_spar=0.8)
    explicit = SignalCorrector(data, base_est=method, **options).fit_full()
    result = SignalCorrector(
        data, auto_methods=["notame-spline"], **options
    ).run_signal_correction(
        output_dir=tmp_path,
    )
    output = result.data["Cubic spline corrected"].annotated_frame()
    pd.testing.assert_frame_equal(explicit.frame, output)
    assert (tmp_path / f"{method}.csv").is_file()
    sparse = output.columns.get_level_values("Batch") == "B1"
    assert not np.allclose(
        output.loc["F0", sparse],
        data.annotated_frame().loc["F0", sparse],
        equal_nan=True,
    )
    selection = result.audit.metrics["selection"]
    assert selection["selection_mode"] == "full_fallback"
    assert selection["selected_method"] == method
    blocks = selection["full_blocks"]
    assert (
        blocks["applied_blocks"]
        > blocks["applied_blocks_on_evaluation_support"]
    )
    assert len(selection["disabled_candidates"]) == 11
    assert not selection["skipped_candidates"]
    with pytest.warns(UserWarning, match="at least 4"):
        with pytest.raises(ValueError, match="No correction AUTO candidates"):
            SignalCorrector(
                data, auto_methods=[method], spline_scope="batch"
            ).run_signal_correction()


def test_reset_batch_coordinates_skip_global_spline_and_allow_batch_fits():
    """Require global coordinates only for the global spline scope."""
    frame, batch, qc, order, blank = spline_input()
    order[batch == "B2"] = order[batch == "B1"]
    metadata = pd.DataFrame(
        {
            "Sample Name": frame.columns,
            "Batch": batch,
            "Inject Order": order,
            "Sample Type": np.where(
                blank, "Blank", np.where(qc, "QC", "Sample")
            ),
        }
    )
    data = MetaboDatasetBuilder(metadata, frame).run_build().data
    method = "Cubic spline correction"
    assert data.context.extra_attrs["injection_order_offsets"]["B2"] > 0
    with pytest.warns(UserWarning, match="positions are reused"):
        with pytest.raises(ValueError, match="No correction AUTO candidates"):
            SignalCorrector(
                data, auto_methods=[method], spline_scope="global"
            ).run_signal_correction()
    with pytest.raises(ValueError, match="positions are reused"):
        SignalCorrector(data, base_est=method).fit_full()
    fitted = SignalCorrector(
        data, base_est=method, spline_scope="batch", spline_spar=0.8
    ).fit_full()
    assert not np.allclose(fitted.frame, data.intensity, equal_nan=True)


def test_global_spline_accepts_interleaved_distinct_positions():
    """Allow interleaved batches when global injection positions are unique."""
    from pimqc.processing.correction.cubic_spline import spline_fitting_batches

    groups = spline_fitting_batches(
        ["B1", "B2", "B1", "B2"], [2, 4, 8, 10], "global"
    )
    assert groups.tolist() == ["global"] * 4
