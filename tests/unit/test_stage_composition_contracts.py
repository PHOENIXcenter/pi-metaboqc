"""Stage composition and audit-boundary architecture contracts."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pimqc.core import MetaboDataset
from pimqc.dataset import MetaboDatasetBuilder
from pimqc.pipeline import _run_pipeline
from pimqc.processing import DatasetAuditPayload
from pimqc.processing.assessment import QualityAssessor
from pimqc.processing.correction import SignalCorrector
from pimqc.processing.filtering import (
    FeatureFilter,
    FeatureMissingValueFilter,
    FeatureQualityFilter,
    SampleMissingValueFilter,
)
from pimqc.processing.imputation import MissingValueImputer
from pimqc.processing.normalization import DataNormalizer
from pimqc.processing.stage import StageResult
from tests.datasets import regression_dataset
from tests.runtime_fixtures import _minimal_dataset


def test_stage_processors_use_composition_not_dataframe_inheritance() -> None:
    """Keep every numerical engine outside the pandas type hierarchy."""
    source = _minimal_dataset()
    stage_types = (
        QualityAssessor,
        SignalCorrector,
        FeatureFilter,
        MissingValueImputer,
        DataNormalizer,
    )

    for stage_type in stage_types:
        stage = stage_type(source)
        assert not isinstance(stage, pd.DataFrame)
        assert pd.DataFrame not in stage_type.__mro__
        assert type(stage.frame) is pd.DataFrame
        assert type(stage.dataset) is MetaboDataset
        stage.frame.iloc[0, 0] = -1
        assert source.intensity.iloc[0, 0] == 1.0


def test_complete_stage_actions_apply_execution_timing() -> None:
    """Time every complete lifecycle without wrapping calculation helpers."""
    stage_actions = (
        MetaboDatasetBuilder.run_build,
        QualityAssessor.run_assessment,
        SampleMissingValueFilter.run_filter_samples_by_missingness,
        FeatureMissingValueFilter.run_filter_features_by_missingness,
        FeatureQualityFilter.run_filter_features_by_quality,
        SignalCorrector.run_signal_correction,
        MissingValueImputer.run_imputation,
        DataNormalizer.run_normalization,
        # The public wrapper sets up checkpoints around the timed pipeline.
        _run_pipeline,
    )

    assert all(hasattr(action, "__wrapped__") for action in stage_actions)
    assert not hasattr(FeatureFilter.classify_missing_types, "__wrapped__")


def test_correction_helpers_read_composed_dataset_roles() -> None:
    """Resolve QC and control features without subclass-only attributes."""
    processor = SignalCorrector(_minimal_dataset())

    controls = processor._prepare_ruv_control_features()

    assert not processor.qc_data.empty
    assert set(controls) == {"F1", "F2"}


def test_stage_result_keeps_data_and_typed_audit_separate() -> None:
    """The stage contract separates transformation output from audit data."""
    dataset = _minimal_dataset()
    result = StageResult(
        data=dataset,
        audit=DatasetAuditPayload(metric_values={"score": 0.8}),
    )
    assert result.data is dataset
    assert result.audit.metrics["score"] == 0.8


def test_auto_imputation_keeps_request_and_selection_separate() -> None:
    """Preserve AUTO in report metrics after selecting a MAR candidate."""
    imputer = MissingValueImputer(
        _minimal_dataset(missing=True),
        mar_method="Auto",
        mnar_method="Row-wise",
    )
    selected_metrics = {
        "NRMSE_Low": 0.1,
        "NRMSE_High": 0.2,
        "NRMSE_Total": 0.15,
        "JSD_Total": 0.1,
        "Wasserstein_Total": 0.2,
        "Wasserstein_Normalized": 0.1,
    }
    candidate_cache = {
        "LLS": (selected_metrics, np.array([1.0]), np.array([1.0]))
    }

    with (
        patch.object(
            imputer,
            "_select_best_imputation_method",
            return_value=("LLS", candidate_cache),
        ),
        patch.object(
            imputer,
            "_apply_isolated",
            side_effect=lambda frame, _method, **_kwargs: frame.fillna(1.0),
        ),
    ):
        result = imputer.transform_imputation()

    selection = result.audit.metrics["selection"]
    assert selection["requested_method"] == "Auto"
    assert selection["selected_method"] == "LLS"
    assert selection["is_auto"] is True
    candidate_result = next(
        candidate
        for candidate in selection["candidate_results"]
        if candidate["method"] == "LLS"
    )
    assert candidate_result["jsd_total"] == 0.1
    assert candidate_result["wasserstein_normalized"] == 0.1
    assert result.audit.metrics["feature_distribution"] == {
        "r_route_count": 2,
        "s_route_count": 0,
        "mar_count": 2,
        "mnar_count": 0,
    }
    assert result.audit.requested_method == "Auto"
    assert result.audit.is_auto is True
    assert type(result.data) is MetaboDataset


@pytest.mark.parametrize("method", ["QC-SVR", "QC-RLSC"])
def test_no_missing_correction_to_normalization_is_numeric(method):
    """Float output remains usable when imputation legitimately skips."""
    # Three original QCs cannot support correction under the common four-QC
    # contract. Passthrough still has to remain numeric for later stages.
    corrected = SignalCorrector(
        regression_dataset(), base_est=method, n_jobs=1
    ).run_signal_correction()
    final = list(corrected.data.values())[-1]
    assert corrected.audit.selected_label == method
    assert all(pd.api.types.is_numeric_dtype(t) for t in final.intensity.dtypes)
    assert np.isfinite(final.intensity.to_numpy()).all()
    imputed = MissingValueImputer(final).run_imputation()
    assert imputed.audit.skipped
    normalized = DataNormalizer(
        imputed.data, norm_method="Median", n_jobs=1
    ).run_normalization()
    assert np.isfinite(normalized.data.intensity.to_numpy()).all()
    validation = corrected.audit.metrics["selection"]["validation"]
    pd.testing.assert_frame_equal(
        final.intensity, regression_dataset().intensity
    )
    assert validation["effective_folds_by_batch"] == [0]
    assert not validation["eligible_for_auto"]
    assert validation["evaluation_basis"] == "unavailable"
