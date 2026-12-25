"""Pydantic configuration models for the pi-metaboqc workflow.

The models define validated settings for dataset construction, assessment,
filtering, correction, imputation, normalization, reporting, and execution.
They supply stage defaults, constrain method names and numerical options, and
provide the normalized configuration surface consumed by every pipeline stage.
"""

import math
from typing import (
    Annotated,
    Dict,
    List,
    Literal,
    Optional,
    Union,
    get_args,
    get_origin,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from ..constants import DEFAULT_RANDOM_SEED

# Package defaults for omitted AUTO scoring settings. User-facing weight
# profiles live in pipeline_parameters.toml. Keeping fallbacks beside
# the validated configuration schema gives library/API users the same profile
# without a separate parameter-source module.
CORRECTION_COMPLETE_WEIGHTS = {
    "qc_performance": 4.0,
    "heldout_qc_gain": 2.0,
    "oof_consistency": 2.0,
    "sample_structure": 2.0,
}
CORRECTION_FULL_WEIGHTS = {
    "qc_performance": 4.0,
    "sample_structure": 2.0,
}
IMPUTATION_WEIGHTS = {
    "reconstruction": 4.0,
    "distribution": 4.0,
    "sample_structure": 2.0,
}
NORMALIZATION_WEIGHTS = {
    "rle_alignment_change_score": 3.0,
    "variance_stabilization_score": 3.0,
    "qc_structure_change_score": 2.0,
    "sample_structure_score": 2.0,
}


def normalize_imputation_route_options(values):
    """Accept preferred route options while preserving serialized old keys.

    Normalize each input layer before merging, so a constructor/runtime alias
    can override a legacy TOML key without being mistaken for a conflict.
    """
    normalized = dict(values)
    for alias, legacy in (
        ("r_route_method", "mar_method"),
        ("s_route_method", "mnar_method"),
    ):
        if alias not in normalized:
            continue
        value = normalized.pop(alias)
        if value is None:
            continue
        old = normalized.get(legacy)
        if old is not None and str(old).casefold() != str(value).casefold():
            raise ValueError(f"Conflicting {alias} and legacy {legacy}.")
        normalized[legacy] = value
    if str(normalized.get("mar_method", "")).replace(" ", "").casefold() in {
        "rf",
        "missforest",
        "randomforest",
    }:
        normalized["mar_method"] = "RF"
    return normalized


def normalize_spline_options(values):
    """Accept earlier spline settings in a single configuration layer."""
    normalized = dict(values)
    if (
        str(normalized.get("base_est", "")).strip().casefold()
        == "notame-spline"
    ):
        normalized["base_est"] = "Cubic spline correction"
    if isinstance(normalized.get("auto_methods"), (tuple, list)):
        normalized["auto_methods"] = [
            "Cubic spline correction"
            if str(method).strip().casefold() == "notame-spline"
            else method
            for method in normalized["auto_methods"]
        ]
    for previous, current in (
        ("notame_spline_scope", "spline_scope"),
        ("notame_spar", "spline_spar"),
        ("notame_spar_range", "spline_spar_range"),
    ):
        value = normalized.pop(previous, None)
        if value is None:
            continue
        other = normalized.get(current)
        if other is not None:
            if isinstance(other, (tuple, list)) and isinstance(
                value, (tuple, list)
            ):
                equal = tuple(value) == tuple(other)
            elif isinstance(value, str) and isinstance(other, str):
                equal = value.casefold() == other.casefold()
            else:
                equal = value == other
            if not equal:
                raise ValueError(
                    f"Conflicting spline settings: {current} and {previous}."
                )
        normalized[current] = value
    return normalized


class _StrictConfigModel(BaseModel):
    """Base class that rejects misspelled or legacy configuration fields."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def normalize_choices(cls, values):
        """Resolve case-insensitive choices consistently at every boundary."""
        if not isinstance(values, dict):
            return values
        normalized = dict(values)
        for key, field in cls.model_fields.items():
            value = normalized.get(key)
            if (
                isinstance(value, str)
                and get_origin(field.annotation) is Literal
            ):
                normalized[key] = next(
                    (
                        choice
                        for choice in get_args(field.annotation)
                        if isinstance(choice, str)
                        and choice.casefold() == value.casefold()
                    ),
                    value,
                )
        return normalized

    @field_validator("n_jobs", check_fields=False)
    @classmethod
    def validate_workers(cls, value: int) -> int:
        """Reject zero workers before starting scientific computation."""
        if value == 0:
            raise ValueError("n_jobs must be -1 or a positive integer.")
        return value


class DatasetConfig(_StrictConfigModel):
    """Core Dataset Construction Schema."""

    mode: Literal[
        "POS",
        "NEG",
        "Pos",
        "Neg",
        "Positive",
        "Negative",
        "ESI+",
        "ESI-",
        "None",
        "N/A",
    ] = Field(
        default="ESI+",
        description=(
            "Label the acquisition polarity in figures and files. Keep a "
            "distinct feature ID and configuration for each polarity."
        ),
    )
    sample_name: str = Field(
        default="Sample Name",
        description=(
            "Name the injection ID column. Match intensity headers "
            "exactly, including leading zeros and file extensions."
        ),
    )
    sample_type: str = Field(
        default="Sample Type",
        description=(
            "Name the column that distinguishes study injections, pooled "
            "QCs and blanks. Set its labels in sample_dict."
        ),
    )
    bio_group: Optional[str] = Field(
        default="Bio Group",
        description=(
            "Name the biological group column for coverage checks. If "
            "unavailable, check the QC-based rule in mv_qc_tol. Avoid "
            "using batch as a substitute."
        ),
    )
    group_order: Optional[List[str]] = Field(
        default_factory=list,
        description=(
            "List groups in display order. Leave the list empty for "
            "alphabetical order. This setting has no effect on "
            "acquisition order."
        ),
    )
    batch: str = Field(
        default="Batch",
        description=(
            "Name the acquisition batch column. Check the distribution of "
            "groups and QCs across batches before fitting drift."
        ),
    )
    inject_order: str = Field(
        default="Inject Order",
        description=(
            "Name the numeric injection position column. Verify unique "
            "positions within each batch and preserve the acquisition "
            "log."
        ),
    )
    boundary: Literal["IQR", "sigma"] = Field(
        default="IQR",
        description=(
            "Choose the IQR or sigma rule for diagnostic outlier limits. "
            "Use one rule across stages when comparing flags."
        ),
    )
    global_seed: int = Field(
        default=DEFAULT_RANDOM_SEED,
        ge=0,
        description=(
            "Set the shared random seed. To isolate a source of "
            "variation, change only the fold, model or mask seed for that "
            "stage."
        ),
    )
    internal_standard: List[str] = Field(
        default_factory=list,
        description=(
            "List internal standard feature IDs in this matrix. Check how "
            "many match and whether RUV uses them as controls."
        ),
    )
    outlier_ref_feat: List[str] = Field(
        default_factory=list,
        description=(
            "List stable reference feature IDs for outlier checks. Leave "
            "empty if none are justified. Check their use as RUV "
            "controls."
        ),
    )
    resort_inject_order: Union[Literal["Auto", "None"], bool] = Field(
        default="Auto",
        description=(
            "Auto shifts batches when order ranges overlap. Use true to "
            'force reordering or false or "None" to preserve positions. '
            "Resolve missing or duplicate positions within a batch first."
        ),
    )
    sample_dict: Dict[str, str] = Field(
        default_factory=lambda: {
            "Actual sample": "Sample",
            "Blank sample": "Blank",
            "QC sample": "QC",
        },
        description=(
            "Map each standard role key to the exact label in the sample "
            "type column. Keep QC material and biological group in "
            "separate columns."
        ),
    )


class QualityAssessorConfig(_StrictConfigModel):
    """Quality Assessment Schema.

    Includes scaling parameters applied locally during assessment.
    """

    export_individual_panels: bool = Field(
        default=False,
        description=(
            "Save individual QA panels for inspection or figure assembly. "
            "Leave off to limit the number of files."
        ),
    )
    corr_method: Literal["Spearman", "Pearson"] = Field(
        default="Spearman",
        description=(
            "Use Spearman for rank association or Pearson for linear "
            "association in sample diagnostics. Hold the choice fixed "
            "when comparing stages."
        ),
    )
    scaling_method: Literal["Auto-scaling", "Pareto-scaling", "None"] = Field(
        default="Auto-scaling",
        description=(
            "Choose scaling for the local QA analysis, including PCA. The "
            "delivered intensity matrix is unchanged."
        ),
    )

    is_outlier_threshold: Union[float, int] = Field(
        default=0.75,
        description=(
            "Flag injections by the number of affected internal "
            "standards. Use a fraction from 0.0 to 1.0, rounded up to at "
            "least one feature, or an integer count of at least 1."
        ),
    )
    orf_outlier_threshold: Union[float, int] = Field(
        default=0.5,
        description=(
            "Apply the same fraction or count rule to usable outlier "
            "reference features. Check how many matched before setting "
            "the cutoff."
        ),
    )

    @field_validator("is_outlier_threshold", "orf_outlier_threshold")
    @classmethod
    def validate_thresholds(cls, v: Union[float, int]) -> Union[float, int]:
        """Enforces the dual-mode threshold logic for outliers.

        - Floats must represent a valid ratio (0.0 to 1.0 inclusive).
        - Integers must represent a valid absolute count (>= 1).
        """
        # Guard against Python's base behavior where bool is a subclass of int
        if isinstance(v, bool):
            raise ValueError("Threshold cannot be a boolean.")
        if isinstance(v, float):
            if not (0.0 <= v <= 1.0):
                raise ValueError(
                    f"Invalid float threshold '{v}'. "
                    "When provided as a float (ratio), "
                    "it must be between 0.0 and 1.0."
                )
        elif isinstance(v, int):
            if v < 1:
                raise ValueError(
                    f"Invalid integer threshold '{v}'. "
                    "When provided as an integer (absolute count), "
                    "it must be >= 1."
                )
        else:
            raise ValueError(
                f"Unsupported type {type(v)} for threshold. "
                "Must be either float or integer."
            )

        return v


class MissingnessDiagnosticReference(_StrictConfigModel):
    """Explicit independent reference on the declared analysis scale."""

    feature: str = Field(
        description="Match the feature ID in the input matrix.",
    )
    batch: str = Field(
        description="Match the acquisition batch for the reference.",
    )
    sample_type: Literal["QC", "Sample"] = Field(
        description="Use QC for controls or Sample for study injections.",
    )
    group: Optional[str] = Field(
        default=None,
        description=(
            "Name the study group when the reference is group-specific."
        ),
    )
    scale: Literal["raw", "log2"] = Field(
        default="raw",
        description=(
            "Declare the scale shared by the reference observations, "
            "distribution parameters and threshold."
        ),
    )
    mean: Optional[float] = Field(
        default=None,
        description=(
            "Supply a finite mean together with a positive standard "
            "deviation for a normal reference."
        ),
    )
    sd: Optional[float] = Field(
        default=None,
        gt=0,
        description=(
            "Supply a finite, positive standard deviation on the same "
            "scale as the mean."
        ),
    )
    threshold: Optional[float] = Field(
        default=None,
        description=(
            "Give a finite threshold on the declared scale when supported "
            "by the reference."
        ),
    )
    values: Optional[List[float]] = Field(
        default=None,
        description=(
            "Supply finite reference observations on the declared scale "
            "when available."
        ),
    )
    estimated_from_input: bool = Field(
        default=False,
        description=(
            "Mark references estimated from the study data so their "
            "dependence is explicit."
        ),
    )
    source: Optional[str] = Field(
        default=None,
        description="Record how and where the reference was obtained.",
    )

    @model_validator(mode="after")
    def validate_reference(self):
        """Require paired normal parameters and finite reference
        observations.
        """
        import math

        if (self.mean is None) != (self.sd is None):
            raise ValueError("Normal mean and sd must be supplied together.")
        numbers = [self.mean, self.sd, self.threshold] + (self.values or [])
        if any(x is not None and not math.isfinite(x) for x in numbers):
            raise ValueError("Reference parameters/values must be finite.")
        return self


class FeatureFilterConfig(_StrictConfigModel):
    """Filtering Thresholds Schema for samples and features."""

    # Sample-level filtering
    sample_mv_tol: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Remove study or QC injections whose fraction of missing "
            "features exceeds this limit. Recount QCs by batch afterward."
        ),
    )

    # Feature-level filtering (missing values)
    mv_global_tol: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description=(
            "Set the maximum missing fraction across retained columns, "
            "including blanks. Features above it cannot enter either "
            "rescue route."
        ),
    )
    batch_absence_policy: Literal["flag", "exclude"] = Field(
        default="flag",
        description=(
            "If an evaluable batch has no detections among retained study "
            "and QC injections, flag records the absence and continues "
            "screening. Use exclude to remove the feature before rescue."
        ),
    )
    mv_qc_tol: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description=(
            "Set the maximum QC missing fraction for regular coverage "
            "when biological groups are unavailable. With valid groups, "
            "coverage uses mv_group_tol."
        ),
    )
    mv_group_tol: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Require at least one study group at or below this missing "
            "fraction when groups are available. Inspect denominators for "
            "small groups."
        ),
    )

    # S-route rescue thresholds (legacy configuration names retained).
    mnar_group_mv_tol: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description=(
            "Rescue a feature with a group at or above this missing "
            "fraction and a group meeting mv_group_tol. Check both counts "
            "before interpreting the pattern."
        ),
    )
    mnar_qc_mv_tol: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description=(
            "Require QC missingness strictly above this fraction for "
            "low-intensity rescue. The intensity and applicable coverage "
            "criteria must also hold."
        ),
    )
    mnar_intensity_pct: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description=(
            "Set the quantile of measured QC feature medians for "
            "low-intensity rescue. A median at or below that cutoff "
            "qualifies. A feature with no QC measurement cannot qualify "
            "by this rule."
        ),
    )

    # Paired Subject testing is selected by the joint processing policy.
    joint_test_routing: bool = Field(
        default=False,
        description=(
            "Enable the paired study-sample tests and force the "
            "metabimpute_legacy diagnostic profile. Set imputation_policy "
            "separately to use those tests for cell routing."
        ),
    )
    missingness_diagnostics: bool = Field(
        default=False,
        description=(
            "Compute missingness distribution diagnostics. Review "
            "unassessable features and the reference used before "
            "interpreting the tests."
        ),
    )
    missingness_diagnostic_profile: Literal[
        "independent_reference", "metabimpute_legacy"
    ] = Field(
        default="independent_reference",
        description=(
            "Use an independent reference or the legacy paired tests. "
            "Joint testing selects the legacy profile and rejects "
            "independent references."
        ),
    )
    missingness_diagnostic_references: List[MissingnessDiagnosticReference] = (
        Field(
            default_factory=list,
            description=(
                "Supply reference records on the declared scale for "
                "independent diagnostics. Include provenance and specify mean "
                "and sd together when using a normal reference."
            ),
        )
    )
    missingness_diagnostic_min_observed: int = Field(
        default=8,
        ge=2,
        description=(
            "Set the minimum observations for a diagnostic comparison. "
            "Check the number of eligible features in each stratum."
        ),
    )
    missingness_diagnostic_ks_sim: int = Field(
        default=100,
        ge=1,
        description=(
            "Set the simulation count for the KS diagnostic. Check "
            "numerical stability near the decision threshold before "
            "increasing the workload."
        ),
    )
    missingness_diagnostic_permutations: int = Field(
        default=1000,
        ge=1,
        description=(
            "Set the permutation count for distribution testing. Increase "
            "it to examine unstable test results independently of "
            "imputation mask repeats."
        ),
    )

    # Feature-level filtering (quality-based)
    blank_qc_ratio_tol: float = Field(
        default=0.2,
        ge=0.0,
        description=(
            "Set the maximum mean blank intensity divided by mean QC "
            "intensity. The check needs both roles and treats a missing "
            "blank mean as zero."
        ),
    )
    qc_rsd_tol: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description=(
            "Set the maximum sample standard deviation divided by the "
            "mean of measured QCs after correction. Check observation "
            "counts near the cutoff."
        ),
    )
    rescued_qc_rsd_policy: Literal["evaluate", "exempt"] | None = Field(
        default=None,
        description=(
            "Apply the precision cutoff to measurable rescued features "
            "with evaluate or exempt them with exempt. Omission selects "
            "evaluate with joint testing and exempt otherwise. Review "
            "unverified precision separately."
        ),
    )

    @model_validator(mode="after")
    def select_subject_profile(self):
        """Enable the paired Subject profile at direct filter entry points."""
        if self.joint_test_routing:
            if self.missingness_diagnostic_references:
                raise ValueError(
                    "Joint Subject routing uses the MetabImpute profile. "
                    "Run independent-reference diagnostics separately."
                )
            self.missingness_diagnostics = True
            self.missingness_diagnostic_profile = "metabimpute_legacy"
        return self


class SignalCorrectorConfig(_StrictConfigModel):
    """Signal Drift Correction Schema."""

    @model_validator(mode="before")
    @classmethod
    def normalize_choices(cls, values):
        """Resolve spline aliases before normalizing method choices."""
        if isinstance(values, dict):
            values = normalize_spline_options(values)
        return super().normalize_choices(values)

    implementation: Literal["python", "r"] = Field(
        default="python",
        description=(
            "Choose the preferred engine for methods with both providers. "
            "Check dependencies and record the actual provider for each "
            "candidate."
        ),
    )
    score_weights_complete: Dict[str, float] = Field(
        default_factory=lambda: dict(CORRECTION_COMPLETE_WEIGHTS),
        description=(
            "Weight full-fit QC performance, held-out QC gain, full and "
            "held-out consistency, and study-sample structure when common "
            "validation evidence exists."
        ),
    )
    score_weights_full_fallback: Dict[str, float] = Field(
        default_factory=lambda: dict(CORRECTION_FULL_WEIGHTS),
        description=(
            "Weight QC performance and study-sample structure when common "
            "out-of-fold evidence is unavailable. Report the reduced "
            "evidence base."
        ),
    )
    base_est: Literal[
        "QC-SVR",
        "QC-RFSC",
        "QC-RLSC",
        "QC-RSC",
        "SERRF",
        "MetaNorm-rLOESS",
        "MetaNorm-rGAM",
        "MetaNorm-tGAM",
        "TIGER",
        "Cubic spline correction",
        "RUV",
        "RUV-III",
        "QC-RUV",
        "QCRUV",
        "WaveICA 2.0",
        "WaveICA2",
        "WAVEICA2",
        "WaveICA2.0",
        "WAVEICA2.0",
        "WaveICA-2.0",
        "WAVEICA-2.0",
        "Auto",
        "AUTO",
    ] = Field(
        default="Auto",
        description=(
            "Use Auto to compare eligible methods or select a fixed "
            "method to follow a prespecified analysis. Fit-only calls "
            "need an explicit method."
        ),
    )
    auto_methods: Optional[
        List[
            Literal[
                "SERRF",
                "RUV-III",
                "QC-RUV",
                "WaveICA 2.0",
                "QC-RLSC",
                "QC-RSC",
                "MetaNorm-rLOESS",
                "MetaNorm-rGAM",
                "MetaNorm-tGAM",
                "QC-SVR",
                "QC-RFSC",
                "TIGER",
                "Cubic spline correction",
            ]
        ]
    ] = Field(
        default=None,
        min_length=1,
        description=(
            "List distinct candidates in evaluation order. The built-in "
            "pool omits QC-RUV and skips QC-RFSC in statTarget-global "
            "mode unless explicitly requested."
        ),
    )

    @field_validator("auto_methods")
    @classmethod
    def validate_auto_methods(cls, values):
        """Require a nonempty candidate pool without duplicate methods."""
        if values is not None and len(values) != len(set(values)):
            raise ValueError("auto_methods cannot contain duplicate methods.")
        return values

    @field_validator("regression_batch_size", "serrf_batch_size")
    @classmethod
    def validate_batch_size(cls, value: Union[str, int]) -> Union[str, int]:
        """Require a positive explicit joblib batch size."""
        if isinstance(value, int) and value <= 0:
            raise ValueError("batch size must be 'auto' or positive.")
        return value

    @field_validator("svr_gamma")
    @classmethod
    def validate_gamma(cls, value: Union[str, float]) -> Union[str, float]:
        """Require positive numeric SVR gamma."""
        if isinstance(value, (int, float)) and value <= 0:
            raise ValueError("svr_gamma must be positive.")
        return value

    @field_validator("rf_max_features")
    @classmethod
    def validate_rf_max_features(
        cls, value: Union[float, Literal["sqrt", "log2"]]
    ) -> Union[float, Literal["sqrt", "log2"]]:
        """Keep sklearn's feature-fraction form inside its valid range."""
        if isinstance(value, bool):
            raise ValueError("rf_max_features cannot be boolean.")
        if isinstance(value, (int, float)) and not (0.0 < float(value) <= 1.0):
            raise ValueError("rf_max_features must satisfy 0 < value <= 1.")
        return value

    loess_span: float = Field(
        default=0.3,
        gt=0.0,
        le=1.0,
        description=(
            "Set the fraction of observations in an ordinary QC-RLSC "
            "window when rlsc_span_selection is fixed. GCV chooses its "
            "own span."
        ),
    )
    loess_degree: Literal[1, 2] = Field(
        default=2,
        description=(
            "Choose a local linear or quadratic fit for ordinary QC-RLSC. "
            "Check held-out coverage when local QC support is sparse."
        ),
    )
    rlsc_span_selection: Literal["fixed", "gcv"] = Field(
        default="gcv",
        description=(
            "Use continuous generalized cross-validation for QC-RLSC or "
            "choose fixed to reproduce a prespecified window."
        ),
    )
    rlsc_span_grid: List[float] = Field(
        default_factory=lambda: [0.3, 0.5, 0.7],
        min_length=1,
        description=(
            "Retained for compatibility. Each span must be above 0 and at "
            "most 1. Use rlsc_span_range to tune continuous GCV."
        ),
    )
    rlsc_span_range: List[float] = Field(
        default_factory=lambda: [0.05, 0.95],
        min_length=2,
        max_length=2,
        description=(
            "Set ascending QC-RLSC search bounds with 0 < lower < upper "
            "<= 1. Inspect boundary solutions. Keep the reference range "
            "for R."
        ),
    )
    rlsc_gcv_tolerance: float = Field(
        default=0.0001220703125,
        gt=0,
        description=(
            "Set the numerical tolerance for the QC-RLSC span search. "
            "Vary it only for Python convergence checks."
        ),
    )

    @field_validator("rlsc_span_range")
    @classmethod
    def validate_rlsc_span_range(cls, values: List[float]) -> List[float]:
        """Require ascending LOESS span bounds within the unit interval."""
        if not (0 < values[0] < values[1] <= 1):
            raise ValueError("rlsc_span_range requires 0 < lower < upper <= 1")
        return values

    rlsc_min_qc: int = Field(
        default=7,
        ge=3,
        description=(
            "Retained for compatibility. Use the shared training and "
            "validation thresholds to change QC support requirements."
        ),
    )

    @field_validator("rlsc_span_grid")
    @classmethod
    def validate_rlsc_span_grid(cls, values: List[float]) -> List[float]:
        """Require all configured candidate spans to be valid fractions."""
        if any(not (0.0 < value <= 1.0) for value in values):
            raise ValueError("rlsc_span_grid values must satisfy 0 < span <= 1")
        return values

    rloess_span_selection: Literal["gcv", "fixed"] = Field(
        default="gcv",
        description=(
            "Choose GCV or a fixed window for Python MetaNorm-rLOESS. The "
            "original R worker requires its default GCV settings."
        ),
    )
    rloess_span: float = Field(
        default=0.75,
        gt=0.0,
        le=1.0,
        description=(
            "Specify the fixed Python MetaNorm-rLOESS window fraction. "
            "Check local support in every training fold."
        ),
    )
    rloess_iterations: int = Field(
        default=4,
        ge=1,
        description=(
            "Set the Python MetaNorm-rLOESS fit count including the "
            "initial fit. The R worker requires the default value."
        ),
    )
    spline_scope: Literal["global", "batch"] = Field(
        default="global",
        description=(
            "Fit one cubic smoothing spline across observed injection "
            "positions or fit each batch separately. Verify positions "
            "across batches before using global."
        ),
    )
    spline_spar: Optional[float] = Field(
        default=None,
        allow_inf_nan=False,
        description=(
            "Fix the smoothing parameter for Cubic spline correction. "
            "Omit it for GCV on training QCs. QC-RSC uses a separate "
            "method."
        ),
    )
    spline_spar_range: tuple[float, float] = Field(
        default=(0.5, 1.5),
        description=(
            "Set two ascending finite GCV bounds for Cubic spline "
            "correction. The bounds matter only when spline_spar is "
            "omitted."
        ),
    )

    @field_validator("spline_spar_range")
    @classmethod
    def validate_spline_spar_range(
        cls, bounds: tuple[float, float]
    ) -> tuple[float, float]:
        """Require finite, strictly increasing spline smoothing bounds."""
        if (
            not all(math.isfinite(bound) for bound in bounds)
            or bounds[0] >= bounds[1]
        ):
            raise ValueError(
                "spline_spar_range requires two ascending finite values."
            )
        return bounds

    rf_n_tree: int = Field(
        default=500,
        gt=0,
        description=(
            "Set the number of trees per QC-RFSC forest. Compare held-out "
            "results and computing time at fixed seeds."
        ),
    )
    rf_min_samples_split: Optional[int] = Field(
        default=None,
        ge=2,
        description=(
            "Set the QC-RFSC node split minimum. The usual value is 6. A "
            "compatible three-QC Python AUTO batch fit uses 2 when "
            "omitted."
        ),
    )
    rf_min_samples_leaf: int = Field(
        default=1,
        ge=1,
        description=(
            "Set the Python QC-RFSC minimum observations per leaf. "
            "Three-QC batch fits require 1."
        ),
    )
    rf_max_features: Union[float, Literal["sqrt", "log2"]] = Field(
        default=1.0,
        description=(
            "Use a predictor fraction above 0 and at most 1, or a named "
            "rule, for Python QC-RFSC splits. The reference uses "
            "injection order alone."
        ),
    )
    rf_bootstrap: bool = Field(
        default=True,
        description=(
            "Resample training observations with replacement in Python "
            "QC-RFSC. Keep enabled for comparison with the reference."
        ),
    )
    rfsc_mode: Literal["batch", "statTarget-global"] = Field(
        default="batch",
        description=(
            "Fit QC-RFSC by batch or select the pooled statTarget-global "
            "reference explicitly. Verify the joint acquisition sequence "
            "before pooling."
        ),
    )
    serrf_n_tree: int = Field(
        default=500,
        gt=0,
        description=(
            "Set trees per SERRF forest. Record the effective tree count "
            "and seed when comparing runs."
        ),
    )
    serrf_source_mode: Literal["original", "adapted"] = Field(
        default="adapted",
        description=(
            "Keep the original R SERRF forest seed of 1 or use adapted to "
            "pass the model seed. Record the source and any missing-value "
            "adaptations."
        ),
    )
    serrf_corr_features: int = Field(
        default=10,
        ge=0,
        description=(
            "Set correlated predictors per SERRF target. R requires at "
            "least two predictors and more features than predictors. "
            "Inspect support in small matrices."
        ),
    )
    serrf_r_source: Optional[str] = Field(
        default=None,
        description=(
            "Give the local path to the pinned Shiny-SERRF source for the "
            "R adapter. Verify its identity before use and keep local "
            "paths out of shared presets."
        ),
    )
    serrf_backend: Literal["threading", "loky"] = Field(
        default="loky",
        description=(
            "Choose thread or process workers for Python SERRF feature "
            "tasks. Keep loky for the R adapter."
        ),
    )
    serrf_batch_size: Union[Literal["auto"], int] = Field(
        default="auto",
        description=(
            "Group Python SERRF feature tasks for joblib. Use auto or a "
            "positive task count. The R adapter requires auto."
        ),
    )
    svr_kernel: Literal["rbf", "linear", "poly"] = Field(
        default="rbf",
        description=(
            "Choose the Python QC-SVR kernel. Inspect drift and held-out "
            "prediction error before changing the reference radial "
            "kernel."
        ),
    )
    svr_c: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "Set the Python QC-SVR error penalty. Evaluate it with "
            "epsilon and gamma on the same folds. The R reference "
            "requires 1."
        ),
    )
    svr_epsilon: float = Field(
        default=0.1,
        ge=0.0,
        description=(
            "Set the Python QC-SVR insensitive interval on the fitted "
            "scale. The R reference requires 0.1."
        ),
    )
    svr_gamma: Union[Literal["scale", "auto"], float] = Field(
        default=1.0,
        description=(
            "Choose a positive kernel coefficient or a scaling rule for "
            "Python QC-SVR. The linear kernel ignores gamma. The R "
            "reference requires 1."
        ),
    )
    ruv_k: int = Field(
        default=5,
        gt=0,
        description=(
            "Set the number of unwanted factors for RUV. Check training "
            "replicate structure, control rank and loss of sample "
            "structure for each fold."
        ),
    )
    ruv_control_features: Optional[List[str]] = Field(
        default=None,
        description=(
            "List explicit control IDs for strict checking. Otherwise "
            "inspect the automatic standard and reference set and any "
            "fallback to all eligible features."
        ),
    )
    ruv_replicate_column: Optional[str] = Field(
        default=None,
        description=(
            "Name a column identifying genuine technical replicates for "
            "RUV. Biological group membership cannot establish technical "
            "replication."
        ),
    )
    waveica_components: int = Field(
        default=10,
        gt=0,
        description=(
            "Set the number of WaveICA components. Check matrix rank and "
            "the number removed before increasing it."
        ),
    )
    waveica_cutoff: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description=(
            "Remove components with injection-order adjusted R squared at "
            "or above this cutoff. Check which components and study "
            "patterns change."
        ),
    )
    waveica_alpha: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Set the stICA weighting for R WaveICA. Python requires 0."
        ),
    )
    waveica_levels: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "Choose native wavelet decomposition depth to fit the "
            "acquisition length. Leave unset for R."
        ),
    )
    waveica_spline_knots: int = Field(
        default=5,
        ge=3,
        description=(
            "Keep 5 for the Python GAM and for R. Other values switch "
            "Python to a legacy fixed-knot spline."
        ),
    )
    waveica_max_iter: int = Field(
        default=1000,
        gt=0,
        description=(
            "Limit Python WaveICA optimization iterations. Inspect "
            "convergence before raising the limit. R requires the "
            "default."
        ),
    )
    regression_backend: Literal["threading", "loky"] = Field(
        default="loky",
        description=(
            "Select joblib threads or processes for Python QC-SVR and "
            "batch QC-RFSC feature tasks. Compare memory and timing under "
            "a fixed worker budget."
        ),
    )
    regression_batch_size: Union[Literal["auto"], int] = Field(
        default="auto",
        description=(
            "Use auto or a positive number of regression tasks per joblib "
            "dispatch. Tune for scheduling overhead independently of "
            "analytical batches."
        ),
    )
    cv_folds: int = Field(
        default=5,
        ge=2,
        description=(
            "Request within-batch QC folds. The splitter can reduce the "
            "count. Verify training and held-out counts and common "
            "feature support."
        ),
    )
    min_qc_for_correction: Optional[int] = Field(
        default=None,
        ge=3,
        strict=True,
        description=(
            "Set the per-feature, per-batch full-fit QC minimum. Usually "
            "4, it can fall to 3 for compatible Python AUTO fits when the "
            "smallest batch has exactly three QCs."
        ),
    )
    svr_min_qc: Optional[int] = Field(
        default=None,
        ge=3,
        strict=True,
        description=(
            "Set the Python QC-SVR training minimum. The shared minimum "
            "also applies. A fixed three-QC fit requires both minima at "
            "3."
        ),
    )
    rfsc_min_qc: Optional[int] = Field(
        default=None,
        ge=3,
        strict=True,
        description=(
            "Set the Python QC-RFSC training minimum. A three-QC batch "
            "fit also needs a split minimum of 2 or 3 and a leaf minimum "
            "of 1."
        ),
    )
    serrf_min_qc: Optional[int] = Field(
        default=None,
        ge=3,
        strict=True,
        description=(
            "Set the Python SERRF training minimum. Verify the shared "
            "minimum, split size and usable correlated predictors."
        ),
    )
    serrf_min_samples_split: Optional[int] = Field(
        default=None,
        ge=2,
        strict=True,
        description=(
            "Set the Python SERRF split minimum. The usual value is 5. A "
            "three-QC fit requires 2 or 3."
        ),
    )
    min_qc_for_oof: int = Field(
        default=5,
        ge=4,
        strict=True,
        description=(
            "Set the minimum original positive QCs per feature and batch "
            "for validation. It must exceed the full-fit minimum. Fold "
            "assignment and method support are additional conditions."
        ),
    )
    min_distinct_orders: Optional[int] = Field(
        default=None,
        ge=1,
        strict=True,
        description=(
            "Require distinct training QC positions up to the full-fit "
            "minimum. Omission uses the smaller of four and that minimum. "
            "Check source duplicates before changing it."
        ),
    )

    @model_validator(mode="after")
    def validate_qc_support(self):
        """Check QC support limits against the selected backend."""
        if self.implementation == "r":
            native_options = {
                "svr_min_qc": 4,
                "rfsc_min_qc": 4,
                "serrf_min_qc": 4,
                "serrf_min_samples_split": 5,
            }
            changes = [
                key
                for key, default in native_options.items()
                if getattr(self, key) not in (None, default)
            ]
            if changes:
                raise ValueError(
                    "Python sparse-QC settings cannot tune the R adapters: "
                    f"{changes}"
                )
        sparse_auto = (
            self.implementation == "python" and self.base_est.upper() == "AUTO"
        )
        if (
            self.serrf_min_qc == 3
            and (self.serrf_min_samples_split or (2 if sparse_auto else 5)) > 3
        ):
            raise ValueError(
                "Three-QC SERRF requires serrf_min_samples_split = 2 or 3."
            )
        if (
            self.rfsc_min_qc == 3
            and self.rfsc_mode == "batch"
            and (
                (self.rf_min_samples_split or (2 if sparse_auto else 6)) > 3
                or self.rf_min_samples_leaf != 1
            )
        ):
            raise ValueError(
                "Three-QC batch QC-RFSC requires rf_min_samples_split <= 3 "
                "and rf_min_samples_leaf = 1."
            )
        full_qcs = self.min_qc_for_correction or 4
        if self.min_qc_for_oof <= full_qcs:
            raise ValueError(
                "min_qc_for_oof must exceed min_qc_for_correction to hold "
                "out a QC."
            )
        if (
            self.min_distinct_orders is not None
            and self.min_distinct_orders > full_qcs
        ):
            raise ValueError(
                "min_distinct_orders cannot exceed min_qc_for_correction."
            )
        return self

    qc_validation_strategy: Literal["random", "blocked"] = Field(
        default="random",
        description=(
            "Use random within-batch folds or withhold contiguous "
            "positions with blocked to test time-local prediction. "
            "Neither strategy withholds an entire batch."
        ),
    )
    fold_seed: Optional[int] = Field(
        default=None,
        ge=0,
        description=(
            "Set the QC fold seed independently of model fitting. "
            "Omission inherits global_seed."
        ),
    )
    model_seed: Optional[int] = Field(
        default=None,
        ge=0,
        description=(
            "Set the seed for stochastic correction models. Omission "
            "inherits global_seed. Original R SERRF fixes its own forest "
            "seed."
        ),
    )
    qc_reserve_boundary_anchors: bool = Field(
        default=False,
        description=(
            "Keep the first and last QC per batch in training. Recount "
            "eligible held-out injections and exclude boundary claims "
            "when enabled."
        ),
    )
    inject_order_mode: Literal["observed", "serialized"] = Field(
        default="serialized",
        description=(
            "Use stable serialized acquisition coordinates by default. "
            "Inspect observed spacing for diagnostics and verify the "
            "separate global spline rule."
        ),
    )
    n_jobs: int = Field(
        default=-1,
        ge=-1,
        description=(
            "Budget correction workers. Use -1 for all available CPUs or "
            "a positive limit on shared systems. Parallel support varies "
            "by method."
        ),
    )


class DataNormalizerConfig(_StrictConfigModel):
    """Configuration for global normalization."""

    qc_pool_column: Optional[str] = Field(
        default=None,
        min_length=1,
        description=(
            "Name the QC material column for within-pool technical "
            "scoring. Omission inherits the imputation pool column if "
            "available or treats QCs as one pool."
        ),
    )
    implementation: Literal["python", "r"] = Field(
        default="python",
        description=(
            "Select the preferred VSN provider. The other normalization "
            "candidates use Python under either preference."
        ),
    )
    score_weights: Optional[Dict[str, float]] = Field(
        default_factory=lambda: dict(NORMALIZATION_WEIGHTS),
        description=(
            "Weight QC relative log expression alignment, variance "
            "stabilization, QC structure and study-sample structure. "
            "Inspect the effective components before comparing scores."
        ),
    )
    norm_method: Literal[
        "Auto",
        "ROBUST_LOG_ONLY",
        "RobustLogOnly",
        "PQN",
        "MDFC",
        "TIC",
        "Median",
        "VSN",
        "Quantile",
    ] = Field(
        default="Auto",
        description=(
            "Fix a method or compare candidates with Auto. Use "
            "ROBUST_LOG_ONLY as a comparator if global shifts might "
            "matter. Avoid taking another log of the transformed output."
        ),
    )
    auto_methods: Optional[
        List[
            Literal[
                "ROBUST_LOG_ONLY",
                "TIC",
                "Median",
                "PQN",
                "MDFC",
                "Quantile",
                "VSN",
            ]
        ]
    ] = Field(
        default=None,
        min_length=1,
        description=(
            "List distinct eligible normalization candidates. "
            "ROBUST_LOG_ONLY remains the scoring reference when omitted "
            "from the list but cannot win in that case."
        ),
    )

    @field_validator("auto_methods")
    @classmethod
    def validate_auto_methods(cls, values):
        """Reject duplicate normalization candidates."""
        if values is not None and len(values) != len(set(values)):
            raise ValueError("auto_methods cannot contain duplicate methods.")
        return values

    n_jobs: int = Field(
        default=-1,
        ge=-1,
        description=(
            "Budget normalization workers. Use -1 for all available CPUs "
            "or a positive limit. Measure actual concurrency for the "
            "selected provider."
        ),
    )


class CensoringEvidence(_StrictConfigModel):
    """External evidence of left censoring for an original role/batch gap."""

    feature: str = Field(
        description="Match a nonblank feature ID to the original gap.",
    )
    role: Literal["QC", "Subject"] = Field(
        description=(
            "Select the QC or Subject observations that the evidence covers."
        ),
    )
    batch: str = Field(
        description="Supply a nonblank acquisition batch identifier.",
    )
    source: str = Field(
        description=(
            "Provide a nonblank source for the independent censoring evidence."
        ),
    )
    upper_bound: Optional[float] = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Supply a positive, finite upper bound in raw intensity "
            "units. Complete delivery can use half this bound for "
            "unresolved original gaps."
        ),
    )

    @field_validator("feature", "batch", "source")
    @classmethod
    def require_text(cls, value: str) -> str:
        """Keep identifier spelling and reject empty evidence fields."""
        if not value.strip():
            raise ValueError(
                "Supply a nonempty feature, batch and evidence source."
            )
        return value


class MissingValueImputerConfig(_StrictConfigModel):
    """Cell routing and reconstruction, with historical method aliases."""

    @model_validator(mode="before")
    @classmethod
    def normalize_choices(cls, values):
        """Accept route-named options before validating method choices."""
        if isinstance(values, dict):
            values = normalize_imputation_route_options(values)
        return super().normalize_choices(values)

    imputation_policy: Literal["role_aware", "legacy_routes", "joint_tests"] = (
        Field(
            default="role_aware",
            description=(
                "Use role_aware to assess original gaps by batch and role, "
                "joint_tests to use paired study-sample tests, or "
                "legacy_routes to follow historical feature routes."
            ),
        )
    )
    censoring_evidence: List[CensoringEvidence] = Field(
        default_factory=list,
        description=(
            "Document independent censoring evidence once per feature, "
            "role and batch for original gaps. This requires a cell-level "
            "policy."
        ),
    )
    completion_policy: Literal["auto", "complete", "retain"] = Field(
        default="auto",
        description=(
            "Choose complete for fallback and possible exclusions or "
            "retain to allow residual gaps. Auto requests complete "
            "delivery only for role_aware. Explicit complete is "
            "incompatible with legacy_routes."
        ),
    )
    candidate_completion_policy: Literal["auto", "complete", "retain"] = Field(
        default="auto",
        description=(
            "Control completion during masked candidate evaluation. Auto "
            "requests completion unless the final completion_policy is "
            "retain. Compare direct predictions with fallback counts."
        ),
    )
    completion_min_observed: int = Field(
        default=3,
        ge=2,
        description=(
            "Require this many observed donors for the role or QC-pool "
            "median fallback. Review excluded features when donor support "
            "is low."
        ),
    )
    completion_qc_pool_column: Optional[str] = Field(
        default=None,
        description=(
            "Name the material column to keep QC donor pools separate "
            "across batches. Verify the sample count per pool before "
            "reconstruction."
        ),
    )

    @model_validator(mode="after")
    def validate_censoring_evidence(self):
        """Require an unambiguous censoring source compatible with the
        policy.
        """
        if (
            self.imputation_policy != "legacy_routes"
            and self.mar_method == "Perseus"
        ):
            raise ValueError(
                f"{self.mar_method} as a reconstruction method requires "
                "imputation_policy='legacy_routes'."
            )
        keys = [(x.feature, x.role, x.batch) for x in self.censoring_evidence]
        if keys and self.imputation_policy == "legacy_routes":
            raise ValueError(
                "censoring_evidence requires a cell-level imputation policy."
            )
        if (
            self.completion_policy == "complete"
            and self.imputation_policy == "legacy_routes"
        ):
            raise ValueError(
                "Complete delivery requires a cell-level imputation policy."
            )
        if len(keys) != len(set(keys)):
            raise ValueError(
                "Supply a single evidence source per feature, role and batch."
            )
        return self

    implementation: Literal["python", "r"] = Field(
        default="python",
        description=(
            "Choose the preferred imputation engine for BPCA, QRILC and "
            "RF. Check the provider recorded for each route."
        ),
    )
    r_route_implementation: Literal["python", "r"] | None = Field(
        default=None,
        description=(
            "Override the reconstruction provider for methods with both "
            "engines. Omission inherits the stage preference. The route "
            "name refers to reconstruction."
        ),
    )
    s_route_implementation: Literal["python", "r"] | None = Field(
        default=None,
        description=(
            "Override the censoring provider for dual-provider methods. "
            "Omission inherits the stage preference. Verify QRILC "
            "dependencies when choosing R."
        ),
    )
    score_weights: Optional[Dict[str, float]] = Field(
        default_factory=lambda: dict(IMPUTATION_WEIGHTS),
        description=(
            "Weight masked reconstruction, distribution preservation and "
            "study-sample structure. Compare the composite ranking with "
            "error and prediction coverage."
        ),
    )
    mnar_method: Literal["Row-wise", "Column-wise", "Global", "QRILC"] = Field(
        default="QRILC",
        description=(
            "Choose the censoring or legacy special-handling method. "
            "Under role_aware, a rescue label alone cannot assign a cell "
            "to QRILC."
        ),
    )
    mnar_fraction: float = Field(
        default=0.5,
        gt=0.0,
        description=(
            "Set the multiplier for constant minimum-based fills. It does "
            "not control the masked fraction."
        ),
    )
    mar_method: Literal[
        "Auto",
        "MinProb",
        "Perseus",
        "QRILC",
        "KNN",
        "LLS",
        "BPCA",
        "Median",
        "RF",
    ] = Field(
        default="Auto",
        description=(
            "Choose Auto for a shared masked comparison or specify a "
            "reconstruction method. Perseus requires legacy_routes. Check "
            "the final delivery records for fallback."
        ),
    )
    auto_methods: Optional[
        List[
            Literal[
                "KNN",
                "Median",
                "LLS",
                "BPCA",
                "RF",
                "MinProb",
                "QRILC",
            ]
        ]
    ] = Field(
        default=None,
        min_length=1,
        description=(
            "List distinct reconstruction candidates in evaluation order. "
            "Add RF explicitly to benchmark it and budget for repeated "
            "fits."
        ),
    )

    @field_validator("auto_methods")
    @classmethod
    def validate_auto_methods(cls, values):
        """Require unique imputation candidates."""
        if values is not None and len(values) != len(set(values)):
            raise ValueError("auto_methods cannot contain duplicate methods.")
        return values

    knn_neighbors: int = Field(
        default=5,
        gt=0,
        description=(
            "Request neighboring samples for KNN. Check the available "
            "donors, overlapping observations and effective neighborhood "
            "in small blocks."
        ),
    )
    lls_neighbors: int = Field(
        default=15,
        gt=0,
        description=(
            "Request neighboring feature rows for local least squares. "
            "Check the number of eligible and complete references and "
            "whether the fit used iteration."
        ),
    )
    bpca_components: int = Field(
        default=2,
        gt=0,
        description=(
            "Set the BPCA component count. Check rank, observed coverage "
            "and held-out error before raising it."
        ),
    )
    bpca_max_iter: int = Field(
        default=100,
        gt=0,
        description=(
            "Limit BPCA updates. Review convergence and runtime together "
            "with bpca_tol."
        ),
    )
    bpca_tol: float = Field(
        default=1e-4,
        gt=0.0,
        description=(
            "Set the numerical convergence tolerance for BPCA. Compare "
            "iterations and reconstruction error when changing it."
        ),
    )
    rf_n_estimators: int = Field(
        default=100,
        gt=0,
        strict=True,
        description=(
            "Set the tree count per imputation target forest. Check "
            "prediction error against the cost of repeated fits."
        ),
    )
    rf_max_iter: int = Field(
        default=10,
        gt=0,
        strict=True,
        description=(
            "Limit RF reconstruction iterations. Inspect the stopping "
            "reason before increasing the limit."
        ),
    )
    rf_n_jobs: int = Field(
        default=1,
        gt=0,
        strict=True,
        description=(
            "Set a positive number of tree workers per RF target forest. "
            "This setting rejects -1."
        ),
    )
    sim_mask_ratio: float = Field(
        default=0.05,
        gt=0.0,
        lt=1.0,
        description=(
            "Request a fraction of observed cells to hide for candidate "
            "comparison. Report the realized mask count and its eligible "
            "denominator."
        ),
    )
    mask_strategy: Literal[
        "random", "support_aware_random", "gmm_low_abundance"
    ] = Field(
        default="random",
        description=(
            "Choose random masking, randomized masking that protects "
            "training support or a low-abundance stress test. This choice "
            "defines the validation target."
        ),
    )
    mask_seed: Optional[int] = Field(
        default=None,
        ge=0,
        le=2**32 - 1,
        description=(
            "Use one seed for the shared candidate mask. Omission "
            "inherits global_seed. Change it to evaluate sensitivity to "
            "the held-out cells."
        ),
    )
    mask_sensitivity: bool = Field(
        default=False,
        strict=True,
        description=(
            "Repeat masking and refit candidates across scenarios. "
            "Disable this extension to save time while keeping the main "
            "AUTO comparison."
        ),
    )
    mask_sensitivity_ratios: List[Annotated[float, Field(gt=0, lt=1)]] = Field(
        default_factory=lambda: [
            0.05,
            0.10,
            0.20,
            0.30,
            0.40,
            0.50,
            0.60,
            0.70,
        ],
        min_length=1,
        description=(
            "Choose distinct fractions strictly between zero and one. "
            "Inspect realized proportions, prediction coverage and "
            "unscorable settings."
        ),
    )
    mask_sensitivity_scopes: List[
        Literal["all_observed", "reconstruction_rows"]
    ] = Field(
        default_factory=lambda: ["all_observed"],
        min_length=1,
        description=(
            "Choose all observed cells or restrict the experiment to "
            "reconstruction rows. Compare denominators before combining "
            "results."
        ),
    )
    mask_sensitivity_strategies: Optional[
        List[Literal["random", "support_aware_random", "gmm_low_abundance"]]
    ] = Field(
        default=None,
        min_length=1,
        description=(
            "List distinct masking designs to compare. Omission reuses "
            "mask_strategy. Report each design separately."
        ),
    )
    mask_sensitivity_seeds: Optional[
        List[Annotated[int, Field(ge=0, le=2**32 - 1)]]
    ] = Field(
        default_factory=lambda: [37, 123, 211, 307, 401],
        min_length=1,
        description=(
            "Give distinct mask seeds for repeated scenarios. Inspect "
            "failures and rankings for each seed alongside the aggregate."
        ),
    )

    @field_validator(
        "mask_sensitivity_ratios",
        "mask_sensitivity_seeds",
        "mask_sensitivity_scopes",
        "mask_sensitivity_strategies",
    )
    @classmethod
    def unique_mask_sensitivity_values(cls, values):
        """Reject repeated values in a mask sensitivity setting."""
        if values is not None and len(values) != len(set(values)):
            raise ValueError("Mask sensitivity settings must be unique.")
        return values


class WeightSensitivityConfig(_StrictConfigModel):
    """Optional frozen-score analysis shared by the three AUTO stages."""

    enabled: bool = Field(
        default=False,
        description=(
            "Reweight saved AUTO component scores. Enable this to examine "
            "ranking stability with the original fits, folds and masks "
            "held fixed."
        ),
    )
    step: float = Field(
        default=0.01,
        ge=0.01,
        le=1.0,
        description=(
            "Choose a grid step that divides 1 evenly. A smaller step "
            "produces more combinations. Report how many grid points "
            "contributed to selection frequencies."
        ),
    )
    stages: List[Literal["correction", "imputation", "normalization"]] = Field(
        default_factory=lambda: ["correction", "imputation", "normalization"],
        min_length=1,
        description=(
            "List distinct AUTO stages to reweight. Only stages with "
            "usable score tables can contribute. The main pipeline still "
            "runs its usual stages."
        ),
    )

    @field_validator("step")
    @classmethod
    def evenly_spaced_step(cls, step: float) -> float:
        """Require a grid step that divides the unit simplex into equal
        intervals.
        """
        from math import isclose

        if not isclose(round(1.0 / step) * step, 1.0, rel_tol=0, abs_tol=1e-10):
            raise ValueError(
                "WeightSensitivity.step must divide 1 (for example 0.01 or "
                "0.02)."
            )
        return step

    @field_validator("stages")
    @classmethod
    def unique_stages(cls, stages: List[str]) -> List[str]:
        """Reject repeated stage names in the sensitivity analysis selection."""
        if len(stages) != len(set(stages)):
            raise ValueError("WeightSensitivity stages must be unique.")
        return stages


class PipelineConfig(_StrictConfigModel):
    """Master Pipeline Configuration Root mapping to TOML sections."""

    Dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    QualityAssessor: QualityAssessorConfig = Field(
        default_factory=QualityAssessorConfig
    )
    FeatureFilter: FeatureFilterConfig = Field(
        default_factory=FeatureFilterConfig
    )
    SignalCorrector: SignalCorrectorConfig = Field(
        default_factory=SignalCorrectorConfig
    )
    DataNormalizer: DataNormalizerConfig = Field(
        default_factory=DataNormalizerConfig
    )
    MissingValueImputer: MissingValueImputerConfig = Field(
        default_factory=MissingValueImputerConfig
    )
    WeightSensitivity: WeightSensitivityConfig = Field(
        default_factory=WeightSensitivityConfig
    )

    @model_validator(mode="after")
    def configure_joint_tests(self):
        """Select the paired Subject profile for joint-policy pipelines."""
        if (
            self.MissingValueImputer.imputation_policy == "joint_tests"
            and not self.FeatureFilter.joint_test_routing
        ):
            self.FeatureFilter = FeatureFilterConfig.model_validate(
                {**self.FeatureFilter.model_dump(), "joint_test_routing": True}
            )
        return self
