# 1 Native Python API — pi-metaboqc 1.6.0

This reference describes the composition-based Python API implemented in pi-metaboqc 1.6.0. For a guided workflow with stage-by-stage dashboards, start with the [interactive tutorial](../examples/tutorial.ipynb). The packaged configuration is available as [primary settings](../src/pimqc/resources/demo/pipeline_parameters.toml), [advanced method settings](../src/pimqc/resources/demo/pipeline_parameters.advanced.toml) and a [standalone JSON equivalent](../src/pimqc/resources/demo/pipeline_parameters.json).

Contents

- [1.1 Workflow and module responsibilities](#11-workflow-and-module-responsibilities)
- [1.2 Dataset API](#12-dataset-api)
- [1.3 Configuration API](#13-configuration-api)
- [1.4 Processing API](#14-processing-api)
- [1.5 Result and audit API](#15-result-and-audit-api)
- [1.6 Pipeline API](#16-pipeline-api)
- [1.7 Plotting API](#17-plotting-api)
- [1.8 Serialization API](#18-serialization-api)
- [1.9 Reporting API](#19-reporting-api)
- [1.10 Integration boundaries](#110-integration-boundaries)
- [1.11 Frozen scorecards and weight sensitivity](#111-frozen-scorecards-and-weight-sensitivity)
- [1.12 Correction observation support and stable dispersion](#112-correction-observation-support-and-stable-dispersion)
- [1.13 Explicit Full fitting without validation workloads](#113-explicit-full-fitting-without-validation-workloads)

## 1.1 Workflow and module responsibilities

### 1.1.1 Scientific workflow

The standard pipeline performs dataset construction → sample missingness filtering → feature missingness classification/filtering → signal correction → feature quality filtering → imputation → normalization. Quality assessment (QA) observes the raw dataset and subsequent feature-processing checkpoints, including every selected correction stage. QA does not replace the intensity matrix.

Sample and feature missingness are separate execution boundaries with independent audits. They share the user-facing `02_MV_Filtered` directory and one combined missingness dashboard. Feature quality filtering remains a separate stage after correction; it uses the original feature missingness tracking to preserve R-route/S-route assignments and retention history. R-route means reconstruction route, not the R programming language. S-route means special-handling route for features retained through group-pattern or low-intensity QC rescue. These operational categories do not identify statistical missingness mechanisms.

```text
MetaboDataset
  intensity + sample_metadata + feature_metadata + schema + context
       |
       v
processing stage -> StageResult
                     |-- data: dataset, diagnostic object, or dataset mapping
                     `-- audit: typed AuditPayload
                                  |-- metrics / decisions / tracking
                                  `-- plot_payload: detached rendering inputs
```

Scientific calculations belong to processing/statistics modules. Plotters consume recorded payloads; reports consume recorded metrics, stage figures, and audit-backed comparison figures. Artifact serialization persists datasets, audits, or plot payloads independently of the live processor.

### 1.1.2 Import surfaces

| Module | Responsibility and principal exports |
| --- | --- |
| `pimqc` | Dataset types, builder, processing classes, `StageResult`, `PipelineResult`, `run_pipeline`, `run_weight_sensitivity`, `__version__` |
| `pimqc.core` | `MetaboDataset`, `DatasetSchema`, `ProcessingContext`, `SampleRoleLabels`, `DatasetProcessor` |
| `pimqc.dataset` | `MetaboDatasetBuilder`, `build_dataset` |
| `pimqc.config` | `PipelineConfig`, section models, `validate_pipeline_params`, `resolve_stage_config` |
| `pimqc.io` | `load_pipeline_config`, `pipeline_config_paths`, `ensure_directory`, `dir_tree`, `read_project_tables`, `read_msdial`, `read_xcms`, `read_mzmine`, `UpstreamFeatureTable` |
| `pimqc.processing` | `StageResult`, typed audits, processing classes and stage utilities |
| `pimqc.processing.assessment` | `QualityAssessor`, `AssessmentDiagnostics` |
| `pimqc.plotting` | Payload types, `BasePlotter`, snapshot helpers |
| `pimqc.serialization` | Typed artifact readers/writers, manifests, validators and serialization errors |
| `pimqc.reporting` | `ReportInput`, `VisualAssetReporter`, `NarrativeStatsReporter` |

Stage-specific plotters are imported from `pimqc.plotting.assessment`, `filtering`, `correction`, `imputation`, and `normalization`; `DatasetPlotter` is in `pimqc.plotting.dataset`. Import `SampleFilterAuditPayload` from `pimqc.processing`, not the package root.

### 1.1.3 Runtime initialization

```python
import pimqc

pimqc.init(
    check_hardware=False,
    log_level="INFO",
    show_progress=True,
    preserve_existing_sinks=False,
)
```

`init()` explicitly configures the application runtime, including logging and progress behavior, with optional hardware diagnostics. It is not a scientific processing stage. Its defaults are `check_hardware=True`, `log_level="DEBUG"`, `show_progress=True`, and `preserve_existing_sinks=False`.

## 1.2 Dataset API

### 1.2.1 `MetaboDataset`

`MetaboDataset(intensity, sample_metadata, feature_metadata, schema=DatasetSchema(), context=ProcessingContext())` stores ordinary pandas tables; it is not a `DataFrame` subclass. Default schema/context values are independently constructed for each instance.

| Member | Contract |
| --- | --- |
| `intensity` | Feature-by-sample `DataFrame`; flat, unique, non-missing identifiers on both axes |
| `sample_metadata` | `DataFrame` indexed by the same sample IDs as `intensity.columns` |
| `feature_metadata` | `DataFrame` indexed by the same feature IDs as `intensity.index` |
| `schema` | Identifier and metadata semantics, including sample-role labels |
| `context` | Acquisition mode, reference features, random seed, stage label, and explicit log/scale state |

Construction defensively copies the tables and aligns metadata order to the intensity axes. Missing or extra metadata IDs, duplicate IDs, MultiIndex identifiers, and missing required metadata fields raise errors. The stored tables remain separate; an annotated calculation view is not the canonical data representation.

`MetaboDataset.from_tables(intensity, sample_metadata, feature_metadata=None, *, schema=None, context=None, sample_id_column=None, feature_id_column=None) -> MetaboDataset` accepts already prepared tables. If feature metadata is omitted, an empty table with the correct feature index is created. Explicit identifier-column arguments must match the corresponding schema names.

```python
from pimqc import DatasetSchema, MetaboDataset

# intensity is already feature-by-sample; metadata includes Sample Name.
dataset = MetaboDataset.from_tables(
    intensity=intensity,
    sample_metadata=metadata,
    sample_id_column="Sample Name",
    schema=DatasetSchema(biological_group=None),
)
```

This example assumes `metadata` contains `Sample Name`, `Sample Type`, `Batch`, and `Inject Order`. Use the builder below for raw-input cleanup and configured injection-order handling; `from_tables()` does not perform zero-to-missing conversion or duplicate-feature resolution.

### 1.2.2 Schema and context

| Type | Fields and defaults |
| --- | --- |
| `SampleRoleLabels` | `actual="Sample"`, `blank="Blank"`, `qc="QC"`, `additional={}` |
| `DatasetSchema` | `feature_id="Metabolite"`, `sample_id="Sample Name"`, `sample_type="Sample Type"`, `batch="Batch"`, `injection_order="Inject Order"`, `biological_group="Bio Group"`, `roles`, `sample_metadata_order=()` |
| `ProcessingContext` | `acquisition_mode="ESI+"`, `internal_standards=()`, `outlier_reference_features=()`, `global_seed=DEFAULT_RANDOM_SEED`, `pipeline_stage="Raw data"`, `is_logged=False`, `log_base="None"`, `is_scaled=False`, `scale_method="None"`, `extra_attrs={}` |

These are frozen dataclasses; collection defaults use factories. Use `dataclasses.replace()` or `dataset.with_intensity(..., context_updates=...)` to construct updated context. `extra_attrs` is for framework-neutral acquisition annotations, not a substitute for typed scientific audits.

`SampleRoleLabels.from_mapping(sample_dict)` and `.to_mapping()` translate the configuration representation. Its standard keys are `"Actual sample"`, `"Blank sample"`, and `"QC sample"`; their values are the labels found in your metadata. For example, `{"Actual sample": "Study", "Blank sample": "Blank", "QC sample": "Pool"}` identifies metadata values `Study`, `Blank`, and `Pool`.

### 1.2.3 Dataset methods and properties

| Member | Return value or behavior |
| --- | --- |
| `copy()` | Detached `MetaboDataset` copy |
| `with_intensity(intensity, *, context=None, context_updates=None, feature_metadata=None)` | New dataset aligned to replacement intensity, preserving or explicitly updating context and feature annotations |
| `to_tables()` | Tuple of detached intensity, sample-metadata, and feature-metadata tables, in that order |
| `annotated_frame()` | Temporary ordinary `DataFrame` with metadata MultiIndex columns and a settings view in `attrs`; not a cross-stage data contract |
| `settings()` | Schema/context settings dictionary used by calculations |
| `sample_ids`, `feature_ids` | Copies of ordered identifier indexes |
| `is_multi_batch`, `ordered_batches` | Batch summaries; batches ordered by their earliest injection |
| `role_sample_ids(role)` | Sample IDs for `"actual"`, `"blank"`, or `"qc"` |
| `qc_data`, `blank_data`, `actual_data` | Role-specific intensity tables |
| `valid_internal_standards`, `valid_outlier_reference_features` | Configured reference-feature IDs present in the data |
| `intensity_order_info(feature_type="IS")` | Reference intensities and injection-order information; `"ORF"` selects outlier references |
| `dataset_metrics` | Dataset composition, sample-role counts, batch distribution, and package-version metrics |

`with_intensity()` can retain subsets of existing samples/features; adding new IDs requires suitable metadata and usually a fresh `from_tables()` call. Treat stage inputs as immutable values even though the constituent pandas tables are mutable.

### 1.2.4 `MetaboDatasetBuilder` and `build_dataset`

For an exported pair of project CSVs, use [`read_project_tables`](#125-read_project_tables). For an aligned quantitative table from upstream software, use one of the three readers below. Import each assay and polarity separately. Each reader returns an `UpstreamFeatureTable` with a feature-by-injection `project_intensity` DataFrame and an injection-aligned `project_meta` DataFrame. The [input guide](input_data.md) covers file layout, identifiers and sample roles.

| Reader | Supported text profile | Acquisition identity |
|---|---|---|
| `read_msdial(path)` | Alignment matrix with an `Alignment ID` header preceded by `Class`, `Type`, and `Injection order` rows, optionally `Batch ID` | Preserve the original sample headers, type and order. Keep class and batch separate. |
| `read_xcms(path, feature_id_column="Row.names", sample_columns=None)` | XCMS/GNPS quantification table or a delimited feature matrix. Use `feature_id_column=""` for base R row names under an empty first header (e.g. MTBLS694). | For the GNPS profile, recognize raw-file headers following the feature annotations. Supply exact `sample_columns` for arbitrary acquisition names, extra annotations or a documented subset of injections. |
| `read_mzmine(path, measure="area")` | MZmine 2/3 wide CSV/TSV with `row ID` and columns ending in ` Peak area` or ` Peak height` | Strip only the selected measurement suffix and retain the original file name and extension. Select one measure per import. |

Supply `sample_metadata` as a canonical DataFrame or a CSV/TSV run sheet containing `Sample Name`. Subset a study-wide manifest to the exact injections in the export. Embedded and supplied values must agree. Unknown roles, batch and order stay missing in the tables until supported by acquisition records. A recorded single batch can be supplied for all injections. The readers preserve literal ID strings and numerical zeros. The builder applies the pipeline's zero-to-missing policy. The default intensity missing tokens are the empty field, `NA` and `N/A`; the `missing_tokens` argument accepts other documented conventions.

```python
from pimqc.io import read_mzmine

tables = read_mzmine("aligned_features.csv", sample_metadata="acquisition_manifest.tsv")
tables.write_tables("converted_case")  # publishes project_meta.csv and project_intensity.csv
dataset = tables.to_dataset()          # requires Sample Type, Batch and Inject Order
```

`to_dataset(pipeline_params=...)` uses the public dataset builder, including configured role labels and injection-order handling. R-serialized XCMS objects require an explicit R-side export, for example `xcms::featureValues(object, value="into", filled=FALSE)`, with feature and sample identities retained. The standard readers handle filtered or unfiltered text matrices as provided by the upstream tool.

`MetaboDatasetBuilder(meta_info, int_df, pipeline_params=None)` copies raw metadata/intensity tables and validates configuration. Metadata includes the configured sample-name column; intensity has feature IDs as its index and sample IDs as columns.

| Entry point | Return type | Side effects |
| --- | --- | --- |
| `builder.compute_build()` | `StageResult[MetaboDataset]` with `DatasetAuditPayload` | No exports or rendering |
| `builder.run_build(output_dir=None)` | Same result/audit contract | Optional CSV and acquisition dashboard |
| `build_dataset(meta_info, int_df, pipeline_params=None, output_dir=None)` | `MetaboDataset` | Functional wrapper around `run_build(...).data`, including optional exports/rendering |

The builder resolves duplicate features, checks sample/metadata consistency and required fields, handles injection order according to configuration, aligns the matrix, and converts explicit zero intensities to missing values. Prefer `run_build()` when you need the audit as well as the data.

```python
from pimqc import MetaboDatasetBuilder

builder = MetaboDatasetBuilder(
    meta_info=metadata,
    int_df=intensity,
    pipeline_params=params,
)
raw_result = builder.run_build(output_dir="outputs/01_Raw_Data")
raw_dataset = raw_result.data
```

With an output directory, the main artifacts are `Raw_Data_Intensity.csv` and `Global_Acquisition_Overview.svg`. Builder settings come from `pipeline_params["Dataset"]`; unlike processing constructors, the builder does not accept arbitrary dataset-field keyword overrides.

### 1.2.5 `read_project_tables`

`pimqc.io.read_project_tables(metadata_path, intensity_path, *, sample_name="Sample Name") -> tuple[pandas.DataFrame, pandas.DataFrame]` reads two UTF-8 CSV files. It returns the metadata table first and the feature-by-sample intensity matrix second. The first column of the intensity CSV contains feature IDs. The reader preserves literal identifiers such as `001` and `NA` and uses pandas missing-value inference for measurements. It rejects empty, duplicate or whitespace-padded IDs and reports sample IDs present in only one file. Each table retains its own file order until the builder aligns the samples by ID.

```python
from pimqc.io import read_project_tables, load_pipeline_config
from pimqc import MetaboDatasetBuilder

params = load_pipeline_config("pipeline_parameters.toml")

metadata, intensity = read_project_tables(
    "project_meta.csv",
    "project_intensity.csv",
)
raw_result = MetaboDatasetBuilder(metadata, intensity, params).run_build()
dataset = raw_result.data
```

When the metadata ID column has a different name, use that name for both `sample_name` and `Dataset.sample_name`. The reader rejects duplicate feature IDs. The builder converts numerical zero intensities to missing values.

## 1.3 Configuration API

### 1.3.1 Loading and validating

```python
from pimqc.io import load_pipeline_config
from pimqc.config import validate_pipeline_params

params = load_pipeline_config("pipeline_parameters.toml")
custom_params = load_pipeline_config("pipeline_parameters.toml", advanced_config="my_methods.toml")
basic_params = load_pipeline_config("pipeline_parameters.toml", advanced_config=None)
validated_params = validate_pipeline_params(params)
```

The CLI requires the primary file via `--base-config`, `--config` or `-c`. The primary TOML holds sample definitions, selection policies and AUTO candidate pools. An optional top-level `advanced_config = "pipeline_parameters.advanced.toml"` line before the first section names the companion. Its path is resolved relative to the primary file. `advanced_config="auto"` (the default) follows that declaration. An explicit path in the API or tutorial selects a companion for this run, even if the primary file has no declaration. Relative paths use the primary directory. An absolute path is used directly. Passing `advanced_config=None` loads only the primary file. `use_advanced=False` reads the primary file alone and the schema supplies omitted parameters. This can change fits in studies with customized tuning. A single-file TOML can omit `advanced_config`, and existing standalone JSON files keep their original behavior.

Each stage field has one owner in a pair. Duplicate fields, a missing declared companion or a nested `advanced_config` declaration raise an error when loading the pair. `pimqc.io.pipeline_config_paths(config_path, advanced_config="auto")` accepts the same selection and returns the resolved source paths in reading order for input hashes and copies. `validate_pipeline_params(pipeline_params)` applies the strict section and field schema to the resulting in-memory mapping. `None` returns an empty dictionary. Unknown sections and fields raise a validation error.

`PipelineConfig` and its section models expose Pydantic validation through `model_validate()` and normalized dictionaries through `model_dump()`. The accepted sections are `Dataset`, `QualityAssessor`, `FeatureFilter`, `SignalCorrector`, `MissingValueImputer`, `DataNormalizer`, and `WeightSensitivity`.

### 1.3.2 Parameter resolution

The effective priority is:

1. Non-`None` keyword overrides passed to the stage's `run_*` method.
2. Non-`None` constructor overrides.
3. The validated configuration section.
4. Built-in defaults.

`resolve_stage_config(pipeline_params, section_name, defaults, explicit_overrides=None)` merges settings without modifying input mappings and validates the resulting stage values against the Pydantic schema. Run-time overrides also undergo an allowed-key check before computation; accepted changes update the processor configuration and invalidate cached calculations.

Omitting a method means “use the resolved configuration,” not “force Auto.” A configured `norm_method="VSN"` remains VSN if the constructor omits `norm_method`; explicitly passing `norm_method="Auto"` requests selection. Omission and explicit Auto coincide when the resolved method is Auto, including the normal default configuration. Inspect the returned audit to determine what ran.

Constructor and runtime overrides are validated against the same stage schema as file configuration before execution or artifact creation. Case-insensitive method choices, including `AUTO`, are normalized consistently. Invalid thresholds, zero workers, nonpositive explicit joblib batch sizes, and nonpositive numeric SVR gamma raise an error. Direct `global_seed` overrides propagate to the returned dataset context and plot payload.

The demo configuration is an example, not a table of immutable class defaults. Some example tuning values differ from constructor defaults; use the loaded configuration and recorded audit rather than copying presumed defaults into a report.

### 1.3.3 Accepted fields

| Section | Fields |
| --- | --- |
| `Dataset` | `mode`, `sample_name`, `sample_type`, `bio_group`, `group_order`, `batch`, `inject_order`, `boundary`, `global_seed`, `internal_standard`, `outlier_ref_feat`, `resort_inject_order`, `sample_dict` |
| `QualityAssessor` | `corr_method`, `scaling_method`, `is_outlier_threshold`, `orf_outlier_threshold`, `export_individual_panels` |
| `FeatureFilter` | `joint_test_routing`, `sample_mv_tol`, `mv_global_tol`, `batch_absence_policy`, `mv_qc_tol`, `mv_group_tol`, `mnar_group_mv_tol`, `mnar_qc_mv_tol`, `mnar_intensity_pct`, `blank_qc_ratio_tol`, `qc_rsd_tol`, `rescued_qc_rsd_policy`, `missingness_diagnostics`, `missingness_diagnostic_profile`, `missingness_diagnostic_references`, `missingness_diagnostic_min_observed`, `missingness_diagnostic_ks_sim`, `missingness_diagnostic_permutations` |
| `SignalCorrector` | `implementation`, `score_weights_complete`, `score_weights_full_fallback`, `base_est`, `auto_methods`, `loess_span`, `loess_degree`, `rlsc_span_selection`, `rlsc_span_grid`, `rlsc_span_range`, `rlsc_gcv_tolerance`, `rlsc_min_qc`, `rloess_span_selection`, `rloess_span`, `rloess_iterations`, `spline_scope`, `spline_spar`, `spline_spar_range`, `rf_n_tree`, `rf_min_samples_split`, `rf_min_samples_leaf`, `rf_max_features`, `rf_bootstrap`, `rfsc_mode`, `serrf_n_tree`, `serrf_source_mode`, `serrf_corr_features`, `serrf_r_source`, `serrf_backend`, `serrf_batch_size`, `svr_kernel`, `svr_c`, `svr_epsilon`, `svr_gamma`, `ruv_k`, `ruv_control_features`, `ruv_replicate_column`, `waveica_components`, `waveica_cutoff`, `waveica_alpha`, `waveica_levels`, `waveica_spline_knots`, `waveica_max_iter`, `regression_backend`, `regression_batch_size`, `cv_folds`, `min_qc_for_correction`, `min_qc_for_oof`, `min_distinct_orders`, `svr_min_qc`, `rfsc_min_qc`, `serrf_min_qc`, `serrf_min_samples_split`, `qc_validation_strategy`, `fold_seed`, `model_seed`, `qc_reserve_boundary_anchors`, `inject_order_mode`, `n_jobs` |
| `MissingValueImputer` | `imputation_policy`, `censoring_evidence`, `completion_policy`, `candidate_completion_policy`, `completion_min_observed`, `completion_qc_pool_column`, `implementation`, `r_route_implementation`, `s_route_implementation`, `score_weights`, `mnar_method`, `mnar_fraction`, `mar_method`, `auto_methods`, `knn_neighbors`, `lls_neighbors`, `bpca_components`, `bpca_max_iter`, `bpca_tol`, `rf_n_estimators`, `rf_max_iter`, `rf_n_jobs`, `sim_mask_ratio`, `mask_strategy`, `mask_seed`, `mask_sensitivity`, `mask_sensitivity_scopes`, `mask_sensitivity_strategies`, `mask_sensitivity_ratios`, `mask_sensitivity_seeds` |
| `DataNormalizer` | `implementation`, `score_weights`, `norm_method`, `auto_methods`, `n_jobs`, `qc_pool_column` |
| `WeightSensitivity` | `enabled`, `step`, `stages` |

The three independent filters share the `FeatureFilter` section; do not create configuration sections named after their individual classes. Their constructor/run-time overrides accept only their relevant field subsets, listed below.

The table lists stored schema fields. For imputation, prefer the input aliases `r_route_method` and `s_route_method` in constructors, run-time overrides, and TOML/JSON configuration. They resolve to `mar_method` and `mnar_method`, respectively; `model_dump()` retains these historical field names for compatibility. Conflicting aliases in the same input layer are rejected. `mnar_fraction` and the filtering thresholds named `mnar_*` remain supported field names; they configure S-route handling and do not imply a missingness mechanism.

`global_seed` is configured under `Dataset`; correction, imputation, and normalization also accept it as a direct constructor/run-time override. It is not an extra field in those three TOML/JSON sections.

### 1.3.4 Method and threshold conventions

| Setting | Canonical choices or interpretation |
| --- | --- |
| QA `corr_method` | `Spearman`, `Pearson` |
| QA `scaling_method` | `Auto-scaling`, `Pareto-scaling`, `None`; applied locally for assessment |
| QA reference outlier thresholds | Float from 0 to 1 means a failing-reference ratio; integer ≥ 1 means an absolute count. `1.0` and `1` therefore have different meanings |
| Dataset `boundary` | `IQR` or `sigma` |
| Correction `base_est` | `Auto`, `QC-RLSC`, `QC-RSC`, `MetaNorm-rLOESS`, `MetaNorm-rGAM`, `MetaNorm-tGAM`, `TIGER`, `QC-RFSC`, `QC-SVR`, `SERRF`, `RUV-III`, `QC-RUV`, `WaveICA 2.0`, `Cubic spline correction` |
| Correction `rlsc_span_selection` | `fixed` or continuous trace-of-smoother `gcv`, for raw-scale QC-RLSC |
| Correction `rloess_span_selection` | `gcv` (continuous GCV, default) or `fixed`, for native Python MetaNorm-rLOESS; `rloess_span` controls fixed fits and `rloess_iterations` controls robust fitting. The public R worker route retains its original defaults. |
| Imputation `s_route_method` (stored as `mnar_method`) | `QRILC`, `Row-wise`, `Column-wise`, `Global` |
| Imputation `r_route_method` (stored as `mar_method`) | `Auto`, `KNN`, `LLS`, `BPCA`, `Median`, and `RF` (aliases `missForest`, `Random Forest`). All policies also support `MinProb` and `QRILC`. Legacy mode additionally accepts `Perseus`. |
| Normalization `norm_method` | `Auto`, `ROBUST_LOG_ONLY`, `TIC`, `Median`, `PQN`, `MDFC`, `Quantile`, `VSN` |

Method dispatch normalizes supported spellings and may record a canonical identifier such as `MEDIAN` or `QUANTILE`. Use `selected_method` for programmatic decisions and `selected_label` for display where provided.

### 1.3.5 Optional R implementations

`implementation="python"` is the default for correction, imputation, and normalization. For a method with both implementations, `"r"` selects the R adapter. A method with one implementation uses that provider under either setting, in AUTO and fixed-method runs. Configure it using the same constructor, run-time, or file precedence rules as other stage settings. A failure of the selected provider follows the stage’s existing failure policy.

AUTO assigns one provider to each candidate before evaluation. Its default correction candidates are QC-RLSC, QC-RSC, MetaNorm-rLOESS, MetaNorm-rGAM, MetaNorm-tGAM, Cubic spline correction, TIGER, QC-SVR, batch QC-RFSC, SERRF, RUV-III and WaveICA 2.0. Request QC-RUV as a fixed method or list it in `auto_methods`. It runs in Python under either preference. The default pool omits QC-RFSC when `rfsc_mode="statTarget-global"`. You can still name QC-RFSC in `auto_methods`, subject to the mode's input and fold requirements.

| Stage | Methods with an R adapter | Methods retaining Python |
|---|---|---|
| Correction | QC-RLSC (`qcrlscR`), QC-RSC (`pmp::QCRSC`), MetaNorm-rLOESS, MetaNorm-rGAM and MetaNorm-tGAM (`metanorm`), TIGER (`TIGERr`), QC-SVR (`masscleaner`), QC-RFSC (`statTarget`, batch mode by default), SERRF, RUV-III, WaveICA 2.0, Cubic spline correction (notame) | QC-RUV for fixed fits or an explicit AUTO list |
| Imputation | BPCA, QRILC, RF (missForest/ranger) | KNN, MinProb, Median, LLS |
| Normalization | VSN | ROBUST_LOG_ONLY, PQN, MDFC, TIC, Median, Quantile |

Correction and normalization keep failed R candidates in the audit while eligible candidates continue. In complete imputation, data-dependent R fitting failures are recorded per block. Missing or invalid predictions enter the same local completion rule for masked evaluation and final delivery. A missing R provider is recorded as a failed candidate in AUTO and stops a fixed R fit or a required censoring fit. Altered observations, wrong output axes and unrecognized imputation backend errors stop the comparison. `selection["requested_implementation"]` retains the request, `selection["implementation"]` identifies the selected method's actual backend, and candidate rows retain their own `implementation` and `implementation_provenance`. Imputation additionally records `s_route_implementation`, with `mnar_implementation` retained as a compatibility key. Repeated AUTO runs retain the original request even when a Python-only candidate wins.

```python
from pimqc import DataNormalizer, MissingValueImputer, SignalCorrector

# Choose only the stages for which you want original R execution.
imputed_result = MissingValueImputer(
    quality_filtered_dataset,
    pipeline_params=params,
    r_route_method="BPCA",
    s_route_method="QRILC",
    implementation="r",
).run_imputation()

normalized_result = DataNormalizer(
    imputed_result.data,
    pipeline_params=params,
    norm_method="VSN",
    implementation="r",
).run_normalization()

# Correction runs earlier in the pipeline, before quality filtering.
corrected_result = SignalCorrector(
    mv_filtered_dataset,
    pipeline_params=params,
    base_est="MetaNorm-rLOESS",
    implementation="r",
).run_signal_correction()
```

Equivalent TOML settings are:

```toml
[MissingValueImputer]
implementation = "r"
r_route_method = "BPCA"
s_route_method = "QRILC"

[DataNormalizer]
implementation = "r"
norm_method = "VSN"

[SignalCorrector]
implementation = "r"
base_est = "MetaNorm-rLOESS"
```

These choices leave the `MetaboDataset`/`StageResult`/typed Audit contract unchanged. Access provenance at `result.audit.metrics["selection"]["implementation_provenance"]`; normalization also exposes the same selection via `result.audit.selection`. Entries contain the actual R package/function, versions, available upstream source metadata, parameters, random seed/RNG kind, transformations, and warnings. No R objects are retained; existing serialization and detached plotting remain usable without R. A skipped imputation has no R invocation and therefore no fabricated execution provenance.

R calls run serially on the main Python thread. R seeds must be integers from 0 to 2,147,483,647; identical integer seeds in Python and R do not imply identical stochastic outputs. The backend restores the host R random state after execution. The imputation stage reports missing dependencies as provider errors and validates adapter inputs, output axes and original observations. Numerical failures in complete delivery are recorded with the original R reason and the actual source of each delivered value. The existing `calc_*` and `impute_by_*` helpers remain native Python computations; the selectable implementation is a processor/stage API. Quantile remains Python-only. WaveICA 2.0, RUV-III, and the pinned-source SERRF adapter are also available for explicit R correction; their requirements are detailed in [1.4.7.1](#1471-original-r-correction-adapters).

Use separate output directories when comparing Python and R runs. Imputation retains its existing method-based CSV/SVG names, and report/audit output locations are not automatic run identifiers.

For installation, the verified local versions, diagnostics, and optional tests, see the [optional R backend guide](r_backend.md). `pimqc.processing.r_backend.check_r_environment(packages=())` reports runtime/package availability without installing anything; the numerical adapter helpers are internal implementation details.

#### 1.3.5.1 Input and output scales

An original R function may perform its own centering, scaling, or generalized-log transformation. Do not pre-log data just because the selected implementation is R. The stage accepts its declared input scale and owns any adapter transformation: imputation uses `log2(x+1)` and `exp2(x)-1`; RUV-III uses the same outer pair; Metanorm rLOESS uses `log2(x)` and `exp2(x)`; VSN receives raw data and returns its intrinsic generalized-log2 output without a second log. WaveICA and SERRF receive raw data but still perform their own internal correction operations.

VSN generalized-log values are not ordinary log2 intensities and cannot be inverted with a generic `exp2(x)-1`. RUV-III may return valid log-space output whose inverse violates the stage's positive raw-intensity contract. The correction boundary converts those raw inverse values to missing and records affected cells; it does not silently recenter, clip, or substitute original measurements. Accurate dataset context is required to detect already transformed inputs. See [original R correction adapters](#1471-original-r-correction-adapters) for the method-specific input and control requirements.

#### 1.3.5.2 Default numeric-domain policies and AUTO evaluation

No additional run-time choice is required. Correction delivers positive raw intensities or missing values; imputation delivers positive reconstructed intensities while preserving observed entries; normalization retains legitimate signed log2 or VSN generalized-log coordinates. These stage-specific policies share inspection utilities but do not apply one positivity rule to every matrix.

Correction preserves feature-level route assignments and adds cell provenance in `feature_metadata["correction_missing_samples"]`, a tuple of sample IDs per feature. Existing provenance is merged. Imputation sends still-missing correction-induced cells through R-route reconstruction even on an S-route feature, leaves original missing cells on S-route features under the configured special-handling strategy, and clears consumed provenance. Normalization uses the completed values, not route labels.

`context.extra_attrs["value_scale"]` records `raw_positive`, `log2`, `log2p1`, `vsn_glog` or `centered_scaled` without changing the artifact schema. QA uses a named positive RSD view: raw intensities, `exp2` for log2, `exp2 - 1` for log2p1, or an `exp2` diagnostic view for VSN. The VSN view is **not an inverse to original intensities**; centered/scaled input has no intensity RSD. Per-feature stable rescaling avoids overflow without changing CV; no epsilon clipping is used.

AUTO evaluates production-policy outputs, independently of Python–R kernel comparison. Shared input support and planned metric weights prevent a candidate from gaining weight by losing observations or diagnostics. Failed candidates retain their reasons and domain diagnostics. Nonconverged native VSN is excluded from AUTO; an explicitly requested finite VSN result remains available with degraded status. Missing dependencies, invalid shapes and model-fitting failures remain errors rather than automatic backend substitutions.

## 1.4 Processing API

### 1.4.1 Stage lifecycle

Recommended entry points are the named `run_*` methods below. They return `StageResult` and follow compute → export → render. With `output_dir=None`, they compute scientific output and audits, including stored plotting diagnostics, without exporting files or drawing figures. Supplying an output directory enables CSV/figure output; it does not automatically create serialized dataset/audit artifacts.

Individual stage runners defer directory creation until computation succeeds. A skipped stage can still export a valid table, but should not render an empty dashboard. The complete pipeline creates its root output directory before running stages, so failure does not imply that no directory exists.

The public build, QA, filtering, correction, imputation, normalization, and pipeline run entry points use execution-time logging. The current decorator logs successful calls only when elapsed time exceeds one second; it includes export/render time when enabled. Timing is not a universal `audit.execution_time` field, and direct compute helpers do not promise the same timing log.

### 1.4.2 `QualityAssessor`

Constructor: `QualityAssessor(data, pipeline_params=None, corr_method=None, scaling_method=None, is_outlier_threshold=None, orf_outlier_threshold=None)`.

| Method | Return type |
| --- | --- |
| `compute_assessment()` | `StageResult[AssessmentDiagnostics]` |
| `run_assessment(output_dir=None, legend_mode="external", context_updates=None, **runtime_overrides)` | Same result, with optional diagnostic exports/rendering |

The four constructor settings are also accepted as run-time overrides. `context_updates` supplies `ProcessingContext` field updates for the assessment input. By default each stage saves the QA dashboard, available reference charts and sample diagnostics. Set `export_individual_panels = true` in `[QualityAssessor]` or pass `export_individual_panels=True` to `run_assessment` to also save the standalone panels. `legend_mode` supports `external` and `local` for these panels.

```python
from pimqc import QualityAssessor

qa_result = QualityAssessor(
    raw_dataset,
    pipeline_params=params,
).run_assessment()
qa_diagnostics = qa_result.data
qa_audit = qa_result.audit
```

`AssessmentDiagnostics` contains correlation, PCA, RSD, reference-feature evaluation, and outlier results. It is not a processed dataset; continue processing with the input `MetaboDataset`. An empty dataset produces a skipped QA audit. See [1.5](#15-result-and-audit-api) for audit fields and [1.7](#17-plotting-api) for rendering without recalculation.

### 1.4.3 `SampleMissingValueFilter`

Constructor: `SampleMissingValueFilter(data, pipeline_params=None, *, sample_mv_tol=None)`.

| Method | Return type |
| --- | --- |
| `filter_samples_by_missingness()` | `StageResult[MetaboDataset]` |
| `run_filter_samples_by_missingness(output_dir=None, **runtime_overrides)` | Same result, with optional CSV exports |

Only `sample_mv_tol` is an allowed run-time override. This action screens pooled-QC and actual samples by sample-level missingness, preserving Blank and other non-target roles. Its `SampleFilterAuditPayload` contains sample tracking, dropped sample IDs, execution status, and counts. It never produces a standalone single-brick dashboard; its sample diagnostic is incorporated into the feature MV dashboard when the result is explicitly supplied.

### 1.4.4 `FeatureMissingValueFilter`

The `batch_absence_policy` setting uses the post-sample-filter QC and study
injections in each analytical batch. With `"exclude"`, a feature having zero
detections across both roles in any evaluable batch leaves the primary analysis
before the group and QC rescue decisions. The distributed cross-batch examples
select this policy. The library default `"flag"` records the same evidence and
preserves the existing group and QC eligibility rules for earlier configurations.
Blank injections supply no detection evidence. A batch with no analytical
injections left has zero denominators and is listed as unevaluable in the audit.
The feature tracking CSV records the absent batches, action and per-role counts.
When there are zero-detection cases, `Batch_Absence_Evidence.csv` gives one row
per feature and affected batch with QC and study detection counts and denominators.

Constructor: `FeatureMissingValueFilter(data, pipeline_params=None, *, sample_result=None, mv_global_tol=None, mv_group_tol=None, mv_qc_tol=None, mnar_group_mv_tol=None, mnar_qc_mv_tol=None, mnar_intensity_pct=None, joint_test_routing=None, ...)`.

| Method | Return type |
| --- | --- |
| `filter_features_by_missingness(*, sample_result=None)` | `StageResult[MetaboDataset]` |
| `run_filter_features_by_missingness(output_dir=None, *, sample_result=None, **runtime_overrides)` | Same result, with optional CSV exports and combined MV dashboard |

The six threshold fields are also allowed run-time overrides. `sample_result` is explicit provenance, not an instruction to run sample filtering again. The input `data` should be the corresponding sample-filtered dataset if that step was executed.

```python
from pimqc import FeatureMissingValueFilter, SampleMissingValueFilter

sample_result = SampleMissingValueFilter(
    raw_dataset,
    pipeline_params=params,
).run_filter_samples_by_missingness(output_dir="outputs/02_MV_Filtered")

feature_mv_result = FeatureMissingValueFilter(
    sample_result.data,
    pipeline_params=params,
    sample_result=sample_result,
).run_filter_features_by_missingness(output_dir="outputs/02_MV_Filtered")
mv_filtered_dataset = feature_mv_result.data
```

Features are assessed using global, QC, and available biological-group missingness, then assigned to R-route or S-route or excluded. R-route retains features meeting the baseline missingness limits. S-route retains features through a group-pattern rule or low-intensity QC rescue. Canonical labels travel in `result.data.feature_metadata["imputation_route"]` as `R-route` or `S-route`; the parallel historical `missingness_type` column retains `MAR`/`MNAR` solely for compatibility. The full retention history is in `result.audit.feature_tracking`, whose `Stage1_Status` records current route labels and any group/QC rescue detail.

Optional distribution diagnostics are controlled by `missingness_diagnostics`,
which defaults to `false`. In the `metabimpute_legacy` profile, the
truncated-normal KS and Cucconi tests use Subject observations only, retain the
MetabImpute missingness-correlation prescreen, and apply a separate BH correction
for each test. The Python compatibility profile uses a matrix-wide
normal reference for KS, a feature-specific deterministic grid for Cucconi, and
R-compatible resampling in input feature order. In Cucconi, the missing
positions in the original target vector receive the final ranks, as in `nonpar`.
The package-style label and its source are recorded separately for each test.
On the two-decimal missing fractions used by the R package, a rounded zero
gives `NONE`, at least 0.80 gives `EX`, and a prescreened feature at or above
0.60 gives `MNAR` through the missingness rule. Other missing features receive
`MCAR` if they fail the correlation prescreen, or `MAR`/`MNAR` according to
BH-adjusted rejection/nonrejection if a test completes. The configured minimum
observed count still applies before testing. KS uses the truncated-normal
likelihood with a Python optimizer, so numerical equality to R is not assumed.
The primary evidence field distinguishes rejection of both
specified references, rejection of neither, and disagreement. It also records
ineligible cases and complete Subject observations. The historical hypothesis
column remains available for historical exports. The quality group follows the
coverage rules. The default `role_aware` imputation policy does not use these
diagnostic labels. With the experimental `joint_test_routing=true` path each retained feature carries
`subject_test_group`, both test statuses, and their q values into Step 05.

The dashboard and feature audit keep **QC missingness** and
**group-specific missingness** as separate, potentially simultaneous
annotations. They describe the operational threshold and rescue evidence for
each feature, independently of the Subject-only distribution diagnostics.

Running without `sample_result` is supported: metrics record `sample_filter_status="not_run"` and the dashboard omits the sample-filter panel. Without biological groups, group-specific routes/panels are unavailable. Each input feature has a `quality_route` in the feature tracking table (R-route, S-route or INVALID). Retained features carry this field in their metadata. With a complete matrix the feature MV screen is marked skipped and every feature receives the regular R-route quality checks. A complete target requires no imputation. The quality filter reads `quality_route` first and accepts the historical route columns for existing datasets.

The shared directory contains the sample and feature tracking CSVs and `Filtered_Data_MV_Features.csv`. The sample-filtered matrix is saved as `Filtered_Data_High-MV_Samples.csv`. In the standard stage layout, a byte-identical copy is omitted when `01_Raw_Data/Raw_Data_Intensity.csv` already supplies that matrix. Sample decisions remain in `Filtering_Tracking_High-MV_Samples.csv`. For the paired Subject tests, the feature tracking CSV records each input feature’s prescreen decision, test status and reason, reference parameters, requested and completed simulations, statistic, p value and BH q value. The cross-tabulation of quality routes and paired outcomes, including excluded features, is available in `result.audit.tables["subject_test_summary"]` and `Subject_Test_Summary.csv`. Both diagnostic profiles export their individual test records in `Missingness_Distribution_Diagnostics.csv`.

### 1.4.5 `FeatureQualityFilter`

`Quality_Filtering_Summary.csv` counts mutually exclusive retained, Blank/QC
excluded and QC-RSD excluded features by route. Its final row counts the features
entering this stage. Both routes undergo background screening when Blank and QC
measurements are available. The rescued-feature precision policy applies to the
subsequent QC-RSD check.

Constructor: `FeatureQualityFilter(data, pipeline_params=None, *, missingness_metadata=None, qc_rsd_tol=None, blank_qc_ratio_tol=None, rescued_qc_rsd_policy=None, joint_test_routing=None)`.

| Method | Return type |
| --- | --- |
| `filter_features_by_quality(*, missingness_metadata=None, idx_mar=None, idx_mnar=None, missingness_tracking=None)` | `StageResult[MetaboDataset]` |
| `run_filter_features_by_quality(output_dir=None, *, missingness_metadata=None, idx_mar=None, idx_mnar=None, **runtime_overrides)` | Same result, with optional CSV exports and quality dashboard |

Allowed run-time overrides are `qc_rsd_tol`, `blank_qc_ratio_tol`, `rescued_qc_rsd_policy`, and `joint_test_routing`. Supply `missingness_metadata` as a Series or DataFrame containing recognized R-route/S-route labels; the preferred column is `quality_route`; supported historical columns include `imputation_route`, `Stage1_Status`, and the legacy `missingness_type` column. Historical MAR/MNAR values remain accepted as route aliases. Prefer the complete feature MV audit table, which retains previously excluded features as well as retained labels.

```python
from pimqc import FeatureQualityFilter

# corrected_dataset is the selected output of signal correction.
quality_result = FeatureQualityFilter(
    corrected_dataset,
    pipeline_params=params,
    missingness_metadata=feature_mv_result.audit.feature_tracking,
).run_filter_features_by_quality(output_dir="outputs/04_Quality_Filtered")
quality_filtered_dataset = quality_result.data
```

Both quality groups undergo the Blank/QC check when blanks are available. The tutorial sets `rescued_qc_rsd_policy="evaluate"` to apply the QC-RSD threshold to every evaluable feature, independently of the Subject distribution diagnostics. Rescued features passing the blank check with undefined QC precision carry `precision_unverified`. Choose `"exempt"` to exempt S-route features. Omission preserves the historical behavior, with evaluation in the joint-test preset and exemption otherwise. Without recognized route labels, the stage runs in `quality_only` mode using the Blank/QC and QC-RSD checks for all eligible features; it does not silently rerun feature routing. Explicit `idx_mar`/`idx_mnar` are retained lower-level API names for R-route/S-route indices but do not reconstruct the complete retention history. Audit tables additionally expose the descriptive aliases `idx_r_route` and `idx_s_route`.

`missingness_tracking` is a compute-method argument, not a supported keyword for `run_filter_features_by_quality()`. For a run lifecycle, pass full tracking through `missingness_metadata` instead.

### 1.4.6 `FilteringOrchestrator` and `FilteringRunResult`

`FilteringOrchestrator(data, pipeline_params=None)` manages hand-offs between the three filters without merging their audits.

| Method | Arguments after `self` | Behavior |
| --- | --- | --- |
| `run_missingness` | `*, output_dir=None, sample_overrides=None, feature_overrides=None` | Runs sample then feature missingness into one directory |
| `run_quality` | `data=None, *, output_dir=None, quality_overrides=None` | Uses saved full MV tracking when available; accepts corrected input data |
| `run` | `*, quality_data=None, missingness_output_dir=None, quality_output_dir=None, sample_overrides=None, feature_overrides=None, quality_overrides=None` | Runs the three filters sequentially; does not execute correction |

Each returns a `FilteringRunResult` with optional `sample_result`, `feature_result`, and `quality_result` fields. `missingness_metadata` returns a copy of retained feature metadata; `missingness_tracking` returns a copy of the full feature MV audit table. Both return `None` if no feature result exists. There is no generic `.data` property on `FilteringRunResult`; select the named result you need.

For the full scientific order, call `run_missingness()`, run correction on `.feature_result.data`, and then call `run_quality(data=corrected_dataset)`. Calling `run_quality()` first is supported and selects `quality_only` behavior.

### 1.4.7 `SignalCorrector`

`SignalCorrector(data, pipeline_params=None, ...)` accepts direct overrides for the [correction fields](#133-accepted-fields) except `qc_validation_strategy`. Set that field in `pipeline_params["SignalCorrector"]` or pass it to `run_signal_correction()`. The constructor also accepts `global_seed` and the three legacy spline aliases listed below. An omitted override leaves the configured value in place. The default implementation is `"python"`.

`run_signal_correction(output_dir=None, **runtime_overrides) -> StageResult[dict[str, MetaboDataset]]` accepts the canonical correction fields and `global_seed`. Run-time overrides also resolve the legacy spline aliases to their canonical names. The result contains an ordered mapping of the selected method's stages. For AUTO, inspect `correction_result.audit.candidate_results` for candidate diagnostics.

```python
from pimqc import SignalCorrector

correction_result = SignalCorrector(
    mv_filtered_dataset,
    pipeline_params=params,
    base_est="QC-RLSC",
).run_signal_correction(qc_validation_strategy="random")
corrected_stages = correction_result.data
corrected_dataset = list(corrected_stages.values())[-1]
```

QC-based correction can produce `Intra-batch corrected` and, when applicable, `Inter-batch corrected` datasets. Global-method outputs use labels such as `SERRF`, `RUV-III`, or `WaveICA 2.0`. Select the last output for downstream quality filtering; assess each output separately when comparing correction stages.

`base_est="QC-RLSC"` selects the ordinary raw-scale QC-RLSC procedure exposed by `qcrlscR::qc.rlsc` on the R backend. The adapter stably sorts each batch by injection order because `qcrlscR` uses row position as its coordinate, and maps results back to the caller's columns. Blank rows retained in the ordered sequence are non-QC observations: they do not enter the LOESS fit or QC centering, and their original values are restored afterward. Boundary Blanks may be removed from an incompatible fitting domain under the common Blank policy. `statTarget` 1.40.0 does not contain QCRLSC.

`base_est="MetaNorm-rLOESS"` is a separate method with Python and R implementations. Its native Python path logs positive intensities with `log2`, fits quadratic robust LOESS within each batch, restores residuals to the reference log-mean, and returns `exp2` intensities. It uses a NumPy implementation of one-dimensional interpolated LOESS with `rloess_span_selection="gcv"`, `rloess_span=0.75` for fixed-span fits, and `rloess_iterations=4` (including the initial fit).

Native MetaNorm-rLOESS refits span selection and robust weights using training QCs inside each shared validation fold; held-out QC responses do not determine the restoring mean. It uses six-MAD bisquare reweighting, a column-scaled SVD pseudoinverse for locally rank-deficient fits, and cubic Hermite interpolation. The GCV trace comes from the initial fit. Each trial uses `min(n, floor(n * span + 1e-5))` neighbours for `n` training QCs. Trials share cached fits only within a single feature, batch and training set. Unsupported extrapolation and failed fits remain unavailable, with coverage reported; Full predictions never replace missing OOF predictions. The public R route calls the original `metanorm::metanormWorker`; the shared pi-metaboqc runner supplies an adapter-level OOF extension by refitting that worker on each training-QC subset and predicting the held-out QCs. This is not an upstream OOF API, but it uses the same explicit fold plan as the Python route.

`MetaNorm-rGAM`, `MetaNorm-tGAM`, and `TIGER` accept `implementation="python"` or `"r"` as explicit correction methods. All three enter the default AUTO pool. Both routes use the shared feature-by-batch support, Blank handling, Full fit, and held-out QC evaluation. The MetaNorm routes use the QC-only batchwise worker profile and restore the observed non-Blank log-scale mean. The native rGAM uses a thin-plate basis and a robust Gaussian REML fit. Native tGAM estimates the Student-t scale, degrees of freedom and smoothing parameter for each feature and batch by Laplace REML. It uses NumPy and SciPy, starts in the column-scaled spline coordinates used by mgcv, and records the outer optimizer status in the Full-fit diagnostics. The original MetaNorm batchwise basis rule requires at least four observed training QCs. Native TIGER uses a compiled bootstrap CART ensemble with TIGER's QC target, correlation-based predictors, tuning grid, and internal validation. Its random stream and forest implementation differ from R randomForest.

Python AUTO checks the least-supported batch against each candidate’s requirements. When that batch contains exactly three QCs, AUTO sets the shared Full-training minimum and the QC-SVR, batch QC-RFSC and SERRF training minima to three. The two batch forests use a node split minimum of two. TIGER can also fit three-QC batches when each feature has at least five other features with finite correlations in both training QCs and biological samples. Both MetaNorm GAM methods are skipped when any batch has fewer than four QCs. Each feature must still have three originally observed positive QCs at distinct injection orders. RUV-III and QC-RUV check replicate support and rank for `ruv_k` in each training fit, using all eligible features when the declared IS/ORF pool is insufficient. AUTO uses one Full-only comparison when the least-supported batch misses the OOF threshold. Full-only scores describe the fitted QC samples.

Omit `auto_methods` to use the built-in pool, or supply a list to restrict candidates. Explicit QC floors and forest settings take precedence. For example, `svr_min_qc = 4` excludes QC-SVR from a three-QC AUTO comparison. The selection audit records `effective_qc_fit_options`, exclusions from the configured pool (`disabled_candidates`), insufficient input support (`skipped_candidates`), and fitting errors (`failed_candidates`). Fixed-method Python fits and the R adapters default to four training QCs. To opt into a three-QC fixed-method Python fit, set the shared `min_qc_for_correction` and the applicable `svr_min_qc`, `rfsc_min_qc` or `serrf_min_qc` to three. Batch QC-RFSC also needs `rf_min_samples_split` of two or three and `rf_min_samples_leaf = 1`. SERRF needs `serrf_min_samples_split` of two or three. Global QC-RFSC uses the pooled training set.

Native MetaNorm-rLOESS runs in one isolated worker process; `n_jobs` does not make these fits multithreaded. A worker failure ends the candidate without retrying in R. GCV searches spans from 0.05 through 0.95. Smaller trial windows inform the search, but a final fit requires at least five neighbours, positive residual degrees of freedom and local support. This requires at least six finite training QCs for GCV. If the selected trial is inadmissible, the adapter repeats GCV on the feasible span interval and records `restricted_search`. A fixed span is never enlarged. Even larger QC counts do not guarantee estimability after robust reweighting or fold splitting. The original R worker has its own fit diagnostics and limitations, which must be reported separately.

Cubic spline correction participates in default AUTO. Set `base_est="Cubic spline correction"` in `[SignalCorrector]` for a fixed fit, or include the canonical name in an explicit `auto_methods` list. Choose `implementation="python"` for the SciPy reconstruction or `implementation="r"` to call the cubic smoothing spline in notame 1.4.0 through rpy2. The default scope, `spline_scope="global"`, uses the original numeric injection orders across the acquisition, preserving gaps between injections. If different batches reuse the same observed injection position, AUTO skips the global spline and records the reason. Use `spline_scope="batch"` to fit and center each batch independently on local coordinates. Both scopes return a single `Cubic spline corrected` dataset. [Pinned notame source](https://github.com/bioc/notame/blob/d4e59e4937a1bac857e58ff2216b8186bc36d54b/R/drift_correction.R#L6-L29)

Earlier configurations can use `base_est="notame-spline"` and the options `notame_spline_scope`, `notame_spar` and `notame_spar_range`. The public result also accepts the earlier key `notame-spline corrected` for lookup.

The spline uses every distinct training QC order as a knot. GCV selects `spar` within `spline_spar_range=[0.5, 1.5]` by default. Set `spline_spar` for a fixed fit. The correction subtracts the predicted drift from the natural-log intensity and adds the mean log intensity of the training QCs. It extrapolates linearly at both ends of the QC interval. π-MetaboQC keeps Blank values and input gaps, requires four distinct observed training QC orders, and repeats fitting, smoothing selection and centering for each shared held-out fold. For global fits, the four positions can span several batches. In batch scope, every batch must contain at least four QCs for entry to AUTO. Scores use the common input-supported cells and fold assignment, including the shared Full-only fallback when the least-supported batch lacks OOF evidence. [R smoothing-spline reference](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/smooth.spline.html)

The public `compare_cubic_spline_full` helper measures both production Full fits on the same dataset with the same spline options. Each result stores the corrected matrix, timing, QC support, and provider provenance. The timer covers preparation, fitting, prediction and restoration. Initialize the R backend and install the reference notame package before calling it.

```python
from pimqc import compare_cubic_spline_full

fits = compare_cubic_spline_full(dataset, spline_scope="global", spline_spar=0.8)
python_matrix, r_matrix = fits["python"].frame, fits["r"].frame
full_seconds = {backend: result.seconds for backend, result in fits.items()}
```

Native SERRF fits per batch, intersects QC and biological-sample correlation rankings, standardizes predictors within each role, and performs role-specific cross-batch alignment. QC validation refits predictor selection, scaling and forests inside each fold; biological-cohort statistics remain transductive and are not a prediction model for a new cohort. The low-level `SERRFCorrector.fit_transform` no longer accepts a precomputed pooled `corr_mat`: that matrix cannot represent batch/fold-specific fitting. Native diagnostics distinguish full and fold fits, unavailable predictors, unsupported fits, invalid denominators and OOF coverage. Nonpositive or nonfinite prediction denominators produce missing full-output values; invalid held-out QC predictions remain unavailable rather than substituting training or original values. The same final correction-domain policy applies to both backends, while any repairs internal to the original R function remain separately documented.

Python QC-RFSC (both batch and global modes) and SERRF parallelize across features with joblib. Each sklearn forest uses one thread. Both share the same regression forest as RF imputation. On scikit-learn 1.8.0 its dense, finite, single-response path calls sklearn's compiled tree builder directly, with the same tree seeds, bootstrap counts and prediction order as the public estimator. Other sklearn versions and model configurations use the public estimator. `n_jobs` is the overall worker budget, capped by the number of features. `regression_backend` / `serrf_backend` and their `*_batch_size` settings control feature dispatch. RFSC reserves tree-seed streams in feature order before dispatch. SERRF prepares shared Full/fold inputs once before worker execution. Full/OOF timing fields report phase wall time. Worker times are cumulative.

Correction AUTO uses the [registered candidates](#135-optional-r-implementations). With shared out-of-fold (OOF) evidence, it weights Full QC performance, held-out QC gain, Full/OOF consistency and study-sample structure at **4:2:2:2**. The Full-only fallback weights QC performance and study-sample structure at **4:2**. Each profile is normalized independently. Components unsupported by the common input are omitted for every candidate. An individual candidate's failure cannot remove a planned component's weight.

QC-RSC takes raw intensities. The R backend calls `pmp::QCRSC` with `spar=0`, `log=TRUE`, `minQC=5`, `qc_label="QC"` and `spar_lim=c(-1.5, 1.5)`. For each feature and batch, both backends fit a generalized-log cubic smoothing spline on training QCs. Ordinary leave-one-out cross-validation (LOOCV) selects the smoothing parameter, as in `stats::smooth.spline(cv=TRUE)`. The independent Python solver records the reported `spar` and the value actually used for prediction, `fitted_spar`. Near interpolation, rounding can lead to different minima. The separate Cubic spline correction method retains its own smoothing settings.

The Full scale anchor is the feature median across positive, finite non-Blank measurements from all batches, including study samples. The correction divides each intensity by the ratio of its fitted baseline to this median. Blank columns are restored unchanged. Outer OOF validation uses the shared folds. It withholds the target QC intensities from both fitting and the median while retaining their injection coordinates for prediction. The R adapter obtains the unscaled curve from pmp's `QC_fit`. Internal LOOCV selects a smoothing parameter within each training set and does not supply the outer validation scores.

QC-RSC requires at least five QCs in each batch for a Full fit. Each feature–batch fit also needs five observed positive training QCs at four or more distinct injection positions. Inadequate feature support or an invalid baseline leaves the correction unavailable. The common delivery policy may retain raw values in blocks excluded before evaluation. Such values do not count as successful predictions.

QC-RFSC has two fitting modes. The default `rfsc_mode="batch"` is the pi-metaboqc production implementation: it fits each batch separately, performs the common inter-batch alignment, preserves Blank values, and supports the shared OOF wrapper. `rfsc_mode="statTarget-global"` is a strict reference to statTarget's global `REGfit`: it sorts the complete sequence once, uses ordered sample positions as the predictor, and requires QC at both sequence endpoints. The common runner can refit this worker on explicit training-QC subsets for adapter-level OOF evidence; statTarget itself does not expose an OOF API. The default AUTO pool uses batch QC-RFSC. To evaluate global QC-RFSC, request a fixed fit or explicitly include `"QC-RFSC"` in `auto_methods`. Verify endpoint support again for each training fold.

Full outputs supply the delivered matrix and Full performance metrics. AUTO first checks the input for shared OOF evidence, including at least one eligible held-out gain unit in every batch. If that check fails, all candidates use Full-only scoring. If the shared plan would leave fewer than five training QCs in a QC-RSC batch and fold, AUTO skips QC-RSC in a mixed comparison. When QC-RSC is the sole available candidate with sufficient Full support, AUTO warns and uses the Full fallback. Both OOF scores then remain unset. Once an OOF comparison starts, a candidate without usable shared-fold predictions remains in the audit and cannot win. Check `validation`, `evaluation_basis`, OOF coverage and `oof_support` when interpreting results.

The candidate comparison dashboard places final Full-model QC-RSD and bounded D-ratio distributions side by side. Each box shows the observed metric across supported features. The AUTO scorecard gives the corresponding transformed components and places OOF consistency before sample-structure preservation. The selected-method dashboard marks the delivered Full fit and shows progression through its correction stages. Detailed paired Full/OOF evidence is available in `Correction_OOF_Consistency.csv` and `Correction_OOF_Features.csv`.

Set `implementation="r"` together with `base_est="MetaNorm-rLOESS"` to call the exported `metanorm::metanormWorker` through `rpy2`. The wrapper calls the worker sequentially because upstream `metanorm()` starts a PSOCK cluster even with one CPU. It uses `log2 → rLOESS → exp2`, QC-only fitting, per-batch GCV, and `keepScale=TRUE`, without pseudocounts or extra batch alignment. The production support adapter excludes Blank columns from the worker and restores original Blank values. Common unsupported feature–batch blocks retain raw values and are excluded from evaluation; method-specific fit failures on otherwise eligible blocks remain unavailable. The worker requires at least four distinct finite QC injection orders and cannot extrapolate beyond the valid-QC range. Its Full diagnostics remain available. When explicit shared folds are requested, the pi-metaboqc runner repeats the worker on training-QC subsets and records held-out predictions as adapter-level OOF evidence; the upstream function remains Full-oriented, while the public adapter follows the same OOF eligibility contract as the Python route. Python `rloess_*` settings and `cv_folds` do not alter the original R worker's fitting defaults.

For `base_est="QC-SVR", implementation="r"`, the adapter constructs `massdataset::create_mass_dataset` and calls `masscleaner::normalize_data(method="svr")`. A temporary KNN-completed matrix satisfies that interface; only originally observed training-QC values may become training labels, and original missing positions and Blank values are restored. Full and shared-fold OOF calls use the same adapter. The original interface fixes the e1071 settings (`kernel="radial"`, cost 1, gamma 1, epsilon 0.1); unsupported overrides are rejected rather than silently ignored.

AUTO records candidate execution errors in `audit.metrics["selection"]["failed_candidates"]` and continues evaluating alternatives. Computed candidates lacking required selection evidence remain in `audit.metrics["selection"]["candidate_results"]` with `status="ineligible"` and validation details. Selection raises an error if every candidate fails or no candidate is eligible; an explicit fixed-method execution error is propagated. The selected `validation` passport reports OOF availability, requested/effective folds, QC-value coverage, and the evaluation basis. A descriptive full-model fallback is not labeled as cross-validation. Global-model QC RSD is not independent validation. Reusing an AUTO processor retains the AUTO request.

#### 1.4.7.1 Original R correction adapters

The R SERRF adapter applies an NA-safe indexing fix (`runtime_fixes`) in memory and records the per-forest seed policy (`runtime_seed_adaptation`). A feature without any observation in a fitting batch cannot supply the reference minimum for that batch. Check `unsupported_feature_ids` and `all_missing_features_by_fit_batch` for excluded features. The adapter rechecks support in each OOF fold using only training QCs and study samples.

Select one of the following explicit `base_est` values, or `base_est="Auto"`, together with `implementation="r"`. AUTO replaces the corresponding candidate kernels with R while retaining the original candidate set; selecting R is not a claim of cross-language numerical equivalence. All three adapters exclude Blank columns from fitting, preserve their values unchanged, and require unlogged, unscaled intensities. WaveICA/RUV-III share a temporary feature-median input adapter with their Python counterparts, since the original kernels require complete matrices. Medians use only observed non-Blank values, in raw space for WaveICA and log space for RUV; the original missing mask is restored after correction. `missing_input_adapter` diagnostics record the scale, counts and reference population. No additional option is needed. Fully missing fitting features and insufficient real RUV replicate-control support are rejected rather than filled with invented references. SERRF accepts NaN and zeros for its unchanged upstream stochastic repair, records input counts and repair ownership, and rejects negative/infinite input. Its adapter restores original non-Blank NA positions in full-fit and OOF outputs before the production correction-domain policy, preserving the later imputation stage's responsibility. Provenance and diagnostics record `output_missing_policy="restore_original_missing_positions"` and `restored_missing_count`, the number of original non-Blank NA cells. Zero inputs are not additionally converted to NA by this restoration. Temporary repairs still influence model fitting and other corrected values; restoring NA does not remove that influence or guarantee support for arbitrary missingness. Upstream failures remain failures; no pipeline reorder occurs.

| Method | Original entry point | Effective settings and input requirements |
| --- | --- | --- |
| `WaveICA 2.0` | `WaveICA2.0::WaveICA_2.0` | `waveica_components` maps to `K`, `waveica_cutoff` to `Cutoff`, and R-only `waveica_alpha` to `alpha` (default `0`). Uses `wf="haar"`, the upstream wavelet depth and GAM defaults, and preserves the supplied finite intensity scale. Requires at least 10 non-Blank samples, distinct globally ordered injection values, and `K >= 2`; the original package limits `K` to the smaller matrix dimension. Sorting is restored on output. Native `waveica_levels`, `waveica_spline_knots`, and `waveica_max_iter` do not tune R and non-default values are rejected. |
| `RUV-III` | `ruv::RUVIII` | `ruv_k` supplies `k`. Automatic controls prefer the IS/ORF union and fall back to all eligible features when training support is insufficient. Optional `ruv_control_features` strictly overrides automatic selection. The adapter applies `log2(x+1)`, centers training features, calls R on samples × features, restores training means, then reconstructs with `exp2(x)-1`. Invalid reconstructed intensities are recorded and converted to missing at the correction boundary. |
| `SERRF` | Pinned Shiny-SERRF `serrfR`, using `ranger` | `serrf_r_source` points to the separately obtained `app.R` or its extracted function. `serrf_corr_features` maps to `num` (at least 2, less than the feature count); the native `serrf_corr_features=0` order-only mode has no R equivalent. `serrf_n_tree` maps to `ranger`'s `num.trees`, and `n_jobs` maps to its thread count. `serrf_source_mode="adapted"` uses the resolved model seed; `"original"` preserves the source function's fixed seed of 1. `serrf_backend` and `serrf_batch_size` must remain at their defaults for this R adapter. Requires at least 3 QCs and 3 biological samples in every batch; constant, fully positive role/batch vectors are rejected. Missing-data fitting can still fail in the source function. |

For RUV-III, the default repeat design assumes all supplied QCs are aliquots of the same pooled material and treats each other non-Blank sample as independent. To use true technical replicates or distinct QC pools, set `ruv_replicate_column` to a sample-metadata column whose shared labels identify the same underlying material. This must not be a biological treatment/group column. Every non-Blank sample needs a label, including unique labels for unreplicated samples. The adapter validates the repeat design, negative controls, and available rank rather than silently reducing `k`. Internal standards can be explicit controls only when their scientific interpretation supports the negative-control assumption.

Example for an already complete raw-intensity dataset (replace the example IDs with scientifically justified controls):

```python
ruv_result = SignalCorrector(
    complete_dataset,
    base_est="RUV-III",
    implementation="r",
    ruv_control_features=["IS_1", "IS_2", "IS_3"],
    ruv_k=2,
).run_signal_correction()

waveica_result = SignalCorrector(
    complete_dataset,
    base_est="WaveICA 2.0",
    implementation="r",
    waveica_components=5,
    waveica_cutoff=0.1,
    waveica_alpha=0.0,
).run_signal_correction()

serrf_result = SignalCorrector(
    complete_dataset,
    base_est="SERRF",
    implementation="r",
    serrf_r_source="/path/to/pinned/Shiny-SERRF/app.R",
    serrf_corr_features=10,
).run_signal_correction()
```

`pimqc.processing.correction.serrf_r.prepare_serrf_source(source_path, output_path) -> pathlib.Path` parses a local R source, checks the `serrfR` interface and extracts one function to a new file without starting the Shiny application. The parser does not verify the file digest. Use a trusted local copy and check the original file against the [source revision and SHA-256](r_backend.md#4-prepare-the-optional-local-serrf-source) before extraction or execution. Keep the extracted source private.

The upstream function calls `set.seed(1)` for each forest. With the default `serrf_source_mode="adapted"`, `model_seed=123` selects 123 for each forest. In `"original"` mode, the effective seed remains 1. Both modes use the configured tree count and thread budget. Inspect `original_model_seed=1`, `effective_model_seed` and `runtime_seed_adaptation` to confirm the policy. The R adapter restores the caller's RNG state after the call.

R SERRF uses the same NA-safe source adapter for the full fit and an explicit pi-metaboqc held-out-QC validation layer. With `cv_folds` enabled, each fold refits the function using training QCs and the real biological samples only. The wrapper captures the actual ranger models, selected predictors and training-QC scales, predicts excluded QCs, and applies alignment learned solely from training output. Held-out QCs are never reclassified as biological samples. Biological-cohort statistics remain transductive, so this validates within-cohort QC repeatability, not prediction on a new cohort. Failed folds or invalid denominators remain missing and are never replaced by full-fit values. The internal `SERRFRCorrector` adapter defaults to five folds and permits `cv_folds=0` for a full-fit-only reference call, which cannot supply OOF evidence for AUTO. The public `SignalCorrector` constructor, run method and TOML/JSON configuration require at least two folds; their built-in default is five, while the bundled demo explicitly requests three.

Python and R SERRF use the same deterministic within-batch fold assignment. Diagnostics record fold IDs, effective folds, coverage, failures, validation origin, and R full-fit/OOF elapsed times. This is an adapter validation layer, not an OOF API provided by the original author. All candidates' primary performance metrics use Full outputs; shared-fold evidence is evaluated separately. For all candidates, a shared lack of input support can trigger Full-only scoring. A candidate-specific loss of OOF support during an OOF comparison does not switch the other candidates to Full scoring.

The audit records actual R functions, runtime/package versions, transformations, Blank policy, effective options, repeat/negative-control design where applicable, and source identity for the SERRF extraction. Source files and R packages are not needed to load the saved results or render their payloads. Use separate output directories when comparing Python and R runs: correction retains method-based CSV/SVG names.

For WaveICA 2.0, the default Python setting `waveica_spline_knots=5` selects a rank-10 thin-plate regression spline. Python uses generalized cross-validation (GCV) to choose the smoothing parameter separately for each component and removes components with adjusted R² at or above `waveica_cutoff` (default 0.1). The value 5 is retained for configuration compatibility. Other supported values select the previous fixed-knot spline with that knot count. The R adapter uses the original package's GAM settings. The Python diagnostics report `order_smoother`, `order_basis_dimension`, and `selected_component_r2` for the Full fit.

WaveICA jointly fits the non-Blank injection sequence. The experimental OOF adapter refits the training sequence in each fold and interpolates the estimated correction within each batch, without extrapolation. Full and OOF fits use separate training designs.

Original WaveICA may return negative intensities. Low-level adapters retain signed/nonfinite outputs as diagnostic evidence; the production correction stage converts invalid raw intensities to missing before metrics, selection, plotting payloads and delivery. Features or cells lost by a candidate do not disappear from its planned AUTO support. Full and OOF coverage and affected coordinates are recorded in the audit.

Python and R `RUV-III` share the original RUVIII algebra and the same input
adaptations. Training-feature mean centering and restoration follow hRUV's
`getRUV`. Each Full/OOF fit selects controls using its training samples.
Automatic selection uses the IS/ORF union when its usable count exceeds `k`
and its observed support and replicate-residual rank support `k`. Otherwise,
it uses all eligible features, following hRUV's all-feature default. The
strictly-greater-than-`k` automatic count rule avoids a saturated control
projection. Explicit IDs retain strict validation, and `k` is preserved.
These operational references require scientific interpretation in each study.

`QC-RUV` shares automatic control selection and retains its separately named
control-residual SVD estimator and recentering. `ruv_replicate_column` is
supported by both RUV-III backends. Diagnostics record selected controls,
fallback reasons, training means, rank, frozen projections and output-domain
counts for the Full model and individual OOF fits. The [R backend guide](r_backend.md)
describes these shared adaptations.

### 1.4.8 `MissingValueImputer`

The constructor and `run_imputation` accept the reconstruction and censoring method options, `imputation_policy`, `censoring_evidence`, `mask_strategy`, and `mask_seed`. The public method names are `r_route_method` and `s_route_method`. Historical configuration keys `mar_method` and `mnar_method` remain readable.

Set `auto_methods` in the constructor, run-time overrides, or
`[MissingValueImputer]` to restrict the ordered AUTO benchmark pool. The [demo primary TOML](../src/pimqc/resources/demo/pipeline_parameters.toml)
selects KNN, Median, LLS, BPCA, MinProb and QRILC. All six are eligible to win.
Add RF to the list to compare it. When no list is supplied, the library uses
its full seven-method pool, including RF. The mask experiment uses the same
candidate list as the production comparison. Documented censoring still follows the
configured censoring method.

```toml
[MissingValueImputer]
r_route_method = "Auto"
auto_methods = ["KNN", "Median", "LLS", "BPCA"]
```

`run_imputation(output_dir=None, **runtime_overrides) -> StageResult[MetaboDataset]` accepts the same algorithm/seed settings as run-time overrides.

For a separate experiment after Step 05, keep the imputer that was fitted on
the Step 04 matrix and its latest result. The optional call uses that original
observed matrix, fits each candidate on every new shared mask and attaches the
tables and dashboard paths to the same result for reporting. Repeating the
call with that result reuses the experiment.

```python
imputer = pimqc.MissingValueImputer(quality_filtered_data, pipeline_params=params)
imputed = imputer.run_imputation(output_dir="outputs/05_Imputation")
scan = imputer.run_mask_sensitivity(imputed, output_dir="outputs/05_Imputation")
```

Set `run_imputation(mask_sensitivity=True)` or
`run_pipeline(..., mask_sensitivity=True)` to refit the AUTO candidates at
artificial mask ratios of 5%, then 10% to 70% in ten-percentage-point steps on the
same Step 04 input. The default scan uses the production masking strategy on all
eligible observations. To investigate a different scope or sampling strategy, set
`mask_sensitivity_scopes` and `mask_sensitivity_strategies`. With the
`reconstruction_rows` scope, holdouts come from features with reconstruction
targets in the current batch and role. The other features remain available to
fit the models. Changes in scope also change the pool of eligible holdout cells.

```toml
[MissingValueImputer]
mask_sensitivity = true
mask_sensitivity_ratios = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
mask_sensitivity_seeds = [37, 123, 211, 307, 401]
mask_sensitivity_scopes = ["all_observed"]
mask_sensitivity_strategies = ["random"]
# Alternative scope: "reconstruction_rows".
# Additional strategies: "support_aware_random" and "gmm_low_abundance".
```

The sweep is disabled by default. When `mask_sensitivity_seeds` is omitted,
it uses the five seeds shown above. An explicit list chooses different repeats.
Model seeds and score weights
remain fixed within a sweep. The stage and pipeline return the diagnostic at
`result.mask_sensitivity`, with `summary`, `scenarios`, `candidates`, `recovery`,
`mask_allocation` and `lls_support` DataFrames. With `output_dir` set, the imputation stage
exports the tables and a standalone vector dashboard in `Mask_Sensitivity/`.
The dashboard compares final delivered values with the known truth at the same
withheld cells for every candidate, including MinProb and QRILC when configured. Both
primary and fallback predictions enter the error on the log2(1 + intensity)
scale. Within each repeat, NRMSE divides RMSE by the range of the withheld log
measurements. The dashboard averages those NRMSEs and the paired percentage
improvements over Median across repeats. Both require complete delivery, and
a percentage improvement requires a positive Median NRMSE for each comparison.
The production export `Imputation_Holdout_Diagnostics.csv` identifies the
worst fold error in (1 + intensity) and counts the features whose raw-intensity
RMSE improves over Median on the same cells. The mask-sensitivity candidate
table records these diagnostics per seed. The recovery table
(`Imputation_Mask_Sensitivity_Recovery.csv`) retains pooled RMSE together
with counts of primary, fallback and unresolved cells.
The scenario and summary tables retain eligible
AUTO ranks, winners, runners-up and paired score margins. The candidate table
includes per-seed errors, coverage and control status, and the LLS table reports
complete reference counts and iterative fits by analytical role and QC pool. Prediction
accuracy on native gaps requires independent reference values. The CLI runs
the same diagnostic with `--mask-sensitivity` and includes the figure in
the comprehensive report.

```python
from pimqc import MissingValueImputer

imputation_result = MissingValueImputer(
    quality_filtered_dataset,
    pipeline_params=params,
    r_route_method="KNN",
).run_imputation()
imputed_dataset = imputation_result.data
```

The default `imputation_policy="role_aware"` acts on missing QC and Subject cells. Reconstruction fits use corrected study samples across batches and fit QCs separately. When `completion_qc_pool_column` is supplied, role-wide QC fits respect this pool identifier. A batch-role block with zero measurements for a feature retains its unsupported status. Documented censoring still uses its originating batch. Validation masks remain stratified by batch and role for paired comparisons. Under the default `completion_policy="auto"`, role-aware runs deliver a finite, positive QC and Subject matrix. The `joint_tests` and `legacy_routes` modes retain their missing-value behavior under `auto`. Set `completion_policy="retain"` to preserve intentional QC or Subject NA, and `completion_policy="complete"` to request complete delivery with either cell-level policy. Observed intensities and Blank cells on retained features pass through exactly. A complete target matrix skips imputation.

The bundled tutorial runs the paired Subject diagnostics at Step 02, applies `rescued_qc_rsd_policy="evaluate"` at Step 04 and completes the retained QC and Subject matrix with `imputation_policy="role_aware"` and `completion_policy="complete"` at Step 05. The alternative `joint_tests` policy uses the paired evidence to dispatch original Subject gaps. With its default completion behavior, supported gaps without censoring records are reconstructed after double rejection and retained as NA after a single rejection, double non-rejection or an unavailable pair. The audit records the paired outcome and cell action. QC and correction-induced gaps follow their role and support rules. See [output interpretation](output_interpretation.md) for delivered-value provenance.

| Missing target | Default action |
| --- | --- |
| Original gap with observed support | Reconstruct. The demo AUTO reconstruction candidates are KNN, Median, LLS, BPCA, MinProb and QRILC. |
| Original gap with observed support and a matching external censoring record | Apply `s_route_method` (default QRILC). |
| Gap introduced during correction with observed support | Reconstruct even when the original feature has a censoring record. |
| No observations in the feature's batch and role, or no observations in its Subject group | With complete delivery, an independently documented quantitative censoring bound can resolve an original gap. Otherwise an unsupported feature is excluded and listed in the audit. Under retain delivery these cells stay NA. |

The Subject-only evidence label records paired rejection, paired non-rejection, disagreement, missing prescreen association, insufficient evidence, or complete Subject observations. These labels travel with the feature from filtering to the cell audit. A low-intensity QC rescue or a test result alone never switches the Subject cells to QRILC. Specify independently documented evidence at the feature, role and batch level. An entry applies to **all original missing cells** in that stratum.

QRILC and Column-wise substitution also need observations in the target sample. Complete delivery excludes all-empty analytical injections and records each exclusion. Retain delivery leaves their unsupported targets missing.

```toml
[MissingValueImputer]
imputation_policy = "role_aware"
censoring_evidence = [
  { feature = "F1", batch = "B1", role = "Subject", source = "B1 dilution series, F1 calibration record" }
]
```

The primary `Median` candidate uses the observed `log2(1 + intensity)` values of the same feature and analytical role across corrected batches. If a QC pool column is configured, QC donors must also share the target's pool. One donor supplies its observed value, two donors supply the midpoint on the log scale, and zero donors leave the prediction unavailable. The independent raw-intensity fallback below uses its configured donor minimum.

`audit.route_entries` and `Imputation_Cell_Routes.csv` list planned actions for each input gap and, under complete delivery, the actual `delivery_action`, `delivery_method`, `delivery_reason`, donor count, delivered intensity and retained flag. The complete policy preserves eligible primary predictions and fills unresolved reconstruction cells with the median of observed raw intensities. The fallback requires at least `completion_min_observed=3` positive input measurements of the same feature and role across the corrected batches. Set `completion_qc_pool_column` to restrict QC donors to the same QC pool. An independent censoring record can supply an optional positive `upper_bound` in input intensity units, used at half that bound for otherwise unsupported original gaps. Complete delivery exports `Imputation_Excluded_Features.csv` and `Imputation_Excluded_Samples.csv`; if there is no usable analytical matrix the stage fails with the exclusion counts. Retain delivery defers normalization when intended target NA remains.

Set `imputation_policy="legacy_routes"` to use feature-level routing labels. This policy reads `imputation_route` or the historical `missingness_type`, applies S-route handling to original S-feature gaps, and includes MinProb and QRILC in the AUTO comparison. Both policies compare the configured candidates on the same held-out cells. MinProb and QRILC can be selected for ordinary reconstruction. MinProb follows imputeLCMD's default column-wise first percentile and pooled feature SD. Use the explicit legacy name `Perseus` to select the earlier left-shifted Gaussian. Historical aliases MAR and MNAR denote operational routes.

Row-wise and Column-wise constant substitution now use the minimum along the requested axis. Earlier versions could fall through to a global minimum when these option names were capitalized. The historical tutorial used QRILC.

Automatic reconstruction metrics come from one observed-cell mask shared by
all candidate methods. Complete delivery scores the final primary and fallback
predictions against every original held-out truth. A feature or sample exclusion
that removes a held-out cell makes the full-mask AUTO score unavailable.
The candidate export retains the historical field `retained_nrmse` as an alias
of the full-mask `nrmse_total` under complete delivery. Earlier exports could
populate that field from a partially delivered holdout. Under `auto` and
`complete`, candidate evaluation uses this completion step even when
`joint_tests` or `legacy_routes` preserves unresolved cells in the final
matrix. The candidate score includes native and fallback predictions, while a
candidate with unresolved held-out cells is not ranked. Set
`completion_policy="retain"` to omit completion from both final delivery and
candidate scoring by default. Set `candidate_completion_policy="complete"` or
`"retain"` to change masked-candidate scoring independently of the final
delivery setting.

For a selected method, the audit records a directly callable configuration.
Reconstruction and censoring have independent provider fields,
`r_route_implementation` and `s_route_implementation`. Both inherit the stage
implementation when omitted. This preserves, for example, a Python KNN winner
alongside original-R QRILC for documented censoring.

Read `settings = auto_result.audit.metrics["selection"]["replay_config"]`.
A value of `None` indicates there was no selected method to replay. Otherwise
call `MissingValueImputer(original_dataset, **settings).transform_imputation()`.

`mask_strategy="random"` is the default and samples
within Batch × QC/Subject strata, preserving training support. The optional
`support_aware_random` strategy also protects up to `completion_min_observed`
values per feature in each populated group (within batch and role) and
reserves up to `lls_neighbors` complete predictor rows per block. Inspect the
realized mask and shortfall in the support table when the requested ratio
would remove too much training evidence. The optional
`gmm_low_abundance` strategy prioritizes low-intensity observations; it tests
that specific reconstruction challenge rather than representing the
experiment's missingness mechanism. Set `mask_seed` to make the mask
independent of the general run seed. The metrics are not identical to
final-data distribution/structure metrics. `audit.candidate_results` stores
method-specific metrics and true/predicted benchmark values. Keep these with
the audit rather than recomputing them in a plotter.

The abundance panel reports **artificially hidden cells / observed cells** in each feature-median stratum. Low means a feature median at or below the 25th percentile among evaluated feature medians. The denominator excludes Blank columns and real missing cells. Total masked NRMSE is the reconstruction endpoint used by AUTO. Low-stratum NRMSE remains a descriptive diagnostic and does not enter the score.

Native QRILC uses the one-dimensional sampling SD of the reference implementation (`fitted_slope * tune_sigma`). The low-level kernel preserves signed draws. For complete delivery, columns with fewer than three or constant observations provide no native QRILC prediction. Artificial holdouts and ordinary input gaps use the same role-specific fallback when eligible. Retain/legacy mode keeps the earlier native constant-fill extension and train-only half-minimum repair. The holdout export records log2(x+1) truths, predictions and their sources.

Set `implementation="r"` with `r_route_method="BPCA"` or `"Auto"`, and `s_route_method="QRILC"`. The stage calls `pcaMethods::pca` and `completeObs` for BPCA and `imputeLCMD::impute.QRILC` for QRILC. AUTO evaluates R BPCA and R QRILC alongside the Python candidates when the R provider is requested. BPCA uses the configured component count and convergence settings with centering enabled and scaling disabled. QRILC uses `tune.sigma=1`. The workflow supplies `log2(x + 1)` and reconstructs with `exp2(x) - 1`. Inputs must be unlogged and unscaled. Under complete delivery, unusable predictions are handled by completion and recorded in the audit. Under retain delivery, the historical training-only half-minimum repair applies to finite nonpositive predictions. Reconstruction fits combine batches within each analytical role. Documented censoring uses the batch and role recorded in the evidence. The legacy S-route QRILC fit uses all target sample roles. R input slices must contain an observation on each axis. Each R invocation is recorded in `audit.metrics["selection"]["implementation_provenance"]`, with phase, role, dimensions, and transformations. Candidate rows retain evaluation and final-fit provenance. The R-route designation means reconstruction.

Select `r_route_method="RF"` for explicit random-forest reconstruction. Include `"RF"` in `auto_methods` to add it to the AUTO ranking and mask experiment. `implementation="python"` uses an independently implemented numeric missForest-style loop with sklearn `RandomForestRegressor`; `implementation="r"` calls `missForest::missForest(backend="ranger")` through rpy2. These are the only supported RF providers. There is no production IterativeImputer or randomForest-package option.

Both providers use mean initialization, sequential updates from originally observed responses, ascending missingness order, and the missForest matrix-change stopping/rollback policy. `rf_n_estimators=100` controls trees per target forest and `rf_max_iter=10` controls maximum sweeps. Each split considers `floor(sqrt(p))` features for the supported block. Set `rf_n_jobs` to a positive tree-worker count for either engine (default 1). Targets and sweeps run in their original order. Python uses `min_samples_split=5, min_samples_leaf=5`. The R package maps numeric `nodesize=5` to ranger `min.bucket=5`. The engines differ in bootstrap accounting and random streams. R supplies out-of-bag diagnostics.

The stage converts raw intensities to log2(x+1), fits RF within each analytical role and configured QC pool across batches, and preserves observations. The completion policy records any secondary fills separately from RF predictions. An explicit run includes an artificial-mask evaluation and a final fit on original gaps. Report these phases separately when measuring runtime. Replaying a recorded explicit configuration runs the masked diagnostic and final fit with the selected method.

```python
from pimqc import MissingValueImputer

rf_result = MissingValueImputer(
    quality_filtered_dataset,
    r_route_method="RF",
    implementation="r",  # "python" selects the numeric loop + sklearn RF.
    rf_n_estimators=100,
    rf_max_iter=10,
).run_imputation()
```

If no target values require imputation, `audit.skipped` is true, `selected_method` is `"Not required"`, `is_auto` is false, and `plot_payload` is `None`. With exports enabled the unchanged result is written as `Imputed_Data_NotRequired.csv`, without a dashboard. An execution with no reconstruction targets omits reconstruction dashboards.

### 1.4.9 `DataNormalizer`

Constructor parameters include `data`, `pipeline_params`, `norm_method`,
`global_seed`, `n_jobs`, `implementation`, `score_weights`, and keyword-only
`auto_methods` and `qc_pool_column`.

`run_normalization(output_dir=None, **runtime_overrides) -> StageResult[MetaboDataset]`
accepts `norm_method`, `auto_methods`, `global_seed`, `n_jobs`, `score_weights`,
and `implementation` overrides.

Set `auto_methods` under `[DataNormalizer]` or in a direct call to restrict the
ordered selection pool. The default is `ROBUST_LOG_ONLY`, `TIC`, `Median`,
`PQN`, `MDFC`, `Quantile`, and `VSN`. Robust Log2 remains the common scoring
reference when excluded from the selection pool. Its audit row then has
`benchmark_role="reference"` and `eligible_for_auto=false`.

The default normalization weights are 30% QC RLE alignment, 30% QC
repeatability, 20% QC compactness and 20% study-sample structure. Each QC's
RLE is measured against the median spectrum from other folds of the same QC
material. This holds the injection out of the reference calculation. The
candidate transformations use their usual fits. Set `qc_pool_column` in
`[DataNormalizer]` to identify distinct materials. If omitted, normalization
uses the imputation QC-pool setting when available. Otherwise it uses one pool.
The repeatability component combines change in median QC dispersion and change
in absolute intensity–dispersion correlation at 3:1. The trend slope remains
available as a diagnostic. QC-to-center and QC-to-QC distances use a common
input scale and report root mean square distance per feature.

For each technical component, a signed relative improvement from the log-only
reference maps to `0.5 + 0.5 × clip(improvement, −1, 1)` after its minimum
change threshold. A 10% improvement therefore scores 0.55 independently of
which other methods enter AUTO. Study-sample preservation uses the same
0–1 score as correction and imputation. Full preservation scores 1. With
all four diagnostics supported and the default weights, log-only therefore
scores 0.60 when it preserves sample geometry. The candidate CSV reports
the weighted loss from full preservation as `sample_structure_penalty`.
The total score already accounts for this loss.

```toml
[DataNormalizer]
norm_method = "Auto"
auto_methods = ["PQN", "Median", "VSN"]
```

```python
from pimqc import DataNormalizer

normalization_result = DataNormalizer(
    imputed_dataset,
    pipeline_params=params,
    norm_method="VSN",
).run_normalization()
normalized_dataset = normalization_result.data
selection = normalization_result.audit.selection
assert selection["requested_method"] == "VSN"
assert selection["is_auto"] is False
```

TIC, Median, PQN, and MDFC apply robust Log2 after scale normalization; Quantile operates on a robust-logged view; `ROBUST_LOG_ONLY` applies robust Log2 alone. VSN uses its intrinsic generalized-log transform, not an additional external robust Log2 step. Blank samples are excluded from normalized output, and dataset context records transformation state.

`audit.selection` contains requested/selected methods, selected label, Auto flag, and available selection evidence. Candidate results are present for Auto comparison, not fabricated for a fixed method. `audit.output_suffix` controls filenames such as `Normalized_Data_PQN_Log2.csv` and `Normalization_Dashboard_PQN_Log2.svg`; AUTO runs export `Normalization_Auto_Summary.csv` with ranks, eligibility, component scores and their effective weights. `Normalization_Candidate_Diagnostics.csv` records the underlying before/after measurements. Correction and imputation use the same ranking format in `Correction_Auto_Summary.csv` and `Imputation_Auto_Summary.csv`.

Native VSN fits sample-specific offsets and positive slopes using a profile likelihood and intensity-stratified least-trimmed-squares refinement. `audit.metrics["vsn_parameters"]` retains sample IDs/coefficients, actual glog output offset, fit feature count, convergence and per-round optimizer diagnostics. `vsn_scale` summarizes the geometric mean of sample slopes; `vsn_shift` is the additive glog output offset, not the previous empirical alignment shift. Do not interpret them as a shared-scale calibration. Nonconverged finite fits issue a warning and retain their actual status.

Set `implementation="r"` with `norm_method="VSN"` or `"Auto"` to call `vsn::vsn2` and `vsn::predict`. AUTO retains all existing strategies and scoring, replacing only VSN with R. The R path requires unlogged, unscaled input; neither backend adds an empirical abundance-alignment shift or a second log transform. Blank columns are excluded before the R fit. R model parameters are not misreported as native Python `vsn_scale`/`vsn_shift`; selected execution provenance is retained in `audit.selection["implementation_provenance"]`, with other executed R candidates recorded in `candidate_results`. Fixed methods such as Median and Quantile also use Python under the R preference. If R VSN wins, output filenames use `VSN_R`, for example `Normalization_Dashboard_VSN_R.svg`; a Python-only winner retains its native suffix.

Upstream VSN fitting constraints are retained: the verified vsn 3.78.1 matrix method defaults to `minDataPointsPerStratum=42L` and may reject small or unsuitable matrices. The R adapter does not silently lower that bound or change model defaults to force a fit. Native VSN retains its documented smaller-input extension (at least three observed features per sample with nonconstant values); small-input acceptance is not a claim of matching the original package's input policy.

The AUTO summary exports each candidate's before/after QC diagnostics on the evaluation scale. Columns beginning with `rle_center_offset` and `rle_spread` use the median spectrum of all analytical injections. The additional `qc_reference_rle_` columns compare QCs against their own median spectrum. Both are descriptive. The scored RLE comparison uses the `heldout_qc_rle_` columns. The summary also contains median QC dispersion, absolute mean–dispersion correlation and trend slope, and QC distance metrics.

Request configuration is separate from completed-output metadata. Reading `normalization_metrics` before execution does not freeze pending values, and repeated AUTO runs remain AUTO. The payload includes computed RLE summaries and paired Wilcoxon p-values as well as variance/structure diagnostics; rendering does not repeat these calculations.

## 1.5 Result and audit API

### 1.5.1 `StageResult`

`StageResult(data, audit, weight_sensitivity=None, mask_sensitivity=None)` is a generic dataclass. Its constructor requires an `AuditPayload` instance. `require_audit(audit_type)` returns the audit narrowed to the requested class or raises `TypeError`. The optional sensitivity fields carry the corresponding analysis records when those checks run.

```python
from pimqc.processing import MissingValueFilterAuditPayload

mv_audit = feature_mv_result.require_audit(MissingValueFilterAuditPayload)
tracking = mv_audit.feature_tracking
metrics = mv_audit.metrics
```

The generic parameter describes `data`, not the audit type. Building, filtering, imputation, and normalization return `MetaboDataset`; QA returns `AssessmentDiagnostics`; correction returns a dataset mapping. Consumers must not assume every `.data` can be passed directly to the next processor.

### 1.5.2 Shared and stage-specific audit fields

All audits provide `metrics`, `audit_type`, `schema_version`, and `contract_identity()`. The latter returns `{"audit_type": ..., "schema_version": ...}`. Audit schema version `"1.0"` is independent of package version `1.6.0`.

There is no universal `status`, `skipped`, `parameters`, or `execution_time` attribute on `AuditPayload`. Status, thresholds, parameters, and decisions are represented by the concrete audit's fields and metric structure.

| Audit type | Principal stage-specific fields/accessors |
| --- | --- |
| `DatasetAuditPayload` | `metric_values`, optional `plot_payload` |
| `AssessQualityAuditPayload` | `outliers`, `qc_correlation`, `batch_qc_correlation`, `pca_results`, `rsd_distribution`, internal-standard/outlier-reference flags and data, metadata-column/role labels, `qc_batches`, `qc_correlation_mask`, `skipped`, optional `plot_payload` |
| `SampleFilterAuditPayload` | `sample_tracking`, `dropped_sample_ids`, `execution_status`, `skip_reason`, `missing_value_count`, `input_sample_count`, `output_sample_count`, `plot_payload` |
| `MissingValueFilterAuditPayload` | `feature_tracking`, `sample_filtered_data`, `sample_tracking`, `qc_mask`, `valid_biological_groups`, `tables`, `execution_status`, `skip_reason`, `missing_value_count`, `plot_payload` |
| `CorrectionAuditPayload` | `requested_method`, `selected_method`, `selected_label`, `is_auto`, metadata labels, `plot_payload`; `candidate_results` and `selected_prediction` forward to the payload |
| `QualityFilterAuditPayload` | `feature_tracking`, `tables`, `plot_payload`; filter mode and execution details are recorded in `metrics` |
| `ImputationAuditPayload` | `candidate_results`, `requested_method`, `selected_method`, `selected_label`, `is_auto`, `mar_feature_count`, `has_candidate_cache`, `skipped`, `route_entries`, `mask_entries`, optional `plot_payload` |
| `NormalizationAuditPayload` | `output_suffix`, `plot_payload`; `selection` and `candidate_results` access stored selection information |

Most classes expose `metric_values` through `metrics`; the sample audit constructs report-facing metrics from tracking/status fields. Preserve typed audits rather than flattening them into generic dictionaries: report metrics alone cannot recreate every figure.

`ImputationAuditPayload.r_route_feature_count` aliases the stored `mar_feature_count`. For role-aware results it counts features with a real reconstructed gap. `audit.metrics["feature_distribution"]` counts quality groups, including complete features. `audit.metrics["missingness_routing"]` separately records `fit_feature_count` (model input rows), `masked_feature_count` (rows with withheld observations) and `reconstruction_feature_count` (rows with a reconstructed target). Historical serialized keys remain readable.

### 1.5.3 Missing, skipped, and degraded results

| Situation | Consumer behavior |
| --- | --- |
| Sample filtering omitted in a custom workflow | The feature filter records `sample_filter_status="not_run"`. There is no sample decision to reconstruct. |
| Sample filter finds no missing values | Check `audit.execution_status` and `audit.skip_reason`. Continue with `result.data`. |
| Feature MV finds no missing values | Inspect `audit.execution_status` and `audit.skip_reason`. Keep the feature tracking, including regular quality checks. |
| Biological groups unavailable | Omit group-dependent routing/diagnostics; retain available QC/global evidence |
| Feature quality has no recognized MV tracking | Respect `quality_only`; do not infer R-route/S-route assignments |
| Imputation has no missing target values | `audit.skipped` is true. Continue with the unchanged dataset. This condition still allows normalization. |
| Imputation retains missing QC or study-sample targets | Inspect `audit.route_entries` and `audit.metrics["missingness_routing"]["retained_target_na_count"]`. The pipeline defers normalization. |
| QA skipped | Do not pass a missing payload to `AssessmentPlotter`; `render_assessment()` handles skipped audits directly |
| Auto candidate evidence absent | Do not invent candidate scores or assume a fixed-method run was Auto |

## 1.6 Pipeline API

### 1.6.1 `run_pipeline`

`run_pipeline(meta_df, int_df, params, output_dir=None, *, weight_sensitivity=None, mask_sensitivity=None, checkpoint_dir=None, resume=True) -> PipelineResult`

Pass the two DataFrames from [`read_project_tables`](#125-read_project_tables) and a configuration mapping from [`load_pipeline_config`](#131-loading-and-validating). Use the same sample identifier column in both the reader and the configuration. The two optional sensitivity flags accept `True`, `False` or `None`. With `None` the configuration applies. The options preserve the remaining settings and leave the caller's mapping unchanged.

| Keyword | Effect |
| --- | --- |
| `output_dir` | Write stage exports, figures and reports to this root. With `None`, keep the results in memory. |
| `weight_sensitivity` | Override `WeightSensitivity.enabled` to rerank saved AUTO scorecards. |
| `mask_sensitivity` | Override `MissingValueImputer.mask_sensitivity` to repeat imputation checks on additional masks. |
| `checkpoint_dir` | Use a private directory for [local stage checkpoints](#164-trusted-local-checkpoints). The default `None` disables them. |
| `resume` | With checkpoints enabled, `True` reuses matching stages. `False` recomputes and replaces the corresponding checkpoints. |

The following call uses the metadata, intensity and parameter objects from [the input example](#125-read_project_tables).

```python
from pimqc import run_pipeline

pipeline_result = run_pipeline(
    meta_df=metadata,
    int_df=intensity,
    params=params,
    output_dir=None,
)
final_dataset = pipeline_result.data
if "normalized" not in pipeline_result.stage_tables:
    print(pipeline_result.pipeline_metrics["normalization"]["reason"])
```

With `output_dir=None` the pipeline still builds `report_input` for the stages that ran. An explicit `checkpoint_dir` can still write private state. See [document export](#193-narrative-and-document-export) for PDF dependencies and fallback behavior.

### 1.6.2 `PipelineResult` members and keys

| Member | Contents |
| --- | --- |
| `data` | Final `MetaboDataset`. Access `data.intensity` for the matrix and `data.context` for the scale and stage. |
| `stage_tables` | Datasets keyed by `raw`, `sample_mv_filtered`, `high_mv_filtered`, `corrected/<stage label>`, `quality_filtered`, `imputed` and, when available, `normalized` |
| `stage_results` | Results keyed by `raw_dataset`, `sample_missing_value_filtering`, `high_mv_feature_filtering`, `signal_correction`, `low_quality_feature_filtering`, `missing_value_imputation` and, when run, `normalization` |
| `filtering_results` | Explicit dataclass field containing results keyed by `sample_missing_value_filtering`, `feature_missing_value_filtering`, `feature_quality_filtering`; retained by `dataclasses.replace()` |
| `assessments` | QA results keyed by `raw_dataset`, `high_mv_feature_filtering`, `signal_correction/<stage label>`, `low_quality_feature_filtering`, `missing_value_imputation` and, when run, `normalization` |
| `pipeline_metrics`, `qa_metrics` | Report-facing mappings assembled from actual audits |
| `report_input` | Structured `ReportInput`, including generated asset manifest when available |
| `output_dir` | Root `Path`, or `None` |
| `report_generated` | Document conversion status. The value is `False` for an in-memory run. Check the output files to distinguish PDF from an HTML fallback. |
| `weight_sensitivity` | Mapping of stage names (`correction`, `imputation`, `normalization`) to available analyses, including any `not_evaluated` records. Empty when no analysis ran. |
| `mask_sensitivity` | Property returning the imputation mask-sensitivity results, or `None` when they were not run |

The sample result is available through both `filtering_results` and `stage_results["sample_missing_value_filtering"]`. The two feature-filter result keys in `stage_results` match the report metric keys. Separate in-memory audits do not imply separate Step 02 directories.

When QC or study-sample targets remain missing after imputation, `data` returns `stage_tables["imputed"]`. The `"normalized"` key is absent from `stage_tables`, and `"normalization"` is absent from `stage_results`, `assessments` and `qa_metrics`. Read `pipeline_metrics["normalization"]` for `execution_status="not_run"` and `reason`. A skipped imputation on a complete target matrix can still yield `stage_tables["normalized"]`.

### 1.6.3 Output directories

| Directory | Main contents |
| --- | --- |
| `01_Raw_Data` | Built dataset CSV and acquisition overview |
| `02_MV_Filtered` | Sample/feature MV tables and combined `MV_Classification_Dashboard.svg` |
| `03_Corrected_Data` | Selected correction-stage datasets and diagnostics |
| `04_Quality_Filtered` | Quality-filtered matrix, tracking table, and dashboard |
| `05_Imputation` | Imputed matrix, per-cell routing audit, and available reconstruction/candidate dashboards |
| `06_Normalized_Data` | Normalized matrix, dashboard, and optional Auto summary |
| `QA_01_Raw_Data`, `QA_02_MV_Filtered`, `QA_03_Corrected_Data/<stage label>`, `QA_04_Quality_Filtered`, `QA_05_Imputed_Data`, `QA_06_Norm_Data` | Observational QA exports |
| `07_Report_Summary` | Comprehensive/brief narratives, `Report_Input.json`, comparison assets, and requested document exports |

These are the pipeline's default paths. Only stages that run can produce exports. Use a fresh output root for each independent analysis so a deferred stage cannot be confused with files from an earlier run. See [output interpretation](output_interpretation.md) for the evidence behind each result.

### 1.6.4 Trusted local checkpoints

Enable checkpoints when a long run may be interrupted. Keep the directory private and separate from the export root. Checkpoints contain data and Python pickle objects. **Only resume from a directory you control.** A pickle can run code while it loads, before any identity checks take place.

```python
from pimqc import run_pipeline

resumable_run = run_pipeline(
    metadata,
    intensity,
    params,
    output_dir="outputs/run_01",
    checkpoint_dir="private_state/run_01",
    resume=True,
)
```

Rerun the same call to resume. The pipeline permits one writer per checkpoint directory. A stage saves its computed result atomically before export and rendering. Reuse depends on its inputs, effective settings, runner options and relevant package code. If matching calculations exist but the stage files or rendering code have changed, the pipeline can regenerate the exports from the saved result.

After changing external R sources, installed dependencies or the runtime environment, use a new directory or set `resume=False` to recompute. The stage identity does not capture all external changes. Use the [serialization API](#18-serialization-api) to save datasets, audits and plotting payloads for later use.

## 1.7 Plotting API

### 1.7.1 Payload-only construction

Plotters require their typed payload, not a processor instance. Payloads contain detached dataset snapshots and previously computed diagnostics. `snapshot_dataset()` and `snapshot_plot_value()` support detached plotting inputs; they do not run scientific analysis.

| Plotter | Required payload | Principal dashboard entry points |
| --- | --- | --- |
| `DatasetPlotter` | `DatasetPlotPayload` | `plot_dataset_dashboard()` |
| `AssessmentPlotter` | `AssessmentPlotPayload` | `plot_assessment_dashboard(...)`; prefer the audit renderer below for the full argument mapping |
| `FilteringPlotter` | `FilteringPlotPayload` | `plot_mv_filtering_dashboard(...)`, `plot_quality_filtering_dashboard()`, `plot_high_mv_filter_article_dashboard()`, `plot_low_quality_filter_article_dashboard()` |
| `CorrectionPlotter` | `CorrectionPlotPayload` | `plot_correction_dashboard(results_store, selected_method, include_auto_summary=True)`, `plot_correction_article_dashboard(...)` |
| `ImputationPlotter` | `ImputationPlotPayload` | `plot_imputation_auto_dashboard(...)`, `plot_imputation_method_dashboard(metrics, true_vals, pred_vals, method_name)`, `plot_imputation_reconstruction_article_dashboard(...)`, `plot_imputation_preservation_article_dashboard(...)` |
| `NormalizationPlotter` | `NormalizationPlotPayload` | `plot_normalization_dashboard()`, `plot_normalization_article_dashboard()` |

Dashboard methods return a patchwork composition or `None` when no meaningful composition is available. Lower-level panels may return Matplotlib figures/axes. Do not assume all plotting methods return the same type. Save a patchwork composition before constructing another dashboard because patchworklib uses shared figure state.

```python
from pimqc.plotting.normalization import NormalizationPlotter

plotter = NormalizationPlotter(normalization_result.audit.plot_payload)
dashboard = plotter.plot_normalization_dashboard()
if dashboard is not None:
    plotter.save_and_show_pw(
        pw_obj=dashboard,
        file_path="Normalization_Dashboard.svg",
        show_plot=False,
    )
```

`BasePlotter.save_and_show_pw()` provides vector export and notebook display for patchwork objects. `show_plot=False` suppresses display, not export. Display width is layout-dependent; compact 2 × 2 and single-brick layouts are not displayed at the same width as larger dashboards.

The six `*_article_dashboard` methods are optional compact-layout helpers.
They reuse current payloads and fit no models. When saved with
`save_and_show_pw()`, the layouts target a shared **17.7 cm total export
width**, including labels and legends. Existing font families and point sizes
are retained while panel geometry is adjusted. Notebook previews default to
60% width. Correction includes D-ratio and sample-structure diagnostics, and
normalization includes sample-preservation diagnostics. These methods are
separate from the standard dashboards and are not invoked by the pipeline.

### 1.7.2 Rendering one assessment audit

`render_assessment(audit, output_dir, *, legend_mode="external", stage_label=None, include_individual_panels=True, include_dashboard=True, include_reference_charts=True, show_plot=False) -> None` is exported from `pimqc.plotting.assessment`. This explicit redraw API includes standalone panels by default.

```python
from pimqc.plotting.assessment import render_assessment

render_assessment(
    qa_result.audit,
    output_dir="qa_redraw",
    legend_mode="local",
    stage_label="Raw data",
    show_plot=False,
)
```

The renderer reuses stored correlation matrices, PCA/outlier results, RSD distributions, and reference diagnostics. A stage-label override applies to a detached context without mutating the audit. Skipped audits return without rendering; a non-skipped audit lacking its required payload raises `ValueError`.

### 1.7.3 Cross-stage comparison

`plot_assessment_comparison(audits, diagnostic, *, cols="auto", is_multi_batch=None)` constructs one diagnostic-wise comparison from a mapping of stage labels to assessment audits. Diagnostic names are `rsd`, `pca`, `correlation`, and `outlier`.

`render_assessment_comparison(audits, output_dir, *, cols="auto", is_multi_batch=None, show_plot=False) -> dict[str, Path]` exports all four grids. Mapping order is preserved; skipped assessments are excluded. An empty active mapping produces no assets.

These grids are drawn from saved audits, not by recalculating QA or stitching intermediate SVG panels. The standard single-stage QA dashboard and cross-stage shared-legend grids are distinct layouts.

### 1.7.4 Conditional layout behavior

When the outlier bar contains no actionable information, the single-stage QA dashboard uses four bricks: heatmap/PCA on the first row and RSD/outlier on the second. The heatmap body stays square, RSD shares its effective width, and the outlier legend is attached to the scatter's right side rather than placed in a standalone legend brick. Brick geometry and composition are implementation details, not scientific input parameters.

Filtering dashboards omit unavailable/skipped panels and adapt the flowchart to actual steps and group availability. Fixed-method imputation uses local density legends; Auto retains its shared comparison legend. Fixed-method normalization/correction does not fabricate candidate-selection panels. Preserve these distinctions when redrawing saved payloads.

## 1.8 Serialization API

### 1.8.1 Supported roots and disk format

The stable artifact boundary accepts three root families: `MetaboDataset`, typed `AuditPayload`, and typed `PlotPayload`. `StageResult`, `PipelineResult`, and live processors are not artifact roots. Save a stage's `.data` and `.audit` separately; for correction, save each selected dataset under its own destination.

Each artifact is a directory containing `manifest.json`, `payload.json`, and referenced member files. JSON stores structure/type metadata, JSONL stores table values, and NPY stores numerical arrays without pickle loading. This format does not replace ordinary stage CSV exports.

The manifest records format/schema identity, root payload, member paths, sizes, and SHA-256 checksums. Metadata alignment, pandas indexes, and typed payload identity are restored through registered wire types, not arbitrary class imports from an artifact.

### 1.8.2 Readers, writers, and validation

| Function | Return type |
| --- | --- |
| `write_metabo_dataset(dataset, path)` | Absolute artifact `Path` |
| `read_metabo_dataset(path, *, strict=True)` | `MetaboDataset` |
| `write_audit_payload(payload, path)` | Absolute artifact `Path` |
| `read_audit_payload(path, *, strict=True)` | Typed `AuditPayload` |
| `write_plot_payload(payload, path)` | Absolute artifact `Path` |
| `read_plot_payload(path, *, strict=True)` | Typed `PlotPayload` |
| `write_artifact(value, path)` | Generic writer for the three supported root families |
| `read_artifact(path, *, expected_kind=None, strict=True)` | Decoded root; optional kind is `dataset`, `audit`, or `plot_payload` |
| `validate_artifact(path, *, strict=True)` | `ArtifactManifest` after format/path/size/checksum validation |

Writer destinations must not already exist. Writes are staged and published as a directory; there is no overwrite switch. Choose a fresh path rather than deleting prior scientific results to rerun an example.

```python
from pimqc.serialization import (
    read_audit_payload,
    read_metabo_dataset,
    write_audit_payload,
    write_metabo_dataset,
)

# Both destination directories must be new.
write_metabo_dataset(normalization_result.data, "artifacts/normalized")
write_audit_payload(normalization_result.audit, "artifacts/normalization_audit")
restored_dataset = read_metabo_dataset("artifacts/normalized")
restored_audit = read_audit_payload("artifacts/normalization_audit")
```

Strict mode additionally rejects unlisted files. `strict=False` permits extra files but does not bypass checksums, required-member checks, registered-type checks, or format validation. `validate_artifact()` validates the container; reading also decodes and checks root identity against the manifest.

### 1.8.3 Errors

| Exception | Meaning |
| --- | --- |
| `SerializationError` | Base serialization error |
| `ArtifactExistsError` | Destination already exists |
| `UnsupportedSerializationTypeError` | Unsupported root or nested value type |
| `ArtifactValidationError` | Malformed/missing members, invalid paths, size/checksum mismatch, unexpected kind, or inconsistent identity |
| `UnsupportedFormatVersionError` | Unsupported artifact format version |
| `UnknownWireTypeError` | Unknown serialized type identifier |

These error classes and `ArtifactManifest`/`ArtifactFile` are exported from `pimqc.serialization`. Do not bypass validation failures by manually editing checksums or substituting default scientific values.

## 1.9 Reporting API

### 1.9.1 `ReportInput`

`ReportInput(pipeline_metrics, qa_metrics, metadata, resolved_config, asset_manifest={})` is a frozen dataclass with an independently created default asset mapping. `to_dict()` returns a JSON-friendly representation; `write_json(path) -> Path` persists it. There is no automatic `from_stage_results()` constructor.

| Field | Source |
| --- | --- |
| `pipeline_metrics` | Processing audits, in the stage-key structure shown in `pipeline.py` |
| `qa_metrics` | Assessment audits, including separate selected correction checkpoints |
| `metadata` | Run metadata such as date, package version, acquisition mode, and multi-batch flag |
| `resolved_config` | Validated configuration used for the run; explicit per-stage changes must also be represented accurately in custom workflows |
| `asset_manifest` | Logical asset names mapped to report-relative paths, normally returned by `VisualAssetReporter` |

Use `pipeline_result.report_input` for the native pipeline. Custom workflows should build metrics from actual audits and retain the same report context structure; arbitrary dictionaries or a live `StageResult` do not supply the required narrative evidence. Missing evidence is not an invitation to insert numerical defaults.

### 1.9.2 `VisualAssetReporter`

`VisualAssetReporter(base_dir)` establishes the output workspace. `compile_assessor_report(audits, is_multi_batch=True, report_folder="13_Report_Markdown", cols="auto", show_plot=True, *, stage_results=None) -> dict[str, Any]` renders the four audit-backed QA grids and returns report-relative paths. When supplied, the current stage results contribute their evaluated sensitivity summaries and figures to the report manifest.

Pass the same explicit report folder to both reporters: their low-level defaults differ, while the pipeline uses `07_Report_Summary`. Supply named `AssessQualityAuditPayload` objects, not processor instances or SVG paths.

### 1.9.3 Narrative and document export

`NarrativeStatsReporter(base_dir)` reads packaged templates. Its public workflow is `generate_markdown(report_input, report_folder="08_Report_Summary") -> None`, followed optionally by `export_report(pdf_engine="weasyprint") -> bool`. `consolidate_metrics(report_input)` builds the template context from supplied evidence.

```python
from pimqc.reporting import NarrativeStatsReporter

# Use the same root that already contains this run's stage figures.
reporter = NarrativeStatsReporter(base_dir="outputs")
reporter.generate_markdown(
    pipeline_result.report_input,
    report_folder="07_Report_Summary",
)
```

For complete figure references, this example requires a pipeline result originally produced with `output_dir="outputs"`, or a custom `ReportInput` backed by equivalent stage/QA assets. A computation-only result has metrics but no generated assets; writing its narrative alone does not create those figures.

Markdown generation writes `Report_Comprehensive.md`, `Report_Brief.md`, and `Report_Input.json`. Document export checks image references and unresolved template content before conversion; this validation belongs to the narrative reporter, not the visual reporter. Stage reports reference `MV_Classification_Dashboard.svg` where that dashboard is available.

PDF/HTML export uses explicitly provisioned tools such as Pandoc, WeasyPrint, XeLaTeX, and rsvg-convert, with fallback paths. It never downloads or installs dependencies. Missing tools are reported; Markdown and scientific stage outputs remain available. Check the boolean export result. The CLI exits with `0` on success, `1` on input/scientific execution failure, and `2` when scientific processing finishes but report export fails; quiet mode still emits errors. A successful HTML fallback counts as successful report export, not as proof that a PDF exists.

## 1.10 Integration boundaries

The 1.6.0 API retains the composition-based redesign introduced in 1.4.0. New workflows should exchange `MetaboDataset`, `StageResult`, typed audits, and detached plot payloads. Do not recreate the removed `MetaboInt` pandas-subclass contract, attach cross-stage state implicitly to `DataFrame.attrs`, or assume former result dictionaries are accepted.

Some current implementation helpers and the exported `FeatureFilter` facade still exist in source. They are not evidence that pre-1.4 workflows remain compatible; the independent filters and named run entry points above are the recommended application interfaces. Private algorithm workers, caches, and runner internals are not an integration contract.

The scientific core has no Rachis, QIIME 2, or `q2-types` dependency. Framework registration, semantic types, transformers, and plugin pipelines belong in the separate adapter project. Adapters should consume native contracts and serialized artifacts without requiring changes to the core dataset model.

## 1.11 Frozen scorecards and weight sensitivity

Use `run_pipeline` or the [interactive tutorial](../examples/tutorial.ipynb)
to rerank the stored AUTO scorecards. The following configuration enables
this optional analysis at all three stages.

```toml
[WeightSensitivity]
enabled = true
step = 0.01
stages = ["correction", "imputation", "normalization"]
```

The same switch is available to a notebook through its configuration mapping:

```python
from pimqc.io import load_pipeline_config
from pimqc.pipeline import run_pipeline

params = load_pipeline_config("pipeline_parameters.toml")
result = run_pipeline(
    meta_df, int_df, params, output_dir="outputs", weight_sensitivity=True,
)
analyses = result.weight_sensitivity
```

Each enabled stage writes `Weight_Sensitivity/` under its ordinary output
directory (`03_Corrected_Data`, `05_Imputation`, or `06_Normalized_Data`).
Start with `*_Summary.csv` for the rank at configured weights and the fraction
of tested profiles each method wins. `*_Winner_Intervals.csv` gives the switch
weights when one component varies. The frozen scorecard, JSON analysis, grid,
rank frequencies and path scores provide the underlying data. Each evaluated
stage saves one SVG/PDF dashboard. A skipped experiment records its reason in
the JSON together with the frozen scorecard when one exists.
The experiment displays its dashboard in Jupyter through the shared plot preview.
Standalone stage calls retain their AUTO scorecards for the optional experiment.
With no `output_dir`, results stay in `PipelineResult.weight_sensitivity` or
`StageResult.weight_sensitivity` and no files or figures are written.

Omit the boolean argument to follow TOML, or pass `False` to disable an
otherwise enabled run. To run just the weight analysis after scoring,
pass the completed stage results and the pipeline output root:

```python
analyses = pimqc.run_weight_sensitivity(
    result.stage_results, output_dir="outputs", config=params["WeightSensitivity"],
)
```

This explicit call uses the configured stages and grid step even when
automatic sensitivity is disabled. It attaches the analyses to the same
stage results for report compilation. The tutorial places this call in an
optional cell. Run the report cell again to include analyses added later.
For an interactive stage-by-stage run, call
`pimqc.pipeline.compile_stage_report(stage_results, assessments, params, output_dir, export_pdf=False)`
to write the Markdown and JSON and include the completed checks. The function
returns the report input and a boolean indicating successful document conversion.
Use `pimqc.reporting.tables.auto_candidate_table(result)` to inspect the
configured ranking, component scores and eligibility before choosing a sweep.

The CLI accepts `--weight-sensitivity` and `--mask-sensitivity` independently.
Use `--no-weight-sensitivity` or `--no-mask-sensitivity` to disable an
experiment enabled in TOML.

The baseline is the stage's **resolved user weights**, or its defaults when
no override is supplied. There is no second set of sensitivity defaults.
The default `step=0.01` gives 5,151 full-grid points for three supported
components and 176,851 for four; `step=0.02` gives 1,326 and 23,426 respectively.
The step must divide one exactly within numerical tolerance. The full grid
requires every weight to be a multiple of `step` and all weights to sum to one.
Each one-weight path varies one coordinate while preserving the ratios of the
remaining weights. The dashboard labels winner transitions on the continuous
score path to two decimal places. A star marks the resolved AUTO weight.
The grid tables retain the evaluated scores at the configured increment. In a
slice fixing weight `c`, each free coordinate instead changes by
`(1-c)*step`. The exact resolved default is always evaluated independently,
without rounding or adding an extra point to the regular-grid frequency
denominator. The exact Full-fallback weights of 2/3 and 1/3 from the
`4:2` ratio lie between points on the regular 0.01 grid.

Frozen scores are reweighted in batches, and exports store fixed candidate
components once in the scorecard. With an output directory, three- and
four-component point records are stored only in the streamed Grid CSV:
use `artifacts["grid"]`, with `points_storage` and `grid_scope` identifying the
source. Their JSON and returned stage payloads retain summaries and the exact
baseline rather than `analysis["points"]`. One/two-axis plot points remain
inline. `analysis_aliases` records `full_simplex` and `configured_slice` without
duplicating analyses. Without an output directory, full points remain in memory.
These changes alter execution and storage, not scoring,
AUTO eligibility, or tie-breaking semantics.

Three supported components use a ternary grid. Four supported components use
the full four-component simplex for summary counts plus ternary slices at
sample-structure preservation weights of zero, the configured value, and 0.5
for visualization. Correction uses `sample_structure`, normalization uses
`sample_structure_score`. Each slice has its own winner-fraction denominator;
the complete simplex coverage remains separately labelled. Each stage's single
dashboard includes full-grid rank frequencies and one winner strip per
supported component. A star marks the configured weight. To inspect score
margins along the paths, call
`pimqc.plotting.sensitivity.plot_weight_sensitivity_paths(payload)` or open
the stage's Paths CSV. Full-grid heatmap proportions use scored lattice points
as their denominator.
The dashboard uses patchworklib with continuous polygon winner regions derived
from the frozen linear scores. Slice annotations report the winner fractions on the displayed slice. Profile metadata and
interpretation notes remain in the analysis files rather than figure footnotes.
The two-component correction fallback uses a one-dimensional path. As the
QC performance weight varies from zero to one, the sample-structure weight
is its complement. Both OOF components are absent. Fixed-method, skipped or
unevaluable runs report `not_evaluated`.

Evaluated AUTO correction, imputation, and normalization selections expose a JSON-serializable `selection["scorecard"]`. Read `selection` from `result.audit.metrics["selection"]` (normalization also provides `result.audit.selection`); skipped or fixed-method runs need not provide an AUTO scorecard. The snapshot contains transformed component values, input-supported components, fixed eligibility, the active evaluation profile, and deterministic tie-break values. Input-unsupported components are removed for every candidate; a missing candidate component contributes zero while retaining its weight. Full-fallback and OOF-constrained correction profiles remain separate. Default correction ratios are **4:2:2:2** for QC performance, held-out QC gain, OOF consistency and sample structure, and **4:2** for the Full fallback. Imputation uses **4:4:2** for reconstruction, distribution fidelity and sample structure. Normalization uses **3:3:2:2** for RLE alignment, variance stabilization, QC structure and sample structure. Explicit named user ratios override these defaults.

### 1.11.1 Interpreting the AUTO score components

| Stage and default component weight | What earns a higher score | What can influence method comparisons |
| --- | --- | --- |
| Correction · QC performance (40%) | Equal mean of the supported Full QC-RSD and bounded D-ratio improvement scores | Both terms respond to tighter training QCs. Higher study-sample variability can also reduce D-ratio. |
| Correction · held-out QC gain (20%) | Lower QC-RSD after correction of the same withheld injections, compared with their raw values | Incomplete predictions score zero within an eligible unit. A low initial RSD limits the scope for improvement. |
| Correction · OOF consistency (20%) | Similar QC-RSD and D-ratio in Full and held-out fits on common observations | Modest, stable corrections can agree closely even when they remove little drift. |
| Imputation · reconstruction (40%) | Lower NRMSE for all withheld cells, including completed values, relative to a half-global-minimum reference | The denominator is the range of the withheld log intensities. A large range makes absolute errors look small. Within a shared mask it preserves the RMSE ordering. |
| Imputation · distribution (40%) | Lower Jensen–Shannon and normalized Wasserstein distances between observed and delivered held-out values | These distances compare distributions. Predictions can reproduce the histogram while assigning values to the wrong samples. |
| Normalization · QC RLE alignment (30%) | Smaller QC residual center offsets and spreads against other folds of the same QC pool | Methods correcting a shared dilution factor can excel. The reference holds out QC injections, while the transformations use their usual fits. |
| Normalization · QC repeatability (30%) | Lower median repeat dispersion and weaker dependence of dispersion on intensity, weighted 3 to 1 | A transformation that compresses intensities can reduce dispersion. The intensity relationship may change in a different direction. |
| Normalization · QC compactness (20%) | Shorter centroid and pairwise distances between repeated QCs of the same material on a fixed feature scale | Compactness and repeatability both respond to reduced QC scatter. |
| All three stages · study-sample structure (20% per complete profile) | Preservation of neighbors (50%), pairwise distance ranks (25%) and distance scale (25%) among actual samples | This favors transformations that preserve the input geometry. That geometry can include unwanted variation. Independent biological accuracy requires a separate endpoint. |

The same study-sample score is used before the stage weights are applied.
Distance-scale tolerances are 0.25 for the absolute log2 shift and 0.35
for the median relative change. Correction compares the input with its
Full fit, imputation compares the pre-mask input with the final held-out
delivery, and normalization compares its input with the candidate output.
The Full-only correction profile gives study-sample structure one third of the weight.

Correction held-out QC gain is calculated separately for each feature, batch
and fold. The default requires at least three eligible raw held-out QCs with
positive, finite QC-RSD. Each eligible unit earns
`clip((raw_rsd - corrected_rsd) / raw_rsd, 0, 1)`. A missing or invalid
prediction in that unit earns zero. A raw RSD of zero excludes the unit
before candidate comparison. Equal means are taken over folds within a batch,
then batches within a feature, then features. Confidence limits resample
feature summaries. A high consistency score alone can also arise from a small
correction, so read it alongside gain and prediction coverage.

For correction, each entry in `selection["candidate_results"]` includes the
production `auto_score` and its one-based `rank`. The selected method has
rank 1. An ineligible method has no rank. These fields are available with
weight sensitivity disabled.

Correction OOF consistency pairs each eligible feature's Full and held-out QC
observations on common support. For each feature, QC-RSD and bounded D-ratio
similarity are calculated as `2 * min(F, O) / (F + O)`, with a one-sided
zero receiving zero similarity. The two similarities are averaged within each
feature. The **conditional G** averages features with both measurable metric
pairs; the G credited to AUTO divides their sum by the original input-eligible
feature count. Thus unavailable or uninformative pairs do not disappear from
the AUTO denominator. Double-zero pairs are recorded as uninformative, and a
candidate with no complete paired evidence is ineligible for OOF-scored
selection. The audit reports eligible/paired feature counts, QC-cell coverage,
conditional G and signed OOF-minus-Full differences in percentage points
(median, quartiles and 10th/90th percentiles for both metrics).

The similarity is the complement of the per-metric [Canberra distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.canberra.html).
The consistency component weights QC-RSD and D-ratio equally and uses the input-eligible denominator.
Its default relative weight is 20% when all four correction components are supported.

```python
import json
from pimqc.statistics import reweight_scorecard, analyze_weight_sensitivity

selection = correction_result.audit.metrics["selection"]
scorecard = json.loads(json.dumps(selection["scorecard"], allow_nan=False))
baseline = reweight_scorecard(scorecard)  # stored default profile
grid = analyze_weight_sensitivity(scorecard, step=0.01)
print(baseline["winner"], grid["candidate_summary"])

# Hold sample-structure preservation at its resolved weight.
if "sample_structure" in scorecard["supported_components"]:
    structure_slice = analyze_weight_sensitivity(
        scorecard,
        step=0.01,
        fixed_weights={"sample_structure": baseline["effective_weights"]["sample_structure"]},
    )
```

Pass a complete named ratio mapping as `reweight_scorecard(scorecard, weights=...)` for one alternative profile. `analyze_weight_sensitivity` returns per-point rankings/margins and candidate win fractions and rank/score ranges; its default simplex varies only input-supported components. A profile assigning no positive weight to supported components is unscorable (`status="no_supported_weight"`) without changing eligibility. These functions only reweight frozen scores: they do not refit candidates, regenerate masks or folds, or recompute component transformations. Grid win fractions describe sensitivity to the sampled weights; they do not establish robustness across random seeds or datasets. Preserve the scorecard's `profile` and evaluate each Full/OOF profile separately.

To regenerate tables and dashboards from a saved scorecard without fitting:

```python
import json
from pathlib import Path
from pimqc.statistics.sensitivity_output import export_weight_sensitivity

card = json.loads(Path("Correction_Weight_Sensitivity_Scorecard.json").read_text(encoding="utf-8"))
analysis = export_weight_sensitivity(card, "replotted", step=0.01, show_plot=True)
```

Weight sensitivity and mask sensitivity answer different questions: the first
changes score weights on a frozen evaluation; the second changes withheld
observations and requires new imputation runs. A stable winner on a weight grid
does not validate reconstruction at genuinely missing entries.

## 1.12 Correction observation support and stable dispersion

`result.audit.metrics["selection"]["full_blocks"]["by_batch"]` records the final Full deliveries by acquisition batch. The table counts observed, non-Blank feature blocks with usable predictions, including a separate count of partial output. It also counts unsupported passthrough, complete output failure, native SERRF blocks without a fitted forest, and blocks with no observed inputs. Each completed candidate exports these counts to `Correction_Full_Block_Summary.csv`. Native fit counts are nullable. A global spline can cover several batches with a single feature model. Joint and opaque providers retain their delivery counts and their available native diagnostics.

The default `QC_SUPPORT_POLICY` in `pimqc.processing.correction.qc_validation` requires four original valid QC observations and four distinct training orders per feature and batch, with five QCs for OOF evaluation. The configured policy derives its thresholds from `min_qc_for_correction`, `min_distinct_orders` and `min_qc_for_oof`. Both QC-RSD and D-ratio require three valid evaluation QCs per feature and batch. D-ratio also requires three Subject observations. OOF counts are checked after stitching held-out predictions across folds and excluding training anchors. The fold planner can increase the fold count to preserve sufficient training QCs. Unsupported blocks pass through and are excluded from scoring.

Common input support shortage switches all AUTO candidates to Full scoring with a warning. A candidate-specific missing paired RSD/D constraint makes that candidate diagnostic-only in OOF mode; it cannot downgrade healthy candidates. Selection audits record the policy, executed folds, per-block support and candidate validity. Missing candidate outputs retain the original score denominator, including the median QC-RSD improvement component.

The bounded D-ratio is `100 * SD(QC) / hypot(SD(QC), SD(Subject))`. Dispersion calculations remove a group origin and use a common binary scale before evaluating variances, avoiding overflow and unit-dependent absolute tolerances. Two constant groups have undefined D; one constant group can give a valid 0 or 100. Algebraically saturated RUV control projections are separately marked as degenerate evidence. Finite dispersion on extreme output does not establish that the model output is scientifically valid.

## 1.13 Explicit Full fitting without validation workloads

`SignalCorrector.fit_full()`, `MissingValueImputer.fit_full()` and
`DataNormalizer.fit_full()` return a `FullFitResult` with `frame`, `seconds`,
`method`, `implementation`, and an `audit` of effective parameters and provider
diagnostics. Correction also returns its named `stages`. They use the same
production fitting kernels and delivery policies as the regular stage calls.
An explicit method is required; AUTO depends on evaluation and is rejected.

```python
from pimqc import SignalCorrector, MissingValueImputer, DataNormalizer

corrected = SignalCorrector(data, base_est="QC-RLSC", implementation="python").fit_full()
imputed = MissingValueImputer(data, r_route_method="RF", implementation="r").fit_full()
normalized = DataNormalizer(completed_data, norm_method="VSN", implementation="python").fit_full()
print(imputed.seconds, imputed.audit["rf_fits"])
```

The timer includes required input preparation, fitting, prediction and output
restoration. Processor construction/imports, extra OOF refits, artificial mask
evaluation, quality scores, serialization and plots are excluded. The regular
stage methods retain their validation behavior. For recovery validation, make
an independently masked input and call `fit_full()` separately; do not combine
that call's time with the final fit on the original input. When `auto_methods` includes RF, AUTO evaluates it
through the regular imputation stage on the shared candidate mask.

This measures the actual provider adapter, not an isolated forest kernel.
In particular, original R SERRF may refit its source worker for several
feature/batch support groups. Check the provenance and effective parameters
before attributing a runtime difference entirely to Python versus R.
