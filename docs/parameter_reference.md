# π-MetaboQC 1.6.0 parameter reference

Find a setting by section or search for its exact name. For study-specific
choices, start with [parameter selection](parameter_selection.md). For file
loading and overrides, see [configuration](configuration.md).

[Dataset](#dataset) · [QualityAssessor](#qualityassessor) · [FeatureFilter](#featurefilter) · [SignalCorrector](#signalcorrector) · [MissingValueImputer](#missingvalueimputer) · [DataNormalizer](#datanormalizer) · [WeightSensitivity](#weightsensitivity)

This page covers 134 settings in 7 sections.
The [primary TOML](../src/pimqc/resources/demo/pipeline_parameters.toml) sets 65 and the
[advanced TOML](../src/pimqc/resources/demo/pipeline_parameters.advanced.toml) sets 39.
The remaining 30 come from model defaults or linked
validation rules.
Nested records and the loader directive `advanced_config` do not count as
separate settings. The tutorial differs from the model in **19 values**,
including explicit candidate lists. Some changes leave the fit unchanged.

**How to read each row.** Default means the value in `PipelineConfig()`.
Tutorial means the validated value after both TOMLs load, before data-dependent
choices and runtime overrides. The word in parentheses identifies its source.
Omit a key in TOML to accept its default. JSON `null` and the string `"None"`
have different meanings. Use the exact listed spelling inside arrays.
Numbers may be integers or decimals unless an integer is specified.

**Shared constraints.** Use distinct entries in candidate, sensitivity and
stage lists. For score tables, supply all the named ratios shown in the default.
Use finite nonnegative numbers with at least one positive value. See
[AUTO selection](auto_selection.md) for how the stage handles missing evidence.
The schema checks types and bounds. The notes below also cover conditions
checked at fit time and interactions between settings.

## Dataset

Replace the tutorial feature lists and role labels with entries from [your own data](input_data.md). A sample ID identifies one injection, even when the same subject was measured repeatedly.

### Acquisition and metadata

| Setting and values | Default, tutorial and use |
| --- | --- |
| `mode`<br>`"POS"`, `"NEG"`, `"Pos"`, `"Neg"`, `"Positive"`, `"Negative"`, `"ESI+"`, `"ESI-"`, `"None"`, `"N/A"` | Default `"ESI+"`<br>Tutorial (primary) same<br>Label the acquisition polarity in figures and files. Keep a distinct feature ID and configuration for each polarity. |
| `sample_name`<br>string | Default `"Sample Name"`<br>Tutorial (primary) same<br>Name the injection ID column. Match intensity headers exactly, including leading zeros and file extensions. |
| `sample_type`<br>string | Default `"Sample Type"`<br>Tutorial (primary) same<br>Name the column that distinguishes study injections, pooled QCs and blanks. Set its labels in sample_dict. |
| `bio_group`<br>string or `null` | Default `"Bio Group"`<br>Tutorial (primary) same<br>Name the biological group column for coverage checks. If unavailable, check the QC-based rule in mv_qc_tol. Avoid using batch as a substitute. |
| `group_order`<br>list of (string) or `null` | Default `[]`<br>Tutorial (primary) same<br>List groups in display order. Leave the list empty for alphabetical order. This setting has no effect on acquisition order. |
| `batch`<br>string | Default `"Batch"`<br>Tutorial (primary) same<br>Name the acquisition batch column. Check the distribution of groups and QCs across batches before fitting drift. |
| `inject_order`<br>string | Default `"Inject Order"`<br>Tutorial (primary) same<br>Name the numeric injection position column. Verify unique positions within each batch and preserve the acquisition log. |
| `boundary`<br>`"IQR"`, `"sigma"` | Default `"IQR"`<br>Tutorial (primary) same<br>Choose the IQR or sigma rule for diagnostic outlier limits. Use one rule across stages when comparing flags. |
| `global_seed`<br>integer ≥ 0 | Default `0`<br>**Tutorial** (primary) `123`<br>Set the shared random seed. To isolate a source of variation, change only the fold, model or mask seed for that stage. |

### References and injection order

| Setting and values | Default, tutorial and use |
| --- | --- |
| `internal_standard`<br>list of (string) | Default `[]`<br>**Tutorial** (primary) [`"Phenylalanine-d5"`, `"Choline-d4"`, `"CA-d4"`, `"CDCA-d4"`, `"Carnitine C10:0-d3"`, `"FFA 18:0-d3"`, `"FFA 16:0-d3"`, `"IS-PC"`, `"IS-TG"`, `"IS-CER"`, `"IS-SM"`, `"IS-PE"`, `"IS-LPC"`, `"IS_PC 38:0+AcO"`, `"IS_PE 30:0-H"`, `"IS_LPC 19:0+AcO"`, `"IS_SM 30:1;2+AcO"`, `"IS_FFA C16:0-d3"`, `"IS_FFA C18:0-d3"`]<br>List internal standard feature IDs in this matrix. Check how many match and whether RUV uses them as controls. |
| `outlier_ref_feat`<br>list of (string) | Default `[]`<br>**Tutorial** (primary) [`"Creatinine"`]<br>List stable reference feature IDs for outlier checks. Leave empty if none are justified. Check their use as RUV controls. |
| `resort_inject_order`<br>`"Auto"`, `"None"` or boolean | Default `"Auto"`<br>Tutorial (primary) same<br>Auto shifts batches when order ranges overlap. Use true to force reordering or false or "None" to preserve positions. Resolve missing or duplicate positions within a batch first. |
| `sample_dict`<br>table of string values | Default {`"Actual sample"` = `"Sample"`, `"Blank sample"` = `"Blank"`, `"QC sample"` = `"QC"`}<br>Tutorial (primary) same<br>Map each standard role key to the exact label in the sample type column. Keep QC material and biological group in separate columns. |

## QualityAssessor

The numeric type matters. With four usable reference features, `1` means one flagged feature, `1.0` means four, and `0.5` means two. Review diagnostic flags before deciding to exclude samples.

### Diagnostics

| Setting and values | Default, tutorial and use |
| --- | --- |
| `export_individual_panels`<br>boolean | Default `false`<br>Tutorial (primary) same<br>Save individual QA panels for inspection or figure assembly. Leave off to limit the number of files. |
| `corr_method`<br>`"Spearman"`, `"Pearson"` | Default `"Spearman"`<br>Tutorial (primary) same<br>Use Spearman for rank association or Pearson for linear association in sample diagnostics. Hold the choice fixed when comparing stages. |
| `scaling_method`<br>`"Auto-scaling"`, `"Pareto-scaling"`, `"None"` | Default `"Auto-scaling"`<br>Tutorial (primary) same<br>Choose scaling for the local QA analysis, including PCA. The delivered intensity matrix is unchanged. |
| `is_outlier_threshold`<br>fraction from 0.0 to 1.0 or integer ≥ 1 | Default `0.75`<br>**Tutorial** (primary) `0.5`<br>Flag injections by the number of affected internal standards. Use a fraction from 0.0 to 1.0, rounded up to at least one feature, or an integer count of at least 1. |
| `orf_outlier_threshold`<br>fraction from 0.0 to 1.0 or integer ≥ 1 | Default `0.5`<br>Tutorial (primary) same<br>Apply the same fraction or count rule to usable outlier reference features. Check how many matched before setting the cutoff. |

## FeatureFilter

Use fractions for missingness and precision. For example, `0.30` means 30%. Rescue rules can overlap and historical `mnar_*` names describe processing decisions. A rescue alone does not establish a missingness mechanism. See the [diagnostic reference fields](#missingnessdiagnosticreference).

### Coverage and batch absence

| Setting and values | Default, tutorial and use |
| --- | --- |
| `sample_mv_tol`<br>number ≥ 0.0 and ≤ 1.0 | Default `0.5`<br>Tutorial (primary) same<br>Remove study or QC injections whose fraction of missing features exceeds this limit. Recount QCs by batch afterward. |
| `mv_global_tol`<br>number ≥ 0.0 and ≤ 1.0 | Default `0.7`<br>Tutorial (primary) same<br>Set the maximum missing fraction across retained columns, including blanks. Features above it cannot enter either rescue route. |
| `batch_absence_policy`<br>`"flag"`, `"exclude"` | Default `"flag"`<br>**Tutorial** (primary) `"exclude"`<br>If an evaluable batch has no detections among retained study and QC injections, flag records the absence and continues screening. Use exclude to remove the feature before rescue. |
| `mv_qc_tol`<br>number ≥ 0.0 and ≤ 1.0 | Default `0.3`<br>Tutorial (primary) same<br>Set the maximum QC missing fraction for regular coverage when biological groups are unavailable. With valid groups, coverage uses mv_group_tol. |
| `mv_group_tol`<br>number ≥ 0.0 and ≤ 1.0 | Default `0.5`<br>Tutorial (primary) same<br>Require at least one study group at or below this missing fraction when groups are available. Inspect denominators for small groups. |

### Rescue rules and distribution tests

| Setting and values | Default, tutorial and use |
| --- | --- |
| `mnar_group_mv_tol`<br>number ≥ 0.0 and ≤ 1.0 | Default `0.8`<br>Tutorial (primary) same<br>Rescue a feature with a group at or above this missing fraction and a group meeting mv_group_tol. Check both counts before interpreting the pattern. |
| `mnar_qc_mv_tol`<br>number ≥ 0.0 and ≤ 1.0 | Default `0.2`<br>Tutorial (primary) same<br>Require QC missingness strictly above this fraction for low-intensity rescue. The intensity and applicable coverage criteria must also hold. |
| `mnar_intensity_pct`<br>number ≥ 0.0 and ≤ 1.0 | Default `0.1`<br>Tutorial (primary) same<br>Set the quantile of measured QC feature medians for low-intensity rescue. A median at or below that cutoff qualifies. A feature with no QC measurement cannot qualify by this rule. |
| `joint_test_routing`<br>boolean | Default `false`<br>**Tutorial** (primary) `true`<br>Enable the paired study-sample tests and force the metabimpute_legacy diagnostic profile. Set imputation_policy separately to use those tests for cell routing. |
| `missingness_diagnostics`<br>boolean | Default `false`<br>**Tutorial** (primary) `true`<br>Compute missingness distribution diagnostics. Review unassessable features and the reference used before interpreting the tests. |
| `missingness_diagnostic_profile`<br>`"independent_reference"`, `"metabimpute_legacy"` | Default `"independent_reference"`<br>**Tutorial** (primary) `"metabimpute_legacy"`<br>Use an independent reference or the legacy paired tests. Joint testing selects the legacy profile and rejects independent references. |
| `missingness_diagnostic_references`<br>list of (MissingnessDiagnosticReference) | Default `[]`<br>Tutorial (model) same<br>Supply reference records on the declared scale for independent diagnostics. Include provenance and specify mean and sd together when using a normal reference. |
| `missingness_diagnostic_min_observed`<br>integer ≥ 2 | Default `8`<br>Tutorial (model) same<br>Set the minimum observations for a diagnostic comparison. Check the number of eligible features in each stratum. |
| `missingness_diagnostic_ks_sim`<br>integer ≥ 1 | Default `100`<br>Tutorial (model) same<br>Set the simulation count for the KS diagnostic. Check numerical stability near the decision threshold before increasing the workload. |
| `missingness_diagnostic_permutations`<br>integer ≥ 1 | Default `1000`<br>Tutorial (model) same<br>Set the permutation count for distribution testing. Increase it to examine unstable test results independently of imputation mask repeats. |

### Quality after correction

| Setting and values | Default, tutorial and use |
| --- | --- |
| `blank_qc_ratio_tol`<br>number ≥ 0.0 | Default `0.2`<br>Tutorial (primary) same<br>Set the maximum mean blank intensity divided by mean QC intensity. The check needs both roles and treats a missing blank mean as zero. |
| `qc_rsd_tol`<br>number ≥ 0.0 and ≤ 1.0 | Default `0.3`<br>Tutorial (primary) same<br>Set the maximum sample standard deviation divided by the mean of measured QCs after correction. Check observation counts near the cutoff. |
| `rescued_qc_rsd_policy`<br>`"evaluate"`, `"exempt"` or `null` | Default `null`<br>**Tutorial** (primary) `"evaluate"`<br>Apply the precision cutoff to measurable rescued features with evaluate or exempt them with exempt. Omission selects evaluate with joint testing and exempt otherwise. Review unverified precision separately. |

## SignalCorrector

Full fits use all eligible training QCs. Out-of-fold (OOF) evaluation scores QCs withheld from each fit. Check each batch and feature separately. With an omitted full-fit minimum, the schema checks the OOF and distinct-order limits against four training QCs before the runtime sparse-QC rule is applied. R adapters require the standard QC-SVR, QC-RFSC and SERRF method minima of four and the SERRF split minimum of five. See [provider restrictions](r_backend.md).

### Correction candidates and weights

| Setting and values | Default, tutorial and use |
| --- | --- |
| `implementation`<br>`"python"`, `"r"` | Default `"python"`<br>Tutorial (primary) same<br>Choose the preferred engine for methods with both providers. Check dependencies and record the actual provider for each candidate. |
| `score_weights_complete`<br>table of number values | Default {`"qc_performance"` = `4.0`, `"heldout_qc_gain"` = `2.0`, `"oof_consistency"` = `2.0`, `"sample_structure"` = `2.0`}<br>Tutorial (primary) same<br>Weight full-fit QC performance, held-out QC gain, full and held-out consistency, and study-sample structure when common validation evidence exists. |
| `score_weights_full_fallback`<br>table of number values | Default {`"qc_performance"` = `4.0`, `"sample_structure"` = `2.0`}<br>Tutorial (primary) same<br>Weight QC performance and study-sample structure when common out-of-fold evidence is unavailable. Report the reduced evidence base. |
| `base_est`<br>`"QC-SVR"`, `"QC-RFSC"`, `"QC-RLSC"`, `"QC-RSC"`, `"SERRF"`, `"MetaNorm-rLOESS"`, `"MetaNorm-rGAM"`, `"MetaNorm-tGAM"`, `"TIGER"`, `"Cubic spline correction"`, `"RUV"`, `"RUV-III"`, `"QC-RUV"`, `"QCRUV"`, `"WaveICA 2.0"`, `"WaveICA2"`, `"WAVEICA2"`, `"WaveICA2.0"`, `"WAVEICA2.0"`, `"WaveICA-2.0"`, `"WAVEICA-2.0"`, `"Auto"`, `"AUTO"` | Default `"Auto"`<br>Tutorial (primary) same<br>Use Auto to compare eligible methods or select a fixed method to follow a prespecified analysis. Fit-only calls need an explicit method. |
| `auto_methods`<br>nonempty list of (`"SERRF"`, `"RUV-III"`, `"QC-RUV"`, `"WaveICA 2.0"`, `"QC-RLSC"`, `"QC-RSC"`, `"MetaNorm-rLOESS"`, `"MetaNorm-rGAM"`, `"MetaNorm-tGAM"`, `"QC-SVR"`, `"QC-RFSC"`, `"TIGER"`, `"Cubic spline correction"`) or `null` | Default `null`<br>**Tutorial** (primary) [`"SERRF"`, `"RUV-III"`, `"WaveICA 2.0"`, `"QC-RLSC"`, `"MetaNorm-rLOESS"`, `"MetaNorm-rGAM"`, `"MetaNorm-tGAM"`, `"Cubic spline correction"`, `"QC-SVR"`, `"TIGER"`, `"QC-RFSC"`, `"QC-RSC"`]<br>List distinct candidates in evaluation order. The built-in pool omits QC-RUV and skips QC-RFSC in statTarget-global mode unless explicitly requested. |

### Ordinary QC-RLSC

| Setting and values | Default, tutorial and use |
| --- | --- |
| `loess_span`<br>number > 0.0 and ≤ 1.0 | Default `0.3`<br>**Tutorial** (advanced) `0.5`<br>Set the fraction of observations in an ordinary QC-RLSC window when rlsc_span_selection is fixed. GCV chooses its own span. |
| `loess_degree`<br>`1`, `2` | Default `2`<br>Tutorial (advanced) same<br>Choose a local linear or quadratic fit for ordinary QC-RLSC. Check held-out coverage when local QC support is sparse. |
| `rlsc_span_selection`<br>`"fixed"`, `"gcv"` | Default `"gcv"`<br>Tutorial (advanced) same<br>Use continuous generalized cross-validation for QC-RLSC or choose fixed to reproduce a prespecified window. |
| `rlsc_span_grid`<br>nonempty list of (number) | Default [`0.3`, `0.5`, `0.7`]<br>Tutorial (model) same<br>Retained for compatibility. Each span must be above 0 and at most 1. Use rlsc_span_range to tune continuous GCV. |
| `rlsc_span_range`<br>pair of numbers | Default [`0.05`, `0.95`]<br>Tutorial (advanced) same<br>Set ascending QC-RLSC search bounds with 0 < lower < upper <= 1. Inspect boundary solutions. Keep the reference range for R. |
| `rlsc_gcv_tolerance`<br>number > 0 | Default `0.0001220703125`<br>Tutorial (advanced) same<br>Set the numerical tolerance for the QC-RLSC span search. Vary it only for Python convergence checks. |
| `rlsc_min_qc`<br>integer ≥ 3 | Default `7`<br>Tutorial (model) same<br>Retained for compatibility. Use the shared training and validation thresholds to change QC support requirements. |

### MetaNorm-rLOESS

| Setting and values | Default, tutorial and use |
| --- | --- |
| `rloess_span_selection`<br>`"gcv"`, `"fixed"` | Default `"gcv"`<br>Tutorial (advanced) same<br>Choose GCV or a fixed window for Python MetaNorm-rLOESS. The original R worker requires its default GCV settings. |
| `rloess_span`<br>number > 0.0 and ≤ 1.0 | Default `0.75`<br>Tutorial (advanced) same<br>Specify the fixed Python MetaNorm-rLOESS window fraction. Check local support in every training fold. |
| `rloess_iterations`<br>integer ≥ 1 | Default `4`<br>Tutorial (advanced) same<br>Set the Python MetaNorm-rLOESS fit count including the initial fit. The R worker requires the default value. |

### Cubic spline correction

| Setting and values | Default, tutorial and use |
| --- | --- |
| `spline_scope`<br>`"global"`, `"batch"` | Default `"global"`<br>Tutorial (model) same<br>Fit one cubic smoothing spline across observed injection positions or fit each batch separately. Verify positions across batches before using global. |
| `spline_spar`<br>number or `null` | Default `null`<br>Tutorial (model) same<br>Fix the smoothing parameter for Cubic spline correction. Omit it for GCV on training QCs. QC-RSC uses a separate method. |
| `spline_spar_range`<br>pair of numbers | Default [`0.5`, `1.5`]<br>Tutorial (model) same<br>Set two ascending finite GCV bounds for Cubic spline correction. The bounds matter only when spline_spar is omitted. |

### QC-RFSC

| Setting and values | Default, tutorial and use |
| --- | --- |
| `rf_n_tree`<br>integer > 0 | Default `500`<br>Tutorial (advanced) same<br>Set the number of trees per QC-RFSC forest. Compare held-out results and computing time at fixed seeds. |
| `rf_min_samples_split`<br>integer ≥ 2 or `null` | Default `null`<br>Tutorial (model) same<br>Set the QC-RFSC node split minimum. The usual value is 6. A compatible three-QC Python AUTO batch fit uses 2 when omitted. |
| `rf_min_samples_leaf`<br>integer ≥ 1 | Default `1`<br>Tutorial (advanced) same<br>Set the Python QC-RFSC minimum observations per leaf. Three-QC batch fits require 1. |
| `rf_max_features`<br>number or `"sqrt"`, `"log2"` | Default `1.0`<br>Tutorial (advanced) same<br>Use a predictor fraction above 0 and at most 1, or a named rule, for Python QC-RFSC splits. The reference uses injection order alone. |
| `rf_bootstrap`<br>boolean | Default `true`<br>Tutorial (advanced) same<br>Resample training observations with replacement in Python QC-RFSC. Keep enabled for comparison with the reference. |
| `rfsc_mode`<br>`"batch"`, `"statTarget-global"` | Default `"batch"`<br>Tutorial (advanced) same<br>Fit QC-RFSC by batch or select the pooled statTarget-global reference explicitly. Verify the joint acquisition sequence before pooling. |

### SERRF

| Setting and values | Default, tutorial and use |
| --- | --- |
| `serrf_n_tree`<br>integer > 0 | Default `500`<br>Tutorial (advanced) same<br>Set trees per SERRF forest. Record the effective tree count and seed when comparing runs. |
| `serrf_source_mode`<br>`"original"`, `"adapted"` | Default `"adapted"`<br>Tutorial (advanced) same<br>Keep the original R SERRF forest seed of 1 or use adapted to pass the model seed. Record the source and any missing-value adaptations. |
| `serrf_corr_features`<br>integer ≥ 0 | Default `10`<br>**Tutorial** (advanced) `5`<br>Set correlated predictors per SERRF target. R requires at least two predictors and more features than predictors. Inspect support in small matrices. |
| `serrf_r_source`<br>string or `null` | Default `null`<br>Tutorial (model) same<br>Give the local path to the pinned Shiny-SERRF source for the R adapter. Verify its identity before use and keep local paths out of shared presets. |
| `serrf_backend`<br>`"threading"`, `"loky"` | Default `"loky"`<br>Tutorial (advanced) same<br>Choose thread or process workers for Python SERRF feature tasks. Keep loky for the R adapter. |
| `serrf_batch_size`<br>`"auto"` or integer ≥ 1 | Default `"auto"`<br>Tutorial (advanced) same<br>Group Python SERRF feature tasks for joblib. Use auto or a positive task count. The R adapter requires auto. |

### QC-SVR

| Setting and values | Default, tutorial and use |
| --- | --- |
| `svr_kernel`<br>`"rbf"`, `"linear"`, `"poly"` | Default `"rbf"`<br>Tutorial (advanced) same<br>Choose the Python QC-SVR kernel. Inspect drift and held-out prediction error before changing the reference radial kernel. |
| `svr_c`<br>number > 0.0 | Default `1.0`<br>Tutorial (advanced) same<br>Set the Python QC-SVR error penalty. Evaluate it with epsilon and gamma on the same folds. The R reference requires 1. |
| `svr_epsilon`<br>number ≥ 0.0 | Default `0.1`<br>Tutorial (advanced) same<br>Set the Python QC-SVR insensitive interval on the fitted scale. The R reference requires 0.1. |
| `svr_gamma`<br>`"scale"`, `"auto"` or number | Default `1.0`<br>Tutorial (advanced) same<br>Choose a positive kernel coefficient or a scaling rule for Python QC-SVR. The linear kernel ignores gamma. The R reference requires 1. |

### RUV controls

| Setting and values | Default, tutorial and use |
| --- | --- |
| `ruv_k`<br>integer > 0 | Default `5`<br>Tutorial (advanced) same<br>Set the number of unwanted factors for RUV. Check training replicate structure, control rank and loss of sample structure for each fold. |
| `ruv_control_features`<br>list of (string) or `null` | Default `null`<br>Tutorial (model) same<br>List explicit control IDs for strict checking. Otherwise inspect the automatic standard and reference set and any fallback to all eligible features. |
| `ruv_replicate_column`<br>string or `null` | Default `null`<br>Tutorial (model) same<br>Name a column identifying genuine technical replicates for RUV. Biological group membership cannot establish technical replication. |

### WaveICA

| Setting and values | Default, tutorial and use |
| --- | --- |
| `waveica_components`<br>integer > 0 | Default `10`<br>Tutorial (advanced) same<br>Set the number of WaveICA components. Check matrix rank and the number removed before increasing it. |
| `waveica_cutoff`<br>number ≥ 0.0 and ≤ 1.0 | Default `0.1`<br>Tutorial (advanced) same<br>Remove components with injection-order adjusted R squared at or above this cutoff. Check which components and study patterns change. |
| `waveica_alpha`<br>number ≥ 0.0 and ≤ 1.0 | Default `0.0`<br>Tutorial (advanced) same<br>Set the stICA weighting for R WaveICA. Python requires 0. |
| `waveica_levels`<br>integer > 0 or `null` | Default `null`<br>Tutorial (model) same<br>Choose native wavelet decomposition depth to fit the acquisition length. Leave unset for R. |
| `waveica_spline_knots`<br>integer ≥ 3 | Default `5`<br>Tutorial (advanced) same<br>Keep 5 for the Python GAM and for R. Other values switch Python to a legacy fixed-knot spline. |
| `waveica_max_iter`<br>integer > 0 | Default `1000`<br>Tutorial (advanced) same<br>Limit Python WaveICA optimization iterations. Inspect convergence before raising the limit. R requires the default. |

### Training support and validation

| Setting and values | Default, tutorial and use |
| --- | --- |
| `regression_backend`<br>`"threading"`, `"loky"` | Default `"loky"`<br>Tutorial (advanced) same<br>Select joblib threads or processes for Python QC-SVR and batch QC-RFSC feature tasks. Compare memory and timing under a fixed worker budget. |
| `regression_batch_size`<br>`"auto"` or integer ≥ 1 | Default `"auto"`<br>Tutorial (advanced) same<br>Use auto or a positive number of regression tasks per joblib dispatch. Tune for scheduling overhead independently of analytical batches. |
| `cv_folds`<br>integer ≥ 2 | Default `5`<br>**Tutorial** (primary) `3`<br>Request within-batch QC folds. The splitter can reduce the count. Verify training and held-out counts and common feature support. |
| `min_qc_for_correction`<br>integer ≥ 3 or `null` (strict type for supplied values) | Default `null`<br>Tutorial (model) same<br>Set the per-feature, per-batch full-fit QC minimum. Usually 4, it can fall to 3 for compatible Python AUTO fits when the smallest batch has exactly three QCs. |
| `svr_min_qc`<br>integer ≥ 3 or `null` (strict type for supplied values) | Default `null`<br>Tutorial (model) same<br>Set the Python QC-SVR training minimum. The shared minimum also applies. A fixed three-QC fit requires both minima at 3. |
| `rfsc_min_qc`<br>integer ≥ 3 or `null` (strict type for supplied values) | Default `null`<br>Tutorial (model) same<br>Set the Python QC-RFSC training minimum. A three-QC batch fit also needs a split minimum of 2 or 3 and a leaf minimum of 1. |
| `serrf_min_qc`<br>integer ≥ 3 or `null` (strict type for supplied values) | Default `null`<br>Tutorial (model) same<br>Set the Python SERRF training minimum. Verify the shared minimum, split size and usable correlated predictors. |
| `serrf_min_samples_split`<br>integer ≥ 2 or `null` (strict type for supplied values) | Default `null`<br>Tutorial (model) same<br>Set the Python SERRF split minimum. The usual value is 5. A three-QC fit requires 2 or 3. |
| `min_qc_for_oof`<br>integer ≥ 4 (strict type for supplied values) | Default `5`<br>Tutorial (primary) same<br>Set the minimum original positive QCs per feature and batch for validation. It must exceed the full-fit minimum. Fold assignment and method support are additional conditions. |
| `min_distinct_orders`<br>integer ≥ 1 or `null` (strict type for supplied values) | Default `null`<br>Tutorial (model) same<br>Require distinct training QC positions up to the full-fit minimum. Omission uses the smaller of four and that minimum. Check source duplicates before changing it. |
| `qc_validation_strategy`<br>`"random"`, `"blocked"` | Default `"random"`<br>Tutorial (primary) same<br>Use random within-batch folds or withhold contiguous positions with blocked to test time-local prediction. Neither strategy withholds an entire batch. |
| `fold_seed`<br>integer ≥ 0 or `null` | Default `null`<br>Tutorial (model) same<br>Set the QC fold seed independently of model fitting. Omission inherits global_seed. |
| `model_seed`<br>integer ≥ 0 or `null` | Default `null`<br>Tutorial (model) same<br>Set the seed for stochastic correction models. Omission inherits global_seed. Original R SERRF fixes its own forest seed. |
| `qc_reserve_boundary_anchors`<br>boolean | Default `false`<br>Tutorial (primary) same<br>Keep the first and last QC per batch in training. Recount eligible held-out injections and exclude boundary claims when enabled. |
| `inject_order_mode`<br>`"observed"`, `"serialized"` | Default `"serialized"`<br>Tutorial (primary) same<br>Use stable serialized acquisition coordinates by default. Inspect observed spacing for diagnostics and verify the separate global spline rule. |
| `n_jobs`<br>integer (-1 or ≥ 1) | Default `-1`<br>Tutorial (primary) same<br>Budget correction workers. Use -1 for all available CPUs or a positive limit on shared systems. Parallel support varies by method. |

## MissingValueImputer

Use `r_route_method` and `s_route_method` in new configurations. Validated dictionaries retain `mar_method` and `mnar_method`, respectively. Supply only one name per setting. The `joint_tests` policy enables joint testing in FeatureFilter. Turning on the tests in FeatureFilter alone leaves the imputation policy unchanged. See [censoring evidence](#censoringevidence).

### Cell routing and delivery

| Setting and values | Default, tutorial and use |
| --- | --- |
| `imputation_policy`<br>`"role_aware"`, `"legacy_routes"`, `"joint_tests"` | Default `"role_aware"`<br>Tutorial (primary) same<br>Use role_aware to assess original gaps by batch and role, joint_tests to use paired study-sample tests, or legacy_routes to follow historical feature routes. |
| `censoring_evidence`<br>list of (CensoringEvidence) | Default `[]`<br>Tutorial (primary) same<br>Document independent censoring evidence once per feature, role and batch for original gaps. This requires a cell-level policy. |
| `completion_policy`<br>`"auto"`, `"complete"`, `"retain"` | Default `"auto"`<br>**Tutorial** (primary) `"complete"`<br>Choose complete for fallback and possible exclusions or retain to allow residual gaps. Auto requests complete delivery only for role_aware. Explicit complete is incompatible with legacy_routes. |
| `candidate_completion_policy`<br>`"auto"`, `"complete"`, `"retain"` | Default `"auto"`<br>Tutorial (model) same<br>Control completion during masked candidate evaluation. Auto requests completion unless the final completion_policy is retain. Compare direct predictions with fallback counts. |
| `completion_min_observed`<br>integer ≥ 2 | Default `3`<br>Tutorial (model) same<br>Require this many observed donors for the role or QC-pool median fallback. Review excluded features when donor support is low. |
| `completion_qc_pool_column`<br>string or `null` | Default `null`<br>Tutorial (model) same<br>Name the material column to keep QC donor pools separate across batches. Verify the sample count per pool before reconstruction. |

### Imputation methods and weights

| Setting and values | Default, tutorial and use |
| --- | --- |
| `implementation`<br>`"python"`, `"r"` | Default `"python"`<br>Tutorial (primary) same<br>Choose the preferred imputation engine for BPCA, QRILC and RF. Check the provider recorded for each route. |
| `r_route_implementation`<br>`"python"`, `"r"` or `null` | Default `null`<br>Tutorial (model) same<br>Override the reconstruction provider for methods with both engines. Omission inherits the stage preference. The route name refers to reconstruction. |
| `s_route_implementation`<br>`"python"`, `"r"` or `null` | Default `null`<br>Tutorial (model) same<br>Override the censoring provider for dual-provider methods. Omission inherits the stage preference. Verify QRILC dependencies when choosing R. |
| `score_weights`<br>table of number values or `null` | Default {`"reconstruction"` = `4.0`, `"distribution"` = `4.0`, `"sample_structure"` = `2.0`}<br>Tutorial (primary) same<br>Weight masked reconstruction, distribution preservation and study-sample structure. Compare the composite ranking with error and prediction coverage. |
| `s_route_method`<br>`"Row-wise"`, `"Column-wise"`, `"Global"`, `"QRILC"` | Default `"QRILC"`<br>Tutorial (primary) same<br>Choose the censoring or legacy special-handling method. Under role_aware, a rescue label alone cannot assign a cell to QRILC. |
| `mnar_fraction`<br>number > 0.0 | Default `0.5`<br>Tutorial (advanced) same<br>Set the multiplier for constant minimum-based fills. It does not control the masked fraction. |
| `r_route_method`<br>`"Auto"`, `"MinProb"`, `"Perseus"`, `"QRILC"`, `"KNN"`, `"LLS"`, `"BPCA"`, `"Median"`, `"RF"` | Default `"Auto"`<br>Tutorial (primary) same<br>Choose Auto for a shared masked comparison or specify a reconstruction method. Perseus requires legacy_routes. Check the final delivery records for fallback. |
| `auto_methods`<br>nonempty list of (`"KNN"`, `"Median"`, `"LLS"`, `"BPCA"`, `"RF"`, `"MinProb"`, `"QRILC"`) or `null` | Default `null`<br>**Tutorial** (primary) [`"KNN"`, `"Median"`, `"LLS"`, `"BPCA"`, `"MinProb"`, `"QRILC"`]<br>List distinct reconstruction candidates in evaluation order. Add RF explicitly to benchmark it and budget for repeated fits. |

### Reconstruction settings

| Setting and values | Default, tutorial and use |
| --- | --- |
| `knn_neighbors`<br>integer > 0 | Default `5`<br>Tutorial (advanced) same<br>Request neighboring samples for KNN. Check the available donors, overlapping observations and effective neighborhood in small blocks. |
| `lls_neighbors`<br>integer > 0 | Default `15`<br>Tutorial (advanced) same<br>Request neighboring feature rows for local least squares. Check the number of eligible and complete references and whether the fit used iteration. |
| `bpca_components`<br>integer > 0 | Default `2`<br>Tutorial (advanced) same<br>Set the BPCA component count. Check rank, observed coverage and held-out error before raising it. |
| `bpca_max_iter`<br>integer > 0 | Default `100`<br>Tutorial (advanced) same<br>Limit BPCA updates. Review convergence and runtime together with bpca_tol. |
| `bpca_tol`<br>number > 0.0 | Default `0.0001`<br>Tutorial (advanced) same<br>Set the numerical convergence tolerance for BPCA. Compare iterations and reconstruction error when changing it. |
| `rf_n_estimators`<br>integer > 0 (strict type for supplied values) | Default `100`<br>Tutorial (advanced) same<br>Set the tree count per imputation target forest. Check prediction error against the cost of repeated fits. |
| `rf_max_iter`<br>integer > 0 (strict type for supplied values) | Default `10`<br>Tutorial (advanced) same<br>Limit RF reconstruction iterations. Inspect the stopping reason before increasing the limit. |
| `rf_n_jobs`<br>integer > 0 (strict type for supplied values) | Default `1`<br>Tutorial (advanced) same<br>Set a positive number of tree workers per RF target forest. This setting rejects -1. |

### Masking and sensitivity

| Setting and values | Default, tutorial and use |
| --- | --- |
| `sim_mask_ratio`<br>number > 0.0 and < 1.0 | Default `0.05`<br>Tutorial (primary) same<br>Request a fraction of observed cells to hide for candidate comparison. Report the realized mask count and its eligible denominator. |
| `mask_strategy`<br>`"random"`, `"support_aware_random"`, `"gmm_low_abundance"` | Default `"random"`<br>Tutorial (primary) same<br>Choose random masking, randomized masking that protects training support or a low-abundance stress test. This choice defines the validation target. |
| `mask_seed`<br>integer ≥ 0 and ≤ 4294967295 or `null` | Default `null`<br>Tutorial (model) same<br>Use one seed for the shared candidate mask. Omission inherits global_seed. Change it to evaluate sensitivity to the held-out cells. |
| `mask_sensitivity`<br>boolean (strict type for supplied values) | Default `false`<br>**Tutorial** (primary) `true`<br>Repeat masking and refit candidates across scenarios. Disable this extension to save time while keeping the main AUTO comparison. |
| `mask_sensitivity_ratios`<br>nonempty list of (number > 0 and < 1) | Default [`0.05`, `0.1`, `0.2`, `0.3`, `0.4`, `0.5`, `0.6`, `0.7`]<br>Tutorial (primary) same<br>Choose distinct fractions strictly between zero and one. Inspect realized proportions, prediction coverage and unscorable settings. |
| `mask_sensitivity_scopes`<br>nonempty list of (`"all_observed"`, `"reconstruction_rows"`) | Default [`"all_observed"`]<br>Tutorial (primary) same<br>Choose all observed cells or restrict the experiment to reconstruction rows. Compare denominators before combining results. |
| `mask_sensitivity_strategies`<br>nonempty list of (`"random"`, `"support_aware_random"`, `"gmm_low_abundance"`) or `null` | Default `null`<br>Tutorial (model) same<br>List distinct masking designs to compare. Omission reuses mask_strategy. Report each design separately. |
| `mask_sensitivity_seeds`<br>nonempty list of (integer ≥ 0 and ≤ 4294967295) or `null` | Default [`37`, `123`, `211`, `307`, `401`]<br>Tutorial (primary) same<br>Give distinct mask seeds for repeated scenarios. Inspect failures and rankings for each seed alongside the aggregate. |

## DataNormalizer

The scoring reference and the eligible candidate pool can differ. Check the stated output scale before downstream analysis.

### Normalization and QC materials

| Setting and values | Default, tutorial and use |
| --- | --- |
| `qc_pool_column`<br>nonempty string or `null` | Default `null`<br>Tutorial (model) same<br>Name the QC material column for within-pool technical scoring. Omission inherits the imputation pool column if available or treats QCs as one pool. |
| `implementation`<br>`"python"`, `"r"` | Default `"python"`<br>Tutorial (primary) same<br>Select the preferred VSN provider. The other normalization candidates use Python under either preference. |
| `score_weights`<br>table of number values or `null` | Default {`"rle_alignment_change_score"` = `3.0`, `"variance_stabilization_score"` = `3.0`, `"qc_structure_change_score"` = `2.0`, `"sample_structure_score"` = `2.0`}<br>Tutorial (primary) same<br>Weight QC relative log expression alignment, variance stabilization, QC structure and study-sample structure. Inspect the effective components before comparing scores. |
| `norm_method`<br>`"Auto"`, `"ROBUST_LOG_ONLY"`, `"RobustLogOnly"`, `"PQN"`, `"MDFC"`, `"TIC"`, `"Median"`, `"VSN"`, `"Quantile"` | Default `"Auto"`<br>Tutorial (primary) same<br>Fix a method or compare candidates with Auto. Use ROBUST_LOG_ONLY as a comparator if global shifts might matter. Avoid taking another log of the transformed output. |
| `auto_methods`<br>nonempty list of (`"ROBUST_LOG_ONLY"`, `"TIC"`, `"Median"`, `"PQN"`, `"MDFC"`, `"Quantile"`, `"VSN"`) or `null` | Default `null`<br>**Tutorial** (primary) [`"ROBUST_LOG_ONLY"`, `"TIC"`, `"Median"`, `"PQN"`, `"MDFC"`, `"Quantile"`, `"VSN"`]<br>List distinct eligible normalization candidates. ROBUST_LOG_ONLY remains the scoring reference when omitted from the list but cannot win in that case. |
| `n_jobs`<br>integer (-1 or ≥ 1) | Default `-1`<br>Tutorial (primary) same<br>Budget normalization workers. Use -1 for all available CPUs or a positive limit. Measure actual concurrency for the selected provider. |

## WeightSensitivity

The grid changes weights on existing scores. Repeated masking is controlled separately in [MissingValueImputer](#missingvalueimputer).

### Reweighting saved scores

| Setting and values | Default, tutorial and use |
| --- | --- |
| `enabled`<br>boolean | Default `false`<br>**Tutorial** (primary) `true`<br>Reweight saved AUTO component scores. Enable this to examine ranking stability with the original fits, folds and masks held fixed. |
| `step`<br>number ≥ 0.01 and ≤ 1.0 | Default `0.01`<br>**Tutorial** (primary) `0.02`<br>Choose a grid step that divides 1 evenly. A smaller step produces more combinations. Report how many grid points contributed to selection frequencies. |
| `stages`<br>nonempty list of (`"correction"`, `"imputation"`, `"normalization"`) | Default [`"correction"`, `"imputation"`, `"normalization"`]<br>Tutorial (primary) same<br>List distinct AUTO stages to reweight. Only stages with usable score tables can contribute. The main pipeline still runs its usual stages. |

## Nested records

### MissingnessDiagnosticReference

| Key | Values | Default | Use |
| --- | --- | --- | --- |
| `feature` | string | required | Match the feature ID in the input matrix. |
| `batch` | string | required | Match the acquisition batch for the reference. |
| `sample_type` | `"QC"`, `"Sample"` | required | Use QC for controls or Sample for study injections. |
| `group` | string or `null` | `null` | Name the study group when the reference is group-specific. |
| `scale` | `"raw"`, `"log2"` | `"raw"` | Declare the scale shared by the reference observations, distribution parameters and threshold. |
| `mean` | number or `null` | `null` | Supply a finite mean together with a positive standard deviation for a normal reference. |
| `sd` | number > 0 or `null` | `null` | Supply a finite, positive standard deviation on the same scale as the mean. |
| `threshold` | number or `null` | `null` | Give a finite threshold on the declared scale when supported by the reference. |
| `values` | list of (number) or `null` | `null` | Supply finite reference observations on the declared scale when available. |
| `estimated_from_input` | boolean | `false` | Mark references estimated from the study data so their dependence is explicit. |
| `source` | string or `null` | `null` | Record how and where the reference was obtained. |

### CensoringEvidence

| Key | Values | Default | Use |
| --- | --- | --- | --- |
| `feature` | string | required | Match a nonblank feature ID to the original gap. |
| `role` | `"QC"`, `"Subject"` | required | Select the QC or Subject observations that the evidence covers. |
| `batch` | string | required | Supply a nonblank acquisition batch identifier. |
| `source` | string | required | Provide a nonblank source for the independent censoring evidence. |
| `upper_bound` | number > 0.0 or `null` | `null` | Supply a positive, finite upper bound in raw intensity units. Complete delivery can use half this bound for unresolved original gaps. |

Generated from the [configuration models](../src/pimqc/config/schema.py) and demo files. After editing either, run `python tools/generate_parameter_reference.py` from the repository root. Add `--check` to verify the checked-in copy.
