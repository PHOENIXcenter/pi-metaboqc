# Choose parameters for your experiment

Start with the injection log and the matrix your downstream analysis needs. Count the study samples, QC injections and blanks **in each batch**, identify the QC materials, and check whether each study group spans several batches. A group observed in only one batch may be inseparable from a technical effect. Avoid tuning a QC procedure to maximize group separation or the number of significant features.

The examples below show changes to a **copy** of a validated configuration. Edit the named keys in their existing tables. Add a missing key once, in one file only. Keep the original run and give each comparison a separate output directory. The [configuration guide](configuration.md) explains how the files combine. The [parameter reference](parameter_reference.md) lists all options. Thresholds below describe software defaults or worked examples. Choose the acceptance criteria for your study before inspecting the results.

## 01. Check the acquisition design and reference features

| Situation | What to set or check | Evidence to inspect |
| --- | --- | --- |
| Repeated injections, multiple batches or polarities | Match each intensity column to one unique injection ID. Set `Dataset.sample_name`, `sample_type`, `batch`, `inject_order` and `mode`. Keep distinct peak IDs across polarities. | Reconcile counts and injection order with the acquisition log using the [input guide](input_data.md). |
| The instrument restarts numbering each batch | Preserve the measured positions. `resort_inject_order = "Auto"` can shift overlapping batch ranges. Resolve missing or duplicate positions within a batch from the log. | Check QC spacing and the order of batches before choosing a drift model. |
| No biological groups | Leave the optional group column out. Map the analytical roles in `Dataset.sample_dict` to the labels in your table. | Check that the QC and study counts agree with the log. The feature screen will use its ungrouped branch. |
| No QC injections | Check the role mapping first. If no QCs were acquired, limit the analysis to operations supported by those data, such as import and sample missingness checks. | The regular missingness classification requires QCs. Import alone cannot establish that correction or QC validation will run. |
| New internal standards or no standards | Replace the tutorial's `internal_standard` and `outlier_ref_feat` lists with matching feature IDs. Use empty lists when none apply. | Check the number actually found. Inspect signals for flagged injections in the QA outputs. Review control selection if using RUV-III. |

`QualityAssessor.scaling_method` controls the diagnostic view. Changing it can alter PCA outlier patterns while leaving the analytical matrix unchanged. Treat an outlier flag as a reason to inspect an injection. With four valid standards, `is_outlier_threshold = 0.75` requires three flags and the tutorial's `0.5` requires two. A count of `1` means one flag, whereas a fraction of `1.0` requires all four. The same distinction applies to `orf_outlier_threshold`.

## 02. Decide which injections and features have adequate coverage

Use fractions for the `FeatureFilter` settings. Check the denominators in the following order.

1. **Injections.** The sample screen removes study samples and QCs missing more than `sample_mv_tol` of all features (default 0.50). Blanks bypass this check. Review `Filtering_Tracking_High-MV_Samples.csv` and count the QCs still available in each batch. Losing an end-of-run QC can leave a long gap even when the total still looks adequate.
2. **Entire batches.** An evaluable batch with zero detections across its retained QCs and study samples triggers the absence rule. A batch with no such injections supplies no denominator. Start with `flag` to inspect `Batch_Absence_Evidence.csv`. Investigate acquisition failures and peak matching. If the planned comparison requires detection in every evaluable batch, compare with `exclude` (the tutorial setting) and list the affected IDs.
3. **Overall coverage.** A feature missing more than `mv_global_tol` (0.70) across all remaining columns, including blanks, fails before rescue. Consider how many blanks your design includes when interpreting this fraction.
4. **Regular coverage.** With valid biological groups, at least one study group must have missingness at or below `mv_group_tol` (0.50). Compare counts alongside percentages for small groups. Without usable groups, the regular criterion is QC missingness at or below `mv_qc_tol` (0.30).
5. **Rescue.** The S-route takes precedence when a feature meets both regular and rescue criteria. The remaining qualifying features follow the R-route. Count the union of the two rescue rules once in `Filtering_Tracking_MV_Features.csv`.

The group rule requires a group with missingness of at least `mnar_group_mv_tol` (0.80) and a group at or below `mv_group_tol`. The low-intensity rule requires QC missingness **above** `mnar_qc_mv_tol` (0.20) and a measured QC median at or below the quantile set by `mnar_intensity_pct` (0.10) across feature QC medians. When groups exist, at least one must also meet the group coverage criterion. A feature without a measured QC median cannot qualify by the intensity rule. Both rules respect the global and batch exclusions.

For an initial review of whole-batch absences with rescued features subject to precision checks, use the following settings.

```toml
[FeatureFilter]
batch_absence_policy = "flag"
rescued_qc_rsd_policy = "evaluate"
```

The historical `mnar_*` names describe screening rules. They do not establish a missingness mechanism. Use `missingness_diagnostics` when you need distribution evidence. The `independent_reference` profile requires suitable reference data for the strata being assessed. `joint_test_routing = true` activates paired study-sample diagnostics with `metabimpute_legacy` and disallows independent reference records. The tutorial enables these diagnostics while keeping role-aware imputation.

## 03. Choose a correction and a validation design

Set `SignalCorrector.base_est` to a prespecified method for a fixed protocol or to `"Auto"` to compare the methods in `auto_methods`. Record any change in the pool and check [backend availability](r_backend.md). Compare Full fits with out-of-fold (OOF) predictions on held-out QCs where the data permit. The selected Full fit produces the corrected data.

The following single-batch examples use Python AUTO, distinct positions, a requested three folds, no reserved anchors, random seed 123, and the ordinary requirement of four training QCs and three held-out QCs per split. They describe **fold assignment** before checking feature measurements or fitting a particular estimator.

| Retained QCs in one batch | Held-out injections by fold | Consequence |
| --- | --- | --- |
| 3 | None | Python AUTO can relax the Full minimum to three for some methods when the smallest batch has exactly three QCs. Fixed methods and R have separate requirements. |
| 4–7 | None | Reaching the default `min_qc_for_oof` of five alone is insufficient. |
| 8 | 4, 4 | Two folds leave four training QCs each. QC-RSC needs five training QCs per batch. |
| 9 | 3, 3, 3 | All three folds are possible. Check each feature's observed positive QCs and distinct training positions. |
| 14 or 16 | 5, 5, 4 or 6, 5, 5 | These are the two batch sizes in the tutorial. Check all three batches separately. |

When QC spacing is uneven, compare the standard random assignment with contiguous blocks in injection order. Keep the candidate pool and model seed fixed. Check the held-out counts and positions before comparing scores.

```toml
[SignalCorrector]
base_est = "Auto"
cv_folds = 3
qc_validation_strategy = "blocked"
qc_reserve_boundary_anchors = false
```

Reserving boundary anchors keeps the first and last QC in each batch in training. This can help assess interpolation, but excludes those positions from validation. Neither split tests a new batch. Check `Correction_Auto_Summary.csv` and `Correction_Heldout_QC_Gain_FeatureBatchFold.csv` for the evaluation basis and usable units. When shared validation is infeasible, report the Full-only result as such. The [AUTO guide](auto_selection.md) distinguishes this from failure of an individual candidate.

Tune a fitter only after checking support. For ordinary QC-RLSC, changing `loess_span` fixes the span only with `rlsc_span_selection = "fixed"`. Continuous GCV uses `rlsc_span_range`. MetaNorm-rLOESS has its own `rloess_*` controls. If batch positions restart, check whether a single observed time coordinate exists for Cubic spline correction. Use `spline_scope = "batch"` for separate batch fits when each batch has adequate support. This setting is independent of QC-RSC.

## 04. Set background and precision criteria

The quality screen operates on corrected intensities before imputation. In `Feature_Filtering_Decisions.csv`, check the two decisions in sequence.

- **Background.** `blank_qc_ratio_tol = 0.20` accepts a mean blank intensity up to 20% of the mean QC intensity. The comparison is skipped without blank injections. An entirely missing blank mean is treated as zero. Inspect the blank measurements before interpreting a low ratio as evidence of little contamination.
- **Precision.** `qc_rsd_tol = 0.30` allows a sample standard deviation of up to 30% of the measured QC mean. Review the actual QC counts and values near the cutoff. Document whether the same precision criterion is appropriate for rescued features.

With `rescued_qc_rsd_policy = "evaluate"`, rescued features with estimable precision face the same threshold. Those retained with `precision_unverified` lack a usable estimate and must be counted separately. `"exempt"` bypasses the rescued-feature QC-RSD check. When omitted, the policy resolves to `evaluate` for joint testing and `exempt` otherwise. A stand-alone quality screen with no route information evaluates all features.

## 05. Decide whether to fill gaps

If the downstream model accepts missing values, you can take `result.stage_tables["quality_filtered"]` and select the intended sample roles. To run only selected operations, use the [stage API](native_api.md). The standard pipeline performs imputation even when `completion_policy = "retain"`.

For a complete analytical matrix with more than one QC material, supply a metadata column naming the pool for every QC. Replace `QC_Pool` below with its actual name. Check the number of observed donors in each pool before fitting.

```toml
[MissingValueImputer]
imputation_policy = "role_aware"
completion_policy = "complete"
completion_qc_pool_column = "QC_Pool"

[DataNormalizer]
qc_pool_column = "QC_Pool"
```

- **Routing.** `role_aware` distinguishes original gaps from gaps introduced by correction. It checks observed support and reconstructs study samples separately from QCs, with donors pooled across batches within role and, for QCs, material. Supply `censoring_evidence` only for documented feature, role and batch combinations. QC rescue alone never forces QRILC under this policy. QRILC can also compete independently as a reconstruction method.
- **Completion.** `complete` can use backup predictions, half a documented upper bound for eligible original gaps, or a same-role observed median with sufficient donors. Fully unsupported injections and features with unresolved targets may be excluded. Compare dimensions and count each `delivery_action` in `Imputation_Cell_Routes.csv`. If no supported matrix remains, completion fails.
- **Retained gaps.** Use `retain` when unresolved values should stay missing. With `completion_policy = "auto"`, final completion applies to `role_aware`. The `joint_tests` policy enables paired testing and can leave study gaps unresolved. `legacy_routes` follows historical feature labels and is incompatible with explicit `complete`. Check `candidate_completion_policy` separately when evaluating artificial masks.

Set `sim_mask_ratio` and `mask_strategy` according to the recovery question. With few observations, compare the achieved mask and donor counts before increasing the ratio or the number of KNN neighbors. A low-abundance mask tests recovery of deliberately hidden low values. It cannot identify why natural gaps occurred.

## 06. Check scale and QC material before normalization

If study or QC targets remain missing, the pipeline defers normalization. Inspect `result.stage_tables` before using `result.data`. A completed normalization excludes blanks. When no `DataNormalizer.qc_pool_column` is set, normalization inherits the imputation pool column if present. Otherwise QCs share one pool. Distinct materials can have different intensity profiles, so confirm the grouping in the diagnostics.

For a study where a broad abundance shift is plausible, keep `ROBUST_LOG_ONLY` in the selectable pool and compare it with scaling methods. If omitted from the pool, it still provides the reference but cannot win. Inspect `Normalization_Candidate_Diagnostics.csv` for QC alignment, dispersion, compactness and sample structure. Check internal standards where available. TIC, Median, PQN and MDFC include robust log2 transformation after scaling. Quantile works on robust-logged data. VSN supplies its own generalized log. Record the actual scale before downstream analysis to avoid logging twice.

## 07. Start small and document the decision

For an initial run, turn off the two optional sensitivity analyses. The main AUTO comparisons still run. Limit `n_jobs` in the correction and normalization sections on shared machines. Loading only the basic TOML does not disable the sensitivity settings in the tutorial.

```toml
[WeightSensitivity]
enabled = false

[MissingValueImputer]
mask_sensitivity = false
```

For the final run, retain the inputs, resolved settings, seeds, candidate lists, software versions and stage audits. Record which sensitivity comparisons you actually ran. Follow the [output walkthrough](output_interpretation.md) to trace exclusions and fills before handing off the matrix. See [reproducibility](reproducibility.md) for the run record.
