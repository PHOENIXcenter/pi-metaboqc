# How AUTO compares methods

AUTO answers one question at a time. Given the matrix entering a stage, which eligible method scores highest under the specified evaluation design? Correction, imputation and normalization each have their own candidate pool, reference and score. Decide which stages your analysis needs in the [parameter selection guide](parameter_selection.md). A score of 0.8 in one stage cannot be compared with 0.8 in another.

## Read the ranking before interpreting a winner

Start with the stage's `*_Auto_Summary.csv`. Inspect `selected`, `eligible`, `rank`, `implementation`, `status` and any `reason` column. Check the candidate list against the resolved configuration. A fixed-method run can have a single summary row without a ranking.

| Observation | What to check |
| --- | --- |
| The method is absent or disabled | Was it requested in `auto_methods`? Did the stage run? |
| It was skipped | Check the input requirements, QC support and provider availability. |
| It failed | Read the fit error and [backend requirements](r_backend.md). A failed fit gives no comparative performance estimate. |
| It ran without a rank | Inspect eligibility, required evidence and whether it served only as a reference. |
| It was ranked | Compare the leading two scores, their component values and actual prediction coverage. A single eligible method supplies no top-two margin. |

Each component is oriented so that a higher score is better. The stage converts the configured nonnegative ratios to weights, removes components unsupported by the input and renormalizes across the supported components. This set is common to the candidates. A candidate that loses a supported metric receives zero credit for that metric or fails an eligibility requirement. Its remaining weights do not increase. If the active components have no positive weight, the ranking has no interpretable score.

The summary labels each component with its effective weight. The total is the sum of the component scores times those weights. Use full-precision scores for close comparisons. The saved scorecard records the profile, supported components, tie breakers and eligibility. For exact ties, correction first favors stronger Full/OOF agreement and held-out gain where available. Imputation favors lower total NRMSE. Normalization uses a fixed order beginning with the log-only reference when eligible. The score margin is the leading score minus the second score. It has no significance threshold.

## 03. Correction

**Full** fits a method using all eligible QC measurements. **Out-of-fold (OOF)** validation withholds QCs within batches, refits on training data, and assembles predictions for the withheld positions. The selected method supplies its Full result for subsequent analysis. Check the [fold examples](parameter_selection.md) for the difference between a feasible split and enough observed values for a particular feature.

| Component in `SignalCorrector.score_weights_complete` | Default ratio | What it measures |
| --- | ---: | --- |
| `qc_performance` | 4 | Full-fit improvement in QC relative standard deviation (QC-RSD) and bounded D-ratio. When both are available, each contributes half. The QC-RSD term combines median and feature-wise improvements. |
| `heldout_qc_gain` | 2 | Reduction in QC-RSD on the same raw and held-out injections within each feature, batch and fold. |
| `oof_consistency` | 2 | Agreement of Full and OOF QC-RSD and D-ratio on common observations. |
| `sample_structure` | 2 | Preservation of relationships among study samples after the Full correction. |

**Check held-out gain.** In `Correction_Heldout_QC_Gain_FeatureBatchFold.csv`, an eligible unit needs at least three raw held-out QCs and a positive finite raw RSD. Its score is `clip((raw_rsd - heldout_rsd) / raw_rsd, 0, 1)`. A fall from 0.20 to 0.15 earns 0.25. A rise to 0.25 earns zero, as does an incomplete prediction in an eligible unit. Inspect the signed improvement and `complete_prediction` to distinguish those cases. The algorithm averages over folds within each batch, then batches within each feature, then features.

**Check agreement and coverage together.** For a metric with Full value F and OOF value O, the similarity is `2 × min(F, O) / (F + O)`. Two zeroes supply no information. D-ratio uses the same Full-corrected study samples in both comparisons, with only the QC predictions changing. In `Correction_OOF_Consistency.csv`, `conditional_score` averages over features with usable pairs. The score credited to AUTO uses the original eligible feature denominator. Check `paired_feature_count`, `expected_feature_count` and the signed OOF-minus-Full differences. High agreement can occur even when neither fit removes much drift. A lower D-ratio can also reflect greater variation among study samples.

**Identify the evaluation mode.** Check `selection_mode` in the correction diagnostics or stage audit.

- `oof_scored` uses the complete profile. If shared evidence exists but a candidate lacks the required paired evidence, that candidate cannot win. The other candidates keep their OOF evaluation.
- `full_fallback` uses `score_weights_full_fallback` with QC performance and study-sample structure in a 4 to 2 ratio. This can occur when a batch lacks enough usable held-out evidence. QC-RSC alone can also require this fallback if its folds have fewer than five training QCs. Describe the result as Full-fit performance. It supplies no held-out validation.

For example, in one three-batch tutorial run SERRF had the higher Full QC performance component (0.7308 versus 0.7149 for TIGER). TIGER scored higher for held-out gain, agreement and study-sample structure, with a total of 0.6456 versus 0.6320. Comparing the four terms explains why the Full metric alone produced a different ordering.

## 05. Imputation

All candidates in one comparison receive the same artificial mask of measured values. Inspect the achieved counts by batch and role in `Imputation_Mask_Support.csv` and the cell coordinates in `Imputation_Mask_Cells.csv`. Naturally missing values supply no known truth for this comparison.

| Component in `MissingValueImputer.score_weights` | Default ratio | What it measures |
| --- | ---: | --- |
| `reconstruction` | 4 | Improvement in total normalized root mean squared error (NRMSE) relative to the half-global-minimum reference. |
| `distribution` | 4 | Improvement against that reference in Jensen–Shannon and normalized Wasserstein distances, equally weighted when both are available. |
| `sample_structure` | 2 | Preservation of relationships among study samples from the pre-mask input to the reconstruction. |

NRMSE divides the RMSE on the `log2(1 + intensity)` scale by the range of the withheld truth on that scale. Fewer than two targets or a range below `1e-9` leaves the error undefined. Compare errors on the same mask. Low-intensity, QC and study-sample errors help identify uneven performance. The low-intensity stratum uses feature medians and has no calibrated detection limit. Recovery of a distribution can be good even if predictions are assigned to the wrong samples.

Under complete candidate delivery, the score covers the entire mask, including any backup values. A candidate unable to deliver all required cells can be marked `unsupported_holdout`. Check native predictions and fallback counts alongside NRMSE. A high-ranked method can still need backups in the final fit. Use `Imputation_Cell_Routes.csv` for the actual delivery. The [output walkthrough](output_interpretation.md) shows why a rescued feature can use KNN.

## 06. Normalization

`ROBUST_LOG_ONLY` provides the comparison reference even when it is outside the selectable pool. Three QC component scores center the reference at 0.5. Values above 0.5 represent improvement on the corresponding score. Study-sample preservation uses its own scale.

| Component in `DataNormalizer.score_weights` | Default ratio | What it measures |
| --- | ---: | --- |
| `rle_alignment_change_score` | 3 | Smaller center offsets and spreads of QC relative log expression (RLE) against a same-pool reference. |
| `variance_stabilization_score` | 3 | Lower repeat dispersion and weaker dependence of dispersion on intensity, in a 3 to 1 ratio. |
| `qc_structure_change_score` | 2 | More compact same-material QC replicates using centroid and pairwise distances. |
| `sample_structure_score` | 2 | Preservation of relationships among study samples in the normalized output. |

For RLE, the software assigns repeated QCs to up to five folds per pool in acquisition order. It constructs each reference from the feature medians of the **other** folds of that pool. A pool of one cannot supply this reference. The holdout concerns the reference calculation. The normalization transformations use their usual fits, unlike correction's fold-specific refits. Check `rle_reference_qc_count`, `rle_reference_folds`, `qc_reference_pool_count` and the before/after measurements in `Normalization_Candidate_Diagnostics.csv`.

All three stages assess study-sample structure through local neighborhood preservation (50%), pairwise distance ranks (25%) and distance scale (25%). The starting geometry can contain technical effects. Preserving it does not establish biological accuracy. Use the [component definitions in the API](native_api.md#1111-interpreting-the-auto-score-components) for additional detail.

## Test the sensitivity of a decision

**Weight sensitivity** asks whether different priorities would change the ranking. It keeps the fits, masks, folds, component values and eligibility fixed. Read the files under each stage's `Weight_Sensitivity/`. In the summary, filter by `scope` before using `wins / scored_point_count`. A full grid, a fixed-weight slice and a one-weight path sample different sets of weights. The baseline is recorded separately and need not fall on the grid. In the tutorial example, TIGER won 13,870 of 23,426 scored points on the full grid at `step = 0.02`. This fraction describes that grid alone.

**Mask sensitivity** asks how imputation changes when different observations are hidden. Each scenario generates a new mask and refits methods. In `05_Imputation/Mask_Sensitivity/`, use the file suffixes below.

| File suffix | Question |
| --- | --- |
| `Scenarios.csv` and `Mask_Allocation.csv` | How many cells were eligible, requested and hidden by scope, strategy, seed, batch and role? What fraction was already missing? |
| `Candidates.csv` and `Recovery.csv` | Which methods had native predictions, backup values or unresolved targets? How did NRMSE change? |
| `LLS_Support.csv`, when present | Did the mask leave enough complete reference rows for local least squares? |
| `Summary.csv` | How many seeds were scored? How often did the leading method win when at least two candidates competed? What was the margin? |

For example, at a 5% random mask and seed 37 in the tutorial, LLS delivered all 5,408 withheld cells. Only 547 came from native predictions and 4,861 required fallback. Coverage alone would hide that distinction. Report the masking design, prediction sources and observed error together. See [configuration](configuration.md) for both sensitivity controls.
