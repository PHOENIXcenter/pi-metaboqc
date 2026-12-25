# How to test a π-MetaboQC workflow

Choose a test that can distinguish the expected result from a plausible
failure. For an import problem, start with two injection IDs and a small
matrix. For a change to QC validation, vary the number of usable QCs in one
batch and inspect the fold assignments. Use the bundled demo when you need
to verify the interaction of the configured methods and sensitivity analyses.

The [test commands](../tests/README.md) cover environment setup, focused
checks and workflows on synthetic and bundled data. The [parameter guide](parameter_selection.md)
explains how the experimental design affects these decisions.

## Choose the test level

The levels below describe the evidence each run supplies. Select actual
tests by path and by the markers in [pytest.ini](../pytest.ini).

| Level | Input and scope | What a pass establishes |
| --- | --- | --- |
| T0. Input and API checks | A few rows, known IDs, explicit configuration and small audit records | Valid inputs survive a round trip. Ambiguous identifiers, invalid options and unsupported combinations trigger the expected errors. |
| T1. Individual methods | A small matrix with the observations needed by one estimator, plus an input just outside its support | The estimator produces the expected numerical result or reports its supported limits. |
| T2. Stage interactions | One or more stages with controlled group, batch, QC or missingness changes | The chosen route, evidence, stage output and reported reason agree. Check plots and reports from the same audit. |
| T3. Synthetic pipeline | Two batches with fixed methods and one worker per correction and normalization stage | The pipeline propagates decisions through filtering, correction, imputation, normalization and reporting. |
| T4. Bundled pipeline | Unmodified demo tables, primary and advanced TOML, AUTO and both sensitivity analyses | The distributed settings run together. The retained feature IDs match the quality audit and the delivered matrix reaches normalization. |
| T5. Live reference checks | A method-sized input and the corresponding installed R provider or verified source | The checked implementation meets the numerical or routing assertions for that input, provider version and tolerance. |

For T0–T2, select files in `tests/unit/` such as the
[API documentation checks](../tests/unit/test_native_api_docs.py), or run
the [offline R contracts](../tests/reference/contracts/test_auto_r_contracts.py).
The latter use simulated calls or previously computed values. T3 uses
`slow and not packaged_data` and T4 uses `packaged_data` in
[the pipeline tests](../tests/integration/test_pipeline.py). T5 requires
separate collection of `tests/reference/live`. An installation that only
needs the native methods can run T0–T4 without initializing R.

## Match the input to the question

Keep the seed, assignment of injections and unrelated thresholds fixed.
Change one condition at a time. When testing a numerical minimum, include
a case below it, one at it and one above it whenever possible.

| Condition to vary | Test input | Expected evidence |
| --- | --- | --- |
| Feature and injection identity | Use literal IDs such as `001` and `1`, then introduce a duplicate or empty ID. | [Input tests](../tests/unit/test_upstream_feature_tables.py) check exact ID spelling and order, value alignment and rejection of ambiguous tables. |
| QC support | Use one feature with zero to five observed positive QCs at distinct positions. Fill the missing cells only in the output. | [QC support tests](../tests/unit/test_qc_support_policy.py) count the original observations. Completed cells cannot create validation evidence. |
| Sparse QC batches | Compare an eligible Python AUTO method with a fixed method on a batch containing three QCs. | [Sparse-method tests](../tests/unit/test_sparse_correction_methods.py) check the effective training thresholds and method restrictions. A full fit can succeed without held-out evidence. |
| Batch absence | Retain a blank signal in a batch where a feature is absent from all retained QCs and study samples. Compare `flag` and `exclude`. | [Filtering tests](../tests/unit/test_filter_stage_contracts.py) verify the analytical denominator, affected batch, decision and surviving IDs. A batch with no retained analytical injections supplies no denominator. |
| Group structure | Leave one group undetected, vary group sizes, then remove the group column from the balanced input. | The grouped fixture triggers group rescue. The ungrouped fixture uses QC coverage. Audit thresholds, feature routes and the [plot data](../tests/unit/test_filter_plotting_contracts.py) must agree. |
| Donor availability | Remove observations from one role, study group or QC pool. Compare cases with and without documented censoring evidence. | Inspect [cell routing](../tests/unit/test_role_aware_imputation.py), [donors](../tests/unit/test_imputation_donors.py) and [completion](../tests/unit/test_imputation_completion.py). Distinguish a direct prediction, fallback, exclusion and retained gap. |
| Normalization | Repeat the same AUTO run on the same input. Check the output scale and the available QC evidence. | The [selection check](../tests/unit/test_normalization_selection.py) verifies repeatability and retained AUTO intent. [Score checks](../tests/unit/test_stage_score_weights.py) verify the named components and weights. |
| Sensitivity | Change one weight profile on fixed scores or generate another mask of observed cells. | [Weight tests](../tests/unit/test_weight_sensitivity.py) check reweighting. [Mask tests](../tests/unit/test_mask_sensitivity.py) check repeated reconstruction. Record actual masked counts and unscorable cases. |

## Distinguish a full fit from a valid held-out comparison

The full fit uses all eligible QC observations. An out-of-fold (OOF)
prediction must come from a fit that excluded the corresponding QC.
Check eligibility at three levels.

1. **Original observations.** Under the standard shared policy, four usable
   QCs per feature and batch meet the full-fit count and five meet the
   OOF count. The policy tests use supplied fold labels to check these
   counts. Each method can impose additional training requirements.
2. **Fold construction.** A splitter that holds out one QC at a time can
   retain four training QCs from five. A dispersion score requiring three
   held-out QCs per fold cannot use that plan. In the
   [held-out gain test](../tests/unit/test_correction_heldout_qc_gain.py),
   eight QCs allow two folds of four and five QCs allow none. Verify
   distinct training positions and the effect of reserved boundary QCs.
3. **Common evidence across batches.** The
   [two-batch contract](../tests/reference/contracts/test_correction_scoring_r_contracts.py)
   keeps seven study samples in each batch and requests two folds.
   With eight QCs per batch, each contributes two four-QC holdouts.
   Reducing only the second batch to five QCs removes shared validation
   support in this fixture.

Run the paired cases without R from the repository root.

```bash
python -m pytest tests/reference/contracts/test_correction_scoring_r_contracts.py -k shared_holdouts -v
```

In the supported case, expect `oof_scored`, assigned QC folds, a positive
weight for held-out gain and a positive weight for OOF consistency.
In the reduced case, expect a warning, `full_fallback`, unassigned fold
IDs of `-1`, an explicit downgrade reason and only `qc_performance` and
`sample_structure` in the score. An unsupported held-out gain has no
score. A method that leaves supported holdouts unchanged can instead
have a measured gain of zero. Inspect candidate-specific failures separately
using the [AUTO guide](auto_selection.md).

## Trace the synthetic workflow

The [fixture](../tests/integration/conftest.py) has 24 features and 44
injections. Each batch contains eight QCs, six samples from each of two
groups and two blanks. It introduces different drift in each batch.
The fixed settings use QC-SVR, Median reconstruction, Row-wise special
handling and Median normalization. The special-handling setting alone
does not assign a rescued feature to that method.

| Controlled change | Required outcome |
| --- | --- |
| Fill all input gaps before running | The high-missingness feature screen and imputation report skips. Normalized values are finite. |
| Raise blank signal on `Feature_020` and perturb a QC on `Feature_021` | The features fail Blank/QC and QC-RSD, respectively. Neither appears in the final matrix. |
| Insert gaps in `Feature_022` and concentrated missingness in `Feature_023` | The two features follow the regular and rescued screening routes, respectively. Both have finite final values. |
| Leave only two observed QCs for `Feature_024` | The missingness screen removes the feature. |
| Remove all GroupA values for `Feature_001` and select `retain` | The gaps remain. The imputed table is the endpoint. Normalization reports `not_run` and both Markdown reports explain why. |
| Use the same missing group and select `complete` | The audit records `no_subject_group_observations` and `excluded_feature`. The remaining matrix reaches normalization. |

Check the actual endpoint in `PipelineResult.data` and compare the feature
IDs with the audit and the [output guide](output_interpretation.md).
A complete matrix can result from exclusions. Always check its dimensions
and the delivery actions before interpreting it.

## Check figures, reports and R execution separately

- **Figures.** Start with the [plot data](../tests/unit/test_plot_payload_contract.py)
  and [layout checks](../tests/unit/test_plot_layout.py). The synthetic
  dispatch test verifies that an active assessment sends the expected QC
  correlation matrix to the dashboard builder. Some workflow tests replace
  writers with mocks. Inspect an actual exported figure to assess its layout.
- **Reports.** Use [report content](../tests/unit/test_stage_report_contracts.py)
  and [export checks](../tests/unit/test_report_export_contracts.py) to
  distinguish a wrong value or missing stage from a file-writing problem.
  The [PDF fallback test](../tests/unit/test_report_fallback.py) checks
  converter order. Open the actual PDF to verify rendering.
- **R adapters.** Check the method requested, the provider actually used
  and any error. An R preference can still select Python for a method
  available only in Python. The [imputation contracts](../tests/reference/contracts/test_imputation_r_contracts.py)
  also check that a failed explicit R BPCA fit is visible to the caller.
  Use [live R checks](r_backend.md) for direct numerical comparisons and
  record skips with their reasons.

## Add a regression case

Use [shared datasets](../tests/datasets.py) and the specialized fixture
modules for repeatable inputs. Keep common assertions in
`tests/correction_checks.py` or `tests/imputation_checks.py`. The
[suite layout checks](../tests/quality/test_suite_layout.py) keep collected
test modules independent and restrict live R imports to their own suite.
For a method with two providers, place native calculations in
`tests/unit/test_*_native.py`, simulated adapter calls in
`tests/reference/contracts/test_*_r_contracts.py` and installed-provider
comparisons in `tests/reference/live/test_*_r_reference.py`.
Include the expected IDs, reason, effective parameters and numerical
tolerance in the assertions. Reserve the bundled workflow for changes that
need the full set of methods and outputs.
