# Trace a feature from input to the final matrix

This walkthrough uses one Python run of the bundled three-batch plasma [tutorial](../examples/tutorial.ipynb) with the two demo TOML files. Generate the output locally and use a fresh directory for each run. The example below assumes the working directory is the repository root and the output is in `examples/tutorial_output`. If you chose another output location, change `root`. The method names, scores and counts below describe this example. Use the files from your own run to identify its actual endpoint.

## Identify the matrix you need

The in-memory `run_pipeline` result provides `result.stage_tables`. Each entry is a dataset with a feature-by-injection `.intensity` matrix and aligned `.sample_metadata`. Choose the processing stage and sample roles that your downstream analysis requires.

| Output directory | Key in `stage_tables` | What to verify in this example |
| --- | --- | --- |
| `01_Raw_Data` | `raw` | 376 features × 466 injections. The acquisition log contains 398 study samples, 44 QCs and 24 blanks. Check the input mapping and which internal standards matched. |
| `02_MV_Filtered` | `sample_mv_filtered`, then `high_mv_filtered` | All 442 screened study and QC injections survived. Blanks bypassed this screen. The feature screen retained 341 regular and 5 rescued features. |
| `03_Corrected_Data` | Keys starting with `corrected/` | TIGER won AUTO. Check the Full output by batch for uncorrected blocks and incomplete predictions. |
| `04_Quality_Filtered` | `quality_filtered` | Background excluded 70 of 346 features. Precision then excluded 26 of the remaining 276. The 250 retained features still contain gaps. |
| `05_Imputation` | `imputed` | KNN filled 2,322 original targets, comprising 2,262 study and 60 QC cells. The matrix still includes blanks in this example. |
| `06_Normalized_Data` | `normalized`, when present | PQN followed by robust log2 transformation produced 250 × 442, including all 44 QCs. Selecting study samples yields 250 × 398. |
| `07_Report_Summary` | Use `result.report_input` and `result.pipeline_metrics` | Check stage statuses, resolved configuration and report files. The `QA_*` folders hold separate diagnostics for successive matrices. |

**If normalization is missing**, check `result.pipeline_metrics["normalization"]` for `execution_status` and `reason`. When imputation leaves study or QC target cells missing, the pipeline defers normalization. In that case `result.data` returns the imputed dataset. Otherwise it returns the normalized dataset. Always check the transformation before applying another log or using the data as raw intensities.

## Follow three decisions by feature ID

Start with `04_Quality_Filtered/Feature_Filtering_Decisions.csv`. The combined decisions include features that never reached the quality screen. Filter by the stable `Feature_ID` and use `final_decision` and `exclusion_reason` to choose the next file. In the imputation tables the matching key is `feature`. In the correction tables it is `feature_id`.

### Feat-059 disappeared before correction

Its final decision was `removed_missingness`. In `02_MV_Filtered/Batch_Absence_Evidence.csv`, batch B1 had detections in **0 of 14 QCs and 0 of 132 study samples**. The tutorial's `batch_absence_policy = "exclude"` removed the feature. The quality status reads `Not reached`. Missing ratio and RSD checks here mean that the feature never entered this step. To investigate a whole-batch absence, compare the acquisition log and upstream peak table with the retained injection IDs in `Filtering_Tracking_High-MV_Samples.csv`.

### Feat-334 met both rescue criteria and failed precision

In `02_MV_Filtered/Filtering_Tracking_MV_Features.csv`, both `Group_Rescue_Flag` and `QC_Rescue_Flag` are true. The feature counts once among the five S-route features. In `04_Quality_Filtered/Filtering_Tracking_Low-quality_Features.csv`, the blank was undetected and treated as zero. The measured QC-RSD was 0.4468 (44.68%), above the configured limit of 0.30. The `evaluate` policy therefore removed this feature. Read `Ratio_Check` and `RSD_Check` with their numeric columns. A blank value in a numeric column can have several causes.

### Feat-369 reached the normalized matrix

This feature met the QC rescue criterion alone. Its QC-RSD was 0.2102 (21.02%) before imputation. Of 44 QC injections, **31 had measured intensities**. Use those same 31 positions when assessing precision before and after correction. The other 13 QC values were filled later.

In `05_Imputation/Imputation_Cell_Routes.csv`, 13 QC and 151 study-sample gaps for Feat-369 had `origin = original`, `action = reconstruction` and `delivery_method = KNN`. The screening label records why the feature advanced. Role-aware imputation assigns each gap separately. Neither the rescue flag nor the paired study-sample diagnostic alone forces a QRILC fill. Check `delivery_action`, `delivery_reason` and `retained_in_output` where available to distinguish primary fills, backups and exclusions.

The following code reproduces the decision lookup and counts actual deliveries in this example. It keeps IDs as text.

```python
from pathlib import Path

import pandas as pd

root = Path("examples/tutorial_output")
decisions = pd.read_csv(
    root / "04_Quality_Filtered" / "Feature_Filtering_Decisions.csv",
    dtype={"Feature_ID": "string"},
    keep_default_na=False,
).set_index("Feature_ID", verify_integrity=True)
ids = ["Feat-059", "Feat-334", "Feat-369"]
print(decisions.loc[ids, ["quality_route", "final_decision", "exclusion_reason"]])

routes = pd.read_csv(
    root / "05_Imputation" / "Imputation_Cell_Routes.csv",
    dtype={"feature": "string", "sample": "string"},
    keep_default_na=False,
)
trace = routes.loc[routes["feature"] == "Feat-369"]
print(trace.groupby(["role", "origin", "delivery_action", "delivery_method"]).size())
```

## Check how much evidence supports the selected method

Use the [AUTO guide](auto_selection.md) for the component definitions and fallback rules. The following checks help distinguish a ranking from the data actually delivered.

| Question | Evidence to inspect |
| --- | --- |
| Did every eligible block receive a correction? | In `Correction_Full_Block_Summary.csv`, filter by method and batch. TIGER applied correction to 343, 343 and 345 of 346 feature blocks across the three batches. The remaining 3, 3 and 1 blocks passed through without support. These are counts of feature–batch pairs. |
| Did correction help withheld QCs? | Compare `Correction_Heldout_QC_Gain.csv` with `Correction_OOF_Consistency.csv`. In this run TIGER had 3,079 scored feature–batch–fold units for gain and 345 paired features for agreement. Use the corresponding feature-level files to investigate losses. |
| How well did imputation recover hidden observations? | In `Imputation_Holdout_Predictions.csv.gz`, when exported, compare `truth_log2p1` with `predicted_log2p1` by method and `source`. These are artificial holdouts. The cell routes file concerns actual gaps. Review any `Imputation_Excluded_Features.csv` and `Imputation_Excluded_Samples.csv` for losses during completion. |
| Did normalization improve all diagnostics? | Compare the selected row with the log-only reference in `Normalization_Auto_Summary.csv` and `Normalization_Candidate_Diagnostics.csv`. In this run PQN improved the alignment component while the repeatability score remained at 0.5. Inspect the raw before/after values and sample structure as well. |

## Read the exported matrix without losing sample metadata

The tutorial's `Normalized_Data_PQN_Log2.csv` has six metadata rows followed by a feature-index label row. The header depth and names can change with your input. Inspect them first. The example reads all labels as text and converts only intensities to numbers. It fails visibly if the header layout differs. For large matrices, prefer the in-memory dataset to avoid loading a second copy.

```python
import csv
from pathlib import Path

import pandas as pd

root = Path("examples/tutorial_output")
path = root / "06_Normalized_Data" / "Normalized_Data_PQN_Log2.csv"
levels = ["Batch", "Sample Type", "Bio Group", "Inject Order", "Sample Name", "File Name"]
with path.open(encoding="utf-8-sig", newline="") as stream:
    reader = csv.reader(stream)
    header = [next(reader) for _ in levels]
    label = next(reader)
    if [row[0] for row in header] != levels or any(label[1:]):
        raise ValueError("Inspect the metadata rows before reading this export.")
    columns = pd.MultiIndex.from_arrays([row[1:] for row in header], names=levels)
    data = pd.DataFrame(reader).set_index(0, verify_integrity=True)
data.index.name = label[0]
data.columns = columns
matrix = data.apply(pd.to_numeric, errors="raise")
if not matrix.columns.get_level_values("Sample Name").is_unique:
    raise ValueError("Duplicate injection IDs in the export.")
study = matrix.loc[:, matrix.columns.get_level_values("Sample Type") == "Sample"]
print(matrix.shape, study.shape, "Feat-369" in matrix.index)
```

The example prints `(250, 442) (250, 398) True`. Retain the original export and metadata alongside any study-only matrix. For another dataset, substitute the appropriate role label, output filename and header layout.

## Archive the run

When written, `07_Report_Summary/Report_Input.json` contains the structured run record. Check that the expected brief and comprehensive reports and any requested PDF files exist. A fallback HTML report can be useful if PDF conversion fails. Verify the computational outputs separately. Keep the exact settings and input IDs with the reports, as described in [reproducibility](reproducibility.md).
