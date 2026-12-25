# Prepare your input tables

π-MetaboQC starts with a quantified feature matrix. Finish peak detection, alignment and the choice of intensity measure upstream. Keep a copy of the acquisition log and a separate feature annotation table. Use one stable ID per peak and one ID per injection, including reinjections.

## Check a small example

From the repository root, open the [eight-injection run sheet](../examples/input/project_meta.csv) and the [three-feature matrix](../examples/input/project_intensity.csv). Use these files to check the layout and the import. Three QCs are too few for the tutorial's held-out comparison. Use the [bundled dataset](installation.md) to try the full workflow.

```python
from pathlib import Path
import pandas as pd
from pimqc import MetaboDatasetBuilder
from pimqc.io import read_project_tables

folder = Path("examples/input")
meta, intensity = read_project_tables(
    folder / "project_meta.csv", folder / "project_intensity.csv"
)
print(pd.crosstab(meta["Batch"], meta["Sample Type"]))
print(meta.sort_values(["Batch", "Inject Order"]))
raw = MetaboDatasetBuilder(meta, intensity).run_build()
print(raw.data.intensity.shape, raw.data.intensity.index.tolist())
print(raw.data.intensity.isna().sum().sum())
```

Expect one blank, three QCs and four study injections. The matrix is `(3, 8)` with IDs `['001', '1', 'F003']`. Building the dataset leaves two gaps. One was `NA` in the input and the other was a zero in the blank. The builder treats every zero intensity as missing. Check that convention before loading a table in which zero has a measured meaning.

## Map your own columns

Use UTF-8 CSV with one header row. Put the feature ID first in the intensity table and put only injections after it. The column order sets the order of the aligned metadata. Leave units, masses, retention times and annotations in a separate file keyed by feature ID.

| Metadata field | How to fill it | What to check |
| --- | --- | --- |
| `Sample Name` | Exact injection header from the matrix | Repeated subject visits need different IDs. Keep file extensions, case and leading zeros. |
| `Sample Type` | `Sample`, `QC` or `Blank`, or the labels mapped below | Count each role in each batch against the run sheet. Keep pooled QC material IDs in a separate column. |
| `Batch` | Actual analytical batch for every injection | For a known single run, give every row the same batch ID. Confirm batch boundaries before combining runs. |
| `Inject Order` | Recorded numeric position within the batch | Resolve missing or duplicated positions from the instrument log. Inspect the first and last QC and the gaps between QCs. |
| `Bio Group` (optional) | Experimental group of each study injection | Omit the column if unknown. A role, acquisition class or batch is not evidence of group membership. |

For custom headers and labels, edit the corresponding entries in your [configuration](configuration.md). This example assumes a run sheet with `Injection` and `Role` columns.

```toml
[Dataset]
sample_name = "Injection"
sample_type = "Role"

[Dataset.sample_dict]
"Actual sample" = "Study"
"QC sample" = "Pool"
"Blank sample" = "Solvent"
```

In Python pass `sample_name=params["Dataset"]["sample_name"]` to `read_project_tables` and `pipeline_params=params` to the builder. The CLI and tutorial already pass the configured ID column. When batches restart at position one, `resort_inject_order = "Auto"` shifts overlapping ranges in sorted batch order. Choose batch labels that sort chronologically or provide verified global positions. This setting cannot reconstruct an unknown injection sequence.

The CSV reader preserves text such as `001` and `NA` in the feature and injection IDs. Measurements still use pandas' CSV missing-value conventions. Resolve nonstandard tokens before import. The reader rejects empty, padded or duplicate IDs and mismatched injection sets. If you pass DataFrames directly to the builder, it trims feature IDs and averages rows whose resulting IDs coincide. Check uniqueness before calling it. Two peaks can share an annotation without sharing a row ID.

## Read a quantified text export

The three readers below accept comma-delimited `.csv` or tab-delimited `.tsv` and `.txt` files. Use one assay and one measurement type per matrix. Each returns an `UpstreamFeatureTable`. A matching acquisition manifest can be a DataFrame or a text file with the standard headers above. Its injection set must match the selected columns exactly. Embedded and supplied values must agree.

| Export | Example call after importing the reader from `pimqc.io` | Requirements |
| --- | --- | --- |
| MS-DIAL alignment | `read_msdial("alignment.txt", sample_metadata="runs.csv")` | Include `Alignment ID` and aligned `Class`, `Type` and `Injection order` rows. `Batch ID` can be supplied in the manifest. `Class` is stored as `MS-DIAL Class`. Remove summary columns after the acquisition block. |
| MZmine wide feature list | `read_mzmine("peaks.csv", measure="height", sample_metadata="runs.csv")` | Keep `row ID`. Select columns ending in ` Peak area` (default) or ` Peak height`. The remaining header, including any extension, becomes the injection ID. |
| XCMS feature matrix | `read_xcms("peaks.tsv", feature_id_column="Row.names", sample_columns=["A", "B"], sample_metadata="runs.csv")` | Export values and stable row IDs first. Specify `feature_id_column=""` for an unnamed R row-name header. List exact acquisition headers for ambiguous names or extra annotations. Record whether peaks were filled upstream. |

By default these readers treat empty cells, `NA` and `N/A` as missing. To include another token, supply the whole set, for example `missing_tokens=("", "NA", "N/A", "ND")`. Confirm what each token means before recoding it. The readers reject infinite values and unknown nonnumeric measurements.

Inspect `table.project_meta` and `table.project_intensity` before calling `table.to_dataset()`. Supply missing roles, batches and integer injection positions from the run sheet. For custom column names, `table.to_dataset(pipeline_params=params)` maps the standard columns during construction. `table.write_tables("converted")` writes both CSVs to a **new** directory and can also export an incomplete manifest for completion. Use standard headers when reloading these files unless you have renamed the columns.

## Convert three tables from TidyMass

Export `expression_data`, `sample_info` and `variable_info` from the same object. Prefer an explicit `variable_id` column in the expression export. For the example below, use injection IDs as expression column headers and include `sample_id` in the run sheet. Add `Sample Type`, `Batch` and `Inject Order` from the acquisition log. An unlabelled expression matrix is usable only when you can verify that the original variable order is intact. Equal row counts alone cannot establish identity.

```python
import csv
from pathlib import Path

import pandas as pd
from pimqc.io import read_xcms

def convert_tidymass(folder, *, verified_row_order=False):
    folder = Path(folder)
    samples = pd.read_csv(folder / "sample_info.csv", dtype=str, keep_default_na=False)
    variables = pd.read_csv(folder / "variable_info.csv", dtype=str, keep_default_na=False)
    samples = samples.rename(columns={"sample_id": "Sample Name"})
    ids = samples["Sample Name"].tolist()
    features = variables["variable_id"]
    if not features.is_unique or features.str.strip().eq("").any():
        raise ValueError("Check variable_id in variable_info.csv")
    path = folder / "expression_data.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    named = "variable_id" in header
    columns = [x for x in header if x != "variable_id"]
    if len(columns) != len(ids) or set(columns) != set(ids):
        raise ValueError("Match the expression columns to sample_id")
    if not named:
        if not verified_row_order:
            raise ValueError("Re-export with IDs or verify the original variable order")
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if len(frame) != len(features):
            raise ValueError("Expression and variable row counts differ")
        frame.insert(0, "variable_id", features.to_numpy())
        path = folder / "expression_with_ids.csv"
        frame.to_csv(path, index=False, mode="x")
    table = read_xcms(path, feature_id_column="variable_id",
                      sample_columns=ids, sample_metadata=samples)
    if set(table.project_intensity.index) != set(features):
        raise ValueError("Resolve mismatched variable IDs before processing")
    return table
```

The function uses the delimited-matrix reader after export. It cannot open an R object. For verified row order it creates `expression_with_ids.csv` without overwriting an existing file. Inspect the converted table and keep the ID-to-annotation mapping. Continue with [choosing parameters](parameter_selection.md) once the counts and identities match.

## Resolve an import failure

| What you see | What to check before trying again |
| --- | --- |
| An ID appears only in one table | Compare the literal headers, including leading zeros, case and file extensions. Restore the verified ID in the export and keep each reinjection separate. |
| Two rows become one after a spreadsheet edit | Check ID columns stored as numbers or dates. Recover the original text IDs from the acquisition log or peak list. |
| A column contains text among intensities | Look for an annotation or summary column. Confirm the meaning of each missing token before declaring it. |
| Import succeeds but QC counts are wrong | Count roles within each batch and compare them with the run sheet. Check the configured role labels and the ID used for each pooled material. |
| QC counts look right but correction is unsupported | Check the remaining QCs after screening, their injection positions and the observed values for that feature. See [QC support examples](parameter_selection.md#03-choose-a-correction-and-a-validation-design). |
