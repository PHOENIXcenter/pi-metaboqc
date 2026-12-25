# Configure a run

Start with a copy of the [primary TOML](../src/pimqc/resources/demo/pipeline_parameters.toml) and its [advanced settings](../src/pimqc/resources/demo/pipeline_parameters.advanced.toml). Replace the column names, sample roles and reference features with those in [your own tables](input_data.md). Check the study design in [Choose parameters](parameter_selection.md) before copying the tutorial thresholds.

## Decide where to edit

| What you want to change | Where to start |
| --- | --- |
| Column mapping, outlier flags, coverage and precision thresholds | `Dataset`, `QualityAssessor` and `FeatureFilter` in the primary file |
| Fixed method or AUTO, candidate list, validation design, weights and sensitivity runs | The relevant stage and `WeightSensitivity` in the primary file |
| Smoother, tree count, neighbors or other fit settings | The matching stage in the advanced file |
| A field missing from both files | Look up its default, constraints and dependencies in the [parameter reference](parameter_reference.md). Add it once to the appropriate section. |

Place the following line **above the first table** in the primary TOML. The path must be relative to that file. You can move the pair together.

```toml
advanced_config = "pipeline_parameters.advanced.toml"
```

The loader combines fields within each section. A stage can span both files, but each field belongs in one file only. Keep a nested setting such as `score_weights_complete` together. The companion must be a separate TOML file and cannot declare another companion. If validation fails, check the section name, spelling, value type and whether an alias duplicates a field in the other file.

For one TOML, remove the declaration and move any fit settings you need into the primary file. JSON is always standalone. A saved JSON file does not track later edits to the TOML pair.

## Check which values will be used

Run this example from any directory after installing the package. Change `base` to the path of your own primary file to inspect it. The hashes identify the exact files read. Keep them with the settings and any later runtime overrides.

```python
from hashlib import sha256
from importlib.resources import files
from pimqc.io import load_pipeline_config, pipeline_config_paths

demo = files("pimqc") / "resources" / "demo"
base = demo / "pipeline_parameters.toml"
for path in pipeline_config_paths(base):
    print(path, sha256(path.read_bytes()).hexdigest())

params = load_pipeline_config(base)
basic = load_pipeline_config(base, advanced_config=None)
for section, settings in params.items():
    for name, value in settings.items():
        other = basic[section][name]
        if value != other:
            print(section, name, "with companion", value, "without", other)
print("Weight sweep", params["WeightSensitivity"]["enabled"])
print("Mask sweep", params["MissingValueImputer"]["mask_sensitivity"])
```

In the bundled pair, `SignalCorrector.loess_span` changes from 0.3 to 0.5 and `serrf_corr_features` from 10 to 5 when the companion is read. The ordinary QC-RLSC span matters only with fixed span selection. GCV chooses its own span. Both sensitivity switches remain on either way.

| Intention | Python loader option | Example script |
| --- | --- | --- |
| Follow the declaration | Omit `advanced_config` | Supply `--base-config` |
| Use only the primary settings and defaults | `advanced_config=None` or `use_advanced=False` | Add `--basic-only` |
| Use a different companion | `advanced_config="other.toml"`, relative to the primary file, or an absolute path | Change the relative declaration in a copy of the primary TOML |

Use the same options with `pipeline_config_paths` and `load_pipeline_config`. The first reports source paths. The second validates values and fills omitted fields. For a setting exposed at multiple levels, the priority from lowest to highest is model default, validated file value, explicit non-`None` constructor argument, then explicit non-`None` run argument. Check the [API](native_api.md) for which arguments a particular stage accepts.

## Run a first comparison

From the checkout, use a new output directory and omit both optional sweeps for the first pass. This still runs the configured AUTO candidate comparisons, including the primary imputation mask. On Windows and Unix shells the following command fits on one line.

```bash
python examples/run_pimqc.py --base-config study/pipeline_parameters.toml --meta study/meta.csv --intensity study/intensity.csv -o runs/first --no-weight-sensitivity --no-mask-sensitivity --n-jobs 1
```

In Python, once `params`, `meta` and `intensity` have been loaded for the same study, the equivalent switches are `run_pipeline(meta, intensity, params, output_dir="runs/first", weight_sensitivity=False, mask_sensitivity=False)`. Omit the two switches to follow the configuration. The CLI `--n-jobs` override applies to correction and normalization. Set those two `n_jobs` fields explicitly for the same limit in Python.

| Stage | Select a method with | What to check when using `"Auto"` |
| --- | --- | --- |
| Correction | `SignalCorrector.base_est` | Which batches and features support held-out QC prediction? Check whether the run used the complete or Full-only profile. |
| Imputation | `MissingValueImputer.r_route_method` | Which hidden observations received predictions from the candidate, a fallback or neither? Check `s_route_method` separately. |
| Normalization | `DataNormalizer.norm_method` | Check the delivered scale, QC material, relative log expression, precision and change to study-sample structure. |

Use `auto_methods` to choose candidates within a stage. For a method with both providers, `implementation` selects Python or R. A method with a single provider uses that provider. Check the actual backend and candidate status in the audit. A failed R call does not trigger a retry of the same method in Python. Imputation can separately use backup values to complete individual cells. See [provider setup](r_backend.md) and [how AUTO ranks candidates](auto_selection.md).

## Add a sensitivity check

Edit the existing tables in the primary file. Use separate output directories for comparisons. These shorter examples limit the analysis to one stage or a few mask scenarios.

```toml
[WeightSensitivity]
enabled = true
stages = ["correction"]
step = 0.1
```

Weight sensitivity reuses the fitted scorecard with frozen eligibility, folds, masks and component scores. A smaller `step` tests more weight combinations. Compare the winning methods and margins with the configured baseline, which can fall between grid points.

```toml
[MissingValueImputer]
mask_sensitivity = true
mask_sensitivity_ratios = [0.05, 0.10]
mask_sensitivity_scopes = ["all_observed"]
mask_sensitivity_seeds = [37, 123]
```

Each mask scenario refits methods on data with known observations hidden. Begin with a small grid, check achieved coverage and unresolved cells, then expand if needed. `mask_strategy` controls the primary mask. Use `mask_sensitivity_strategies` to compare specific strategies in the sweep. Recovery on artificial gaps cannot identify the cause of naturally missing values. See [output interpretation](output_interpretation.md) for the files to compare.

## Move a configuration from 1.5 to 1.6

Keep your old environment, configuration and output together if you need to reproduce a previous fit. Work on a copy for 1.6. Remove `SignalCorrector.rlsc_robust` from TOML or JSON. The loader rejects that retired field even when its value is false. Choose `base_est` according to what you want to run.

| Goal | `SignalCorrector.base_est` | Check before running |
| --- | --- | --- |
| Compare eligible methods | `"Auto"` | Review `auto_methods` and the two correction weight profiles. |
| Fit ordinary QC smoothing | `"QC-RLSC"` | Check `rlsc_span_selection` and, for a fixed span, `loess_span`. |
| Fit robust smoothing on the log2 scale | `"MetaNorm-rLOESS"` | Check positive QC support and `rloess_span_selection` for the chosen provider. |

None of these choices guarantees an identical 1.5 fit. Validate the copy, compare the eligible features and inspect the observed QC support before comparing outputs. Save the [run record](reproducibility.md) with the new configuration.
