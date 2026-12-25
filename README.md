# π-MetaboQC

[![PyPI version](https://badgen.net/pypi/v/pi-metaboqc)](https://pypi.org/project/pi-metaboqc/)
[![Python 3.10+](https://badgen.net/badge/python/3.10%2B/blue)](https://www.python.org/downloads/)
[![License MIT](https://badgen.net/badge/license/MIT/blue)](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/LICENSE)

**Quality control and preprocessing for untargeted LC–MS feature tables**

π-MetaboQC takes a quantified feature table, sample metadata and a TOML or JSON configuration. It checks the inputs, screens features, evaluates processing choices and records stage outputs and decisions so you can trace retained features and delivered values.

![Pipeline of π-MetaboQC](https://github.com/PHOENIXcenter/pi-metaboqc/raw/main/docs/pipeline_of_pi-metaboqc.png)

The overview shows the main data path from input tables through screening, correction, filtering, imputation and normalization. Quality assessment and audit records accompany the processing stages.

## Core capabilities

- **A traceable staged workflow.** Keep feature intensities, sample metadata and feature metadata in a typed dataset. Inspect stage results, quality checks and audit details as the data move through the workflow.
- **Choices for fixed or adaptive processing.** Specify a method when the analysis plan calls for one, or use `AUTO` to compare eligible candidates. Correction evaluation can use held-out QC predictions when the required support is available. Stage-specific scores and the evidence used for a selection remain inspectable.
- **Missingness-aware screening and handling.** Use QC coverage, blanks and study-group detection patterns to guide retention. Configure reconstruction and special handling for rescued features separately, and inspect where predictions or completion values came from.
- **Python by default, with selected R providers.** The core workflow does not require R. Optional R implementations are available for specified methods and retain provider details in the stage audit. See the [R backend guide](docs/r_backend.md) for dependencies and method-level limits.
- **Diagnostics and reproducible outputs.** Export processed matrices, stage tables, dashboards and reports. Optional weight and masking sensitivity analyses help examine the configured decisions. Save checkpoints and environment details when repeatability matters.

> [!IMPORTANT]
> Start with a small input and verify QC counts and injection order within each batch before fitting correction methods. A full `AUTO` run evaluates multiple candidates and can take substantially longer than the data-construction check below. The [parameter-selection guide](docs/parameter_selection.md) explains which settings depend on batch structure, QC support and group information.

## Check your installation

The distribution is `pi-metaboqc` and the Python import is `pimqc`. Use `python -m pip install pi-metaboqc` for the published release. The examples below use the **1.6.0** interface. For an unreleased version, run `python -m pip install -e .` in the matching checkout. See [installation and report tools](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/installation.md) for environment setup.

Build the bundled dataset in memory. This check needs neither R nor a PDF converter.

```python
from importlib.resources import files

import pimqc
from pimqc.io import load_pipeline_config, read_project_tables

demo = files("pimqc") / "resources" / "demo"
params = load_pipeline_config(demo / "pipeline_parameters.toml")
meta, intensity = read_project_tables(
    demo / "project_meta.csv",
    demo / "project_intensity.csv",
    sample_name=params["Dataset"]["sample_name"],
)
raw = pimqc.MetaboDatasetBuilder(
    meta, intensity, pipeline_params=params
).run_build()
print(pimqc.__version__, raw.data.intensity.shape)
```

Expect `1.6.0 (376, 466)` for this checkout, with one row per feature and one column per injection. To try a small file of your own, start with the [three-feature example](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/input_data.md). Before fitting a correction, check the number and spacing of QC injections within each batch.

## Choose how to run

| Entry point | What you can do |
| --- | --- |
| [Notebook](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/examples/tutorial.ipynb) | Inspect each stage and its quality checks. The full demo includes two sensitivity analyses. |
| [Command-line script](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/examples/run_pimqc.py) | Run a configured workflow and export stage tables, diagnostic figures and reports. |
| [Python API](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/native_api.md) | Run individual stages, retrieve intermediate matrices and inspect audit records. |

For a first end-to-end run from the checkout, choose a new output directory. This command uses the bundled inputs and skips the two optional sensitivity sweeps. The main AUTO comparisons still run and can take time.

```bash
python examples/run_pimqc.py --base-config src/pimqc/resources/demo/pipeline_parameters.toml -o runs/demo-first --no-weight-sensitivity --no-mask-sensitivity --n-jobs 1
```

## Work with your data

For offline use, open `docs/input_data.md` in your checkout. Follow the links there to configure a run and check the results for that version.

| Question | Guide |
| --- | --- |
| How do I bring in MS-DIAL, MZmine, XCMS or TidyMass exports? | [Prepare input tables](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/input_data.md) |
| What should I change for my batches, pooled QCs, blanks or groups? | [Choose parameters stage by stage](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/parameter_selection.md) |
| Which TOML file should I edit? How do I migrate from 1.5? | [Configure a run](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/configuration.md) |
| What does each field accept and how does the tutorial differ from the defaults? | [Parameter reference](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/parameter_reference.md) |
| Why did a method win, fail or use a fallback? | [AUTO scores and validation](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/auto_selection.md) |
| Which features survived, which values were filled and which matrix should I use? | [Interpret the output](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/output_interpretation.md) |
| How can I repeat a run or compare two environments? | [Reproduce a run](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/reproducibility.md) and [test the installation](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/docs/testing_strategy.md) |

Additional datasets and comparison workflows are maintained separately in [pi-metaboqc-supplementary](https://github.com/PHOENIXcenter/pi-metaboqc-supplementary). The core package runs independently.

## Development and support

See the [change log](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/CHANGELOG.md), [test commands](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/tests/README.md) and [MIT license](https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/LICENSE). For [issues](https://github.com/PHOENIXcenter/pi-metaboqc/issues), include the package version, operating system, smallest reproducible input, relevant settings and error message. Remove private identifiers and paths before sharing.

### AI-assisted development

OpenAI Codex assisted with selected Python reconstructions of R-based methods, project-code standardization, and boundary-condition testing, including edge cases. The authors selected the methods and analyses, reviewed the code and numerical outputs, interpreted the results, and are responsible for the software and final manuscript.
