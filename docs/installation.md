# Install and check π-MetaboQC 1.6.0

Choose the installation that matches the code you intend to run. The distribution is `pi-metaboqc`. Import it in Python as `pimqc`. The examples on this page use the 1.6.0 interface.

## Set up Python

Use Python 3.10 or later. The package requires pandas 2 or later. To create a separate environment with Conda, run the following commands in a terminal.

```bash
conda create -n pimqc python=3.13 pip -y
conda activate pimqc
```

| What you need | Installation command |
| --- | --- |
| The release available on PyPI | `python -m pip install pi-metaboqc` |
| The code in your local 1.6.0 checkout | From the directory containing `pyproject.toml`, run `python -m pip install -e .` |
| Local tests | From the checkout, run `python -m pip install -e ".[test]"` |
| A notebook interface | Run `python -m pip install jupyterlab` and then `python -m jupyter lab` in the same environment |

While the [1.6.0 change log](../CHANGELOG.md) says **Unreleased**, a PyPI install may have an older API. Check the version and path before using the examples. To use a particular revision, install from the checkout containing it. The example script and notebook live in the checkout. The wheel includes the demo CSVs, configuration and report templates.

```bash
python -m pip check
python -c "import sys, pimqc; print(sys.executable, pimqc.__version__, pimqc.__file__)"
```

### Repeat the Windows environment check

The [Python 3.13 constraints](../examples/environments/windows-py313-1.6.0.txt) record the direct Python dependencies used to check the 1.6.0 wheel on 64-bit Windows. For a matching checkout, run the following in a fresh Python 3.13 environment from the repository root.

```bash
python -m pip install -c examples/environments/windows-py313-1.6.0.txt .
python -m pip check
```

This example covers package import, the bundled tables and a small two-batch AUTO run. It leaves transitive dependencies, system libraries and optional providers to the environment. Keep a [full environment record](reproducibility.md) for exact comparisons. On other platforms, start with the package requirements above.

## Check the bundled tables

Run this block without changing directories. It builds the data in memory without fitting models, starting R or exporting reports.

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

Expect `1.6.0 (376, 466)` for this checkout. The two dimensions are features and injections. If the version differs, check your interpreter and restart any running notebook kernel. If `read_project_tables` is missing, check that Python imported the same installation you just inspected.

## Choose a workflow

- **Prepare your own data.** Start with the [eight-injection example](input_data.md). Match each injection to the run sheet, inspect blanks and count the QCs remaining in each batch.
- **Run one stage.** Use the [Python API](native_api.md) with the dataset returned in `raw.data`. This is often the quickest way to investigate a filtering choice.
- **Run the workflow.** From the checkout, open the [tutorial](../examples/tutorial.ipynb) or run the command below. The notebook requests PDF export by default. Set `EXPORT_PDF = False` in its setup cell to skip conversion. The script requires a base configuration. Omitting both input paths selects the installed demo tables. When switching to your own study, supply both `--meta` and `--intensity`.

```bash
python examples/run_pimqc.py --base-config src/pimqc/resources/demo/pipeline_parameters.toml -o runs/demo-first --no-weight-sensitivity --no-mask-sensitivity --n-jobs 1
```

Use a fresh output path for each comparison. The CLI default points to `examples/tutorial_output`. The command above preserves that example and avoids the two optional sensitivity sweeps. It still compares multiple methods, refits eligible correction methods on training QCs and renders diagnostics. Use the build check above for a quick installation test. See [configuration](configuration.md) for more ways to control the work.

## Optional tools

**R providers.** Install the [R backend](r_backend.md) only for methods that need it. Install R and the required packages, then run `python -m pip install -e ".[r]"` from the checkout. Some methods also need a local source file. Check the backend recorded for the method you ran.

**Converted reports.** Pandoc is required for conversion to HTML or PDF. The default PDF path tries WeasyPrint, then XeLaTeX if installed, then HTML. On Conda, one way to provision Pandoc and the graphics libraries is to run the commands below. The Python `pdf` extra by itself does not provide Pandoc.

```bash
conda install -c conda-forge pandoc weasyprint tinycss2 librsvg
python -m pip install -e ".[pdf]"
pandoc --version
weasyprint --version
```

The software does not download missing converters during a run. Check `07_Report_Summary` for the actual file extensions. A successful HTML fallback counts as successful export. If conversion fails, retain the stage outputs and check for Markdown reports. During execution the CLI returns `0` for success, `1` for input or processing failure and `2` for failed report export after processing. Invalid command syntax can also produce `2`. Read the accompanying message.

For a Windows interpreter or graphics library mismatch, follow the [Conda troubleshooting guide](vscode_conda_troubleshooting_guide.md). To compare two installations, save a [run record](reproducibility.md).
