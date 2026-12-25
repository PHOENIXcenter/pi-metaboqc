# Running the π-MetaboQC tests

Run these commands from the repository root in a dedicated Python environment.
The tests use local fixtures and the demo files included in this checkout.
Start with the resource check to verify that the package can load its tables,
settings and report templates without fitting any models.

```bash
python -m pip install -e ".[test]"
python -m pytest tests/integration/test_packaged_resources.py -q
```

That check compares the JSON and two-file TOML settings, builds a dataset,
checks sample order and loads both report templates. For a particular input
format, try `python -m pytest tests/unit/test_upstream_feature_tables.py -q`.
See [test design and expected outcomes](../docs/testing_strategy.md) to
choose a small dataset or diagnose a fallback.

## Choose the scope

Each command below runs independently. Start with the first two for routine
development. Run the synthetic workflows before the larger demo if you
changed the pipeline or its final output.

| What you want to check | Command |
| --- | --- |
| Native methods, plots, reports, API, resources and repository checks | `python -m pytest -m "not slow" -q -rs --durations=15` |
| R adapter routing and stored expectations without R | `python -m pytest tests/reference/contracts -q -rs` |
| Complete workflows on a small two-batch study | `python -m pytest tests/integration/test_pipeline.py -m "slow and not packaged_data" -q -rs` |
| Full bundled demo with its configured AUTO and sensitivity analyses | `python -m pytest tests/integration/test_pipeline.py -m packaged_data -q -rs` |
| Comparisons against installed R implementations | `python -m pytest tests/reference/live -q -rs` |

[pytest.ini](../pytest.ini) selects `unit/`, `integration/` and `quality/`
by default. An unfiltered `python -m pytest` includes slow workflows on
synthetic and bundled data. To preview a selection, add `--collect-only -q`.
Pytest imports test modules during collection. Select the contracts directory
explicitly on a Python-only machine. Filtering by marker after selecting
`tests/reference/` can still initialize R. Likewise, `-m reference` alone
does not add the reference directories to default discovery.

## Run a focused check

These commands let you reproduce a problem without rerunning the demo.

```bash
python -m pytest tests/unit/test_qc_support_policy.py tests/unit/test_correction_heldout_qc_gain.py -q
python -m pytest tests/reference/contracts/test_correction_scoring_r_contracts.py -k shared_holdouts -v
python -m pytest tests/unit/test_imputation_completion.py tests/unit/test_imputation_donors.py -q
python -m pytest tests/unit/test_plot_payload_contract.py tests/unit/test_stage_report_contracts.py -q
```

For a documentation or code change, install Ruff separately and check the
generated parameter reference against the local models and demo files.

```bash
python -m pip install ruff
python -m ruff check src tests tools examples/run_pimqc.py --select E9,F,E501
python tools/generate_parameter_reference.py --check
python -m pytest tests/unit/test_native_api_docs.py tests/unit/test_tutorial_api.py -q
```

The tutorial tests check syntax, API usage and settings. Execute
[the tutorial](../examples/tutorial.ipynb) separately to verify its complete
calculation and inspect the saved files. The test configuration uses
Matplotlib's noninteractive Agg backend.

## Validate a live R provider

Follow the [R setup guide](../docs/r_backend.md) for the chosen method.
Install R and its method-specific packages before running these commands.

```bash
python -m pip install -e ".[test,r]"
python -m pytest tests/reference/live/test_qc_regression_r_reference.py -q -rs
python -m pytest tests/reference/live -q -rs
```

The first pytest command targets QC regression. The second includes the
other installed providers. SERRF comparisons read `PIMQC_SERRF_R_SOURCE`
from the environment. Set it to the verified upstream file or its verified
function extraction. For missingness diagnostics, set
`PIMQC_MISSINGNESS_R_SOURCE_DIR` to the directory containing the original
KS and Cucconi functions. The tests do not download these sources.

## Read the result

Check the final pytest summary for failures, errors, skips and deselections.
A skipped comparison leaves that provider unverified. Use `-rs` to see the
reason and rerun the relevant file after resolving it. A passing test can
confirm a deliberate rejection, a recorded fallback or a skipped **pipeline
stage**. In each case, the assertions must have run. A collection count alone
does not show that they passed.

To investigate a failure, rerun the reported node ID with `-vv -x` and keep
the traceback, command, package versions and input settings. If the default
temporary location is unavailable, use `--basetemp` with a dedicated empty
scratch directory. Pytest can clear its contents. Keep all inputs, results
and checkpoints elsewhere.
