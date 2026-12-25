# Reproduce and compare runs

Use a separate directory for each analysis. Keep the original inputs, the exact command and the environment record alongside the exported results. A repeat run should reproduce the decisions that led to the final matrix, including exclusions, unsupported fits and fallback predictions.

## Record the inputs and environment

Start in the repository root after [installing the package](installation.md). Check which copy of `pimqc` the active interpreter imports. An editable checkout can change while its version string stays the same. Record the Git revision and preserve any local source changes, including untracked files needed for the run.

For your own data, save the upstream software version, peak area or height, alignment and gap-filling settings, and the mapping from feature IDs to annotations. Preserve the injection order, batches, sample roles, QC material IDs and any group assignments. Check the [input tables](input_data.md) before processing. Include any external evidence files used to make filtering or imputation decisions.

The following example creates a new record for the bundled data. It hashes the two CSVs and both TOML files and records the Python environment. Use a different directory for each independent repeat. Adapt the file list if your analysis uses other inputs.

```python
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import pimqc

run = Path("runs/plasma-01")
run.mkdir(parents=True, exist_ok=False)
demo = Path("src/pimqc/resources/demo")
paths = [
    demo / "project_meta.csv",
    demo / "project_intensity.csv",
    demo / "pipeline_parameters.toml",
    demo / "pipeline_parameters.advanced.toml",
]

def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

record = {
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
    "pimqc": pimqc.__version__,
    "module": str(Path(pimqc.__file__).resolve()),
    "sha256": {str(p): checksum(p) for p in paths},
    "packages": subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze", "--all"], text=True
    ).splitlines(),
}
(run / "environment.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
```

Save copies of the files or retain an immutable location for each digest. For an [R backend](r_backend.md), also record the R home, library paths, R and rpy2 versions, provider package versions, and any external source revision or checksum. Save the actual provider and warnings for each fit. Check local paths and private package locations before sharing the record.

## Run a baseline

Save this command with the record and capture the console log. The explicit input paths ensure the CLI reads the files hashed above. This example runs the main workflow with both optional sensitivity analyses disabled. It still fits the configured AUTO candidates and can take time.

```bash
python examples/run_pimqc.py --base-config src/pimqc/resources/demo/pipeline_parameters.toml --meta src/pimqc/resources/demo/project_meta.csv --intensity src/pimqc/resources/demo/project_intensity.csv --outdir runs/plasma-01/results --checkpoint-dir runs/plasma-01/checkpoints --n-jobs 2 --no-weight-sensitivity --no-mask-sensitivity
```

Keep both the [configuration files](configuration.md) and all CLI or Python overrides. For example, `--basic-only` skips the companion file. In `07_Report_Summary/Report_Input.json`, inspect `resolved_config`, `pipeline_metrics`, `qa_metrics` and `metadata` when available. For an in-memory run, use `result.report_input` and retain the calling script. The CLI exits with code 2 if processing finished but report export failed. Check the saved stage tables before repeating a costly calculation.

### Resume an interrupted run

Reuse the same command and trusted local checkpoint directory. With `--checkpoint-dir`, resumption is on by default. The runner checks each stage's inputs, settings, options and computational source before reusing its result. Changes to rendering code or exported files can trigger regeneration from the saved calculation. A stage checkpoint does not save progress inside an unfinished fit or mask sweep.

Checkpoint files contain Python pickles. Load only files you created in a trusted directory. Keep them private and allow one writer per directory. For an independent repeat, use fresh output and checkpoint directories or omit `--checkpoint-dir`. With an existing checkpoint directory, `--no-resume` recomputes and replaces the saved stage results. Recompute after changing installed dependencies or external R sources because the checkpoint identity does not capture the entire environment.

## Control cost and randomness

| Decision | What to record |
| --- | --- |
| CPU and memory | `--n-jobs 2` sets the correction and normalization worker budgets. RF imputation has its own `MissingValueImputer.rf_n_jobs`. Record thread limits for numerical libraries and lower concurrency when memory is tight. |
| Randomness | The demo uses `Dataset.global_seed = 123`. Record any separate `SignalCorrector.fold_seed`, `SignalCorrector.model_seed` and `MissingValueImputer.mask_seed`. R SERRF fixes its forest seed at 1 in original mode. The default adapted mode uses the resolved model seed. |
| Weight sensitivity | `--weight-sensitivity` reuses fitted scores. Save the stages, grid step, baseline weights and scored point counts. Finer grids increase the number of rankings. |
| Mask sensitivity | `--mask-sensitivity` refits candidates. The demo combines eight ratios, five seeds, one scope and one strategy for 40 scenarios. Record the number actually scored, observed-cell denominators and prediction sources. |

To reproduce the full demo settings, remove both negative sensitivity switches and the worker override in a new run. To investigate a difference, change one setting at a time. Reducing the candidate pool changes the comparison. See [AUTO selection](auto_selection.md) for the meaning of each score and sensitivity analysis.

### Estimate the cost of a tutorial run

One Windows run of the notebook used Python 3.13, the 376 × 466 demo matrix, the two bundled TOML files and both sensitivity analyses. With an eight-worker limit for joblib and one thread per BLAS library, the notebook took about 18 minutes and wrote 155 MB of results including PDF reports. The sum of process working sets sampled once a second peaked at about 3.6 GB. Shared memory can be counted more than once. Treat this as one example for planning, not a minimum memory requirement or a runtime guarantee.

For a first run on a different machine, time a baseline without either sweep. Measure the full process tree, including workers. Record the output directory size separately from temporary files and checkpoints. If a worker reports a temporary-directory error at shutdown, retain the log and verify completed stage tables and reports before reusing the outputs.

## Compare two independent runs

1. Compare input digests, resolved settings, provider versions and seeds. Check feature and injection IDs, order and counts by role and batch.
2. Locate the first changed decision in the [stage outputs](output_interpretation.md). Compare exclusion reasons and rescue flags, then candidate eligibility, QC fold support, Full versus held-out evidence and uncorrected blocks.
3. Compare masked-cell recovery separately from actual imputation. Count primary, fallback and unresolved targets. Verify that normalization ran and that both matrices use the same transformation.
4. Check labels, missing-value positions and discrete decisions exactly. For finite values, choose absolute and relative tolerances appropriate to the output scale before comparing. Record the largest discrepancies and inspect values near thresholds or nearly tied scores. Matching file sizes or identical winning methods alone cannot establish agreement.
