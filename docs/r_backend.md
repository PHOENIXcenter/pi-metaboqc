# Optional R backend for pi-metaboqc 1.6.0

Use the default Python workflow without R, or select R independently for signal correction, imputation and normalization. A useful first comparison is to run one fixed method on the same input with each provider. Save the two runs in separate directories. Compare the fitted scale, eligible observations, effective settings and predictions before interpreting any difference in AUTO scores.

[Providers by method](#providers-by-method) · [Install](#1-install-r-and-rpy2) · [Check the bridge](#3-diagnose-and-test-the-optional-backend) · [SERRF source](#4-prepare-the-optional-local-serrf-source) · [External test files](#external-files-for-the-missingness-tests) · [Read an audit](#read-the-execution-record)

## Providers by method

Set `implementation = "r"` in the relevant TOML section, or pass the same option to a stage constructor or its run method. For methods with two implementations, this selects the R provider. A Python-only method continues to use Python. AUTO evaluates one provider per candidate. To compare two implementations of one method, run them separately.

The tables identify the R entry points and the versions used for the reference environment. The Python implementations are independent computations. The settings in the last column explain which inputs or calculations can differ across providers. For exact field names and defaults, see the [parameter reference](parameter_reference.md). For eligibility and scoring, see [AUTO selection](auto_selection.md).

### Signal correction

Choose a fixed `SignalCorrector.base_est`, or supply an ordered `auto_methods` list with `base_est = "Auto"`. The default pool includes the first twelve methods below with QC-RFSC in batch mode. A method still needs sufficient measured QC support and a usable fit. Start with unlogged, unscaled intensities. The stage restores Blank values on delivery.

| Method | R entry point and reference version | Python implementation and controls for comparison |
| --- | --- | --- |
| `QC-RLSC` | `qcrlscR::qc.rlsc` 0.1.3 | LOESS on raw intensities. R uses sorted row positions and divide mode. Match `loess_degree` and the span policy. With GCV, R fixes the range at 0.05–0.95 and the tolerance at machine epsilon to the power 0.25. |
| `QC-RSC` | `pmp::QCRSC` 1.26.0 | Python reconstructs the generalized-log smoothing spline and leave-one-out selection. Both use five measured training QCs as a minimum. See [the pmp fitting details](#5-qc-rsc-with-pmp). |
| `MetaNorm-rLOESS` | `metanorm::metanormWorker` 0.10.2 | Robust quadratic LOESS on log2 positive values. The R worker uses GCV and its own robust fit. Leave `rloess_span_selection`, `rloess_span` and `rloess_iterations` at defaults for R. |
| `MetaNorm-rGAM` | `metanorm::metanormWorker(model="rGAM")` 0.10.2 with mgcv 1.9-5 | Python fits a Gaussian GAM with a bisquare-weighted refit. The QC-only model uses log2 intensities and a batchwise fit. |
| `MetaNorm-tGAM` | `metanorm::metanormWorker(model="tGAM")` 0.10.2 with mgcv 1.9-5 | Python fits a scaled Student-t GAM. Both providers retain the multi-batch design when determining model complexity. |
| `Cubic spline correction` | `notame:::.calc_cubic_spline` 1.4.0 | SciPy reconstruction on natural-log intensities, centered on the training-QC log mean. Match `spline_scope`, `spline_spar` and `spline_spar_range`. The R function is internal. |
| `TIGER` | TIGERr 1.0.2, `select_variable`, `compute_targetVal`, `run_TIGER` | Python reconstructs the ensemble. R uses 500 trees per forest and an internal five-fold comparison. Selection uses training QCs and real study samples. Each target needs at least five other features with finite correlations in both sets. |
| `QC-SVR` | `massdataset::create_mass_dataset` 0.99.3 and `masscleaner::normalize_data(method="svr")` 1.0.12 | The R interface fixes the e1071 radial kernel, cost 1, gamma 1 and epsilon 0.1. Custom model settings require Python. Temporary KNN completion for R preserves the original QC training mask and restores missing positions. |
| `QC-RFSC` | statTarget 1.40.0, internal `REGfit` worker of `shiftCor` | Both support `rf_n_tree` and `rfsc_mode`. The R forest uses one predictor, bootstrap sampling and `nodesize=5`. Keep the other tree settings at their reference values. See [batch and global fits](#6-batch-and-global-fits). |
| `SERRF` | Shiny-SERRF `serrfR`, source adapter with ranger 0.18.0 | Native Python forests and the R source adapter differ in preprocessing and random streams. Match `serrf_n_tree`, `serrf_corr_features` and the effective seed. R requires a [local source file](#4-prepare-the-optional-local-serrf-source). |
| `RUV-III` | `ruv::RUVIII` 0.9.7.2 | The Python sample-Gram implementation and R share training-feature centering on log2(x + 1), a replicate design and control selection. Report `ruv_k`, actual controls and the [replicate labels](#7-controls-replicates-and-missing-values). |
| `WaveICA 2.0` | `WaveICA2.0::WaveICA_2.0` 0.1.0 | Both use a joint non-Blank sequence. Match `waveica_components` and `waveica_cutoff`. R uses its own GAM settings and accepts `waveica_alpha`. Keep Python-only levels, spline knots and iteration limit at defaults for R. |
| `QC-RUV` | Python only | The control-residual SVD estimator is separate from RUV-III. Request it as a fixed method or list it explicitly in `auto_methods`. |

All three MetaNorm adapters use a QC-only configuration with `QConly=TRUE`, `QCcheck=FALSE` and `batchwise=TRUE`. A run of the full upstream workflow that fits study samples as well as QCs answers a different question. Positive raw intensities enter on the log2 scale, and the adapter returns results to the intensity scale. Choose QC-RLSC for ordinary smoothing on the intensity scale or MetaNorm-rLOESS for robust smoothing on the log2 scale.

### Imputation and normalization

The **R-route** label in feature screening means regular, and **S-route** means rescued. Neither label identifies a programming language. Under role-aware imputation, observed support within a batch and sample role informs the handling of each gap. A rescued feature can receive a KNN prediction. External censoring evidence can direct specific gaps to the censoring method.

| Stage and method | Pool or use | Provider under the R preference and effective settings |
| --- | --- | --- |
| Imputation `BPCA` | Default AUTO or fixed | pcaMethods 2.2.0, `pca(method="bpca")` then `completeObs`. Both use the configured component count, iteration limit and tolerance. R receives samples by features with centering and no extra scaling. |
| Imputation `QRILC` | Default AUTO, fixed reconstruction or censoring | `imputeLCMD::impute.QRILC` 2.1, `tune.sigma=1`. The per-sample stochastic draws can differ across languages. |
| Imputation `RF` | Explicit AUTO list or fixed | `missForest::missForest(backend="ranger")` 1.6.1 with ranger 0.18.0. The Python numeric missForest-style loop uses scikit-learn. Match `rf_n_estimators` (100), `rf_max_iter` (10) and `rf_n_jobs` (1). Node rules, bootstrap accounting and random streams differ. |
| Imputation `KNN`, `Median`, `LLS`, `MinProb` | Default AUTO or fixed | Python. R comparisons of individual calculations in the test suite do not add an R provider. |
| Imputation `Perseus` | Fixed reconstruction with `imputation_policy="legacy_routes"` | Python. |
| Imputation `Row-wise`, `Column-wise`, `Global` | Censoring method only | Python. `mnar_fraction` scales a minimum intensity in linear space. |
| Normalization `VSN` | Default AUTO or fixed | `vsn::vsn2` and `vsn::predict` 3.78.1. Use unlogged, unscaled non-Blank values. The generalized-log2 result receives no second log transform. The R matrix method retains its minimum of 42 data points per stratum. Python accepts some smaller inputs. |
| Normalization `ROBUST_LOG_ONLY`, `TIC`, `Median`, `PQN`, `MDFC`, `Quantile` | Default AUTO or fixed | Python. Robust Log2 also supplies the scoring reference when excluded from selection. |

The imputation stage treats zeros as missing on entry to the log2(x + 1) fit. It sends the transformed matrix to the chosen provider. Compare estimates on a common scale and distinguish primary predictions from completion values. For RF, the out-of-bag error from missForest and the masked evaluation in pi-metaboqc have different denominators.

Each route inherits the stage preference unless you override it. In the following configuration BPCA uses R, and the censoring route uses Python when invoked. Leave the other stages unchanged.

```toml
[MissingValueImputer]
implementation = "python"
r_route_method = "BPCA"
r_route_implementation = "r"
s_route_method = "QRILC"
s_route_implementation = "python"
```

Use `norm_method` in `[DataNormalizer]` for a fixed normalization method. The [stage API](native_api.md#135-optional-r-implementations) shows equivalent Python calls. The standalone numerical helpers such as `calc_*` and `impute_by_*` continue to use Python.

## 1. Install R and rpy2

Skip this section for Python-only runs. The `[r]` extra adds the Python bridge, rpy2. Install [R](https://cran.r-project.org/) and the providers you plan to call separately. The checked Windows x64 environment used Python 3.13.13, R 4.5.2 and rpy2 3.6.7 for bridge and provider checks. This is a tested environment record, not a complete dependency lock or a claim that every provider was installed and validated. In particular, `pmp` was absent during the local check, so QC-RSC was not live-tested there. For another R release, confirm package availability and rerun the relevant tests.

On Windows, choose the installation before starting Python or a notebook kernel. Replace the example directory with your own. With a working automatic R lookup you can omit these overrides.

```powershell
$env:R_HOME = "D:\R\R-4.5.2"
$env:R_ARCH = "/x64"
$env:PATH = "$env:R_HOME\bin\x64;$env:R_HOME\bin;$env:PATH"
```

From the source checkout, use the same Python environment for installation and execution.

```bash
python -m pip install -e ".[r]"
Rscript --version
python -m rpy2.situation
```

Source builds may need development tools such as [Rtools on Windows](https://cran.r-project.org/bin/windows/Rtools/). When using a separate R package library, set `R_LIBS` or `R_LIBS_USER` to the existing library directory before initializing R. The checked Windows installation searched both the user library and the R installation library. Record `.libPaths()` with each run when package provenance matters. After changing R installations or library paths, restart the Python process or notebook kernel.

## 2. Install the original R packages

Use the R installation that rpy2 will load. For a first **QC-RSC** run, these two R commands install its provider and dependencies.

```r
install.packages("BiocManager", repos = "https://cloud.r-project.org")
BiocManager::install("pmp", ask = FALSE, update = FALSE)
```

For other methods, choose the packages you need from the following groups. Bioconductor resolves packages for the selected R release. If that release provides a different version of pmp, the reference source is [pmp 1.26.0](https://github.com/bioc/pmp/tree/f46e77237b0706e3a6ece7264d7de665b1f98047). Record the actual version in your run manifest. The historical 1.25.1 source archive in this repository corresponds to an earlier comparison.

```r
options(repos = c(CRAN = "https://cloud.r-project.org"))
install.packages(c("remotes", "qcrlscR", "ruv", "randomForest", "ranger",
                   "missForest", "e1071", "waveslim", "ica", "JADE", "corpcor"))
BiocManager::install(c("vsn", "pcaMethods", "imputeLCMD", "statTarget", "impute"),
                     ask = FALSE, update = FALSE)
options(repos = BiocManager::repositories())
```

For selected source installations, the following revisions identify the workers in the matrix. Keep the Bioconductor repositories configured for their dependencies. Check that `mgcv` is installed for the GAM fits. The spline adapter uses an internal function that may move between notame versions. For QC-SVR, install the three tidymass components in dependency order.

```r
sources <- c(
    "UGent-LIMET/Metanorm@ef6f6ee66436b8222f92d926e829aaa959fc56da",
    "HAN-Siyu/TIGER@8227544bfce0f1d89e0317ce20cdbd31128d5726",
    "bioc/notame@d4e59e4937a1bac857e58ff2216b8186bc36d54b",
    "tidymass/masstools@c2187fffb4ed87f34452f2b20e2c2d4f98d9adfe",
    "tidymass/massdataset@24c895abe9cd3ff422aaa620fb73335582efdd70",
    "tidymass/masscleaner@e0979ec8bcc5c519c4d2160d7d9e93d5ea7d6274"
)
for (repo in sources) remotes::install_github(repo, upgrade = "never")
```

These revisions identify source packages. They do not pin every transitive dependency. For example, masscleaner declares remote dependencies. Verify which masstools and massdataset versions the installation actually loaded. Each external package keeps its own licensing terms. The [WaveICA 2.0 source](https://github.com/dengkuistat/WaveICA_2.0/tree/56fff2e6b0410b5957c6ea83bc658241df222f41) lists `License: No` in its DESCRIPTION. Confirm permission for your intended use. If authorized, install it separately with `remotes::install_github("dengkuistat/WaveICA_2.0@56fff2e6b0410b5957c6ea83bc658241df222f41", upgrade = "never")`. For SERRF, see [the separate source instructions](#4-prepare-the-optional-local-serrf-source).

## 3. Diagnose and test the optional backend

In the Python process that will run your analysis, inspect the exact R home and loaded package locations. The example checks QC-RSC. To check several methods, put their package names in the tuple. The result is true only when R initializes and every requested package loads. With an empty tuple, the check covers the bridge alone.

```python
from pimqc.processing.r_backend import check_r_environment

providers = ("pmp",)
report = check_r_environment(providers)
print(report.get("r_home"), report.get("library_paths"))
for name, info in report["packages"].items():
    print(name, info["available"], info.get("version"), info.get("path"))
assert report["available"], report
```

A broader inventory for the table above is `("qcrlscR", "pmp", "metanorm", "mgcv", "notame", "TIGERr", "masscleaner", "massdataset", "masstools", "e1071", "statTarget", "randomForest", "ranger", "ruv", "WaveICA2.0", "pcaMethods", "imputeLCMD", "missForest", "vsn")`. Package discovery alone cannot verify an internal worker, a separately supplied file or a numerical fit.

### Run a fixed correction

This synthetic example checks the R pmp worker on 20 features, 12 interleaved QC injections and 11 study samples after `pmp` has been installed in the R library loaded by rpy2. With three balanced folds, eight QCs remain for each training fit. The checks confirm the selected provider and the available QC predictions. They make no claim about which method best corrects study data. The example was not executed in the locally checked environment because `pmp` was not installed there.

```python
import numpy as np
import pandas as pd
from pimqc import MetaboDataset, SignalCorrector

ids = [f"I{i:02d}" for i in range(23)]
metadata = pd.DataFrame(
    {"Sample Type": ["QC", "Sample"] * 11 + ["QC"],
     "Batch": "B1", "Inject Order": range(1, 24)},
    index=ids,
)
raw = pd.DataFrame(
    np.random.default_rng(123).lognormal(5, 0.15, (20, 23)),
    index=[f"F{i:02d}" for i in range(20)], columns=ids,
)
result = SignalCorrector(
    MetaboDataset.from_tables(raw, metadata),
    base_est="QC-RSC", implementation="r", cv_folds=3, n_jobs=1,
).run_signal_correction()
selection = result.audit.metrics["selection"]
assert selection["implementation"] == "r"
assert selection["selected_method"] == "QC-RSC"
validation = selection["validation"]
assert validation["effective_folds_by_batch"] == [3]
assert validation["qc_value_coverage"] == 1.0
print(selection["implementation_provenance"][0]["reference_function"])
```

Expect `pmp::QCRSC`. If the diagnostic finds the wrong package copy, compare the printed path with `.libPaths()` in R and restart after correcting the library settings. If a package loads but a worker is missing, check the reference version and the worker name in the table. If the fit runs but lacks held-out values, inspect the training counts, distinct injection positions and failed folds before changing any thresholds.

Embedded R calls run on the main Python thread. Individual workers can still use parallel resources. MetaNorm GAM can start R workers, TIGER uses its own parallel controls, and R SERRF and RF imputation pass thread counts to ranger. Start with `n_jobs=1` for correction and `rf_n_jobs=1` for imputation when checking a new installation.

### Run the reference tests

From the source checkout, install the test dependencies and run the suites separately. Set the source paths in the next sections before the live checks if you need those comparisons.

```bash
python -m pip install -e ".[test,r]"
python -m pytest tests/reference/contracts -q
python -m pytest tests/reference/live -q -rs
```

The contract tests check routing and stored results without starting R. The live suite calls installed providers or separately obtained source functions. Read the skip reasons. A skipped comparison leaves that provider or source unverified. The [test guide](../tests/README.md) explains the test groups and their scope.

## 4. Prepare the optional local SERRF source

The R provider uses a function from the [Shiny-SERRF application](https://github.com/slfan2013/Shiny-SERRF/tree/fb19f2a80a742dcdd469a9d9bcc1ecef8ee585a2). pi-metaboqc does not distribute that source. Check upstream terms before using or sharing it. Obtain the pinned [app.R](https://raw.githubusercontent.com/slfan2013/Shiny-SERRF/fb19f2a80a742dcdd469a9d9bcc1ecef8ee585a2/app.R) separately and keep the original bytes. Verify the file **before running it**. The expected SHA-256 is `3e37953afa70edfc4310afebcd58e6cac83f64cc2cbc9686bcf84ae4a87b8551`.

For example, from the directory containing the downloaded file, run the following in PowerShell.

```powershell
$expected = "3e37953afa70edfc4310afebcd58e6cac83f64cc2cbc9686bcf84ae4a87b8551"
$source = (Resolve-Path -LiteralPath ".\app.R").Path
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $source).Hash -ne $expected) {
    throw "Unexpected Shiny-SERRF file. Check the revision and original bytes."
}
$env:PIMQC_SERRF_R_SOURCE = $source
```

That environment variable configures the **live tests**. For a production run, pass the absolute path explicitly as `SignalCorrector.serrf_r_source`. The adapter checks the function structure, argument names and seed expression. It does **not** verify the supplied file against the digest. Use only trusted code. The helper `pimqc.processing.correction.serrf_r.prepare_serrf_source(source_path, output_path)` extracts the function to a new file without launching the Shiny app. The extraction has different bytes from the original and should be tracked separately.

Use forward slashes in a TOML path and replace the example path with your local copy.

```toml
[SignalCorrector]
base_est = "SERRF"
implementation = "r"
serrf_r_source = "/path/to/Shiny-SERRF/app.R"
serrf_source_mode = "adapted"
serrf_corr_features = 5
serrf_n_tree = 500
model_seed = 123
n_jobs = 1
```

- **Predictors and support.** Set `serrf_corr_features` to at least two and below the number of usable features. The Python order-only setting of zero has no R equivalent. The source adapter checks for at least three QCs and three study samples in each batch and rejects fully positive constant traces within a role and batch. The Full-fit support check also needs at least four positive observed training QCs per feature and batch. A feature with no measured value in a fitting batch cannot supply that batch's repair reference.
- **Seed and threads.** The default `"adapted"` mode uses the resolved model seed for each forest. The `"original"` mode retains the upstream setting `original_model_seed=1`. Both modes apply the NA-safe indexing repair, suppress interface callbacks and pass `serrf_n_tree` and `n_jobs` to ranger. Keep `serrf_backend` and `serrf_batch_size` at defaults for R. Check `effective_model_seed`, `runtime_seed_adaptation` and `runtime_fixes` in the audit.
- **Missing data and validation.** The function can temporarily repair zeros and missing values. The wrapper restores original missing positions. The temporary values can influence other predictions. In each held-out fold, the adapter uses the training QCs and study samples to fit the forests and alignment, then predicts the excluded QCs. These estimates describe repeatability within the observed cohort. They do not measure performance on a new cohort.

### External files for the missingness tests

These files support optional numerical comparisons. Production filtering runs in Python. Place the following six unchanged files together in one directory, outside the project. Use the `R/` directory at each linked revision.

| Source | Files |
| --- | --- |
| [truncgof](https://github.com/cran/truncgof/tree/f48ef14f63a986697372ff58d29d98b0e9ecdc34/R) | `cdens.R`, `ks.test.R`, `mctest.R` |
| [nonpar](https://github.com/tpepler/nonpar/tree/34f4ec29c8af11f0c13aa53a10f4636f3c3adef4/R) | `cucconi.test.R`, `cucconi.teststat.R`, `cucconi.dist.perm.R` |

Set `PIMQC_MISSINGNESS_R_SOURCE_DIR` to that directory. On Windows, from the parent directory of a folder named `missingness`, use the following commands in the same PowerShell session as the SERRF check.

```powershell
$env:PIMQC_MISSINGNESS_R_SOURCE_DIR = (Resolve-Path -LiteralPath ".\missingness").Path
python -m pytest tests/reference/live/test_missingness_statistics_r_reference.py tests/reference/live/test_serrf_r_reference.py -q -rs
```

The [missingness comparison](../tests/reference/live/test_missingness_statistics_r_reference.py) shares the random plans across languages. It runs the original R statistic and fitting functions and implements the small truncgof C exceedance-counting loop in R. This scope matters when reporting agreement.

## 5. QC-RSC with pmp

The [QC-RSC adapter](../src/pimqc/processing/correction/qcrsc.py) uses `spar=0`, `log=TRUE`, `minQC=5`, `qc_label="QC"` and `spar_lim=c(-1.5, 1.5)`. For each feature and batch, the smoother selects its parameter by leave-one-out cross-validation among the training QCs. Numerical minima can differ near interpolation. The outer held-out QC folds evaluate the resulting correction separately.

Only positive finite non-Blank observations enter the R fit. The scaling reference is the feature median across study samples and training QCs. Held-out intensities are masked while their injection coordinates are retained. The adapter uses the returned unscaled `QC_fit` and the training median to correct the held-out observations after fitting. Five measured training QCs at four or more distinct positions are necessary for each spline. For repeated or nearly coincident coordinates, inspect `insufficient_order_feature_positions`. The adapter excludes unsupported traces from fitting and preserves the original training median for the other batches.

## 6. Batch and global fits

The default `rfsc_mode="batch"` fits QC-RFSC separately in each batch and aligns them afterwards. The `"statTarget-global"` mode uses one ordered sequence and requires QCs at both fitting endpoints. For the global R worker, temporary completion can be necessary before `REGfit`. The adapter restores missing positions on delivery. Request global mode explicitly. It is excluded from the built-in AUTO pool when `auto_methods` is absent. An explicit list that includes QC-RFSC still requests the configured mode, subject to support checks. If a fold loses a required endpoint, the Full result cannot replace the missing held-out prediction.

## 7. Controls, replicates and missing values

RUV-III assumes a single pooled QC material and a distinct identity for each study injection by default. For multiple QC pools or technical replicates, use `ruv_replicate_column` to label aliquots of the same material. Give unreplicated samples unique labels. Biological treatment groups do not define technical replicates.

RUV-III and QC-RUV first consider declared internal standards and outlier reference features. The automatic policy can expand to all eligible features if the usable control count is at most `ruv_k`, or if observed replicate support or residual rank is insufficient. Review that expansion against the scientific assumptions of your study. Explicit `ruv_control_features` receive strict validation, and the estimator keeps the requested rank. Inspect each training fit separately.

Both providers temporarily complete missing values for WaveICA on the raw scale and for RUV on the log scale, using medians of observed non-Blank values. They restore the original missing positions after correction. A fully missing fitting feature or inadequate real control support can still prevent a fit. For the WaveICA validation design and RUV prediction rules, see the [correction adapters](native_api.md#1471-original-r-correction-adapters).

## Read the execution record

Look at `result.audit.metrics["selection"]` for the stage. Save the effective configuration, package versions and source identities with the [reproducibility record](reproducibility.md).

| Observation | What to inspect |
| --- | --- |
| Requested R but obtained Python | Compare `requested_implementation`, `implementation`, the candidate rows and any imputation route overrides. Single-provider methods use their existing implementation. |
| A requested provider failed | Correction and normalization retain failed AUTO candidates while other eligible candidates continue. Missing R dependencies can also remove an imputation candidate. A fixed R fit or a required R censoring fit needs that provider. There is no automatic retry of the same dual-provider method in Python. |
| An imputed matrix is complete despite a fit error | Under a completion policy, recognized data-dependent failures or partial predictions can leave gaps for the completion rule. Inspect `candidate_completion_policy`, `delivery_policy` and the actual source of each value. Altered observations, misaligned axes and unexpected imputation interface errors stop the comparison. |
| Fewer held-out QCs than expected | Inspect `validation`, fold support and the comparison's scoring profile. The Full matrix supplies delivered values. Shared out-of-fold (OOF) predictions come from the pi-metaboqc adapters. Once an OOF comparison starts, a candidate without usable OOF evidence cannot win on Full results alone. |
| No R provenance for a skipped stage | Check whether the run needed a fit. A skipped imputation makes no provider call. For an executed fit, inspect `implementation_provenance`, package and source details, warnings and effective seeds. |

Use R-compatible seeds from 0 through 2,147,483,647. The bridge restores the surrounding R random state after a call. Matching integer seeds cannot force different numerical engines to produce identical draws. Keep correction fold assignment, model fitting and imputation masking seeds separate in comparisons. See [output interpretation](output_interpretation.md) for file-level checks and [the project overview](../README.md) for the companion benchmarks.
