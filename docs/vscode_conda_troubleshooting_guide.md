# VS Code and Conda troubleshooting — pi-metaboqc 1.6.0

This guide covers the public [interactive tutorial](../examples/tutorial.ipynb) and [CLI example](../examples/run_pimqc.py). Follow the [installation instructions](installation.md) first. The optional R backend has its own [setup guide](r_backend.md).

## Select and verify the environment

Select the environment you created (named `pimqc` in the installation guide) with **Python: Select Interpreter**. For notebooks, also select the matching kernel: a terminal's active environment does not determine the notebook kernel. Open a fresh terminal, activate the environment, and check the actual executable and installed package:

```bash
conda activate pimqc
python -c "import sys, pimqc; print(sys.executable); print(pimqc.__version__)"
```

If environment activation is missing, review VS Code's `python.terminal.activateEnvironment` and `terminal.integrated.inheritEnv` settings, then close the old terminal and open a new one. Activation behavior can also depend on the installed Python environment extensions. Selecting an interpreter alone does not prove that every external executable or shared library is available.

The notebook uses the packaged configuration without additional worker caps. Adjust `n_jobs` in your configuration for your machine; `-1` requests the available CPU workers. Saved notebook displays are historical results, not evidence that your local environment has completed the workflow.

## Diagnose report conversion separately from processing

Generating Markdown reports does not require a PDF converter. Exporting HTML or PDF uses Pandoc; PDF export additionally needs WeasyPrint or XeLaTeX. The recommended Conda setup is:

```bash
conda install -c conda-forge pandoc weasyprint tinycss2 librsvg -y
pandoc --version
weasyprint --version
```

On Windows, `where.exe pandoc` and `where.exe weasyprint` help check which executables the terminal resolves. Shared-library errors such as a missing GObject or Pango library can indicate incomplete activation, a missing dependency, or incompatible library versions; they are not automatically a VS Code defect.

Compare these checks in a newly activated Conda terminal and the notebook kernel. Since 1.6.0, report export adds the current Python environment's existing `Library/bin` directory to the process PATH on Windows before checking Pandoc, then uses the same setup for WeasyPrint. This handles kernels that inherit an incomplete Conda PATH without changing shell or system settings. An explicit `PYPANDOC_PANDOC` remains authoritative. Missing executables or incompatible libraries still require correction in the selected environment; avoid committing machine-specific paths to the repository.

With `pdf_engine="weasyprint"`, export tries WeasyPrint, then XeLaTeX, then HTML. XeLaTeX is optional and needs `rsvg-convert` for SVG assets. Tools are not downloaded automatically. Successful HTML fallback returns `True`, so inspect the generated file and log to determine the actual format. If the CLI finishes processing and then returns `2`, check the report converter. The stage outputs remain available. A command-line syntax error can return the same code before processing begins.

The tutorial sets `EXPORT_PDF = True`. Set it to `False` to keep Markdown and JSON without requesting conversion. Processing and diagnostic plots still run.

## PowerShell activation policy

If PowerShell reports that script execution is disabled, inspect the effective policies:

```powershell
Get-ExecutionPolicy -List
```

You can use Anaconda Prompt or another approved shell without changing the PowerShell policy. If local policy permits and you choose to allow local activation scripts, the following setting affects only your user account and normally does not require an administrator console:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Organizational Group Policy can override this setting. Do not bypass an enforced policy; ask your administrator for an approved activation route. Reopen the terminal after changing activation settings.

## Before running

- Confirm that the terminal and notebook kernel use the intended Python environment.
- Verify the package version and load a valid TOML or JSON configuration.
- Check report converters only if report conversion is required.
- For `implementation="r"`, check R, the needed packages and any external SERRF source using the [R backend guide](r_backend.md).
- Save the executed notebook to retain visible tables, plots, warnings and logs in VS Code.
