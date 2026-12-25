"""Keep notebook examples executable against the current native report API."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import pandas as pd

from pimqc.reporting.tables import (
    auto_candidate_table,
    export_auto_candidate_table,
)
from pimqc.statistics.sensitivity import build_scorecard
from pimqc.pipeline import compile_stage_report
from pimqc.statistics.sensitivity_output import run_stage_weight_sensitivity


def _cells():
    path = Path(__file__).parents[2] / "examples" / "tutorial.ipynb"
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def _python_source(cell):
    """Return code-cell source with IPython line magics omitted for AST use."""
    return "".join(
        line for line in cell["source"] if not line.lstrip().startswith("%")
    )


def test_tutorial_code_cells_compile():
    """Parse every code cell without executing expensive processing stages."""
    for index, cell in enumerate(_cells()):
        if cell["cell_type"] == "code":
            ast.parse(_python_source(cell), filename=f"tutorial cell {index}")


def test_tutorial_does_not_embed_contract_assertions():
    """Keep API invariants out of executable tutorial cells."""
    for index, cell in enumerate(_cells()):
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(
            _python_source(cell), filename=f"tutorial cell {index}"
        )
        assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree))


def test_tutorial_compiles_from_the_same_stage_results_as_the_pipeline():
    """Build the tutorial report from the stage results used by the pipeline."""
    (cell,) = [
        c
        for c in _cells()
        if c["cell_type"] == "code"
        and "compile_stage_report(" in _python_source(c)
    ]
    (call,) = [
        node
        for node in ast.walk(ast.parse(_python_source(cell)))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "compile_stage_report"
    ]
    assert [arg.id for arg in call.args] == [
        "stage_results",
        "assessments",
        "params",
        "OUTPUT_DIR",
    ]
    assert any(
        kw.arg == "export_pdf" and kw.value.id == "EXPORT_PDF"
        for kw in call.keywords
    )
    assert "not report_generated" in _python_source(cell)


@pytest.mark.parametrize(
    "switch, entry",
    [
        ("RUN_WEIGHT_SENSITIVITY", "run_weight_sensitivity"),
        ("RUN_MASK_SENSITIVITY", "run_mask_sensitivity"),
    ],
)
def test_tutorial_optional_cells_start_their_experiment(switch, entry):
    """Check that optional notebook cells invoke the corresponding
    experiments.
    """
    cells = _cells()
    (index,) = [
        i
        for i, c in enumerate(cells)
        if c["cell_type"] == "code" and f".{entry}(" in _python_source(c)
    ]
    assert "Optional:" in "".join(cells[index - 1]["source"])
    tree = ast.parse(_python_source(cells[index]))
    (gate,) = [node for node in tree.body if isinstance(node, ast.If)]
    assert gate.test.id == switch
    assert any(
        isinstance(node, ast.Attribute) and node.attr == entry
        for node in ast.walk(gate)
    )
    code = "\n".join(
        _python_source(c) for c in cells if c["cell_type"] == "code"
    )
    assert "main_params" not in code
    assert "IPython.display" not in code
    assert "display(SVG" not in code
    assert gate.orelse, (
        "A disabled experiment should tell the tutorial user how to enable it."
    )


def test_tutorial_explanations_match_selected_methods():
    """Keep walkthrough prose focused on analysis and current method choices."""
    markdown = "\n".join(
        "".join(cell["source"])
        for cell in _cells()
        if cell["cell_type"] == "markdown"
    )
    assert (
        "## Step 02: Missing-value filtering and feature quality routes"
        in markdown
    )
    assert "R-route" in markdown and "S-route" in markdown
    assert "KS and Cucconi" in markdown
    assert 'base_est="Auto"' in markdown
    assert 'imputation_policy="role_aware"' in markdown
    assert 'imputation_policy="legacy_routes"' in markdown
    assert "KNN, Median, LLS, BPCA, MinProb and QRILC" in markdown
    assert "Add RF to `auto_methods`" in markdown
    assert "gmm_low_abundance" in markdown
    assert "normalization_reason" in markdown
    assert "TIC, Median, PQN" in markdown
    assert "patchworklib" in markdown


def test_tutorial_initialization_documents_developer_and_runtime_context():
    """Keep the development helper, version, and path style discoverable."""
    code = "\n".join(
        "".join(cell["source"])
        for cell in _cells()
        if cell["cell_type"] == "code"
    )
    assert "%load_ext autoreload" in code
    assert "%autoreload 2" in code
    assert "pimqc.__version__" in code
    initialization = next(
        "".join(cell["source"])
        for cell in _cells()
        if cell["cell_type"] == "code"
        and "pimqc.init(" in "".join(cell["source"])
    )
    assert "os.path.join" in initialization
    assert "Path(" not in initialization
    assert "TQDM_DISABLE" not in initialization


def test_tutorial_passes_editable_configuration_inputs_to_loader():
    """Pass editable base and advanced configuration paths to the loader."""
    (cell,) = [
        c
        for c in _cells()
        if c["cell_type"] == "code"
        and "load_pipeline_config(" in _python_source(c)
    ]
    tree = ast.parse(_python_source(cell))
    settings = {
        target.id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert "BASE_CONFIG" in settings
    assert (
        ast.literal_eval(settings["ADVANCED_CONFIG"])
        == "pipeline_parameters.advanced.toml"
    )
    (config_call,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "load_pipeline_config"
    ]
    assert config_call.args[0].id == "BASE_CONFIG"
    assert any(
        kw.arg == "advanced_config" and kw.value.id == "ADVANCED_CONFIG"
        for kw in config_call.keywords
    )


def test_fixed_method_has_no_auto_rank_from_internal_scorecard():
    """Keep fixed-method diagnostics separate from AUTO rankings."""
    selection = {
        "is_auto": False,
        "selected_method": "QC-RLSC",
        "scorecard": {"stage": "correction"},
    }
    result = SimpleNamespace(
        audit=SimpleNamespace(metrics={"selection": selection})
    )
    table = auto_candidate_table(result)
    assert list(table.index) == ["QC-RLSC"]
    assert "rank" not in table
    check = run_stage_weight_sensitivity(result, stage="correction", config={})
    assert check["status"] == "not_evaluated"
    assert check["scorecard"] is None


def test_candidate_summary_labels_effective_weights_and_clears_stale_fixed_run(
    tmp_path,
):
    """Label effective weights and clear previous results after a fixed run."""
    rows = pd.DataFrame(
        [
            {
                "method": "KNN",
                "distribution": 0.5,
                "reconstruction": 0.8,
                "sample_structure": None,
            },
            {
                "method": "LLS",
                "distribution": 0.6,
                "reconstruction": 0.9,
                "sample_structure": None,
            },
        ]
    )
    card = build_scorecard(
        rows,
        stage="imputation",
        profile="holdout",
        weights={"distribution": 4, "reconstruction": 4, "sample_structure": 2},
        supported_components=["distribution", "reconstruction"],
        eligible_mask=[True, False],
    )
    selection = {
        "is_auto": True,
        "scorecard": card,
        "candidate_results": [
            {"method": "KNN", "status": "ok", "selected": True},
            {
                "method": "LLS",
                "status": "unsupported",
                "reason": "Incomplete holdout",
            },
        ],
    }
    result = SimpleNamespace(
        audit=SimpleNamespace(metrics={"selection": selection})
    )
    output = tmp_path / "Imputation_Auto_Summary.csv"
    export_auto_candidate_table(result, output)
    table = pd.read_csv(output, index_col="method")
    assert table.loc["KNN", "rank"] == 1
    assert table.loc["KNN", "auto_score"] == pytest.approx(0.65)
    assert table.loc["KNN", "Distribution preservation (0.5)"] == 0.5
    assert "Masked reconstruction (0.5)" in table
    assert all("Study-sample structure" not in key for key in table)
    assert not table.loc["LLS", "eligible"]
    assert pd.isna(table.loc["LLS", "auto_score"])
    selection["is_auto"] = False
    export_auto_candidate_table(result, output)
    assert not output.exists()


def test_report_records_deferred_checks_without_mutating_main_settings():
    """Describe deferred checks while preserving the main workflow settings."""
    audit = SimpleNamespace(metrics={})
    stage = SimpleNamespace(audit=audit, weight_sensitivity=None)
    stages = {
        "raw_dataset": SimpleNamespace(
            data=SimpleNamespace(is_multi_batch=True), audit=audit
        ),
        "missing_value_imputation": SimpleNamespace(
            audit=audit, mask_sensitivity={}, weight_sensitivity={"step": 0.05}
        ),
        "normalization": stage,
    }
    config = {
        "WeightSensitivity": {"enabled": False, "step": 0.01},
        "MissingValueImputer": {"mask_sensitivity": False},
    }
    report, exported = compile_stage_report(stages, {}, config)
    assert not exported
    assert report.resolved_config["WeightSensitivity"] == {
        "enabled": True,
        "step": 0.05,
        "stages": ["imputation"],
    }
    assert report.resolved_config["MissingValueImputer"]["mask_sensitivity"]
    assert config["WeightSensitivity"]["enabled"] is False
    assert config["MissingValueImputer"]["mask_sensitivity"] is False


def test_tutorial_respects_loaded_configuration():
    """Use file settings without study-specific parameter or worker caps."""
    for cell in _cells():
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse(_python_source(cell))):
            if isinstance(node, ast.Subscript) and isinstance(
                node.ctx, ast.Store
            ):
                root = node.value
                while isinstance(root, ast.Subscript):
                    root = root.value
                assert not (isinstance(root, ast.Name) and root.id == "params")


def test_tutorial_does_not_depend_on_private_manuscript_exports():
    """Keep the public tutorial independent of author-only figure assembly."""
    source = "\n".join("".join(cell["source"]) for cell in _cells())
    for private_marker in (
        "TEMPORARY ARTICLE DASHBOARD",
        "EXPORT_ARTICLE_DASHBOARDS",
        "ARTICLE_FIGURE_DIR",
        "manuscript_figure_drafts.ipynb",
    ):
        assert private_marker not in source
