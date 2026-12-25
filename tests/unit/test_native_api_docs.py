"""Keep the native reference aligned with executable public contracts."""

import ast
from dataclasses import dataclass
import importlib
import inspect
from pathlib import Path
import re
from urllib.parse import urldefrag

import numpy as np
import pandas as pd

from pimqc import MetaboDataset
from pimqc.config import PipelineConfig


ROOT = Path(__file__).parents[2]
DOCUMENT = ROOT / "docs" / "native_api.md"


def _markdown_anchors(source):
    """Return heading anchors outside fenced code for local navigation."""
    prose = re.sub(r"^```.*?^```", "", source, flags=re.MULTILINE | re.DOTALL)
    return {
        re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        for title in re.findall(r"^#{1,6} (.+)$", prose, re.MULTILINE)
    }


def test_project_documentation_links():
    """Keep installation, API and developer guides linked after migration."""
    documents = [ROOT / "README.md", ROOT / "tests" / "README.md"]
    documents.extend((ROOT / "docs").glob("*.md"))
    prefixes = [
        "https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/",
        "https://github.com/PHOENIXcenter/pi-metaboqc/tree/main/",
        "https://github.com/PHOENIXcenter/pi-metaboqc/raw/main/",
    ]
    for document in documents:
        source = document.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", source):
            base = document.parent
            for prefix in prefixes:
                if target.startswith(prefix):
                    target, base = target[len(prefix) :], ROOT
                    break
            if target.startswith(("https://", "http://", "mailto:")):
                continue
            path, fragment = urldefrag(target)
            linked = base / path if path else document
            assert linked.is_file(), (document, target)
            if fragment and linked.suffix == ".md":
                assert fragment in _markdown_anchors(
                    linked.read_text(encoding="utf-8")
                ), (document, target)


def test_current_guides_identify_package_version():
    """Distinguish current reference guides from historical release notes."""
    metadata = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "([^"]+)"', metadata, re.MULTILINE)[1]
    for name in (
        "native_api.md",
        "r_backend.md",
        "vscode_conda_troubleshooting_guide.md",
    ):
        text = (ROOT / "docs" / name).read_text(encoding="utf-8")
        title = text.splitlines()[0]
        assert version in title, name


def _examples():
    return re.findall(
        r"^```python\n(.*?)^```",
        DOCUMENT.read_text(encoding="utf-8"),
        flags=re.MULTILINE | re.DOTALL,
    )


@dataclass
class _Instance:
    """Resolve instance method signatures without constructing processors."""

    cls: type


def _resolve(node, namespace):
    if isinstance(node, ast.Name):
        return namespace.get(node.id)
    if isinstance(node, ast.Call):
        target = _resolve(node.func, namespace)
        if inspect.isclass(target):
            return _Instance(target)
    if isinstance(node, ast.Attribute):
        parent = _resolve(node.value, namespace)
        if isinstance(parent, _Instance):
            method = getattr(parent.cls, node.attr)
            return method.__get__(object(), parent.cls)
        if parent is not None:
            return getattr(parent, node.attr)
    return None


def test_reference_examples_import_and_bind_public_calls():
    """Check real imports, constructors, and methods without costly runs."""
    namespace = {}
    checked = 0
    for index, source in enumerate(_examples()):
        tree = ast.parse(source, filename=f"native API example {index}")
        for statement in tree.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                if isinstance(statement, ast.Import):
                    for alias in statement.names:
                        namespace[alias.asname or alias.name] = (
                            importlib.import_module(alias.name)
                        )
                else:
                    module = importlib.import_module(statement.module)
                    for alias in statement.names:
                        namespace[alias.asname or alias.name] = getattr(
                            module, alias.name
                        )
            for node in ast.walk(statement):
                if not isinstance(node, ast.Call):
                    continue
                target = _resolve(node.func, namespace)
                if target is None:
                    continue
                assert not any(isinstance(a, ast.Starred) for a in node.args)
                assert all(kw.arg is not None for kw in node.keywords)
                inspect.signature(target).bind(
                    *[object() for _ in node.args],
                    **{kw.arg: object() for kw in node.keywords},
                )
                checked += 1
            if isinstance(statement, ast.Assign):
                value = _resolve(statement.value, namespace)
                for target in statement.targets:
                    if isinstance(target, ast.Name):
                        namespace[target.id] = value
    assert checked >= 20


def test_reference_config_inventory_matches_schema():
    """Reject undocumented or deleted configuration fields in the table."""
    source = DOCUMENT.read_text(encoding="utf-8")
    for name, field in PipelineConfig.model_fields.items():
        row = re.search(rf"^\| `{name}` \| (.+) \|$", source, re.MULTILINE)
        assert row is not None, name
        documented = set(re.findall(r"`([^`]+)`", row.group(1)))
        assert documented == set(field.annotation.model_fields), name


def test_reference_headings_and_links():
    """Validate hierarchical numbering and local/README navigation."""
    source = DOCUMENT.read_text(encoding="utf-8")
    prose = re.sub(
        r"^```.*?^```",
        "",
        source,
        flags=re.MULTILINE | re.DOTALL,
    )
    headings = re.findall(r"^(#{1,6}) (.+)$", prose, re.MULTILINE)
    previous = []
    anchors = set()
    for marks, title in headings:
        match = re.match(r"(\d+(?:\.\d+)*)\s+", title)
        assert match is not None, title
        number = [int(part) for part in match.group(1).split(".")]
        assert len(number) == len(marks)
        if len(number) > len(previous):
            assert len(number) == len(previous) + 1
            assert number[:-1] == previous and number[-1] == 1
        else:
            assert number[:-1] == previous[: len(number) - 1]
            assert number[-1] == previous[len(number) - 1] + 1
        previous = number
        anchor = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        anchors.add(anchor)
    for target in re.findall(r"\]\(([^)]+)\)", source):
        if target.startswith("#"):
            assert target[1:] in anchors
        elif not target.startswith("https://"):
            path, fragment = urldefrag(target)
            linked = DOCUMENT.parent / path
            assert linked.is_file()
            if fragment:
                titles = re.findall(
                    r"^#{1,6} (.+)$",
                    linked.read_text(encoding="utf-8"),
                    re.MULTILINE,
                )
                linked_anchors = {
                    re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
                    for title in titles
                }
                assert fragment in linked_anchors

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    prefix = "https://github.com/PHOENIXcenter/pi-metaboqc/blob/main/"
    for path in (
        "examples/tutorial.ipynb",
        "examples/run_pimqc.py",
        "docs/native_api.md",
    ):
        assert f"]({prefix}{path}) |" in readme
        assert (ROOT / path).is_file()


def test_native_filter_and_normalization_examples(tmp_path, monkeypatch):
    """Run native examples; original R examples belong to reference tests."""

    def unexpected_r():
        """Keep optional R initialization out of native documentation tests."""
        raise AssertionError("Native documentation smoke must not invoke R")

    monkeypatch.setattr("pimqc.processing.r_backend._load_r", unexpected_r)
    rng = np.random.default_rng(42)
    ids = [f"S{i}" for i in range(12)]
    samples = pd.DataFrame(
        {
            "Sample Type": ["QC"] * 6 + ["Sample"] * 6,
            "Batch": ["B1"] * 12,
            "Inject Order": list(range(1, 13)),
        },
        index=ids,
    )
    intensity = pd.DataFrame(
        rng.lognormal(mean=5, sigma=0.1, size=(50, 12)),
        index=[f"F{i}" for i in range(50)],
        columns=ids,
    )
    dataset = MetaboDataset.from_tables(intensity, samples)
    namespace = {"raw_dataset": dataset, "params": {}}
    monkeypatch.chdir(tmp_path)
    markers = (
        "from pimqc import FeatureMissingValueFilter,",
        "from pimqc import FeatureQualityFilter",
        "from pimqc import MissingValueImputer",
        "from pimqc import DataNormalizer",
        "from pimqc.serialization import",
    )
    for marker in markers:
        source = next(
            s
            for s in _examples()
            if marker in s
            and not any(
                isinstance(node, ast.keyword)
                and node.arg == "implementation"
                and isinstance(node.value, ast.Constant)
                and node.value.value == "r"
                for node in ast.walk(ast.parse(s))
            )
        )
        tree = ast.parse(source)
        # Keep the published argument shape; disable rendering in this smoke.
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "output_dir":
                node.value = ast.Constant(value=None)
        ast.fix_missing_locations(tree)
        namespace["corrected_dataset"] = namespace.get(
            "mv_filtered_dataset", dataset
        )
        exec(compile(tree, str(DOCUMENT), "exec"), namespace)
    assert namespace["imputation_result"].audit.skipped
    restored = namespace["restored_dataset"]
    pd.testing.assert_frame_equal(
        restored.intensity, namespace["normalized_dataset"].intensity
    )
    assert namespace["restored_audit"].selection["is_auto"] is False


def _guide_blocks(name, language="python"):
    """Extract executable examples from a user guide."""
    source = (ROOT / name).read_text(encoding="utf-8")
    return re.findall(
        rf"^```{language}\n(.*?)^```",
        source,
        re.MULTILINE | re.DOTALL,
    )


def test_installation_and_configuration_examples(tmp_path, monkeypatch):
    """Exercise installed resources and check both configuration layers."""
    monkeypatch.chdir(tmp_path)
    quick, = _guide_blocks("docs/installation.md")
    assert _guide_blocks("README.md") == [quick]
    state = {}
    exec(quick, state)
    assert state["raw"].data.intensity.shape == (376, 466)
    example, = _guide_blocks("docs/configuration.md")
    exec(example, state)
    full, basic = state["params"], state["basic"]
    assert {
        (section, name)
        for section, fields in full.items()
        for name, value in fields.items()
        if value != basic[section][name]
    } == {
        ("SignalCorrector", "loess_span"),
        ("SignalCorrector", "serrf_corr_features"),
    }
    for config in (full, basic):
        assert config["WeightSensitivity"]["enabled"]
        assert config["MissingValueImputer"]["mask_sensitivity"]


def test_input_guide_templates_and_tidymass(tmp_path, monkeypatch):
    """Preserve IDs, align shuffled columns and reject ambiguous exports."""
    import pytest

    monkeypatch.chdir(ROOT)
    template, conversion = _guide_blocks("docs/input_data.md")
    state = {}
    exec(template, state)
    matrix = state["raw"].data.intensity
    assert matrix.index.tolist() == ["001", "1", "F003"]
    assert matrix.shape == (3, 8)
    assert matrix.isna().sum().sum() == 2
    exec(conversion, state)
    convert = state["convert_tidymass"]
    samples = state["meta"].rename(columns={"Sample Name": "sample_id"})
    samples.to_csv(tmp_path / "sample_info.csv", index=False)
    expected = state["intensity"]
    variables = pd.DataFrame({"variable_id": expected.index})
    variables.to_csv(tmp_path / "variable_info.csv", index=False)
    path = tmp_path / "expression_data.csv"
    shuffled = expected.iloc[:, ::-1]
    shuffled.to_csv(path, index_label="variable_id")
    for named in (True, False):
        if not named:
            shuffled.to_csv(path, index=False)
            with pytest.raises(ValueError, match="verify"):
                convert(tmp_path)
        table = convert(tmp_path, verified_row_order=not named)
        assert table.project_intensity.columns.tolist() == list(expected)
        assert table.project_intensity.index.tolist() == list(expected.index)
        np.testing.assert_allclose(table.project_intensity, expected)
    shuffled.iloc[:, :-1].to_csv(path, index_label="variable_id")
    with pytest.raises(ValueError, match="sample_id"):
        convert(tmp_path)
    shuffled.rename(index={"001": "X"}).to_csv(path, index_label="variable_id")
    with pytest.raises(ValueError, match="variable IDs"):
        convert(tmp_path)


def test_configuration_fragments_in_guides(tmp_path):
    """Validate user-facing TOML examples with the project loader."""
    from pimqc.io import load_pipeline_config

    path = tmp_path / "example.toml"
    for name in ("input_data", "configuration", "parameter_selection"):
        blocks = _guide_blocks(f"docs/{name}.md", "toml")
        assert blocks
        for block in blocks:
            if block.startswith("advanced_config"):
                companion = tmp_path / "pipeline_parameters.advanced.toml"
                companion.write_text("", encoding="utf-8")
            path.write_text(block, encoding="utf-8")
            load_pipeline_config(path)
