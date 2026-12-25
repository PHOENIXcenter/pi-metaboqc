"""Guard the boundary between native tests and the two R reference suites."""

import ast
from importlib.util import resolve_name
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]


def _imports(tree, package="tests"):
    """Resolve imports inside functions as well as package-level imports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield f"{base}.{alias.name}"


def _dependency_errors(root):
    """Find suite imports that cross collection or live-R boundaries."""
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        package = ".".join(("tests", *relative.parent.parts))
        tree = ast.parse(path.read_text(encoding="utf-8"))
        live = relative.parts[:2] == ("reference", "live")
        for name in _imports(tree, package):
            parts = name.split(".")
            if any(part.startswith("test_") for part in parts[:-1]):
                yield relative, name
            elif parts[-1].startswith("test_") and (
                parts[0] == "tests" or len(parts) == 1
            ):
                yield relative, name
            elif not live and (
                parts[0] == "rpy2"
                or parts[:3] == ["tests", "reference", "live"]
            ):
                yield relative, name
            elif relative.parts[0] != "reference" and parts[:2] == [
                "tests",
                "reference",
            ]:
                yield relative, name


def test_helpers_and_suites_do_not_import_collected_tests():
    """Keep collection independent of test order and optional R imports."""
    assert not list(_dependency_errors(TESTS))


def _requests_r(tree):
    """Find explicit R providers in calls, mappings and test parameters."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "parametrize"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and "implementation" in node.args[0].value
        ):
            if any(
                isinstance(item, ast.Constant) and item.value in ("r", "R")
                for item in ast.walk(node.args[1])
            ):
                return True
        if isinstance(node, ast.keyword):
            settings = [(node.arg, node.value)]
        elif isinstance(node, ast.Dict):
            settings = [
                (key.value, value)
                for key, value in zip(node.keys, node.values)
                if isinstance(key, ast.Constant)
            ]
        else:
            continue
        for name, value in settings:
            if (
                isinstance(name, str)
                and name.endswith("implementation")
                and isinstance(value, ast.Constant)
                and value.value in ("r", "R")
            ):
                return True
    return False


def test_native_suite_keeps_r_adapters_in_reference():
    """Catch explicit R dependencies even when a test has a generic name."""
    adapters = {
        "r_backend",
        "regression_reference",
        "ruv_r",
        "waveica_r",
        "serrf_r",
        "serrf_r_missing",
        "serrf_r_validation",
        "metanorm",
    }
    for path in (TESTS / "unit").rglob("*.py"):
        assert not path.stem.endswith(
            ("_r_backend", "_r_contracts", "_r_reference")
        ), path
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert not _requests_r(tree), f"{path.name} selects an R provider"
        for name in _imports(tree):
            assert name.split(".")[0] != "rpy2", path
            assert not name.startswith("tests.reference."), path
            if name.startswith("pimqc.processing."):
                assert adapters.isdisjoint(name.split(".")), (path, name)


def test_reference_suite_names_identify_r_requirements():
    """Distinguish offline contracts from installed-package tests."""
    reference = TESTS / "reference"
    for path in reference.rglob("test_*.py"):
        if path.parent == reference / "contracts":
            assert path.stem.endswith("_r_contracts"), path
            tree = ast.parse(path.read_text(encoding="utf-8"))
            assert all(
                name.split(".")[0] != "rpy2" for name in _imports(tree)
            ), path
        else:
            assert path.parent == reference / "live", path
            assert path.stem.endswith("_r_reference"), path
