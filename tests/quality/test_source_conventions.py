"""Check documentation on maintained modules and public definitions."""

import ast
from collections.abc import Iterator
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[2]
PACKAGE_ROOT = PROJECT_ROOT / "src" / "pimqc"
PYTHON_FILES = tuple(
    sorted(
        [
            *PACKAGE_ROOT.rglob("*.py"),
            *PROJECT_ROOT.joinpath("tests").rglob("*.py"),
        ]
    )
)
PublicDefinition = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


def _public_definitions(tree: ast.Module) -> Iterator[PublicDefinition]:
    """Yield public top-level definitions and public class methods."""
    definition_types = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    callable_types = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in tree.body:
        if isinstance(node, definition_types) and (
            not node.name.startswith("_") or node.name == "__init__"
        ):
            yield node
        if isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, callable_types) and (
                    not member.name.startswith("_") or member.name == "__init__"
                ):
                    yield member


def test_modules_and_public_apis_have_docstrings() -> None:
    """Require documentation for every module and public callable."""
    problems = []
    for source_path in PYTHON_FILES:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        module_docstring = ast.get_docstring(tree)
        if module_docstring is None:
            problems.append(f"Missing module docstring: {source_path}")
        undocumented = [
            node.name
            for node in _public_definitions(tree)
            if ast.get_docstring(node) is None
        ]
        if undocumented:
            problems.append(f"{source_path}: {undocumented}")
    assert not problems, "\n".join(problems)
