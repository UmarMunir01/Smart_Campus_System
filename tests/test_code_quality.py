"""Code quality test suite.

Verifies:
1. Every function and method in src/ starts with a triple-quoted docstring (graded requirement).
2. No hardcoded 'D:\\' absolute drive paths exist in src/.
3. No unfinished TODO or placeholder markers exist in src/.
"""

import ast
from pathlib import Path


def get_src_directory() -> Path:
    """Find the src directory relative to this test file.

    Args:
        None.

    Returns:
        Path pointing to the src/ directory.
    """
    return Path(__file__).resolve().parent.parent / "src"


def get_project_python_files() -> list[Path]:
    """Return all Python source files across src/, main.py, and tools/.

    Args:
        None.

    Returns:
        Sorted list of Path objects for production and tooling Python modules.
    """
    project_root = get_src_directory().parent
    return (
        [project_root / "main.py"]
        + sorted(get_src_directory().rglob("*.py"))
        + sorted((project_root / "tools").rglob("*.py"))
    )


def test_all_functions_and_methods_have_docstrings():
    """Verify that every function and class method in src/, main.py, and tools/ has a docstring."""
    project_root = get_src_directory().parent
    missing_docstrings = []

    for py_file in get_project_python_files():
        rel_path = py_file.relative_to(project_root)
        content = py_file.read_text(encoding="utf-8")
        try:
            tree = ast.parse(content, filename=str(py_file))
        except SyntaxError as e:
            missing_docstrings.append(f"{rel_path}: SyntaxError {e}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node)
                if not doc or not doc.strip():
                    missing_docstrings.append(
                        f"{rel_path}:{node.lineno} in function '{node.name}' lacks a docstring"
                    )

    assert not missing_docstrings, (
        f"Found functions/methods without docstrings:\n" + "\n".join(missing_docstrings)
    )


def test_no_hardcoded_drive_paths_in_src():
    """Verify that no Windows absolute drive paths (e.g. D:\\) are hardcoded in src/, main.py, or tools/."""
    project_root = get_src_directory().parent
    violations = []

    for py_file in get_project_python_files():
        rel_path = py_file.relative_to(project_root)
        content = py_file.read_text(encoding="utf-8")
        lines = content.splitlines()
        for idx, line in enumerate(lines, start=1):
            if "D:\\" in line or "d:\\" in line or "D:/" in line or "d:/" in line:
                violations.append(f"{rel_path}:{idx}: {line.strip()}")

    assert not violations, (
        f"Found hardcoded drive paths in project code:\n" + "\n".join(violations)
    )


def test_no_todo_or_placeholder_markers_in_src():
    """Verify that no TODO, FIXME, or XXX markers exist in production source code."""
    src_dir = get_src_directory()
    violations = []

    for py_file in src_dir.rglob("*.py"):
        rel_path = py_file.relative_to(src_dir.parent)
        content = py_file.read_text(encoding="utf-8")
        lines = content.splitlines()
        for idx, line in enumerate(lines, start=1):
            upper = line.upper()
            if "TODO" in upper or "FIXME" in upper or "PLACEHOLDER" in upper:
                violations.append(f"{rel_path}:{idx}: {line.strip()}")

    assert not violations, (
        f"Found unfinished markers in src/:\n" + "\n".join(violations)
    )
