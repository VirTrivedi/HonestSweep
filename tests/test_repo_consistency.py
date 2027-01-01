"""Fast, stdlib-only guards against repository drift (version, notebooks, docs nav, old name, links)."""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import honestsweep

ROOT = Path(__file__).resolve().parent.parent
SEMVER = r"\d+\.\d+\.\d+(?:[-+.\w]*)?"


def _need(*paths: str) -> None:
    for p in paths:
        if not (ROOT / p).exists():
            pytest.skip(f"{p} not available (e.g. running from an sdist)")


def _git_files() -> list[str]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("git or repository metadata unavailable")
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True, timeout=30
        ).stdout
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git ls-files failed")
    return [f for f in out.decode("utf-8").split("\0") if f]


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


# 1. version ---------------------------------------------------------------

def test_version_matches_everywhere():
    _need("pyproject.toml", "docs/index.md")
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    py_version = data["project"]["version"]
    assert honestsweep.__version__ == py_version
    index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    # docs/index.md writes it as: alpha software (`0.1.0`)
    m = re.search(rf"alpha software \(`({SEMVER})`\)", index)
    assert m, "docs/index.md no longer states the version as: alpha software (`X.Y.Z`)"
    assert m.group(1) == py_version


# 2. notebooks -------------------------------------------------------------

def _notebooks() -> list[Path]:
    return sorted((ROOT / "examples").glob("**/*.ipynb"))


def _neutralize_ipython(text: str) -> str:
    """Make a code cell parseable as plain Python.

    Cell magics (``%%bash`` ...) make the whole cell non-Python, so it is replaced by ``pass``.
    Line magics (``%timeit``) and shell lines (``!pip``) keep their indentation and become
    ``pass`` so they stay valid inside indented blocks.
    """
    lines = text.splitlines()
    first = next((ln for ln in lines if ln.strip()), "")
    if first.lstrip().startswith("%%"):
        return "pass"
    out = []
    for ln in lines:
        body = ln.lstrip()
        if body.startswith(("%", "!")):
            out.append(ln[: len(ln) - len(body)] + "pass")
        else:
            out.append(ln)
    return "\n".join(out)


def test_neutralize_ipython_handles_magics():
    ast.parse(_neutralize_ipython("if True:\n    %timeit x\n    !ls\n    y = 1\n"))
    ast.parse(_neutralize_ipython("\n%%bash\necho hi\nthis is ( not python\n"))
    ast.parse(_neutralize_ipython("x = 1\n%matplotlib inline\n"))


def test_notebooks_valid_and_code_compiles():
    _need("examples")
    nbs = _notebooks()
    assert nbs, "no notebooks found under examples/"
    for nb_path in nbs:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for key in ("cells", "metadata", "nbformat"):
            assert key in nb, f"{nb_path.name}: missing {key!r}"
        assert nb["nbformat"] >= 4, f"{nb_path.name}: nbformat < 4"
        assert isinstance(nb["cells"], list)
        for i, cell in enumerate(nb["cells"]):
            assert "cell_type" in cell and "source" in cell, f"{nb_path.name} cell {i}"
            if cell["cell_type"] != "code":
                continue
            src = cell["source"]
            text = "".join(src) if isinstance(src, list) else src
            try:
                ast.parse(_neutralize_ipython(text), filename=f"{nb_path.name}[cell {i}]")
            except SyntaxError as e:  # pragma: no cover - failure path
                pytest.fail(f"{nb_path.name} cell {i} does not parse: {e}")


# 3. docs pages vs mkdocs nav ----------------------------------------------

# Pages intentionally not in the nav (path relative to docs/). Empty today.
NAV_ALLOWLIST: set[str] = set()


def test_every_docs_page_is_in_nav():
    _need("mkdocs.yml", "docs")
    # Minimal regex parse: pyyaml is not a declared dev/docs dependency.
    text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    nav_block = re.search(r"^nav:\s*\n((?:[ \t]+.*\n?|\n)*)", text, re.MULTILINE)
    assert nav_block, "no nav: section in mkdocs.yml"
    in_nav = set(re.findall(r"([\w./-]+\.md)\b", nav_block.group(1)))
    pages = {p.relative_to(ROOT / "docs").as_posix() for p in (ROOT / "docs").rglob("*.md")}
    missing = pages - in_nav - NAV_ALLOWLIST
    assert not missing, f"docs pages neither in nav nor allow-listed: {sorted(missing)}"
    dangling = in_nav - pages
    assert not dangling, f"nav entries without a file: {sorted(dangling)}"


# 4. old project name ------------------------------------------------------

OLD_NAME_ALLOWLIST = {
    "CHANGELOG.md",  # history mentions the rename
    "src/honestsweep/ledger.py",  # migrates sweeplab_version -> honestsweep_version
    "tests/test_optuna_adapter.py",  # tests that migration
    "docs/ledger-format.md",  # documents the sweeplab_version -> honestsweep_version migration
    "tests/test_ledger_format_doc.py",  # tests that documentation
    "docs/architecture.md",  # explains the migration code in ledger.py
    "tests/helpers/store.py",  # migration-test ledger setup; goes away with the migration tests in the storage PR
    "tests/test_repo_consistency.py",  # this file
}


def test_no_old_project_name():
    offenders = []
    for rel in _git_files():
        if rel in OLD_NAME_ALLOWLIST:
            continue
        text = _read(ROOT / rel)
        if text is not None and "sweeplab" in text.lower():
            offenders.append(rel)
    assert not offenders, f"old name 'sweeplab' found in: {offenders}"


# 5. referenced files exist ------------------------------------------------

def test_referenced_examples_and_assets_exist():
    _need("README.md", "docs")
    sources = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]
    # Matches examples/... and docs/assets/... (also inside github blob/main/ URLs),
    # plus assets/... relative to docs/.
    pat = re.compile(r"(?<![\w/.-])((?:examples|docs/assets)/[\w./-]+\w)|\(((?:\.\./)?assets/[\w./-]+\w)\)")
    missing = []
    for src in sources:
        for m in pat.finditer(src.read_text(encoding="utf-8")):
            if m.group(1):
                target = ROOT / m.group(1)
            else:
                target = src.parent / m.group(2)
            if not target.exists():
                missing.append(f"{src.relative_to(ROOT)} -> {target.relative_to(ROOT) if target.is_relative_to(ROOT) else target}")
    assert not missing, f"dangling references: {missing}"
    # blob/main URLs
    for src in sources:
        for m in re.finditer(r"/blob/main/([\w./-]+\w)", src.read_text(encoding="utf-8")):
            assert (ROOT / m.group(1)).exists(), f"{src.name}: {m.group(1)} missing"
