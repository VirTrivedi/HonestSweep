"""Keep docs/api.md and the code in sync: every public name must be documented."""

from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import re
from pathlib import Path

import pytest

import honestsweep
from honestsweep import stats
from honestsweep.results import Honest, Results
from honestsweep.study import Study

ROOT = Path(__file__).resolve().parents[1]
API_DOC = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
DOC_FILES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def _public_members(cls):
    return [
        name
        for name, member in inspect.getmembers(cls)
        if not name.startswith("_") and (callable(member) or isinstance(member, property))
    ]


def _mentioned(name: str) -> bool:
    return re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", API_DOC) is not None


@pytest.mark.parametrize("name", honestsweep.__all__)
def test_top_level_export_documented(name):
    assert _mentioned(name), f"honestsweep.{name} is not mentioned in docs/api.md"


@pytest.mark.parametrize("name", stats.__all__)
def test_stats_export_documented(name):
    assert _mentioned(name), f"honestsweep.stats.{name} is not mentioned in docs/api.md"


@pytest.mark.parametrize("name", _public_members(Study))
def test_study_member_documented(name):
    assert _mentioned(name), f"Study.{name} is not mentioned in docs/api.md"


@pytest.mark.parametrize("name", _public_members(Results))
def test_results_member_documented(name):
    assert _mentioned(name), f"Results.{name} is not mentioned in docs/api.md"


@pytest.mark.parametrize("name", [f.name for f in dataclasses.fields(Honest)] + ["to_dict"])
def test_honest_member_documented(name):
    assert _mentioned(name), f"Honest.{name} is not mentioned in docs/api.md"


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: p.name)
def test_doc_snippets_reference_existing_names(path):
    text = path.read_text(encoding="utf-8")
    missing = []
    for name in re.findall(r"honestsweep\.stats\.(\w+)", text):
        if not hasattr(stats, name):
            missing.append(f"honestsweep.stats.{name}")
    for name in re.findall(r"\b(?:hs|honestsweep)\.(?!stats\b)([A-Za-z_]\w*)", text):
        if name in ("results", "study") or hasattr(honestsweep, name):
            continue
        if importlib.util.find_spec(f"honestsweep.{name}") is not None:  # a submodule, e.g. honestsweep.cli
            continue
        if name in ("com", "org", "io"):
            continue
        missing.append(f"honestsweep.{name}")
    for name in re.findall(r"\bstudy\.(\w+)\(", text):
        if not hasattr(Study, name):
            missing.append(f"Study.{name}")
    for name in re.findall(r"\bres\.(\w+)", text):
        if not hasattr(Results, name):
            missing.append(f"Results.{name}")
    assert not missing, f"{path.name} references unknown names: {sorted(set(missing))}"


@pytest.mark.parametrize("name", honestsweep.errors.__all__)
def test_error_documented(name):
    assert _mentioned(name), f"honestsweep.errors.{name} is not mentioned in docs/api.md"


@pytest.mark.parametrize("name", honestsweep.diagnostics.__all__)
def test_diagnostics_export_documented(name):
    assert _mentioned(name), f"honestsweep.diagnostics.{name} is not mentioned in docs/api.md"


@pytest.mark.parametrize("code", sorted(honestsweep.diagnostics.CODES))
def test_diagnostic_code_documented(code):
    assert f"`{code}`" in API_DOC, f"diagnostic code {code} is not listed in docs/api.md"
