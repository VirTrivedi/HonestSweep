"""The README caption / docs/assets/report.png quote numbers from the seeded null demo.

Guards against the demo or the statistics drifting away from the published numbers. If this
fails after an intended change, rerun scripts/make_report_screenshot.py, update the README
caption and regenerate the image. No screenshots here.

Tolerance: quoted values are rounded to 2 decimals, so allow 0.006 absolute.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def script():
    return _load("make_report_screenshot", "scripts/make_report_screenshot.py")


def test_null_demo_matches_caption(script, tmp_path_factory, monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path_factory.mktemp("ledger")))
    demo = _load("null_demo", "examples/null_demo.py")
    got = script.headline_numbers(demo.run_null_demo(n_jobs=1, progress=False))
    assert script.compare(got) == [], got


def test_readme_quotes_the_expected_numbers(script):
    readme = " ".join((ROOT / "README.md").read_text().split())  # undo line wraps
    assert f"{script.EXPECTED['sharpe_ann']:.2f}" in readme
    assert f"{script.EXPECTED['n_trials']} configurations" in readme


def test_compare_flags_mismatch(script):
    got = dict(script.EXPECTED)
    assert script.compare(got) == []
    got["pbo"] += 0.05
    got["n_trials"] = 199
    assert len(script.compare(got)) == 2


def test_missing_browser_is_a_clear_error(script, monkeypatch, capsys):
    monkeypatch.setenv("CHROME", "/nonexistent/browser")
    assert script.find_browser() is None
    monkeypatch.delenv("CHROME")
    monkeypatch.setattr(script.shutil, "which", lambda n: None)
    monkeypatch.setattr(script, "BROWSER_PATHS", ())
    assert script.find_browser() is None
