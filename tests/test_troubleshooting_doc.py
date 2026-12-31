"""Keep docs/troubleshooting.md honest: trigger documented errors, check the quoted text."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from honestsweep import Study
from honestsweep.cli import main

DOC = (Path(__file__).resolve().parents[1] / "docs" / "troubleshooting.md").read_text(encoding="utf-8")


def _data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({"r": rng.normal(0.001, 0.01, 120)}, index=pd.bdate_range("2020-01-01", periods=120))


def strat(d, k=1):
    return d["r"] * k


def nan_strat(d, k=1):
    return d["r"].shift(1) * k


def _study(tmp_path, name="s", fn=strat):
    s = Study(name, data=_data(), root=tmp_path / name)
    if fn is not None:
        s.strategy(fn)
    return s


def _raises(exc, fragment, fn):
    assert fragment in DOC, f"documented text missing from the page: {fragment!r}"
    with pytest.raises(exc) as ei:
        fn()
    assert fragment in str(ei.value)


def test_unknown_backend(tmp_path):
    s = _study(tmp_path)
    _raises(ValueError, "unknown backend 'dask': choose 'local' or 'ray'",
            lambda: s.run({"k": [1]}, backend="dask", progress=False))


def test_timeout_with_ray(tmp_path):
    s = _study(tmp_path)
    _raises(ValueError, "timeout is only supported by the 'local' backend",
            lambda: s.run({"k": [1]}, backend="ray", timeout=5, progress=False))


@pytest.mark.parametrize("bad", [0, -1, "5"])
def test_invalid_timeout(tmp_path, bad):
    s = _study(tmp_path)
    _raises(ValueError, f"timeout must be a positive number of seconds or None, got {bad!r}",
            lambda: s.run({"k": [1]}, timeout=bad, progress=False))


def test_sampler_with_backend(tmp_path):
    s = _study(tmp_path)
    _raises(ValueError, "sampler= only supports backend='local' (got 'ray'): the Optuna adapter "
            "asks and tells trials from this process. For parallelism use n_jobs=N with the local "
            "backend; for a time limit use timeout=SECONDS.",
            lambda: s.run(lambda t: {"k": 1}, sampler=object(), backend="ray"))


def test_missing_strategy_and_data(tmp_path):
    _raises(RuntimeError, "register a strategy with @study.strategy first",
            lambda: _study(tmp_path, "nostrat", fn=None).run({"k": [1]}))
    s = Study("nodata", root=tmp_path / "nodata")
    s.strategy(strat)
    _raises(RuntimeError, "Study needs data=... to run", lambda: s.run({"k": [1]}))


def test_invalid_study_name():
    _raises(ValueError, "invalid study name 'a/b': must be a plain folder name", lambda: Study("a/b"))
    _raises(ValueError, "invalid study name '': must be a plain folder name", lambda: Study(""))


def test_reset_needs_confirm(tmp_path):
    s = _study(tmp_path)
    _raises(ValueError, "reset() wipes the study history; pass confirm=True", s.reset)


def test_unreadable_source(tmp_path):
    ns: dict = {}
    exec("def g(d):\n    return d['r']\n", ns)
    s = _study(tmp_path, fn=None)
    _raises(ValueError, "cannot read the source of strategy 'g'", lambda: s.strategy(ns["g"]))


def test_no_successful_trials(tmp_path):
    s = _study(tmp_path, fn=nan_strat)
    res = s.run({"k": [1]}, progress=False, n_jobs=1)
    err = s.trials().iloc[0]["error"]
    assert "strategy returned 1 NaN values" in err and "strategy returned 1 NaN values" in DOC
    _raises(ValueError, "no successful trials", res.best)
    _raises(ValueError, "no successful trials", res.honest)


def test_cli_unknown_study_and_empty_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))
    assert main(["show", "nope"]) == 1
    assert "honestsweep: no study 'nope' under" in capsys.readouterr().err
    s = Study("failed", data=_data())
    s.strategy(nan_strat)
    s.run({"k": [1]}, progress=False, n_jobs=1)
    assert main(["report", "failed", "-o", str(tmp_path / "f.html")]) == 0
    err = capsys.readouterr().err
    assert "warning: no successful trials; writing a report of the failures only (no statistics)" in err
    assert ("$ honestsweep report failonly\nwarning: no successful trials; writing a report of the "
            "failures only (no statistics)") in DOC
    assert main(["show", "failed", "--json"]) == 1


def test_missing_optional_packages(tmp_path, monkeypatch):
    s = _study(tmp_path)
    monkeypatch.setitem(sys.modules, "ray", None)  # makes `import ray` raise ImportError
    _raises(ImportError, "the 'ray' backend requires Ray: pip install honestsweep[ray]",
            lambda: s.run({"k": [1]}, backend="ray", progress=False))
    monkeypatch.setitem(sys.modules, "optuna", None)
    _raises(ImportError, "the Optuna adapter needs optuna: pip install honestsweep[optuna]",
            lambda: s.run(lambda t: {"k": 1}, sampler=object(), n_trials=1))


def test_stale_global_is_not_hashed():
    from honestsweep.hashing import code_hash
    ns1: dict = {}
    ns2: dict = {}
    src = "def f(d):\n    return d * SCALE\n"
    import linecache
    for i, (ns, val) in enumerate(((ns1, 1), (ns2, 5))):
        fname = f"<doc-global-{i}>"
        linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
        ns["SCALE"] = val
        exec(compile(src, fname, "exec"), ns)
    assert code_hash(ns1["f"]) == code_hash(ns2["f"])


def test_portability_limits_are_real_and_documented():
    import pathlib

    from honestsweep.hashing import canonical_params, code_hash, data_hash

    for fragment in ("`Path` parameters hash differently on Windows and POSIX",
                     "Closures hash non-plain captured values as null",
                     "`datetime64[ns]` and `datetime64[us]` indexes change the data hash",
                     "WindowsPath('C:/data/x')", "silent cache misses"):
        assert fragment in DOC, fragment
    # Path params hash by repr, which names the concrete class.
    assert "PosixPath(" in canonical_params({"p": pathlib.Path("/x")}) or "WindowsPath(" in canonical_params(
        {"p": pathlib.Path("/x")})
    # Non-plain captured values do not affect the code hash.
    def make(o):
        def f(d):
            return d * len(o)
        return f
    assert code_hash(make(np.zeros(2))) == code_hash(make(np.zeros(3)))
    assert code_hash(make([1, 2])) != code_hash(make([1, 2, 3]))
    # The index unit changes the data hash (units need pandas >= 2.0).
    if not hasattr(pd.DatetimeIndex([]), "as_unit"):
        pytest.skip("DatetimeIndex.as_unit needs pandas >= 2.0; ns-vs-us part not testable here")
    idx = pd.bdate_range("2020-01-01", periods=5)
    ns = pd.DataFrame({"r": range(5)}, index=idx.as_unit("ns"))
    us = pd.DataFrame({"r": range(5)}, index=idx.as_unit("us"))
    assert data_hash(ns) != data_hash(us)


@pytest.mark.parametrize("bad", [-5, 0, float("nan"), "252"])
def test_invalid_periods_per_year(tmp_path, bad):
    s = _study(tmp_path)
    assert "periods_per_year must be a positive finite number (e.g. 252 for daily bars), got -5" in DOC
    with pytest.raises(ValueError) as ei:
        s.run({"k": [1]}, periods_per_year=bad, progress=False)
    assert f"periods_per_year must be a positive finite number (e.g. 252 for daily bars), got {bad!r}" in str(ei.value)
