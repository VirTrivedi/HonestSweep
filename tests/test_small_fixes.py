"""Regression tests for the small-fixes PR: n_jobs semantics, grid dedupe key, ppy meta order,
CLI name check and LedgerError exit, ls wording, dead names, Honest.to_dict isolation."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.adapters.optuna import _resolve_batch
from honestsweep.backends.njobs import resolve_n_jobs
from honestsweep.grid import expand_grid
from honestsweep.identity import cache_key
from honestsweep.ledger import Ledger
from honestsweep.study import resolve_ppy
from tests.helpers.subprocess import child_env

ENV = {**child_env(), "LOKY_MAX_CPU_COUNT": "2"}


def _data(n=120):
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, n)}, index=idx)


def _study(tmp_path, name="s", data=None):
    s = hs.Study(name, data=_data() if data is None else data, root=tmp_path / name)
    s.strategy(lambda data, a: data["ret"] * (1 + a) + a * 1e-4)
    return s


def _cli(args, home):
    return subprocess.run([sys.executable, "-m", "honestsweep.cli", *args], capture_output=True, text=True,
                          env={**ENV, "HONESTSWEEP_HOME": str(home)}, cwd=str(home.parent), timeout=120)


# -- (1) n_jobs ---------------------------------------------------------------------------
def test_resolve_n_jobs_semantics():
    cpus = os.cpu_count() or 1
    assert resolve_n_jobs(None) == cpus and resolve_n_jobs(-1) == cpus
    assert resolve_n_jobs(1) == 1 and resolve_n_jobs(5) == 5
    assert resolve_n_jobs(None, none=1) == 1 and _resolve_batch(None) == 1 and _resolve_batch(-1) == cpus


@pytest.mark.parametrize("bad", [0, -2, -10, True, False, 1.5, "2"])
def test_resolve_n_jobs_rejects(bad):
    with pytest.raises(ValueError, match="n_jobs must be"):
        resolve_n_jobs(bad)


@pytest.mark.parametrize("bad", [0, -2, True])
@pytest.mark.parametrize("backend", ["local", "ray"])
def test_study_run_rejects_bad_n_jobs_before_running(tmp_path, bad, backend):
    s = _study(tmp_path)
    with pytest.raises(ValueError, match="n_jobs must be"):
        s.run({"a": [1, 2]}, n_jobs=bad, backend=backend, progress=False)
    assert len(s.trials()) == 0


def test_run_local_and_ray_reject_bad_n_jobs_directly():
    from honestsweep.backends.local import run_local
    with pytest.raises(ValueError, match="n_jobs must be"):
        list(run_local(lambda d, a: d["ret"], _data(), [(0, {"a": 1})], n_jobs=-2))


# -- (2) grid dedupe ------------------------------------------------------------------------
def test_grid_dedupes_nested_numpy_scalars():
    g = expand_grid([{"a": [np.int64(1)], "b": {"c": np.float64(0.5)}}, {"a": [1], "b": {"c": 0.5}}])
    assert len(g) == 1
    assert len({cache_key("c", "d", p) for p in g}) == 1


def test_grid_dedupe_keeps_distinct_and_run_once(tmp_path):
    s = hs.Study("g", data=_data(), root=tmp_path / "g")
    s.strategy(lambda data, a: data["ret"] * (1 + a[0]) + 1e-4)
    s.run([{"a": [np.int64(1)]}, {"a": [1]}, {"a": [2]}], n_jobs=1, progress=False)
    assert len(s.trials()) == 2


# -- (3) ppy meta order and one resolver --------------------------------------------------
def test_ppy_meta_written_even_if_sweep_is_interrupted(tmp_path):
    s = hs.Study("i", data=_data(), root=tmp_path / "i")

    def strat(data, a):
        raise KeyboardInterrupt

    s.strategy(strat)
    with pytest.raises(KeyboardInterrupt):
        s.run({"a": [1, 2]}, n_jobs=1, progress=False, periods_per_year=365)
    assert Ledger(tmp_path / "i").get_meta("periods_per_year") in ("365", 365)


def test_ppy_meta_not_written_when_validation_fails(tmp_path):
    s = _study(tmp_path)
    with pytest.raises(ValueError):
        s.run({"a": [1]}, n_jobs=1, progress=False, timeout=-1)
    assert s.ledger.get_meta("periods_per_year") is None


def test_cli_and_results_share_ppy_resolver(tmp_path):
    idx = pd.date_range("2020-01-01", periods=200, freq="D")  # daily calendar: 365
    s = _study(tmp_path, data=pd.DataFrame({"ret": np.random.default_rng(1).normal(0, 0.01, 200)}, index=idx))
    s.run({"a": [1, 2, 3]}, n_jobs=1, progress=False)
    assert s.results().ppy == 365
    assert resolve_ppy(s.ledger, None) == 365  # the CLI has no data: it reads the meta
    s.ledger.con.execute("DELETE FROM meta WHERE key='periods_per_year'")
    s.ledger.con.commit()
    assert resolve_ppy(s.ledger, s.data) == 365  # falls back to inference, as results() does
    assert resolve_ppy(s.ledger, None) == 252


# -- (4) CLI --------------------------------------------------------------------------------
def test_cli_bad_study_name_exit_code_and_message(tmp_path):
    home = tmp_path / "h"
    for cmd in ("show", "report", "export"):
        p = _cli([cmd, ".."], home)
        assert p.returncode == 2
        assert "honestsweep: invalid study name '..': must be a plain folder name" in p.stderr


def test_cli_lost_history_is_a_clean_error(tmp_path):
    home = tmp_path / "h"
    s = hs.Study("lost", data=_data(), root=home / "lost")
    s.strategy(lambda data, a: data["ret"] * (1 + a) + 1e-4)
    s.run({"a": [1, 2]}, n_jobs=1, progress=False)
    s.ledger.con.close()  # Windows cannot rewrite or delete files an open connection holds
    (home / "lost" / "ledger.sqlite").write_bytes(b"")  # zero-byte database: history lost
    for f in ("ledger.sqlite-wal", "ledger.sqlite-shm"):
        (home / "lost" / f).unlink(missing_ok=True)
    for cmd in (["ls"], ["show", "lost"], ["report", "lost", "-o", str(tmp_path / "r.html")],
                ["export", "lost"]):
        p = _cli(cmd, home)
        assert p.returncode == 1, (cmd, p.stderr[-400:])
        assert "Traceback" not in p.stderr and "honestsweep:" in p.stderr


# -- (5) dead names -------------------------------------------------------------------------
def test_dead_names_removed(tmp_path):
    s = _study(tmp_path)
    assert not hasattr(s.ledger, "seen_pair")
    s.run({"a": [1, 2]}, n_jobs=1, progress=False)
    assert not hasattr(s.results(), "_cache")


# -- (6) Honest.to_dict ---------------------------------------------------------------------
def test_honest_to_dict_is_a_deep_copy(tmp_path):
    s = _study(tmp_path)
    r = s.run({"a": [1, 2, 3, 4]}, n_jobs=1, progress=False)
    h = r.honest()
    before_flags, before_params = list(h.flags), dict(h.best_params)
    d = h.to_dict()
    d["flags"].append("mutated")
    d["best_params"]["zzz"] = 1
    assert h.flags == before_flags and h.best_params == before_params
    assert r.honest() is h and "mutated" not in r.honest().flags


# -- (7) ls wording ------------------------------------------------------------------------
def test_ls_reports_distinct_trials_and_ledger_rows(tmp_path):
    home = tmp_path / "h"
    s = hs.Study("w", data=_data(), root=home / "w")
    s.strategy(lambda data, a: data["ret"] * (1 + a) + 1e-4)
    s.run({"a": [1, 2, 3]}, n_jobs=1, progress=False)
    s.run({"a": [1, 2, 3]}, n_jobs=1, progress=False, force=True)  # 3 more rows, same 3 trials
    p = _cli(["ls"], home)
    assert p.returncode == 0 and p.stdout.strip() == "w\t3 distinct trials, 6 ledger rows"
