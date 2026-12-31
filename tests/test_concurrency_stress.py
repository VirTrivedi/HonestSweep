"""Multi-process stress tests for the ledger.

Each scenario launches several real OS processes (``subprocess``) that share one
``HONESTSWEEP_HOME`` and hammer the same study at the same time, then checks the ledger.

This file doubles as the worker script: the subprocesses run ``python
tests/test_concurrency_stress.py <role> ...``.  Everything that runs a study sits behind
``if __name__ == "__main__":`` so it is spawn-safe on Windows and macOS (it is also what
``multiprocessing`` needs when ``n_jobs > 1``).  Nothing here is POSIX-only, so nothing is
skipped on Windows.

Processes are released together through a barrier file: each worker imports everything,
drops ``ready.<name>``, then spins until the parent creates ``go``.  The strategy sleeps a
little so that the race window (check-cache -> compute -> insert) is wide.  Every wait is
bounded; on a hang the workers are killed and the test fails with their captured output.

Known-bug tests are ``xfail(strict=False, raises=AssertionError)``: they fail today because
of a real race, but whether a given run actually hits an overlap is timing dependent, so a lucky
run must be allowed to XPASS without failing CI. Once the race is fixed they will XPASS every
time; remove the marker then. ``raises=AssertionError`` keeps an unrelated crash a real failure.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
STUDY = "stress"
N_OBS = 120
SLEEP = 0.05          # per-trial sleep in the strategy: widens the race window
TIMEOUT = 90          # hard cap per scenario (s); typical scenario takes a few seconds
BARRIER_WAIT = 60     # how long a worker waits for "go" before giving up


# --------------------------------------------------------------------------------------
# Strategies. Variants differ in logic (not just name), so their code_hash differs.
# --------------------------------------------------------------------------------------
def _make_data():
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2020-01-01", periods=N_OBS)
    return pd.DataFrame({"ret": rng.normal(0.0004, 0.01, N_OBS)}, index=idx)


def _register(study, variant: str):
    import time as _time

    if variant == "a":
        @study.strategy
        def strat(data, a):
            _time.sleep(0.05)
            return data["ret"].rolling(a + 2).mean().dropna()
    else:
        @study.strategy
        def strat(data, a):
            _time.sleep(0.05)
            return data["ret"].rolling(a + 2).mean().shift(1).dropna()
    return strat


# --------------------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------------------
def _barrier(args) -> None:
    d = Path(args["barrier"])
    (d / f"ready.{args['name']}").write_text("1")
    deadline = time.monotonic() + BARRIER_WAIT
    while not (d / "go").exists():
        if time.monotonic() > deadline:
            raise SystemExit("barrier timeout: parent never released the workers")
        time.sleep(0.005)


def _worker_run(args) -> dict:
    from honestsweep import Study
    study = Study(STUDY, data=_make_data())
    _register(study, args["variant"])
    lo, hi = args["lo"], args["hi"]
    _barrier(args)
    res = study.run({"a": list(range(lo, hi))}, n_jobs=args["n_jobs"], progress=False)
    out = {"n_rows": len(study.trials())}
    if not res.ok().empty:
        out["honest_n_raw"] = res.honest().n_trials_raw
    return out


def _worker_read(args) -> dict:
    """Read-only client: honest(), report(), and the CLI `ls` / `show`, in a loop."""
    from honestsweep import Study
    from honestsweep.cli import main
    from honestsweep.results import Results
    data = _make_data()
    report_path = str(Path(args["barrier"]) / f"report.{args['name']}.html")
    _barrier(args)
    stop = Path(args["barrier"]) / "stop"
    rounds = honest_ok = 0
    deadline = time.monotonic() + BARRIER_WAIT
    while not stop.exists() and time.monotonic() < deadline:
        rounds += 1
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert main(["ls"]) == 0
            assert main(["show", STUDY]) == 0
        assert STUDY in buf.getvalue()
        s = Study.open(STUDY, data=data)
        res = Results(s, 252)
        try:
            res.honest()
            honest_ok += 1
        except ValueError as e:  # only acceptable while the study has no ok trial yet
            if "no successful trials" not in str(e):
                raise
        if rounds % 5 == 1:
            with contextlib.suppress(ValueError):
                res.report(report_path)
        s.ledger.close()
        time.sleep(0.01)
    return {"rounds": rounds, "honest_ok": honest_ok}


def _worker_main(argv: list[str]) -> int:
    role = argv[0]
    args = dict(zip(argv[1::2], argv[2::2], strict=True))
    args = {k.lstrip("-"): v for k, v in args.items()}
    for k in ("lo", "hi", "n_jobs"):
        if k in args:
            args[k] = int(args[k])
    try:
        out = {"run": _worker_run, "read": _worker_read}[role](args)
    except Exception:  # noqa: BLE001 - any worker failure is reported with its traceback
        traceback.print_exc()
        return 1
    print("RESULT " + json.dumps(out))
    return 0


# --------------------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------------------
class Proc:
    def __init__(self, name, popen, out, err):
        self.name, self.popen, self.out, self.err = name, popen, out, err

    def text(self) -> str:
        return (f"--- {self.name} rc={self.popen.returncode}\n"
                f"stdout:\n{self.out.read_text()}\nstderr:\n{self.err.read_text()}")


def _spawn(home: Path, barrier: Path, name: str, role: str, **kw) -> Proc:
    env = dict(os.environ, HONESTSWEEP_HOME=str(home), PYTHONUNBUFFERED="1")
    cmd = [sys.executable, str(HERE), role, "--name", name, "--barrier", str(barrier)]
    for k, v in kw.items():
        cmd += [f"--{k}", str(v)]
    out, err = barrier / f"{name}.out", barrier / f"{name}.err"
    with open(out, "w") as fo, open(err, "w") as fe:
        p = subprocess.Popen(cmd, env=env, stdout=fo, stderr=fe)
    return Proc(name, p, out, err)


def _kill_all(procs):
    for p in procs:
        if p.popen.poll() is None:
            p.popen.kill()
    for p in procs:
        with contextlib.suppress(Exception):
            p.popen.wait(10)


def _wait_for(path_pred, procs, what, limit):
    deadline = time.monotonic() + limit
    while not path_pred():
        if time.monotonic() > deadline:
            _kill_all(procs)
            pytest.fail(f"timed out waiting for {what}; worker output:\n"
                        + "\n".join(p.text() for p in procs))
        dead = [p for p in procs if p.popen.poll() not in (None, 0)]
        if dead:
            _kill_all(procs)
            pytest.fail(f"worker died while waiting for {what}:\n" + "\n".join(p.text() for p in procs))
        time.sleep(0.02)


def _run_scenario(tmp_path: Path, specs: list[tuple[str, str, dict]], *, readers: list | None = None,
                  preseed: bool = False, limit: int = TIMEOUT) -> dict:
    """specs / readers: (name, role, kwargs). All start together; readers are stopped when the
    writers finish. Returns {"home", "procs", "outputs"}."""
    home = tmp_path / "home"
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    if preseed:  # a quick sequential run so the study already exists for the readers
        pre = _spawn(home, barrier, "preseed", "run", variant="a", lo=100, hi=104, n_jobs=1)
        # preseed has no barrier wait trouble: release it immediately
        (barrier / "go").write_text("1")
        _wait_for(lambda: pre.popen.poll() is not None, [pre], "preseed", limit)
        assert pre.popen.returncode == 0, pre.text()
        (barrier / "go").unlink()
        for f in barrier.glob("ready.*"):
            f.unlink()
    writers = [_spawn(home, barrier, n, r, **kw) for n, r, kw in specs]
    rdrs = [_spawn(home, barrier, n, r, **kw) for n, r, kw in (readers or [])]
    allp = writers + rdrs
    _wait_for(lambda: len(list(barrier.glob("ready.*"))) >= len(allp), allp, "workers to be ready", limit)
    (barrier / "go").write_text("1")
    _wait_for(lambda: all(p.popen.poll() is not None for p in writers), allp, "writers to finish", limit)
    (barrier / "stop").write_text("1")
    _wait_for(lambda: all(p.popen.poll() is not None for p in allp), allp, "readers to stop", limit)
    outputs = {}
    for p in allp:
        assert p.popen.returncode == 0, f"worker failed:\n{p.text()}"
        assert "database is locked" not in p.text(), f"lock error escaped:\n{p.text()}"
        line = [ln for ln in p.out.read_text().splitlines() if ln.startswith("RESULT ")]
        assert line, f"no RESULT line:\n{p.text()}"
        outputs[p.name] = json.loads(line[-1][7:])
    return {"home": home, "procs": allp, "outputs": outputs}


def _rows(home: Path) -> list[dict]:
    con = sqlite3.connect(home / STUDY / "ledger.sqlite", timeout=30)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM trials ORDER BY trial_id")]
    finally:
        con.close()


def _pair(r):
    return (r["code_hash"], r["params"])


def _check_core(res: dict, expected_n: int) -> list[dict]:
    """Invariants that must hold regardless of the known races."""
    home = res["home"]
    rows = _rows(home)
    # no failures at all: the strategy is total
    assert [r for r in rows if r["status"] != "ok"] == []
    # N: number of distinct (code_hash, params) pairs, none lost
    assert len({_pair(r) for r in rows}) == expected_n, (
        f"expected {expected_n} distinct trials, ledger has {len({_pair(r) for r in rows})}")
    # every ok row has a readable Parquet with the right length
    import pandas as pd
    for r in rows:
        p = home / STUDY / "returns" / f"{r['cache_key']}.parquet"
        assert p.exists(), f"missing parquet for {r['cache_key']}"
        assert len(pd.read_parquet(p)) == r["n_obs"], f"truncated/mismatched parquet {p}"
    # no orphan parquet either
    files = {p.stem for p in (home / STUDY / "returns").glob("*.parquet")}
    assert files == {r["cache_key"] for r in rows}
    # honest() works and agrees on N
    from honestsweep import Study
    from honestsweep.results import Results
    s = Study.open(STUDY, data=_make_data(), root=home / STUDY)
    h = Results(s, 252).honest()
    assert h.n_trials_raw == expected_n
    s.ledger.close()
    # the CLI reads it too
    r = subprocess.run([sys.executable, "-m", "honestsweep.cli", "show", STUDY],
                       env=dict(os.environ, HONESTSWEEP_HOME=str(home)),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert f"{expected_n} distinct trials" in r.stdout
    return rows


def _dup_ok_keys(rows) -> dict:
    from collections import Counter
    c = Counter(r["cache_key"] for r in rows if r["status"] == "ok")
    return {k: n for k, n in c.items() if n > 1}


DUP_REASON = (
    "Study.run checks has_ok(cache_key) once, up front, then computes and inserts later with no "
    "uniqueness constraint or re-check in Ledger.add. Two processes that start the same grid "
    "before either has written all (code_hash, params) rows both see 'not cached', both compute, "
    "and both INSERT: several status='ok' rows share one cache_key (and race on writing the same "
    "<cache_key>.parquet). Consequence: the append-only ledger over-counts rows (the CLI `show` "
    "ledger-row count, any COUNT(*) based on rows); honest() stays correct because it dedupes "
    "on (code_hash, params), and Results.trials dedupes on cache_key.")


# ---- scenario fixtures (each scenario runs once per module) ---------------------------
@pytest.fixture(scope="module")
def scen_a(tmp_path_factory):
    """3 processes, the SAME study, the SAME grid, at the same time."""
    specs = [(f"p{i}", "run", {"variant": "a", "lo": 0, "hi": 12, "n_jobs": 1}) for i in range(3)]
    return _run_scenario(tmp_path_factory.mktemp("a"), specs)


@pytest.fixture(scope="module")
def scen_b(tmp_path_factory):
    """3 processes, overlapping but different grids: [0,10) [5,15) [10,20) -> 20 distinct."""
    specs = [("p0", "run", {"variant": "a", "lo": 0, "hi": 10, "n_jobs": 1}),
             ("p1", "run", {"variant": "a", "lo": 5, "hi": 15, "n_jobs": 1}),
             ("p2", "run", {"variant": "a", "lo": 10, "hi": 20, "n_jobs": 1})]
    return _run_scenario(tmp_path_factory.mktemp("b"), specs)


@pytest.fixture(scope="module")
def scen_c(tmp_path_factory):
    """2 processes, different strategy code (different code_hash), the same grid."""
    specs = [("pa", "run", {"variant": "a", "lo": 0, "hi": 10, "n_jobs": 1}),
             ("pb", "run", {"variant": "b", "lo": 0, "hi": 10, "n_jobs": 1})]
    return _run_scenario(tmp_path_factory.mktemp("c"), specs)


@pytest.fixture(scope="module")
def scen_d(tmp_path_factory):
    """A writer running while two readers loop honest()/report()/CLI ls+show."""
    specs = [("w", "run", {"variant": "a", "lo": 0, "hi": 20, "n_jobs": 1})]
    readers = [("r0", "read", {}), ("r1", "read", {})]
    return _run_scenario(tmp_path_factory.mktemp("d"), specs, readers=readers, preseed=True)


@pytest.fixture(scope="module")
def scen_e(tmp_path_factory):
    """2 processes both creating a brand-new study at once (disjoint grids, same code)."""
    specs = [("p0", "run", {"variant": "a", "lo": 0, "hi": 8, "n_jobs": 1}),
             ("p1", "run", {"variant": "a", "lo": 8, "hi": 16, "n_jobs": 1})]
    return _run_scenario(tmp_path_factory.mktemp("e"), specs)


# ---- (a) same grid ---------------------------------------------------------------------
def test_a_same_grid_consistent(scen_a):
    _check_core(scen_a, expected_n=12)


@pytest.mark.xfail(strict=False, raises=AssertionError, reason=DUP_REASON)
def test_a_same_grid_no_duplicate_ok_rows(scen_a):
    assert _dup_ok_keys(_rows(scen_a["home"])) == {}


# ---- (b) overlapping grids -------------------------------------------------------------
def test_b_overlapping_grids_consistent(scen_b):
    _check_core(scen_b, expected_n=20)


@pytest.mark.xfail(strict=False, raises=AssertionError, reason=DUP_REASON)
def test_b_overlapping_grids_no_duplicate_ok_rows(scen_b):
    assert _dup_ok_keys(_rows(scen_b["home"])) == {}


# ---- (c) different code_hash -----------------------------------------------------------
def test_c_different_code_hash(scen_c):
    rows = _check_core(scen_c, expected_n=20)
    assert len({r["code_hash"] for r in rows}) == 2
    # different code never collides: same params, different cache_key, so no duplicates at all
    assert _dup_ok_keys(rows) == {}
    assert len(rows) == 20


# ---- (d) readers during a write ---------------------------------------------------------
def test_d_readers_while_writing(scen_d):
    _check_core(scen_d, expected_n=24)  # 4 preseeded (100..103) + 20
    for name in ("r0", "r1"):
        assert scen_d["outputs"][name]["rounds"] >= 1
        assert scen_d["outputs"][name]["honest_ok"] >= 1


# ---- (e) brand-new study ----------------------------------------------------------------
def test_e_new_study_race_consistent(scen_e):
    rows = _check_core(scen_e, expected_n=16)
    assert len(rows) == 16 and _dup_ok_keys(rows) == {}  # disjoint grids: no overlap possible


@pytest.mark.xfail(strict=False, raises=AssertionError, reason=(
    "Timing dependent (may XPASS when the processes do not overlap). Ledger.next_run_id() is SELECT MAX(run_id)+1 with no lock and is read at the start of "
    "Study.run, long before any row is inserted. Two processes starting at once both read "
    "MAX=0 and both get run_id=1, so rows from two different sweeps share a run_id. run_id is "
    "the primary sort key of Results.trials (then grid_pos, then trial_id), so the trials of the "
    "two sweeps interleave by grid_pos instead of being ordered sweep-by-sweep, which changes "
    "the 'run order' used for the running-best / SR0 curve and the order of Results.ok()."))
def test_e_run_ids_are_unique_per_sweep(scen_e):
    by_proc = {}
    for r in _rows(scen_e["home"]):
        a = json.loads(r["params"])["a"]
        by_proc.setdefault("p0" if a < 8 else "p1", set()).add(r["run_id"])
    assert by_proc["p0"].isdisjoint(by_proc["p1"]), f"shared run_id(s): {by_proc}"


if __name__ == "__main__":
    sys.exit(_worker_main(sys.argv[1:]))
