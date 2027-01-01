"""CLI: `verify`, the exit codes of every command, and what `show` reads (public API only)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.errors import LedgerCorruptError
from tests import qa_fixtures as Q
from tests.helpers.cli import cli, in_home


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "h"
    with in_home(h, tmp_path), hs.Study("demo", data=Q.make_data(300, 0, "B")) as s:
        s.strategy(Q.good)
        s.run({"a": [1, 2, 3, 4]}, n_jobs=1, progress=False)
    return h


def _returns(home, n):
    return sorted((home / "demo" / "returns").glob("*.parquet"))[n]


def test_verify_clean(home):
    p = cli(["verify", "demo"], home)
    assert p.returncode == 0 and p.stdout.startswith("ok: 4 returns file(s)"), p.stdout
    assert p.stderr == ""
    j = cli(["verify", "demo", "--json"], home)
    assert j.returncode == 0
    assert json.loads(j.stdout) == {"ok": True, "checked": 4, "problems": [], "orphans": [], "superseded": []}


def test_verify_reports_damage_and_exits_1(home):
    _returns(home, 0).unlink()
    p = cli(["verify", "demo"], home)
    assert p.returncode == 1 and "missing_file" in p.stdout and "1 problem(s) in 4" in p.stdout
    j = json.loads(cli(["verify", "demo", "--json"], home).stdout)
    assert j["ok"] is False and [x["kind"] for x in j["problems"]] == ["missing_file"]
    assert set(j["problems"][0]) == {"kind", "cache_key", "detail"}


def test_verify_bad_checksum_and_wrong_length(home):
    a, b = _returns(home, 0), _returns(home, 1)
    pd.Series([1.0, 2.0], name="returns").to_frame().to_parquet(a)          # wrong length
    n = len(pd.read_parquet(b))
    pd.Series([9.0] * n, name="returns").to_frame().to_parquet(b)           # same length, other bytes
    p = cli(["verify", "demo", "--json"], home)
    assert p.returncode == 1
    assert sorted(x["kind"] for x in json.loads(p.stdout)["problems"]) == ["bad_checksum", "wrong_length"]


def test_verify_orphans_are_informational(home):
    pd.Series([1.0], name="returns").to_frame().to_parquet(home / "demo" / "returns" / "stray.parquet")
    p = cli(["verify", "demo"], home)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "1 orphan returns file(s) (informational): stray" in p.stdout
    j = json.loads(cli(["verify", "demo", "--json"], home).stdout)
    assert j["ok"] is True and j["orphans"] == ["stray"] and j["superseded"] == []


def test_verify_superseded_is_informational(home, tmp_path):
    with in_home(home, tmp_path), hs.Study.open("demo", data=Q.make_data(300, 0, "B")) as s:
        s.strategy(Q.good)
        for key in [s.trial_key({"a": 1}).cache_key]:
            s.ledger.add({"study": "demo", "params": '{"a": 1}', "code_hash": s.code_hash, "data_hash": s.data_hash,
                          "cache_key": key, "status": "ok", "n_obs": 3, "run_id": 9, "grid_pos": 0},
                         pd.Series([0.1, 0.2, 0.3]), replace=True)
    p = cli(["verify", "demo", "--json"], home)
    j = json.loads(p.stdout)
    assert p.returncode == 0 and j["ok"] is True and len(j["superseded"]) == 1
    assert "superseded returns file(s) (informational)" in cli(["verify", "demo"], home).stdout


@pytest.mark.parametrize("cmd", [["verify"], ["show"], ["show", "--json"], ["export"], ["report"]])
def test_unknown_study_exits_1_and_bad_name_exits_2(home, cmd):
    none = cli([cmd[0], "nope", *cmd[1:]], home)
    assert none.returncode == 1 and "no study 'nope'" in none.stderr and "Traceback" not in none.stderr
    bad = cli([cmd[0], "../x", *cmd[1:]], home)
    assert bad.returncode == 2 and "invalid study name" in bad.stderr and "Traceback" not in bad.stderr


def test_usage_errors_of_argparse_exit_2(home):
    assert cli(["verify"], home).returncode == 2
    assert cli(["frobnicate"], home).returncode == 2


@pytest.mark.parametrize("cmd", [["show"], ["show", "--json"], ["export"], ["report"], ["verify"]])
def test_ledger_error_after_open_is_one_clean_line(home, monkeypatch, cmd):
    def boom(self, *a, **k):
        raise LedgerCorruptError("ledger is damaged")
    for name in ("trials", "export_rows", "verify"):
        monkeypatch.setattr(hs.store.Ledger, name, boom)
    p = cli([cmd[0], "demo", *cmd[1:]], home)
    assert p.returncode == 1
    assert p.stderr.strip() == "honestsweep: ledger is damaged" and p.stdout == ""


def test_ls_ledger_error_exit_code_from_the_error_tree(home, monkeypatch):
    def boom(*a, **k):
        raise LedgerCorruptError("bad ledger")
    monkeypatch.setattr(hs.Study, "open", boom)
    p = cli(["ls"], home)
    assert p.returncode == LedgerCorruptError.exit_code and "honestsweep: bad ledger" in p.stderr


def test_show_counts_come_from_results(home, tmp_path):
    with in_home(home, tmp_path), hs.Study.open("demo") as s:
        s.add_external_trials(3, "elsewhere")
    p = cli(["show", "demo"], home)
    assert p.returncode == 0
    assert p.stdout.splitlines()[0].startswith("demo: 4 ledger rows, 4 distinct trials, 0 failed, 1 code version(s)")
    assert "3 external trial(s) recorded; they count toward N" in p.stdout
    with in_home(home, tmp_path), hs.Study.open("demo", data=Q.make_data(300, 0, "B")) as s:
        s.strategy(Q.good)
        assert s.results().n_trials() == 7   # 4 distinct + 3 external: N as `show` derives it


def test_results_autocorrelation_is_public(home, tmp_path):
    with in_home(home, tmp_path), hs.Study.open("demo", data=Q.make_data(300, 0, "B")) as s:
        s.strategy(Q.good)
        res = s.results()
        ac1, vif = res.autocorrelation()
        ev = res.evidence()
    assert (ac1, vif) == (ev.autocorr_lag1, ev.autocorr_vif)
