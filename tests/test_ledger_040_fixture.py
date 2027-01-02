"""A ledger written by the PUBLISHED honestsweep 0.4.0 (tests/fixtures/ledger_040, see its generate.py.txt)
opens, verifies, reports and exports identically under this version; the 0.5.0 ``proposals`` table is
created lazily (never by a read), changes no number, and does not stop a 0.4.x reader."""
import csv
import json
import math
import shutil
import sqlite3
import threading
from html.parser import HTMLParser
from pathlib import Path

import pytest

from honestsweep.cli import main
from honestsweep.errors import LedgerReadOnlyError
from honestsweep.store import Ledger
from tests.helpers import store as raw

FIXTURE = Path(__file__).parent / "fixtures" / "ledger_040"

# what 0.4.0 required of a ledger (its ``TABLES`` tuple) and which format it read
TABLES_040 = ("trials", "events", "meta", "external_trials", "annotations", "code_versions")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A HONESTSWEEP_HOME holding a fresh copy of the 0.4.0 study, named ``study``."""
    shutil.copytree(FIXTURE / "study", tmp_path / "study")
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))
    return tmp_path


def tables(db) -> set[str]:
    return {r[0] for r in raw.sql(db, "SELECT name FROM sqlite_master WHERE type='table'")} - {"sqlite_sequence"}


def fingerprint(led: Ledger) -> tuple:
    return (led.signature(), led.count_rows(), led.count_trials(), led.count_trials(external=True),
            led.external_total(), len(led.annotations()), len(led.code_versions()), len(led.trials()))


def approx_equal(a, b, path="") -> bool:
    """Exact for everything but floats; floats within 1e-6 (numerics of near-collinear series, such as the
    simple effective N, differ in the last digits across numpy/pandas/BLAS builds and Python versions)."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(approx_equal(a[k], b[k], f"{path}/{k}") for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(
            approx_equal(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b, strict=True)))
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b, rel=1e-6, abs=1e-9)
    return a == b


def without_env_mismatch(h: dict) -> dict:
    """The env.mismatch warning depends on the machine running the test (the fixture records 0.4.0's Python)."""
    h = dict(h)
    h["diagnostics"] = [d for d in h["diagnostics"] if d["code"] != "env.mismatch"]
    h["flags"] = [f for f in h["flags"] if not f.startswith("this ledger was written under a different environment")]
    return h


class Visible(HTMLParser):
    """The text a reader sees in an HTML report (scripts and styles dropped), one stripped line per text node."""

    def __init__(self):
        super().__init__()
        self.skip, self.lines = 0, []

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style")

    def handle_endtag(self, tag):
        self.skip -= tag in ("script", "style")

    def handle_data(self, data):
        if not self.skip:
            self.lines += [" ".join(x.split()) for x in data.splitlines() if x.strip()]


def drop_version(lines: list[str]) -> list[str]:
    return [x for x in lines if not x.startswith("honestsweep 0.")]  # the version line differs by design


def visible(html: str) -> list[str]:
    v = Visible()
    v.feed(html)
    return drop_version(v.lines)


def test_fixture_is_a_040_ledger_without_proposals(home):
    manifest = json.loads((home / "study" / "manifest.json").read_text())
    assert manifest["created_by"] == "honestsweep 0.4.0" and manifest["schema_version"] == 1
    assert tables(home / "study") == set(TABLES_040)


def test_opens_verifies_and_reads_as_before(home):
    with Ledger(home / "study") as led:
        assert led.verify().ok
        assert led.count_rows() == 12 and led.count_trials() == 9 and led.count_trials(external=True) == 13
        assert len(led.proposals()) == 0 and list(led.proposals().columns) == [
            "id", "ts", "kind", "run_id", "basis", "configs", "options"]
    assert tables(home / "study") == set(TABLES_040)  # opening and reading created nothing


def test_show_json_is_the_040_result(home, capsys):
    assert main(["show", "study", "--json"]) == 0
    got = without_env_mismatch(json.loads(capsys.readouterr().out))
    want = without_env_mismatch(json.loads((FIXTURE / "expected_honest.json").read_text()))
    for key in ("n_trials_raw", "n_trials_ok", "best_params", "verdict_status", "flags"):
        assert got.get(key) == want.get(key), key  # counts, N, the pick and the verdict wording: exactly
    assert approx_equal(got, want), [k for k in want if not approx_equal(got.get(k), want[k])]


def test_export_is_the_040_export(home, tmp_path):
    out = tmp_path / "out.csv"
    assert main(["export", "study", "--format", "csv", "--out", str(out)]) == 0
    rows = list(csv.reader(out.read_text(encoding="utf-8").splitlines()))
    want = list(csv.reader((FIXTURE / "expected_export.csv").read_text(encoding="utf-8").splitlines()))
    assert rows == want and len(rows) == 13
    with Ledger(home / "study") as led:  # and the raw rows, column for column
        cols, data = led.export_rows()
    assert cols == rows[0] and len(data) == 12


def test_report_keeps_every_040_line_in_order(home, tmp_path):
    out = tmp_path / "r.html"
    assert main(["report", "study", "-o", str(out)]) == 0
    got = visible(out.read_text(encoding="utf-8"))
    want = drop_version((FIXTURE / "expected_report.txt").read_text(encoding="utf-8").splitlines())
    it = iter(got)  # every 0.4.0 line appears, in the same order (later releases may add lines)
    missing = [line for line in want if not any(line == g for g in it)]
    assert not missing, missing[:5]


def test_read_only_calls_change_neither_counts_nor_signature_nor_tables(home, capsys, tmp_path):
    db = home / "study" / "ledger.sqlite"
    before_bytes = sqlite3.connect(db).execute("SELECT COUNT(*) FROM trials").fetchone()
    with Ledger(home / "study") as led:
        before = fingerprint(led)
    for args in (["show", "study"], ["show", "study", "--json"], ["export", "study"],
                 ["report", "study", "-o", str(tmp_path / "r.html")], ["ls"]):
        main(args)
        capsys.readouterr()
    with Ledger(home / "study") as led:
        led.proposals(), led.trials(), led.verify(), led.signature()
        assert fingerprint(led) == before
    assert tables(db) == set(TABLES_040)
    assert before_bytes == (12,)


def test_first_proposal_creates_the_table_and_changes_no_number(home):
    with Ledger(home / "study") as led:
        before = fingerprint(led)
        keys = led.trials()["cache_key"].tolist()[:2]
        pid = led.add_proposal("refine", {"last_trial_id": 12, "n_trials": 9},
                               [{"cache_key": k, "params": {"a": 1}, "reason": "midpoint"} for k in keys],
                               {"edited": False}, run_id=3)
        assert pid == 1
        assert fingerprint(led) == before  # no trial, no N, same signature, same everything
        assert led.verify().ok
    assert "proposals" in tables(home / "study" / "ledger.sqlite")
    with Ledger(home / "study") as led:  # reopens fine with the extra table
        df = led.proposals()
        assert df["kind"].tolist() == ["refine"] and df["run_id"].tolist() == [3]
        assert df["basis"][0] == {"last_trial_id": 12, "n_trials": 9}
        assert [c["cache_key"] for c in df["configs"][0]] == keys
        assert fingerprint(led) == before
    # the triggers came with it
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        raw.sql(home / "study", "UPDATE proposals SET kind='x'")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        raw.sql(home / "study", "DELETE FROM proposals")


def test_a_040_reader_still_accepts_a_ledger_with_proposals(home):
    """0.4.x's ``_validate``: format 1, the manifest agrees, every table of its TABLES tuple present.
    Extra tables are ignored. (Verified against the real 0.4.0 package by hand, see the PR.)"""
    with Ledger(home / "study") as led:
        led.add_proposal("extend", {"last_trial_id": 12}, [{"cache_key": "k"}])
    db = home / "study" / "ledger.sqlite"
    con = sqlite3.connect(db)
    assert con.execute("PRAGMA user_version").fetchone()[0] == 1
    assert json.loads((home / "study" / "manifest.json").read_text())["schema_version"] == 1
    assert [t for t in TABLES_040 if t not in tables(db)] == []
    # what a 0.4.x reader reads is the same: the trials
    assert con.execute("SELECT COUNT(*) FROM trials").fetchone()[0] == 12
    con.close()


def test_two_writers_racing_to_create_the_table_leave_two_rows(home):
    errors = []

    def go(i):
        try:
            with Ledger(home / "study") as led:
                led.add_proposal("refine", {"last_trial_id": 12}, [{"cache_key": f"k{i}"}])
        except BaseException as e:  # noqa: BLE001 - collected and asserted below
            errors.append(e)

    ts = [threading.Thread(target=go, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
    with Ledger(home / "study") as led:
        assert len(led.proposals()) == 4
        assert led.count_trials() == 9


def test_read_only_open_has_no_proposals_and_cannot_record_one(home):
    db = home / "study" / "ledger.sqlite"
    led = Ledger(home / "study")
    led.close()
    for p in (db, home / "study"):
        p.chmod(0o555 if p.is_dir() else 0o444)
    try:
        with Ledger(home / "study") as ro:
            if not ro.readonly:
                pytest.skip("this platform or user can write read-only files")
            assert ro.proposals().empty
            with pytest.raises(LedgerReadOnlyError):
                ro.add_proposal("refine", {}, [])
            names = {r[0] for r in ro.con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            assert "proposals" not in names
    finally:
        (home / "study").chmod(0o755)
        db.chmod(0o644)
