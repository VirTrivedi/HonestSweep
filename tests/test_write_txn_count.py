"""run_proposed pays only the write transactions it needs (read first, write only when needed)."""
import sys

import pytest

from honestsweep.errors import LedgerError
from honestsweep.store import sqlite_parquet as sp
from tests import strategies as S
from tests.helpers.study import mk


@pytest.fixture
def counter(monkeypatch):
    calls = []
    real = sp.write_txn

    def counting(con, path):
        calls.append(1)
        return real(con, path)

    monkeypatch.setattr(sp, "write_txn", counting)
    return calls


def test_steady_state_call_costs_next_run_id_plus_one_per_new_trial(tmp_path, data, counter):
    s = mk(tmp_path, data, S.momentum)
    cfgs = [{"lookback": 5, "hold": 1}, {"lookback": 6, "hold": 1}]
    s.run_proposed(cfgs[:1], progress=False, new_snapshot=True)
    first = len(counter)
    counter.clear()
    s.run_proposed(cfgs[1:], progress=False, new_snapshot=False)
    assert len(counter) == 2  # next_run_id + the one new trial row; code/meta/env already recorded
    assert first > 2
    counter.clear()
    s.run_proposed(cfgs, progress=False, new_snapshot=False)  # all cached
    assert len(counter) == 1  # only the run_id reservation


def test_skipped_writes_keep_state_identical(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run_proposed([{"lookback": 5, "hold": 1}], progress=False, new_snapshot=True)
    con = s.ledger.con
    before = (con.execute("SELECT * FROM meta ORDER BY key").fetchall(),
              con.execute("SELECT * FROM code_versions").fetchall())
    s.ledger.add_code_version(s._identity.code_id, s._identity.source)
    s.ledger.set_meta("periods_per_year", s.ledger.get_meta("periods_per_year"))
    s.ledger.record_env()
    after = (con.execute("SELECT * FROM meta ORDER BY key").fetchall(),
             con.execute("SELECT * FROM code_versions").fetchall())
    assert before == after


def test_set_meta_still_changes_value_and_guards_reset(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.ledger.set_meta("k", 1)
    s.ledger.set_meta("k", 2)
    assert s.ledger.get_meta("k") == "2"
    other = mk(tmp_path, data, S.momentum)  # a second handle on the same study
    other.ledger.set_meta("k", 2)
    if sys.platform == "win32":  # a folder cannot be moved while a stale handle holds ledger.sqlite open:
        other.ledger._con.close()  # release its file locks but keep the handle, so the guard is what is tested
    s.ledger.reset()
    with pytest.raises(LedgerError, match="reset or moved while this handle was open"):
        other.ledger.set_meta("k", 2)  # same value, but the handle is stale: still refused
    with pytest.raises(LedgerError):
        other.ledger.add_code_version("abc", "src")
    with pytest.raises(LedgerError):
        other.ledger.record_env()
    other.ledger.close()
    s.ledger.close()


def test_record_env_fills_missing_keys_on_empty_ledger(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.ledger.record_env()
    s.ledger.forget_env()
    assert s.ledger.get_meta("env_python") is None
    s.ledger.record_env()
    assert s.ledger.get_meta("env_python") is not None
