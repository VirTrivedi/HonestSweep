"""``verify`` reads each returns file once and reports exactly what it always did."""
import json

import numpy as np
import pandas as pd
import pytest

from honestsweep.store import integrity
from honestsweep.store.sqlite_parquet import SqliteParquetStore


def _row(i, **kw):
    d = {"study": "s", "params": json.dumps({"i": i}), "code_hash": "c", "data_hash": "d",
         "cache_key": f"{i:064x}", "status": "ok", "n_obs": 50, "run_id": 1, "grid_pos": i}
    d.update(kw)
    return d


def _file(root, i):
    return next(p for p in (root / "returns").glob("*.parquet") if p.name.startswith(f"{i:064x}"))


@pytest.fixture
def damaged(tmp_path):
    lg = SqliteParquetStore(tmp_path / "s")
    rng = np.random.default_rng(0)
    for i in range(8):
        lg.add(_row(i, n_obs=None if i == 7 else 50), pd.Series(rng.normal(size=50), name="returns"))
    lg.add(_row(8), pd.Series(rng.normal(size=50), name="returns"))
    lg.add(_row(8), pd.Series(rng.normal(size=50), name="returns"), replace=True)  # superseded file
    root = lg.root
    _file(root, 1).unlink()                                                        # missing
    pd.Series(np.ones(50), name="returns").to_frame().to_parquet(_file(root, 2))   # bad checksum
    pd.Series(np.ones(5), name="returns").to_frame().to_parquet(_file(root, 3))    # wrong length
    _file(root, 4).write_bytes(b"garbage")                                         # unreadable
    b = _file(root, 5).read_bytes()
    _file(root, 5).write_bytes(b[: len(b) // 2])                                   # truncated
    _file(root, 6).write_bytes(b"")                                                # empty
    pd.Series([1.0], name="returns").to_frame().to_parquet(root / "returns" / "stray.parquet")  # orphan
    yield lg
    lg.close()


def test_report_for_every_kind_of_damage(damaged):
    rep = damaged.verify()
    by_key = {int(p.cache_key, 16): p.kind for p in rep.problems}
    assert by_key == {1: "missing_file", 2: "bad_checksum", 3: "wrong_length",
                      4: "unreadable", 5: "unreadable", 6: "unreadable"}
    assert rep.checked == 9 and rep.orphans == ["stray"] and len(rep.superseded) == 1 and not rep.ok
    assert str(rep).count("\n") == 5


def test_clean_ledger_reports_ok(tmp_path):
    lg = SqliteParquetStore(tmp_path / "s")
    for i in range(3):
        lg.add(_row(i), pd.Series(np.arange(50.0), name="returns"))
    rep = lg.verify()
    assert rep.ok and rep.checked == 3 and str(rep).startswith("ok: 3 returns file(s)")
    lg.close()


def test_each_file_is_opened_once(damaged, monkeypatch):
    """The footer is parsed from the bytes already read for the checksum, never from the path again."""
    real = integrity.pq.read_metadata
    sources = []

    def spy(src, *a, **k):
        sources.append(src)
        return real(src, *a, **k)

    monkeypatch.setattr(integrity.pq, "read_metadata", spy)
    damaged.verify()
    assert sources and all(not isinstance(s, (str, bytes)) and not hasattr(s, "__fspath__") for s in sources)
