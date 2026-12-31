import json
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.cli import main
from tests import strategies as S

GRID = {"lookback": [5, 10, 20, 40], "hold": [1, 5, 10]}


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 500)}, index=pd.bdate_range("2018-01-01", periods=500))


@pytest.fixture
def study(tmp_path, data):
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(S.momentum)
    s.run(GRID, n_jobs=1, progress=False)
    return s


def _make_old_ledger(root):
    """A 0.1.0-style ledger: no external_trials / annotations tables."""
    from honestsweep import ledger as L
    root.mkdir(parents=True)
    (root / "returns").mkdir()
    con = sqlite3.connect(root / "ledger.sqlite")
    con.executescript(L.SCHEMA)
    con.execute("INSERT INTO trials (study, params, code_hash, cache_key, status) "
                "VALUES ('old', '{}', 'c', 'k1', 'failed')")
    con.commit()
    con.close()


def _open(root):
    return len(hs.Study("old", root=root).trials())


def test_old_ledger_migrates_and_keeps_rows(tmp_path):
    root = tmp_path / "old"
    _make_old_ledger(root)
    s = hs.Study.open("old", root=root)
    assert len(s.trials()) == 1
    assert s.external_trials().empty and s.annotations().empty
    s.add_external_trials(3, "notebook")
    assert s.ledger.external_total() == 3


def test_reopen_is_idempotent(tmp_path, study):
    study.add_external_trials(5, "x")
    study.annotate({"lookback": 5, "hold": 1}, "a", ["t"])
    for _ in range(3):
        s = hs.Study.open("t", data=study.data, root=study.root)
    assert list(s.external_trials()["n"]) == [5]
    assert len(s.annotations()) == 1 and len(s.trials()) == 12


def test_concurrent_reopen_of_old_ledger(tmp_path):
    root = tmp_path / "old"
    _make_old_ledger(root)
    with ProcessPoolExecutor(6) as ex:
        assert set(ex.map(_open, [root] * 12)) == {1}
    assert hs.Study.open("old", root=root).external_trials().empty


@pytest.mark.parametrize("n, exc", [(0, ValueError), (-2, ValueError), (1.5, TypeError),
                                    ("3", TypeError), (True, TypeError), (None, TypeError)])
def test_external_bad_n(study, n, exc):
    with pytest.raises(exc):
        study.add_external_trials(n, "r")
    assert study.external_trials().empty


@pytest.mark.parametrize("reason", ["", "   ", None, 3])
def test_external_bad_reason(study, reason):
    with pytest.raises(ValueError):
        study.add_external_trials(4, reason)
    assert study.external_trials().empty


def test_external_counts_toward_n_cumulatively(study):
    base = study.run(GRID, n_jobs=1, progress=False).honest()
    assert base.n_trials_raw == 12 and base.n_trials_external == 0
    assert study.add_external_trials(10, "other notebook") == 10
    assert study.add_external_trials(np.int64(5), "grid on the cluster") == 15
    res = study.run(GRID, n_jobs=1, progress=False)  # all cached; honest must still refresh
    h = res.honest()
    assert h.n_trials_raw == 27 and h.n_trials_external == 15
    assert "15 run externally" in h.verdict
    assert any("15 external trials count toward raw N only" in f for f in h.flags)
    assert not any("external" in f for f in base.flags)
    assert h.dsr_raw_n <= base.dsr_raw_n
    ext = study.external_trials()
    assert list(ext["n"]) == [10, 5] and list(ext["reason"]) == ["other notebook", "grid on the cluster"]
    assert len(study.trials()) == 12 and "n" not in study.trials().columns


def test_cannot_lower_or_hide(study):
    study.add_external_trials(4, "x")
    study.annotate({"lookback": 5, "hold": 1}, "n")
    con = study.ledger.con
    for sql in ("UPDATE external_trials SET n=1", "DELETE FROM external_trials",
                "UPDATE annotations SET note='z'", "DELETE FROM annotations"):
        with pytest.raises(sqlite3.DatabaseError), con:
            con.execute(sql)
    with pytest.raises(sqlite3.DatabaseError), con:
        con.execute("INSERT INTO external_trials (n, reason) VALUES (-1, 'x')")
    study.reset(confirm=True)
    assert list(study.external_trials()["n"]) == [4]


def test_report_and_cli_mention_external(study, tmp_path, monkeypatch, capsys):
    study.add_external_trials(7, "colleague's sweep")
    html = study.run(GRID, n_jobs=1, progress=False).report(str(tmp_path / "r.html"))
    text = Path(html).read_text(encoding="utf-8")
    assert "of which external" in text and "colleague&#x27;s sweep" in text
    monkeypatch.setenv("HONESTSWEEP_HOME", str(study.root.parent))
    assert main(["show", "t"]) == 0
    assert "7 external trial(s)" in capsys.readouterr().out


def test_annotate_by_params_and_key(study):
    key = study.annotate({"hold": 1, "lookback": 5}, "  looks fragile ", tags=["fragile", "idea-3"])
    study.annotate(key, "second note", tags="solo")
    a = study.annotations()
    assert list(a["cache_key"]) == [key, key]
    assert list(a["note"]) == ["looks fragile", "second note"]
    assert a["tags"].tolist() == [["fragile", "idea-3"], ["solo"]]
    assert len(study.trials()) == 12


def test_annotate_does_not_change_trials_or_honest(study):
    before = study.trials()
    h0 = study.run(GRID, n_jobs=1, progress=False).honest().to_dict()
    study.annotate({"lookback": 10, "hold": 5}, "n")
    pd.testing.assert_frame_equal(before, study.trials())
    assert study.run(GRID, n_jobs=1, progress=False).honest().to_dict() == h0


def test_annotate_errors(study):
    with pytest.raises(KeyError):
        study.annotate("nope", "n")
    with pytest.raises(KeyError):
        study.annotate({"lookback": 999, "hold": 1}, "n")
    for bad in ("", "  ", None, 5):
        with pytest.raises(ValueError):
            study.annotate({"lookback": 5, "hold": 1}, bad)
    with pytest.raises(ValueError):
        study.annotate({"lookback": 5, "hold": 1}, "n", tags=["ok", ""])
    with pytest.raises(ValueError):
        study.annotate({"lookback": 5, "hold": 1}, "n", tags=[1])
    with pytest.raises(TypeError):
        study.annotate({"lookback": 5, "hold": 1}, "n", tags=5)
    with pytest.raises(TypeError):
        study.annotate(12, "n")
    assert study.annotations().empty


def test_annotate_params_ambiguous_across_code_versions(study):
    study.strategy(S.momentum_edited)
    study.run(GRID, n_jobs=1, progress=False)
    p = {"lookback": 5, "hold": 1}
    assert study.annotate(p, "current code") in set(study.trials()["cache_key"])
    study._code_hash = None
    with pytest.raises(ValueError, match="cache_key"):
        study.annotate(p, "ambiguous")


def test_annotations_survive_reopen_json_tags(study):
    study.annotate({"lookback": 5, "hold": 1}, "n", ["a"])
    s2 = hs.Study.open("t", root=study.root)
    assert s2.annotations()["tags"].tolist() == [["a"]]
    assert json.loads(s2.ledger.con.execute("SELECT tags FROM annotations").fetchone()[0]) == ["a"]
