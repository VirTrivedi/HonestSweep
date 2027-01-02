"""The returns Parquet files: the direct-pyarrow writer reads back exactly like a pandas-written (0.3.0)
file, is deterministic, and ledgers written by 0.3.0 still open, verify and read next to new files."""
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from honestsweep.store import Ledger
from honestsweep.store import returns as rmod

FIXTURE = Path(__file__).parent / "fixtures" / "ledger_030"
KEY = "v1-" + "a" * 64


def _series(index):
    return pd.Series(np.random.default_rng(1).normal(0, 0.01, len(index)), index=index)


INDEXES = {
    "bdate": pd.bdate_range("2020-01-01", periods=50),
    "tz": pd.bdate_range("2020-01-01", periods=50, tz="America/New_York"),
    "range": pd.RangeIndex(50),
    "ints": pd.Index(np.arange(50) * 3),
    "named": pd.bdate_range("2020-01-01", periods=50).rename("date"),
    "multi": pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=10), list("abcde")]),
    "irregular": pd.DatetimeIndex(pd.to_datetime(["2020-01-01", "2020-01-05", "2020-03-01"] * 10)),
}


def _legacy_bytes(s, tmp_path):
    p = tmp_path / "legacy.parquet"
    s.rename("returns").to_frame().to_parquet(p)  # what 0.3.0 wrote
    return p


@pytest.mark.parametrize("name", ["bdate", "range"])
def test_parquet_is_snappy_without_dictionary_encoding(name, tmp_path):
    """Pins the writer options: Snappy compression and no dictionary encoding (release 0.4.0)."""
    p = tmp_path / "f.parquet"
    p.write_bytes(rmod.encode(_series(INDEXES[name])))
    rg = pq.read_metadata(p).row_group(0)
    for i in range(rg.num_columns):
        col = rg.column(i)
        assert col.compression == "SNAPPY"
        assert not any("DICTIONARY" in e for e in col.encodings), col.encodings


@pytest.mark.parametrize("name", INDEXES)
def test_reads_back_like_a_pandas_written_file(name, tmp_path):
    s = _series(INDEXES[name])
    legacy = _legacy_bytes(s, tmp_path)
    new = tmp_path / "new.parquet"
    new.write_bytes(rmod.encode(s))
    a, b = pd.read_parquet(legacy), pd.read_parquet(new)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_series_equal(b["returns"], s.rename("returns"), check_freq=False)
    sa, sb = pq.read_schema(legacy), pq.read_schema(new)
    assert sa.equals(sb, check_metadata=True)  # same columns, types and pandas metadata
    assert pq.read_metadata(new).num_rows == len(s)
    assert rmod.footer_ok(new, {len(s)})
    assert rmod.read_checked(new, len(s), hashlib.sha256(new.read_bytes()).hexdigest()).equals(b["returns"])


def test_attrs_fall_back_to_pandas_and_round_trip(tmp_path):
    s = _series(INDEXES["bdate"])
    s.attrs["source"] = "x"
    p = tmp_path / "a.parquet"
    p.write_bytes(rmod.encode(s))
    ref = tmp_path / "ref.parquet"
    s.rename("returns").to_frame().to_parquet(ref)  # whatever this pandas does with attrs, we do the same
    assert pd.read_parquet(p).attrs == pd.read_parquet(ref).attrs


def test_encode_is_deterministic_and_the_name_is_the_hash_of_the_bytes(tmp_path):
    s = _series(INDEXES["bdate"])
    assert rmod.encode(s) == rmod.encode(s.copy())
    (tmp_path / "returns").mkdir()
    d1 = rmod.write_atomic(tmp_path, KEY, s)
    d2 = rmod.write_atomic(tmp_path, KEY, s.copy())
    assert d1 == d2
    f = rmod.path_for(tmp_path, KEY, d1)
    assert f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == d1 == rmod.sha256_of(f)
    assert [p.name for p in (tmp_path / "returns").iterdir()] == [f.name]  # no temp file left


def test_values_survive_exactly_including_extremes(tmp_path):
    x = np.array([0.0, -0.0, 1e-300, -1e300, 0.1, np.nextafter(1.0, 2.0), 5e-324])
    s = pd.Series(x, index=pd.bdate_range("2020-01-01", periods=len(x)))
    p = tmp_path / "x.parquet"
    p.write_bytes(rmod.encode(s))
    back = pd.read_parquet(p)["returns"].to_numpy()
    assert back.tobytes() == x.tobytes()


# ---- ledgers written by 0.3.0 ---------------------------------------------------------------
@pytest.fixture
def old(tmp_path):
    dst = tmp_path / "old030"
    shutil.copytree(FIXTURE, dst, ignore=shutil.ignore_patterns("*.txt"))
    led = Ledger(dst)
    yield led
    led.close()


def _old_expected(a, b):
    idx = pd.bdate_range("2021-01-04", periods=60)
    ret = pd.Series(np.random.default_rng(7).normal(0.0005, 0.01, 60), index=idx)
    return ret * (1 + a / 10) + b * 0.0001


def test_old_ledger_opens_verifies_and_reads(old):
    assert old.count_rows() == 9 and not old.readonly
    rep = old.verify()
    assert rep.ok and rep.checked == 6 and not rep.orphans
    trials = old.trials()
    ok = trials[trials.status == "ok"]
    assert len(ok) == 6 and (trials.status == "failed").sum() == 3
    assert set(trials[trials.status == "failed"].failure_kind) == {"undefined_vol"}
    for _, r in ok.iterrows():
        p = eval(r.params.replace("null", "None"))  # {"a": .., "b": ..}
        got = old.load_returns(r.cache_key)
        np.testing.assert_allclose(got.to_numpy(), _old_expected(p["a"], p["b"]).to_numpy(), rtol=1e-12)
        assert got.index.equals(pd.bdate_range("2021-01-04", periods=60))
        assert rmod.sha256_of(rmod.path_for(old.root, r.cache_key, r.returns_sha256)) == r.returns_sha256
    assert old.has_ok_many(ok.cache_key) == set(ok.cache_key)


def test_new_files_next_to_old_ones_verify_and_read(old):
    ok = old.trials().query("status == 'ok'")
    s = _old_expected(9, 9)
    key = "v1-" + "b" * 64
    row = {"study": "old030", "params": '{"a":9,"b":9}', "code_hash": "c", "data_hash": "d", "cache_key": key,
           "status": "ok", "n_obs": 60, "sharpe": 1.0}
    old.add(row, s)
    new_file = rmod.path_for(old.root, key, old.trials().query("cache_key == @key").returns_sha256.iloc[0])
    old_file = rmod.path_for(old.root, ok.cache_key.iloc[0], ok.returns_sha256.iloc[0])
    so, sn = pq.read_schema(old_file), pq.read_schema(new_file)
    assert so.names == sn.names and so.field("returns").type == sn.field("returns").type  # the timestamp unit depends on the pandas version
    assert so.pandas_metadata["index_columns"] == sn.pandas_metadata["index_columns"]
    rep = old.verify()
    assert rep.ok and rep.checked == 7
    assert old.has_ok_many([key, *ok.cache_key]) == {key, *ok.cache_key}
    pd.testing.assert_series_equal(old.load_returns(key).rename(None), s.rename(None), check_freq=False)
    # a forced rerun of an OLD key writes a new-layout file; the old one stays as history
    k0 = ok.cache_key.iloc[0]
    old.add({**row, "cache_key": k0, "params": ok.params.iloc[0]}, _old_expected(1, 1) * 1.0, replace=True)
    rep = old.verify()
    assert rep.ok and len(rep.superseded) == 1
