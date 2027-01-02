"""The numpy rewrites (CSCV, simple N_eff, cluster assignment), the read-once matrix and the
shared per-snapshot analysis must reproduce the straightforward implementations they replaced.

The reference implementations below are the pre-0.4 code, kept verbatim in spirit: a per-combination
loop with ``rankdata``, the N x N ``corrcoef`` matrix, and a ``corrcoef`` call per column.
"""
from __future__ import annotations

import importlib
import itertools
import math
import threading
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as hst
from scipy.stats import rankdata

from honestsweep import stats as st
from honestsweep.analysis.snapshot import Snapshot
from tests import golden_honest as g

cscv_mod = importlib.import_module("honestsweep.stats.cscv")   # stats.cscv is the function
en = importlib.import_module("honestsweep.stats.effective_n")

# ---------------------------------------------------------------- reference implementations


def ref_cscv(X, S=16, max_combinations=5000, seed=0):
    X = np.asarray(X, dtype=float)
    T, N = X.shape
    while S > 2 and T // S < 2:
        S -= 2
    L = T // S
    X = np.nan_to_num(X[: L * S])
    blocks = X.reshape(S, L, N)
    bs, bss = blocks.sum(axis=1), (blocks**2).sum(axis=1)
    half = S // 2
    if math.comb(S, half) <= max_combinations:
        combos = list(itertools.combinations(range(S), half))
    else:
        rng = np.random.default_rng(seed)
        seen: set = set()
        while len(seen) < max_combinations:
            seen.add(tuple(sorted(rng.choice(S, size=half, replace=False).tolist())))
        combos = sorted(seen)
    logits, is_sr, oos_sr = [], [], []
    n = half * L
    for c in combos:
        ins = np.array(c)
        oos = np.setdiff1d(np.arange(S), ins)
        sr_is = cscv_mod._sharpe_from_sums(n, bs[ins].sum(0), bss[ins].sum(0))
        sr_oos = cscv_mod._sharpe_from_sums(n, bs[oos].sum(0), bss[oos].sum(0))
        b = int(np.argmax(sr_is))
        omega = rankdata(sr_oos)[b] / (N + 1)
        logits.append(math.log(omega / (1 - omega)))
        is_sr.append(sr_is[b])
        oos_sr.append(sr_oos[b])
    lg = np.array(logits)
    return float(np.mean(lg <= 0)), lg, np.array(is_sr), np.array(oos_sr), len(combos)


def ref_fallback(a):
    """The old effective_n_fallback for a T x N returns array (no inf): full N x N matrix."""
    a = np.asarray(a, dtype=float)
    if a.shape[0] < 2:
        return float("nan")
    c = en._corr(a)
    n = c.shape[0]
    if n < 2:
        return 1.0
    rho = (c.sum() - np.trace(c)) / (n * (n - 1))
    return float(np.clip(rho + (1 - rho) * n, 1.0, n))


def ref_assign(cols, reps):
    out = np.empty(cols.shape[1], dtype=int)
    for i in range(cols.shape[1]):
        with np.errstate(invalid="ignore", divide="ignore"):
            cc = [np.corrcoef(cols[:, i], reps[:, j])[0, 1] for j in range(reps.shape[1])]
        out[i] = int(np.nanargmax(np.nan_to_num(cc, nan=-2.0)))
    return out


def messy(rng, T, N, *, const=0, dup=0, nan_cols=0, zero_cols=0):
    """Correlated returns with the awkward columns that real sweeps contain."""
    common = rng.normal(0, 1, (T, 1))
    X = 0.6 * common + rng.normal(0, 1, (T, N))
    cols = rng.permutation(N)
    k = 0
    for j in cols[k:k + const]:
        X[:, j] = 0.001
    k += const
    for j in cols[k:k + zero_cols]:
        X[:, j] = 0.0
    k += zero_cols
    for j in cols[k:k + dup]:
        X[:, j] = X[:, cols[-1]]
    k += dup
    for j in cols[k:k + nan_cols]:
        X[rng.integers(0, T), j] = np.nan
    return X


# ---------------------------------------------------------------- CSCV


@pytest.mark.parametrize("T,N,S,maxc", [(64, 5, 16, 5000), (40, 2, 8, 5000), (200, 50, 16, 60),
                                        (32, 7, 16, 100), (100, 300, 6, 5000), (16, 3, 16, 5000)])
def test_cscv_bit_identical_to_the_loop(T, N, S, maxc):
    X = messy(np.random.default_rng(T + N), T, N, zero_cols=min(2, N - 1), dup=min(2, N - 2) if N > 3 else 0)
    r = st.cscv(X, S=S, max_combinations=maxc, seed=3)
    pbo, lg, i_sr, o_sr, nc = ref_cscv(X, S=S, max_combinations=maxc, seed=3)
    assert r.n_combinations == nc
    assert r.pbo == pbo
    np.testing.assert_array_equal(r.logits, lg)
    np.testing.assert_array_equal(r.is_sharpe, i_sr)
    np.testing.assert_array_equal(r.oos_sharpe, o_sr)


def test_cscv_sampled_combinations_keep_the_rng_stream():
    """Sampling draws the same combinations in the same order, so existing ledgers keep their PBO."""
    X = np.random.default_rng(0).normal(size=(160, 30))
    for seed in (0, 1, 7):
        a = st.cscv(X, S=16, max_combinations=300, seed=seed)
        assert a.n_combinations == 300
        np.testing.assert_array_equal(a.logits, ref_cscv(X, 16, 300, seed)[1])
    assert not np.array_equal(st.cscv(X, 16, 300, 0).logits, st.cscv(X, 16, 300, 1).logits)


def test_cscv_chunking_does_not_change_results(monkeypatch):
    X = np.random.default_rng(5).normal(size=(96, 40))
    whole = st.cscv(X, S=8)
    monkeypatch.setattr(cscv_mod, "_CHUNK_ELEMENTS", 40 * 3)   # 3 combinations per chunk
    small = st.cscv(X, S=8)
    np.testing.assert_array_equal(whole.logits, small.logits)
    np.testing.assert_array_equal(whole.oos_sharpe, small.oos_sharpe)


def test_cscv_ties_use_average_rank():
    X = np.tile(np.random.default_rng(1).normal(size=(64, 1)), (1, 6))   # six identical trials: all tie
    r = st.cscv(X, S=4)
    np.testing.assert_array_equal(r.logits, ref_cscv(X, S=4)[1])
    assert np.isfinite(r.logits).all()


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(T=hst.integers(8, 90), N=hst.integers(2, 25), S=hst.sampled_from([2, 4, 6, 8, 16]),
       seed=hst.integers(0, 50), zeros=hst.integers(0, 3))
def test_cscv_property(T, N, S, seed, zeros):
    X = np.random.default_rng(seed).normal(size=(T, N))
    X[:, : min(zeros, N - 1)] = 0.0
    try:
        ref = ref_cscv(X, S=S, max_combinations=200, seed=seed)
    except ValueError:
        return
    r = st.cscv(X, S=S, max_combinations=200, seed=seed)
    assert r.pbo == ref[0]
    np.testing.assert_array_equal(r.logits, ref[1])


# ---------------------------------------------------------------- simple N_eff


CASES = {
    "plain": {"T": 300, "N": 40},
    "wide_T_lt_N": {"T": 30, "N": 200},
    "constant_columns": {"T": 120, "N": 30, "const": 4, "zero_cols": 3},
    "duplicates": {"T": 120, "N": 30, "dup": 8},
    "nan_columns": {"T": 120, "N": 30, "nan_cols": 5},
    "everything": {"T": 80, "N": 60, "const": 3, "zero_cols": 2, "dup": 6, "nan_cols": 4},
    "two_columns": {"T": 50, "N": 2},
}


@pytest.mark.parametrize("case", CASES)
def test_effective_n_fallback_matches_the_matrix_formula(case):
    X = messy(np.random.default_rng(11), **CASES[case])
    assert en.effective_n_fallback(X) == pytest.approx(ref_fallback(X), rel=1e-12, abs=1e-12)


def test_effective_n_fallback_degenerate_inputs():
    rng = np.random.default_rng(0)
    assert en.effective_n_fallback(rng.normal(size=(50, 1))) == 1.0            # N = 1
    assert np.isnan(en.effective_n_fallback(rng.normal(size=(1, 5))))          # T = 1
    allc = np.zeros((20, 6))
    assert en.effective_n_fallback(allc) == pytest.approx(ref_fallback(allc)) == 1.0
    assert en.effective_n_fallback(np.ones((20, 6))) == pytest.approx(ref_fallback(np.ones((20, 6))))
    bad = rng.normal(size=(20, 4)); bad[3, 2] = np.inf
    assert np.isnan(en.effective_n_fallback(bad))
    z = rng.normal(size=(60, 1)); anti = np.hstack([z, -z])
    assert en.effective_n_fallback(anti) == pytest.approx(ref_fallback(anti), rel=1e-12) == 2.0
    same = np.hstack([z, z, z])
    assert en.effective_n_fallback(same) == pytest.approx(1.0, abs=1e-12)
    c = np.corrcoef(rng.normal(size=(200, 7)), rowvar=False)                   # a correlation matrix input
    rho = (c.sum() - 7) / 42
    assert en.effective_n_fallback(c) == pytest.approx(float(np.clip(rho + (1 - rho) * 7, 1, 7)))


def test_effective_n_fallback_blocks_match(monkeypatch):
    X = messy(np.random.default_rng(2), 90, 70, const=3, nan_cols=3, dup=5)
    whole = en.effective_n_fallback(X)
    monkeypatch.setattr(en, "_BLOCK_COLS", 7)
    assert en.effective_n_fallback(X) == pytest.approx(whole, rel=1e-13)


def test_effective_n_fallback_does_not_build_an_n_by_n_matrix():
    import tracemalloc
    X = np.random.default_rng(0).normal(size=(60, 3000))       # N x N would be 72 MB
    tracemalloc.start()
    en.effective_n_fallback(X)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 20e6


@settings(max_examples=40, deadline=None)
@given(T=hst.integers(2, 60), N=hst.integers(1, 40), seed=hst.integers(0, 1000),
       k=hst.integers(0, 3))
def test_effective_n_fallback_property(T, N, seed, k):
    X = messy(np.random.default_rng(seed), T, N, const=min(k, N), nan_cols=min(k, max(0, N - k)))
    assert en.effective_n_fallback(X) == pytest.approx(ref_fallback(X), rel=1e-12, abs=1e-12, nan_ok=True)


# ---------------------------------------------------------------- cluster assignment


def test_assign_matches_the_corrcoef_loop():
    rng = np.random.default_rng(4)
    T = 100
    reps = rng.normal(size=(T, 5))
    cols = rng.normal(size=(T, 400)) + reps[:, rng.integers(0, 5, 400)] * 1.5
    cols[:, 0] = 0.0                      # no spread
    cols[5, 1] = np.nan                   # NaN
    cols[:, 2] = reps[:, 3]               # exact copy of a representative
    cols[:, 3] = -reps[:, 1]              # anti-correlated
    np.testing.assert_array_equal(en._assign_to_reps(cols, reps), ref_assign(cols, reps))
    reps2 = reps.copy(); reps2[:, 2] = 0.0; reps2[:, 4] = reps2[:, 0]    # flat rep, and a tie
    np.testing.assert_array_equal(en._assign_to_reps(cols, reps2), ref_assign(cols, reps2))
    reps3 = reps.copy(); reps3[2, 1] = np.nan
    np.testing.assert_array_equal(en._assign_to_reps(cols, reps3), ref_assign(cols, reps3))


def test_assign_blocks_match(monkeypatch):
    rng = np.random.default_rng(8)
    reps, cols = rng.normal(size=(50, 4)), rng.normal(size=(50, 33))
    monkeypatch.setattr(en, "_BLOCK_COLS", 5)
    np.testing.assert_array_equal(en._assign_to_reps(cols, reps), ref_assign(cols, reps))


def test_clustering_with_sampled_columns_recovers_blocks():
    """N > max_trials goes through the assignment path: blocks of correlated columns stay together."""
    rng = np.random.default_rng(0)
    T, per, k = 400, 30, 4
    f = rng.normal(size=(T, k))
    X = np.hstack([f[:, [j]] * 0.9 + rng.normal(0, 0.4, (T, per)) for j in range(k)])
    n, labels, order = st.effective_n_clustering(X, max_trials=50, seed=1)
    assert n == k
    truth = np.repeat(np.arange(k), per)
    assert len({(a, b) for a, b in zip(truth, labels, strict=True)}) == k
    assert sorted(order) == list(range(k * per))


# ---------------------------------------------------------------- snapshot: one matrix, one analysis


def _snap(series: dict, *, values_loader=None):
    keys = list(series)
    df = pd.DataFrame({"cache_key": keys, "status": "ok"})
    return Snapshot(all_trials=df, trials=df, n_external=0, ppy=252, data_hash=None,
                    _loader=lambda k: series[k].copy(), _values_loader=values_loader)


def test_matrix_read_equals_pandas_concat(tmp_path):
    s, _S, _seed = g.build("small_grid", tmp_path)
    res = s.results()
    snap = res.snapshot()
    ref = pd.concat({k: s.ledger.load_returns(k) for k in snap.ok["cache_key"]}, axis=1, join="inner").dropna()
    mat = snap.matrix()
    pd.testing.assert_frame_equal(mat, ref, check_exact=True, check_freq=False)
    assert mat.index.equals(ref.index) and mat.index.dtype == ref.index.dtype
    assert mat is snap.matrix()                      # built once
    assert res.returns_matrix() is not mat           # callers get a copy they may modify
    mine = res.returns_matrix()
    mine.iloc[0, 0] = 99.0
    assert snap.matrix().iloc[0, 0] != 99.0
    # a series asked for afterwards comes from the same bytes without a second file read
    k = snap.ok["cache_key"].iloc[0]
    pd.testing.assert_series_equal(snap.returns(k), s.ledger.load_returns(k), check_exact=True)


def _values_of(series):
    """What Ledger.load_returns_values returns for a stored series."""
    import json

    import pyarrow as pa

    def load(k):
        t = pa.Table.from_pandas(series[k].rename("returns").to_frame())
        meta = json.dumps(json.loads(t.schema.metadata[b"pandas"])["index_columns"])
        return t.column("returns").to_numpy(), meta, t.select([n for n in t.schema.names if n != "returns"])
    return load


def test_matrix_with_differing_indexes_matches_concat():
    idx = pd.date_range("2020-01-01", periods=8)
    rng = np.random.default_rng(0)
    series = {"a": pd.Series(rng.normal(size=8), idx, name="returns"),
              "b": pd.Series(rng.normal(size=6), idx[2:], name="returns"),       # a later start
              "c": pd.Series(rng.normal(size=8), idx, name="returns"),
              "d": pd.Series(rng.normal(size=5), idx[:5], name="returns")}       # an earlier end
    series["c"].iloc[3] = np.nan                                                  # a NaN row is dropped
    snap = _snap(series, values_loader=_values_of(series))
    ref = pd.concat(series, axis=1, join="inner").dropna()
    assert len(ref) == 2                                                          # 1..4 is the overlap, minus the NaN
    pd.testing.assert_frame_equal(snap.matrix(), ref, check_exact=True, check_freq=False)
    for k, s in series.items():                                                   # each series as stored, not trimmed
        pd.testing.assert_series_equal(snap.returns(k), s, check_exact=True, check_freq=False)


def test_matrix_single_index_is_one_block_of_the_transposed_frame():
    idx = pd.date_range("2020-01-01", periods=7)
    rng = np.random.default_rng(1)
    series = {f"k{i}": pd.Series(rng.normal(size=7), idx, name="returns") for i in range(4)}
    snap = _snap(series, values_loader=_values_of(series))
    ref = pd.concat(series, axis=1, join="inner").dropna()
    pd.testing.assert_frame_equal(snap.matrix(), ref, check_exact=True, check_freq=False)
    np.testing.assert_array_equal(np.asarray(snap.matrix(), dtype=float), np.asarray(ref, dtype=float))


def test_matrix_without_values_loader_or_with_prior_reads_uses_the_pandas_path():
    idx = pd.date_range("2020-01-01", periods=4)
    series = {"a": pd.Series([1.0, 2, 3, 4], idx, name="returns"), "b": pd.Series([2.0, 1, 5, 3], idx, name="returns")}
    ref = pd.concat(series, axis=1, join="inner").dropna()
    pd.testing.assert_frame_equal(_snap(series).matrix(), ref)
    called = []
    snap = _snap(series, values_loader=lambda k: called.append(k))
    snap.returns("a")
    pd.testing.assert_frame_equal(snap.matrix(), ref)
    assert called == []


def test_empty_snapshot_matrix():
    snap = Snapshot(all_trials=pd.DataFrame(), trials=pd.DataFrame({"cache_key": [], "status": []}),
                    n_external=0, ppy=252, data_hash=None)
    assert snap.matrix().empty


def _count_calls(monkeypatch):
    counts: Counter = Counter()
    for mod, name in [(st, "cscv"), (st, "effective_n_clustering"), (st, "effective_n_fallback")]:
        orig = getattr(mod, name)

        def wrap(*a, _o=orig, _n=name, **k):
            counts[_n] += 1
            return _o(*a, **k)

        monkeypatch.setattr(mod, name, wrap)
    return counts


def test_report_reuses_the_analysis_honest_computed(tmp_path, monkeypatch):
    s, _S, _seed = g.build("noise_s0", tmp_path)
    res = s.results()
    counts = _count_calls(monkeypatch)
    h = res.honest(16, 0)
    assert counts == {"cscv": 1, "effective_n_clustering": 1, "effective_n_fallback": 1}
    res.report(str(tmp_path / "r.html"))
    res.honest(16, 0); res.evidence(16, 0)
    assert counts == {"cscv": 1, "effective_n_clustering": 1, "effective_n_fallback": 1}
    assert res.honest(16, 0).pbo == h.pbo
    res.honest(8, 0)                                     # another S: new CSCV, the clustering is shared
    assert counts["cscv"] == 2 and counts["effective_n_clustering"] == 1
    res.honest(16, 1)                                    # another seed: everything is recomputed
    assert counts["effective_n_clustering"] == 2


def test_report_first_then_honest_also_computes_once(tmp_path, monkeypatch):
    s, _S, _seed = g.build("small_grid", tmp_path)
    res = s.results()
    counts = _count_calls(monkeypatch)
    res.report(str(tmp_path / "r.html"))
    res.honest()
    assert counts["cscv"] == 1 and counts["effective_n_clustering"] == 1


def test_shared_analysis_is_dropped_when_the_ledger_changes(tmp_path, monkeypatch):
    s, S, seed = g.build("small_grid", tmp_path)
    res = s.results()
    counts = _count_calls(monkeypatch)
    res.honest(S, seed)
    s.add_external_trials(3, "later")                    # changes the ledger signature
    res.honest(S, seed)
    assert counts["cscv"] == 2 and counts["effective_n_clustering"] == 2


def test_cached_analysis_arrays_are_read_only(tmp_path):
    s, S, seed = g.build("small_grid", tmp_path)
    snap = s.results().snapshot()
    c = snap.cscv(S, seed)
    _k, labels, order = snap.clustering(seed)
    for a in (c.logits, c.is_sharpe, c.oos_sharpe, labels, order):
        with pytest.raises(ValueError):
            a[0] = 0


def test_concurrent_callers_share_one_computation(monkeypatch):
    idx = pd.date_range("2020-01-01", periods=40)
    rng = np.random.default_rng(0)
    series = {f"k{i}": pd.Series(rng.normal(size=40), idx, name="returns") for i in range(5)}
    snap = _snap(series)
    counts = _count_calls(monkeypatch)
    got, errs = [], []

    def go():
        try:
            got.append((snap.n_eff_simple(), snap.cscv(4, 0).pbo, snap.matrix()))
        except Exception as e:  # noqa: BLE001  # pragma: no cover
            errs.append(e)

    ts = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and len(got) == 8
    assert len({(a, b) for a, b, _ in got}) == 1 and all(m is got[0][2] for *_, m in got)
    assert counts["effective_n_fallback"] == 1 and counts["cscv"] == 1


def test_honest_numbers_unchanged_by_the_read_path(tmp_path):
    """The preallocated read and the pandas read give the same Honest."""
    s, S, seed = g.build("signal_s0", tmp_path)
    fast = s.results().honest(S, seed).to_dict()
    res = s.results()
    res.snapshot()._values_loader = None
    assert res.honest(S, seed).to_dict() == fast


def test_checksum_still_verified_on_the_matrix_read(tmp_path):
    from honestsweep.errors import LedgerCorruptError
    s, _S, _seed = g.build("small_grid", tmp_path)
    res = s.results()
    key = res.snapshot().ok["cache_key"].iloc[1]
    path = next((s.ledger.root / "returns").glob(f"{key}.*.parquet"))
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(LedgerCorruptError, match="checksum"):
        s.results().returns_matrix()




# ---------------------------------------------------------------- the matrix read on real ledger files


def _index_of(kind: str, n: int, off: int):
    if kind == "range":
        return pd.RangeIndex(off, off + n)
    if kind == "datetime":
        return pd.date_range("2020-01-01", periods=n + off, freq="B")[off:]
    if kind == "named_datetime":
        return pd.date_range("2020-01-01", periods=n + off, freq="B", name="date")[off:]
    if kind == "tz_utc":
        return pd.date_range("2020-01-01", periods=n + off, freq="B", tz="UTC")[off:]
    if kind == "tz_newyork":
        return pd.date_range("2020-01-01", periods=n + off, freq="B", tz="America/New_York")[off:]
    if kind == "string":
        return pd.Index([f"d{i}" for i in range(off, off + n)])
    if kind == "int":
        return pd.Index(np.arange(off, off + n) * 3)
    if kind == "period":
        return pd.period_range("2020-01", periods=n + off, freq="M")[off:]
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["range", "datetime", "named_datetime", "tz_utc", "tz_newyork", "string", "int", "period"])
@pytest.mark.parametrize("lengths", [(30, 30, 30), (30, 26, 28)])
def test_matrix_read_equals_pandas_for_any_stored_index(tmp_path, kind, lengths):
    """The fast read builds the index from Arrow; it must equal what pd.read_parquet + concat build."""
    from honestsweep.store import Ledger
    rng = np.random.default_rng(0)
    led = Ledger(tmp_path / "s")
    keys = []
    for i, n in enumerate(lengths):
        key = "v1-" + str(i) * 64
        keys.append(key)
        r = pd.Series(rng.normal(size=n), index=_index_of(kind, n, 30 - n))   # shorter ones start later
        led.add({"study": "s", "params": "{}", "code_hash": "c", "data_hash": "d", "cache_key": key,
                 "status": "ok", "n_obs": n, "sharpe": 1.0}, r)
    df = pd.DataFrame({"cache_key": keys, "status": "ok"})
    snap = Snapshot(all_trials=df, trials=df, n_external=0, ppy=252, data_hash=None,
                    _loader=led.load_returns, _values_loader=led.load_returns_values)
    ref = pd.concat({k: led.load_returns(k) for k in keys}, axis=1, join="inner").dropna()
    mat = snap.matrix()
    assert snap._raw is not None          # the fast read was used
    pd.testing.assert_frame_equal(mat, ref, check_exact=True)
    assert type(mat.index) is type(ref.index) and mat.index.dtype == ref.index.dtype and mat.index.name == ref.index.name
    led.close()


def test_flat_nonzero_columns_are_assigned_as_before():
    """A constant column whose mean does not round-trip has a spread of pure round-off; the old
    per-column corrcoef picked a label from that noise. The same label must come out."""
    bad = 0
    for c in (0.1, 0.003, 1e-4, 0.07, 1 / 3, 0.001):
        for T in (13, 100, 333, 1000):
            rng = np.random.default_rng(T)
            reps = rng.normal(size=(T, 4))
            cols = rng.normal(size=(T, 6))
            cols[:, 0], cols[:, 1] = c, -c
            reps2 = reps.copy()
            reps2[:, 2] = c
            for r in (reps, reps2):
                bad += int((en._assign_to_reps(cols, r) != ref_assign(cols, r)).any())
    assert bad == 0


def _tie_case(seed: int):
    """Exact duplicate strategies whose representatives are identical: every column ties."""
    r = np.random.default_rng(seed)
    T = int(r.choice([64, 128, 252, 300]))
    H = r.choice([-1.0, 1.0], (T, 4))
    H -= H.mean(0)
    sc = r.uniform(0.001, 0.05, 4)
    base = [H[:, i] * sc[i] for i in range(4)]
    cols = [base[int(i)].copy() for i in r.integers(0, 4, 80)]
    for _ in range(40):
        i, j = r.choice(4, 2, replace=False)
        cols.append(base[i] / sc[i] + base[j] / sc[j])
    X = np.column_stack(cols)[:, r.permutation(120)]
    reps = np.column_stack([base[0], base[0], base[1], base[1], base[2], base[3], base[3]])  # identical pairs
    return X, reps


def test_assignment_ties_break_as_the_corrcoef_loop_does():
    for seed in range(40):
        X, reps = _tie_case(seed)
        np.testing.assert_array_equal(en._assign_to_reps(X, reps), ref_assign(X, reps), err_msg=f"seed {seed}")


def test_missing_returns_column_has_the_pandas_path_message(tmp_path):
    from honestsweep.errors import LedgerCorruptError
    from honestsweep.store import returns as R
    p = tmp_path / "f.parquet"
    pd.DataFrame({"x": [1.0, 2.0]}).to_parquet(p)
    with pytest.raises(LedgerCorruptError) as old:
        R.read_checked(p, None, None)
    with pytest.raises(LedgerCorruptError) as new:
        R.read_checked_values(p, None, None)
    assert str(new.value) == str(old.value) and "KeyError: 'returns'" in str(new.value)


def test_shared_matrix_is_read_only_but_returns_matrix_is_a_writable_copy(tmp_path):
    s, _S, _seed = g.build("tiny_grid", tmp_path)
    res = s.results()
    snap = res.snapshot()
    shared = snap.matrix()
    with pytest.raises(ValueError):
        shared.to_numpy()[0, 0] = 1.0            # the backing array is not writeable
    before = shared.to_numpy().copy()
    mine = res.returns_matrix()
    mine.iloc[0, 0] = 99.0                       # a copy: writable, and the shared one is untouched
    np.testing.assert_array_equal(snap.matrix().to_numpy(), before)
    assert mine.iloc[0, 0] == 99.0
