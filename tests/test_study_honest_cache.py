"""``Study.honest()`` keeps one Results between calls, and the clustering runs under one OpenMP thread
with a distance matrix computed once. None of it may change a number, or serve a stale one."""
from __future__ import annotations

import importlib
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep import stats as st
from tests import golden_honest as g

en = importlib.import_module("honestsweep.stats.effective_n")


def strat_a(data, k):
    return data["ret"].rolling(k).mean().shift(1).fillna(0)


def strat_b(data, k):
    return (data["ret"].rolling(k).mean().shift(2).fillna(0)) * 2


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))


def _study(data, fn=strat_a, name="c"):
    s = hs.Study(name, data=data)
    s.strategy(fn)
    return s


def _fresh(data, fn=strat_a, name="c", **kw):
    """What a brand-new Study object reports for the same ledger."""
    s = hs.Study.open(name, data=data)
    s.strategy(fn)
    try:
        return s.honest(**kw).to_dict()
    finally:
        s.close()


def _count(monkeypatch):
    counts: Counter = Counter()
    for name in ("cscv", "effective_n_clustering", "effective_n_fallback"):
        orig = getattr(st, name)

        def wrap(*a, _o=orig, _n=name, **k):
            counts[_n] += 1
            return _o(*a, **k)

        monkeypatch.setattr(st, name, wrap)
    return counts


def _count_reads(monkeypatch, study):
    reads: Counter = Counter()
    for name in ("load_returns", "load_returns_values", "trials"):
        orig = getattr(study.ledger, name)

        def wrap(*a, _o=orig, _n=name, **k):
            reads[_n] += 1
            return _o(*a, **k)

        monkeypatch.setattr(study.ledger, name, wrap)
    return reads


def test_second_call_equals_a_fresh_study_and_reads_nothing(make_data, monkeypatch):
    data = make_data(300, 1)
    s = _study(data)
    s.run({"k": [2, 3, 5, 8]}, n_jobs=1, progress=False)
    first = s.honest().to_dict()
    counts, reads = _count(monkeypatch), _count_reads(monkeypatch, s)
    second = s.honest().to_dict()
    assert sum(counts.values()) == 0
    assert reads["load_returns"] == reads["load_returns_values"] == 0
    assert reads["trials"] == 0  # not even the emptiness check loads the table
    assert second == first == _fresh(data)


def test_other_S_recomputes_cscv_only_and_matches_a_fresh_study(make_data, monkeypatch):
    data = make_data(300, 1)
    s = _study(data)
    s.run({"k": [2, 3, 5, 8, 13]}, n_jobs=1, progress=False)
    s.honest()
    counts = _count(monkeypatch)
    h8 = s.honest(S=8).to_dict()
    assert counts["cscv"] == 1 and counts["effective_n_clustering"] == 0
    s.honest(seed=1)  # another seed: CSCV and clustering are redone
    assert counts["cscv"] == 2 and counts["effective_n_clustering"] == 1
    h1 = s.honest(seed=1).to_dict()
    assert s.honest(S=8).to_dict() == h8 and counts["cscv"] == 2  # still memoised
    assert h8 == _fresh(data, S=8) and h1 == _fresh(data, seed=1)


def test_appended_trials_are_seen(make_data):
    data = make_data(300, 1)
    s = _study(data)
    s.run({"k": [2, 3, 5]}, n_jobs=1, progress=False)
    a = s.honest()
    s.run({"k": [2, 3, 5, 8, 13]}, n_jobs=1, progress=False)
    b = s.honest()
    assert b.n_trials_raw == 5 > a.n_trials_raw == 3
    assert b.to_dict() == _fresh(data)
    s.add_external_trials(7, "elsewhere")
    assert s.honest().n_trials_raw == 12 and s.honest().to_dict() == _fresh(data)


def test_forced_rerun_is_seen(make_data):
    data = make_data(300, 1)
    s = _study(data)
    s.run({"k": [2, 3, 5, 8]}, n_jobs=1, progress=False)
    s.honest()
    s.run({"k": [2, 3, 5, 8]}, n_jobs=1, progress=False, force=True)
    assert s.honest().to_dict() == _fresh(data)


def test_changed_periods_per_year_is_seen(make_data):
    data = make_data(300, 1)
    s = _study(data)
    s.run({"k": [2, 3, 5, 8]}, n_jobs=1, progress=False, periods_per_year=252)
    a = s.honest()
    s.run({"k": [2, 3, 5, 8]}, n_jobs=1, progress=False, periods_per_year=12)
    b = s.honest()
    assert b.best_sharpe_ann != a.best_sharpe_ann
    assert b.to_dict() == _fresh(data)


def test_reset_and_a_new_strategy_with_the_same_row_count_is_not_stale(make_data):
    data = make_data(300, 1)
    s = _study(data)
    s.run({"k": [2, 3, 5]}, n_jobs=1, progress=False)
    a = s.honest()
    sig = s.ledger.signature()
    s.reset(confirm=True)
    assert s._honest_results is None  # dropped at once, not only when the key changes
    with pytest.raises(ValueError, match="nothing cached"):
        s.honest()
    s.strategy(strat_b)
    s.run({"k": [2, 3, 5]}, n_jobs=1, progress=False)
    assert s.ledger.signature()[:2] == sig[:2]  # the ledger signature alone could not tell the two apart
    b = s.honest().to_dict()
    # the reset adds one info diagnostic (N restarted); everything else equals a fresh study's
    assert "study.reset_drops_n" in [d["code"] for d in b["diagnostics"]]
    b["diagnostics"] = [d for d in b["diagnostics"] if d["code"] != "study.reset_drops_n"]
    b["flags"] = [f for f in b["flags"] if not f.startswith("this study was reset")]
    fresh = _fresh(data, fn=strat_b)
    assert b == fresh and b != a.to_dict()


def test_reregistering_the_strategy_switches_results(make_data):
    data = make_data(300, 1)
    s = _study(data)
    s.run({"k": [2, 3, 5]}, n_jobs=1, progress=False)
    s.honest()
    s.strategy(strat_b)
    with pytest.raises(ValueError, match="nothing cached"):
        s.honest()
    s.run({"k": [2, 3, 5]}, n_jobs=1, progress=False)
    assert s.honest().to_dict() == _fresh(data, fn=strat_b)


def test_close_drops_the_cached_results(make_data):
    s = _study(make_data(300, 1))
    s.run({"k": [2, 3, 5]}, n_jobs=1, progress=False)
    s.honest()
    assert s._honest_results is not None
    s.close()
    assert s._honest_results is None


def test_results_still_returns_a_new_object_each_time(make_data):
    s = _study(make_data(300, 1))
    s.run({"k": [2, 3, 5]}, n_jobs=1, progress=False)
    r1, r2 = s.results(), s.results()
    assert r1 is not r2
    assert r1.honest().to_dict() == s.honest().to_dict()


def test_errors_are_unchanged(make_data):
    data = make_data(300, 1)
    s = hs.Study("e", data=data)
    with pytest.raises(hs.errors.StrategyNotRegisteredError):
        s.honest()
    s.strategy(strat_a)
    with pytest.raises(ValueError, match="nothing cached"):
        s.honest()
    with pytest.raises(ValueError, match="nothing cached"):
        s.results()
    nodata = hs.Study("e2")
    nodata.strategy(strat_a)
    with pytest.raises(hs.errors.MissingDataError):
        nodata.honest()


def test_emptiness_check_does_not_load_the_table(make_data, monkeypatch):
    s = _study(make_data(300, 1))
    s.run({"k": [2, 3, 5]}, n_jobs=1, progress=False)
    reads = _count_reads(monkeypatch, s)
    s.results()
    assert reads["trials"] == 0


def test_data_window_warning_points_at_the_caller_and_is_once(make_data):
    d = make_data(400, 1)
    first = _study(d.iloc[:200], name="w")
    first.run({"k": [2, 3, 5]}, n_jobs=1, progress=False)
    s = _study(d.iloc[200:], name="w")
    s.run({"k": [2, 3, 5]}, n_jobs=1, progress=False)
    with pytest.warns(UserWarning, match="data hashes") as rec:
        s.honest()  # <- the warning must name this line
    w = [x for x in rec if "data hashes" in str(x.message)]
    assert len(w) == 1 and w[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "windows.multi" in [x.code for x in s.honest().diagnostics]


def test_golden_scenarios_through_the_cached_study(tmp_path):
    for name in ("small_grid", "noise_s0"):
        study, S, seed = g.build(name, tmp_path)
        a = study.honest(S=S, seed=seed).to_dict()
        assert study.honest(S=S, seed=seed).to_dict() == a == study.results().honest(S=S, seed=seed).to_dict()


# ----------------------------------------------------------------- the clustering loop


def _ref_clustering_loop(D, seed):
    """The loop as it was (silhouette on the embedding every time), under one thread so that the
    reference does not depend on the number of cores."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="openmp"):
        return _ref_loop(D, seed, KMeans, silhouette_score)


def _ref_loop(D, seed, KMeans, silhouette_score):
    m = D.shape[0]
    best_k, best_s, best_lab = 1, -np.inf, np.zeros(m, dtype=int)
    scores = {}
    for k in range(2, min(m - 1, max(2, m // 2), 50) + 1):
        lab = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(D)
        if len(set(lab)) < 2:
            continue
        s = silhouette_score(D, lab)
        scores[k] = s
        if s > best_s:
            best_k, best_s, best_lab = k, s, lab
    return best_k, best_lab, scores


def _matrix(seed):
    r = np.random.default_rng(seed)
    kind = seed % 8
    T, N = int(r.integers(8, 200)), int(r.integers(4, 130))
    ncl = int(r.integers(1, 9))
    f = r.normal(size=(T, ncl))
    X = f[:, r.integers(0, ncl, N)] * r.uniform(.3, 1, N) + r.normal(size=(T, N)) * r.uniform(.2, 2, N)
    if kind == 1:
        X[:, : N // 3] = X[:, [0]]                    # duplicated columns
    if kind == 2:
        X[:, r.integers(0, N, 3)] = 0.01              # constant columns
    if kind == 3:
        X = np.round(X, 1)                            # ties
    if kind == 4:
        X = X[: max(3, N // 4)]                       # T < N
    if kind == 5:
        X = X[:, :4]                                  # tiny N
    if kind == 6:
        X[3, 2] = np.nan
    return X


@pytest.mark.parametrize("seed", range(48))
def test_clustering_is_identical_to_the_reference_loop(seed):
    X = _matrix(seed)
    k, labels, _order = en.effective_n_clustering(X, seed=seed % 3)
    c = en._corr(X)
    if c.shape[0] < 3 or np.min(c[~np.eye(len(c), dtype=bool)]) > en.HIGH_CORR:
        assert k == 1 and (labels == 0).all()
        return
    D = np.sqrt(np.clip((1 - c) / 2, 0, None))
    rk, rlab, scores = _ref_clustering_loop(D, seed % 3)
    if not scores:
        assert k == 1
        return
    assert k == rk and np.array_equal(labels, np.unique(rlab, return_inverse=True)[1])


@pytest.mark.parametrize("seed", range(0, 48, 3))
def test_precomputed_silhouette_equals_the_embedding_silhouette_exactly(seed):
    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances, silhouette_score
    X = _matrix(seed)
    c = en._corr(X)
    if c.shape[0] < 4:
        pytest.skip("too few columns to cluster")
    D = np.sqrt(np.clip((1 - c) / 2, 0, None))
    E = pairwise_distances(D)
    for k in range(2, min(len(D) - 1, 6) + 1):
        lab = KMeans(n_clusters=k, n_init=3, random_state=0).fit_predict(D)
        if len(set(lab)) > 1:
            assert silhouette_score(E, lab, metric="precomputed") == silhouette_score(D, lab)


def test_large_samples_fall_back_to_the_metric_path(monkeypatch):
    X = _matrix(11)
    a = en.effective_n_clustering(X, seed=0)
    monkeypatch.setattr(en, "_PRECOMPUTE_MAX", 1)
    b = en.effective_n_clustering(X, seed=0)
    assert a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])


def test_thread_limit_is_undone_even_on_error(monkeypatch):
    import sklearn.cluster  # noqa: F401  (loads the OpenMP runtime)
    from threadpoolctl import threadpool_info
    before = [(i["internal_api"], i["num_threads"]) for i in threadpool_info()]
    en.effective_n_clustering(_matrix(11), seed=0)
    assert [(i["internal_api"], i["num_threads"]) for i in threadpool_info()] == before

    import sklearn.metrics as skm

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(skm, "silhouette_score", boom)
    with pytest.raises(RuntimeError):
        en.effective_n_clustering(_matrix(11), seed=0)
    assert [(i["internal_api"], i["num_threads"]) for i in threadpool_info()] == before


def test_clustering_does_not_import_sklearn_until_called():
    import subprocess
    import sys
    code = ("import sys, honestsweep, honestsweep.stats.effective_n; "
            "assert 'sklearn' not in sys.modules and 'threadpoolctl' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_series_input_unchanged(make_data):
    X = pd.DataFrame(_matrix(2))
    assert en.effective_n_clustering(X, seed=0)[0] == en.effective_n_clustering(X.to_numpy(), seed=0)[0]


def test_concurrent_clusterings_leave_no_limit_and_keep_their_labels():
    import threading

    import sklearn.cluster  # noqa: F401  (loads the OpenMP runtime)
    from threadpoolctl import threadpool_info
    before = [i["num_threads"] for i in threadpool_info()]
    assert before
    X = _matrix(11)
    want = {s: en.effective_n_clustering(X, seed=s) for s in (0, 1)}
    got: dict = {}
    errs: list = []

    def go(seed):
        try:
            got[seed] = en.effective_n_clustering(X, seed=seed)
        except Exception as e:  # noqa: BLE001  # pragma: no cover
            errs.append(e)

    for _ in range(3):
        ts = [threading.Thread(target=go, args=(s,)) for s in (0, 1)]
        [t.start() for t in ts]
        [t.join(timeout=120) for t in ts]
        assert not any(t.is_alive() for t in ts)  # no deadlock
        assert not errs
        for s in (0, 1):
            assert got[s][0] == want[s][0] and np.array_equal(got[s][1], want[s][1])
        # checked after both finished: on a runtime with a process-wide count, a reading taken
        # while the other call holds its limit would be 1
        assert [i["num_threads"] for i in threadpool_info()] == before


def test_an_unusable_threadpoolctl_only_skips_the_limit(monkeypatch):
    import threadpoolctl

    a = en.effective_n_clustering(_matrix(11), seed=0)

    def broken(*args, **kwargs):
        raise AttributeError("cannot read the BLAS config")

    monkeypatch.setattr(threadpoolctl, "threadpool_limits", broken)
    b = en.effective_n_clustering(_matrix(11), seed=0)
    assert a[0] == b[0] and np.array_equal(a[1], b[1])
    with pytest.raises(ZeroDivisionError), en._one_openmp_thread():
        raise ZeroDivisionError  # an error in the body still propagates
