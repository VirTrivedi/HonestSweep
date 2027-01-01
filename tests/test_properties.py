"""Property tests (hypothesis) for hashing, grid expansion and ledger invariants.

Settings are bounded so the suite stays fast.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import sys
import uuid

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import honestsweep as hs
from honestsweep.grid import expand_grid
from honestsweep.hashing import cache_key, canonical_params, code_hash, data_hash
from tests.helpers import store

FAST = settings(max_examples=40, deadline=None)
SLOW = settings(max_examples=25, deadline=None,
                suppress_health_check=[HealthCheck.function_scoped_fixture])

# ---------------------------------------------------------------- source generation
_ident = st.from_regex(r"[a-z][a-z0-9_]{0,10}", fullmatch=True).filter(
    lambda s: s not in {"data", "x", "r", "a", "b"} and not __import__("keyword").iskeyword(s))
_text = st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126, exclude_characters='"\\'),
                max_size=30)
_blank = st.sampled_from(["", "\n", "\n\n", "  \n"])
_const = st.integers(-1000, 1000)

TEMPLATE = '''\
def {name}(data, a):
{doc}{c1}    r = data["ret"]{c2}
{blank}    x = r.rolling(a).mean().dropna() * {k}
    return x + {k2}
'''


def _render(name="f", k=3, k2=1, doc=None, c1=None, c2=None, blank=""):
    return TEMPLATE.format(
        name=name, k=k, k2=k2,
        doc=f'    """{doc}"""\n' if doc is not None else "",
        c1=f"    # {c1}\n" if c1 is not None else "",
        c2=f"  # {c2}" if c2 is not None else "",
        blank=blank)


@pytest.fixture(scope="module")
def srcdir(tmp_path_factory):
    return tmp_path_factory.mktemp("propsrc")


def _load(srcdir, source: str, name: str):
    path = srcdir / f"mod_{uuid.uuid4().hex}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, name)


@FAST
@given(name=_ident, doc=st.none() | _text, c1=st.none() | _text, c2=st.none() | _text,
       blank=_blank, k=_const, k2=_const)
def test_code_hash_ignores_cosmetics(srcdir, name, doc, c1, c2, blank, k, k2):
    base = _load(srcdir, _render(k=k, k2=k2), "f")
    other = _load(srcdir, _render(name=name, k=k, k2=k2, doc=doc, c1=c1, c2=c2, blank=blank), name)
    assert code_hash(base) == code_hash(other)


@FAST
@given(k=_const, k2=_const, dk=st.integers(1, 50))
def test_code_hash_changes_with_logic(srcdir, k, k2, dk):
    base = _load(srcdir, _render(k=k, k2=k2), "f")
    assert code_hash(base) != code_hash(_load(srcdir, _render(k=k + dk, k2=k2), "f"))
    assert code_hash(base) != code_hash(_load(srcdir, _render(k=k, k2=k2 + dk), "f"))
    op = _render(k=k, k2=k2).replace("return x + ", "return x - ")
    assert code_hash(base) != code_hash(_load(srcdir, op, "f"))


def _make(c):
    def f(data):
        return data * c
    return f


@FAST
@given(c=st.integers(-100, 100), d=st.integers(-100, 100))
def test_code_hash_tracks_closure_values(c, d):
    assert code_hash(_make(c)) == code_hash(_make(c))
    if c != d:
        assert code_hash(_make(c)) != code_hash(_make(d))


def _with_default(v):
    def f(data, a=v):
        return data * a
    return f


@FAST
@given(c=st.integers(-100, 100), d=st.integers(-100, 100))
def test_code_hash_tracks_defaults(c, d):
    assert (code_hash(_with_default(c)) == code_hash(_with_default(d))) == (c == d)


def _helper_a(x):
    return x + 1


def _helper_b(x):
    return x + 2


def _uses_helper(data):
    return data


def test_code_hash_depends_on_helpers():
    base = code_hash(_uses_helper, [_helper_a])
    assert base == code_hash(_uses_helper, [_helper_a])
    assert base != code_hash(_uses_helper, [_helper_b])
    assert base != code_hash(_uses_helper)


# ---------------------------------------------------------------- data_hash
_frames = st.lists(st.floats(-1e6, 1e6, allow_nan=False), min_size=2, max_size=40).map(
    lambda v: pd.DataFrame({"ret": v}, index=pd.date_range("2020-01-01", periods=len(v))))


@FAST
@given(df=_frames)
def test_data_hash_content_based(df):
    assert data_hash(df) == data_hash(df.copy())
    assert data_hash(df) == data_hash(pd.DataFrame(df.to_numpy().copy(), index=df.index.copy(),
                                                   columns=list(df.columns)))
    assert data_hash(df.ret) == data_hash(df.ret.copy())


@FAST
@given(df=_frames, i=st.integers(0, 39), delta=st.floats(0.5, 100))
def test_data_hash_sensitive_to_value_index_columns_order(df, i, delta):
    h = data_hash(df)
    edited = df.copy()
    edited.iloc[i % len(df), 0] += delta
    assert data_hash(edited) != h
    assert data_hash(df.rename(columns={"ret": "other"})) != h
    shifted = df.copy()
    shifted.index = shifted.index + pd.Timedelta(days=1)
    assert data_hash(shifted) != h
    rev = df.iloc[::-1]
    if not df.equals(rev):
        assert data_hash(rev) != h


@FAST
@given(v=st.lists(st.integers(0, 100), min_size=2, max_size=30))
def test_data_hash_array_dtype_and_shape(v):
    a = np.array(v, dtype="int64")
    assert data_hash(a) == data_hash(a.copy())
    assert data_hash(a) != data_hash(a.astype("int32"))
    assert data_hash(a) != data_hash(a.astype("float64"))
    if len(v) % 2 == 0:
        assert data_hash(a) != data_hash(a.reshape(2, -1))
    assert data_hash(None) == "none"


# ---------------------------------------------------------------- cache_key / params
_scalar = st.none() | st.booleans() | st.integers(-10**6, 10**6) | st.floats(
    allow_nan=False, allow_infinity=False) | st.text(max_size=8)
_params = st.dictionaries(st.text(min_size=1, max_size=6), _scalar, min_size=1, max_size=6)


@FAST
@given(p=_params, data=st.data())
def test_cache_key_deterministic_and_order_independent(p, data):
    keys = list(p)
    shuffled = {k: p[k] for k in data.draw(st.permutations(keys))}
    assert canonical_params(p) == canonical_params(shuffled)
    assert cache_key("c", "d", p) == cache_key("c", "d", shuffled) == cache_key("c", "d", dict(p))
    assert len(cache_key("c", "d", p)) == 64


@FAST
@given(p=_params, ch=st.text(max_size=5), dh=st.text(max_size=5))
def test_cache_key_distinguishes_inputs(p, ch, dh):
    k = cache_key(ch, dh, p)
    assert k != cache_key(ch + "x", dh, p)
    assert k != cache_key(ch, dh + "x", p)
    key = next(iter(p))
    q = {**p, key: ("changed", p[key])}
    assert k != cache_key(ch, dh, q)


# ---------------------------------------------------------------- grid expansion
_axes = st.dictionaries(st.from_regex(r"[a-z]{1,4}", fullmatch=True),
                        st.lists(st.integers(-5, 5), min_size=1, max_size=4, unique=True),
                        min_size=1, max_size=4)


@FAST
@given(g=_axes, data=st.data())
def test_grid_count_order_deterministic(g, data):
    out = expand_grid(g)
    assert len(out) == int(np.prod([len(v) for v in g.values()]))
    keys = sorted(g)
    assert out == [dict(zip(keys, c)) for c in itertools.product(*[g[k] for k in keys])]
    assert expand_grid(g) == out
    reordered = {k: g[k] for k in data.draw(st.permutations(list(g)))}
    assert expand_grid(reordered) == out  # key insertion order doesn't matter
    assert len({json.dumps(p, sort_keys=True) for p in out}) == len(out)


@FAST
@given(g=st.lists(st.fixed_dictionaries({"a": st.integers(0, 4), "b": st.integers(0, 2)}),
                  max_size=15))
def test_explicit_list_dedupes_keeping_first_occurrence(g):
    out = expand_grid(g)
    expected = list(dict.fromkeys(json.dumps(p, sort_keys=True) for p in g))
    assert [json.dumps(p, sort_keys=True) for p in out] == expected


# ---------------------------------------------------------------- ledger invariants
def strat(data, a):
    if a % 5 == 4:
        raise RuntimeError("boom")
    return data["ret"] * (1 + a / 100.0) + a / 10000.0


def _data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"ret": rng.normal(0.0005, 0.01, 120)},
                        index=pd.date_range("2020-01-01", periods=120, freq="B"))


_DATA = _data()
_counter = itertools.count()


def _study(tmp_path):
    s = hs.Study("p", data=_DATA, root=tmp_path / f"s{next(_counter)}")
    s.strategy(strat)
    return s


def _run(s, vals):
    return s.run({"a": vals}, n_jobs=1, progress=False)


def _distinct(df):
    return len(df[["code_hash", "params"]].drop_duplicates())


_vals = st.lists(st.integers(0, 12), min_size=1, max_size=8, unique=True)


@SLOW
@given(batches=st.lists(_vals, min_size=1, max_size=4))
def test_ledger_append_only_and_n_is_distinct(tmp_path, batches):
    s = _study(tmp_path)
    prev_ids: list[int] = []
    prev_rows = prev_n = 0
    seen: set[int] = set()
    last = None
    for vals in batches:
        r = _run(s, vals)
        last = r
        t = s.trials()
        seen |= set(vals)
        ids = list(t.trial_id)
        assert ids[:len(prev_ids)] == prev_ids       # existing rows untouched, in order
        assert len(t) >= prev_rows                    # never shrinks
        assert _distinct(t) >= prev_n
        assert _distinct(t) == len(seen)              # N = distinct pairs, incl. failed
        assert set(t[t.status == "failed"].params.map(lambda x: json.loads(x)["a"])) \
            == {a for a in seen if a % 5 == 4}
        prev_ids, prev_rows, prev_n = ids, len(t), _distinct(t)
    if last is not None and any(a % 5 != 4 for a in seen):  # honest() needs an ok trial
        assert last.honest().n_trials_raw == len(seen)
    store.close(s)


@SLOW
@given(vals=_vals)
def test_rerun_only_adds_failed_retries(tmp_path, vals):
    s = _study(tmp_path)
    _run(s, vals)
    before = s.trials()
    _run(s, vals)
    after = s.trials()
    n_failed = int(sum(a % 5 == 4 for a in vals))
    assert len(after) == len(before) + n_failed     # ok trials cached, failed retried
    assert _distinct(after) == _distinct(before) == len(vals)
    assert after.iloc[:len(before)].drop(columns=[]).equals(before)
    store.close(s)


@SLOW
@given(vals=_vals, data=st.data())
def test_resume_after_partial_run_matches_full_run(tmp_path, vals, data):
    cut = data.draw(st.integers(0, len(vals)))
    full = _study(tmp_path)
    _run(full, vals)
    part = _study(tmp_path)
    if cut:
        _run(part, vals[:cut])        # interrupted after `cut` configs
    _run(part, vals)                  # resume with the whole grid

    def ok_set(s):
        t = s.trials()
        return {(r.code_hash, r.params, r.cache_key) for r in t[t.status == "ok"].itertuples()}

    def fail_set(s):
        t = s.trials()
        return {(r.code_hash, r.params) for r in t[t.status == "failed"].itertuples()}

    assert ok_set(part) == ok_set(full)
    assert fail_set(part) == fail_set(full)
    ok_t = part.trials()
    ok_t = ok_t[ok_t.status == "ok"]
    assert len(ok_t) == len(ok_set(part))           # no duplicate ok rows
    for ck in ok_t.cache_key:
        pd.testing.assert_series_equal(store.returns(part, ck), store.returns(full, ck))
    assert part.trials().drop_duplicates(["code_hash", "params"]).shape[0] == len(vals)
    store.close(full)
    store.close(part)


@SLOW
@given(vals=_vals)
def test_force_rerun_does_not_inflate_n(tmp_path, vals):
    s = _study(tmp_path)
    _run(s, vals)
    n_ok = int((s.trials().status == "ok").sum())
    s.run({"a": vals}, n_jobs=1, progress=False, force=True)
    t = s.trials()
    assert int((t.status == "ok").sum()) == 2 * n_ok
    assert n_ok == 0 or len(s.results().ok()) == n_ok
    assert _distinct(t) == len(vals)
    store.close(s)

