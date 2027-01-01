"""Regression tests for the third identity review: no compile verification (pytest assert
rewriting, private names in nested functions, multi-line strings, lambda defaults), numba-style
dispatchers, partials, bound methods, class-based decorators, project-class instances, data inside
containers, and the capture-drift diagnostic."""
import functools
import importlib.util
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.errors import StrategySourceError, UnstableCaptureError
from honestsweep.identity import code_id, strategy_identity
from tests.helpers.subprocess import run_py


def load(tmp_path, name, source):
    path = Path(tmp_path) / f"{name}.py"
    path.write_text(textwrap.dedent(source))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def data():
    return pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, 90)},
                        index=pd.bdate_range("2020-01-01", periods=90))


# ---- B1: pytest assertion rewriting

_PYTEST_FILE = '''
import numpy as np, pandas as pd
import honestsweep as hs

def helper(x):
    assert x is not None
    return x

def _study(tmp_path):
    d = pd.DataFrame({"ret": np.random.default_rng(0).normal(0, .01, 90)}, index=pd.bdate_range("2020", periods=90))
    return hs.Study("s", data=d, root=tmp_path / "s")

def test_assert_in_strategy(tmp_path):
    st = _study(tmp_path)
    @st.strategy
    def s(data, lookback):
        assert lookback > 0, "bad"
        return data["ret"].rolling(lookback).sum().dropna()
    st.run({"lookback": [2, 3]}, n_jobs=1, progress=False)

def test_assert_in_helper(tmp_path):
    st = _study(tmp_path)
    @st.strategy
    def s(data, lookback):
        return helper(data["ret"].rolling(lookback).sum().dropna())
    st.run({"lookback": [2, 3]}, n_jobs=1, progress=False)

def test_assert_in_method(tmp_path):
    class B:
        def go(self, data, lookback):
            assert lookback
            return data["ret"].rolling(lookback).sum().dropna()
    st = _study(tmp_path)
    st.strategy(B().go)
    st.run({"lookback": [2, 3]}, n_jobs=1, progress=False)
'''


def test_asserts_in_a_pytest_file_register_and_run(tmp_path):
    (tmp_path / "test_strat.py").write_text(_PYTEST_FILE)
    r = run_py("-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", tmp_path / "bt", tmp_path / "test_strat.py")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "3 passed" in r.stdout


# ---- B2: private names in a function nested in a method

class _Builder:
    def build(self, k):
        def strat(data, lookback):
            return data * self.__k * k
        return strat

    def __init__(self):
        self.__k = 2


def test_private_name_in_function_nested_in_a_method():
    fn = _Builder().build(3)
    a = code_id(fn)
    assert a == code_id(_Builder().build(3)) and a != code_id(_Builder().build(4))


# ---- B3: multi-line strings, any indent

def _nested_with_string():
    def strat(data, k):
        q = """first
   deeper
shallower
"""
        return data * k * len(q)
    return strat


class _Holder:
    def make(self):
        def strat(data, k):
            s = """a
    b
c"""
            return data * len(s) * k
        return strat

    def method(self, data, k):
        doc = """one
  two
three"""
        return data * len(doc) * k


@pytest.mark.parametrize("fn", [_nested_with_string(), _Holder().make(), _Holder().method])
def test_multiline_strings_in_indented_defs_use_the_ast_path(fn):
    ident = strategy_identity(fn)
    assert "raw:" not in ident.source and ident.code_id == strategy_identity(fn).code_id
    assert "len(" in ident.source


def test_comment_edits_do_not_change_the_id_with_dedented_strings(tmp_path):
    body = 'def f(data, k):\n    s = """x\ny"""\n    return data * len(s) * k\n'
    a = load(tmp_path, "ms_a", "class C:\n    def go(self, data, k):\n        s = '''x\ny'''\n        return data * len(s) * k\n")
    b = load(tmp_path, "ms_b", "class C:\n    def go(self, data, k):\n        # a comment\n        s = '''x\ny'''\n        return data * len(s) * k\n")
    assert body and code_id(a.C().go) == code_id(b.C().go)


def test_string_equal_to_the_docstring_is_not_a_problem():
    def f(data):
        """same"""
        return "same"
    assert code_id(f)


# ---- S1: lambda default arguments

def test_lambda_default_argument():
    def s(data, lookback, f=lambda x: x):
        return f(data)

    def t(data, lookback, f=lambda x: x + 1):
        return f(data)

    assert code_id(s) == code_id(s) and code_id(s) != code_id(t)


# ---- source files are checked by content

def test_edited_file_is_refused_before_a_ledger_row(tmp_path, data):
    src = "def strat(d, k):\n    return d['ret'] * k\n"
    mod = load(tmp_path, "edit_after", src)
    s = hs.Study("e", data=data, root=tmp_path / "e")
    s.strategy(mod.strat)
    (tmp_path / "edit_after.py").write_text(src + "# touched\n")
    with pytest.raises(StrategySourceError, match="edited after import; restart your session"):
        s.run({"k": [1]}, n_jobs=1, progress=False)
    assert len(s.trials()) == 0 and len(s.ledger.code_versions()) == 0


# ---- S2: numba-style dispatchers

class _Dispatcher:
    """What numba's njit returns, as far as identity is concerned: a callable with ``py_func``."""

    def __init__(self, py_func):
        self.py_func = py_func
        self.__wrapped__ = None

    def __call__(self, *a, **k):
        return self.py_func(*a, **k)


def _kernel(x):
    return x * 2


def _kernel2(x):
    return x * 3


def _uses_kernel(data, k):
    return _K(data) * k


_K = _Dispatcher(_kernel)


def test_dispatcher_is_transparent_and_hashes_py_func(monkeypatch):
    before = code_id(_uses_kernel)
    monkeypatch.setitem(globals(), "_K", _Dispatcher(_kernel2))
    assert before != code_id(_uses_kernel)  # editing the kernel is a code change
    monkeypatch.setitem(globals(), "_K", _Dispatcher(_kernel))
    assert before == code_id(_uses_kernel)
    # the strategy itself may be a dispatcher
    assert code_id(_Dispatcher(_kernel)) != code_id(_Dispatcher(_kernel2))


def test_real_numba_if_installed():
    numba = pytest.importorskip("numba")

    @numba.njit
    def kern(x):
        return x * 2

    @numba.njit
    def kern2(x):
        return x * 3

    def s1(data):
        return kern(data)

    def s2(data):
        return kern2(data)

    assert code_id(s1) == code_id(s1) and code_id(s1) != code_id(s2)


# ---- S3: partials, bound methods, class-based decorators, instances

def _scaled(data, k, scale):
    return data * k * scale


def test_partial_as_closure_default_global_and_strategy():
    p2, p3 = functools.partial(_scaled, scale=2), functools.partial(_scaled, scale=3)

    def make(p):
        def s(data, k):
            return p(data, k)
        return s

    assert code_id(make(p2)) == code_id(make(functools.partial(_scaled, scale=2)))
    assert code_id(make(p2)) != code_id(make(p3))

    def d2(data, k, f=p2):
        return f(data, k)

    def d3(data, k, f=p3):
        return f(data, k)

    assert code_id(d2) != code_id(d3)
    assert code_id(p2) == code_id(functools.partial(_scaled, scale=2)) and code_id(p2) != code_id(p3)
    assert code_id(functools.partial(_scaled, 2)) != code_id(functools.partial(_scaled, 3))


class _Model:
    def __init__(self, w):
        self.w = w

    def predict(self, data, k):
        return data * self.w * k


def test_bound_method_as_the_strategy():
    assert code_id(_Model(1).predict) == code_id(_Model(1).predict)
    assert code_id(_Model(1).predict) != code_id(_Model(2).predict)


class _Cost:
    """A class-based decorator."""

    def __init__(self, fn, bps=1):
        functools.update_wrapper(self, fn)
        self.fn = fn
        self.bps = bps

    def __call__(self, *a, **k):
        return self.fn(*a, **k) - self.bps


def test_class_based_update_wrapper_decorator():
    def base(data, k):
        return data * k

    a, b = _Cost(base, 1), _Cost(base, 50)
    assert code_id(a) == code_id(_Cost(base, 1)) and code_id(a) != code_id(b)

    def uses(data, k, f=a):
        return f(data, k)
    assert code_id(uses) != code_id(lambda data, k, f=b: f(data, k))


def test_project_instance_is_hashed_by_class_and_attributes():
    class Plain:
        def __init__(self, a, arr):
            self.a, self.arr = a, arr

        def go(self):
            return self.a

    def make(o):
        def s(data):
            return o.go()
        return s

    assert code_id(make(Plain(1, np.arange(3)))) == code_id(make(Plain(1, np.arange(3))))
    assert code_id(make(Plain(1, np.arange(3)))) != code_id(make(Plain(2, np.arange(3))))
    assert code_id(make(Plain(1, np.arange(3)))) != code_id(make(Plain(1, np.arange(4))))


def test_unhashable_attribute_names_the_variable_and_the_exact_fix():
    class Holder:
        def __init__(self):
            self.lock = threading.Lock()

    def make(o):
        def s(data):
            return o
        return s

    with pytest.raises(UnstableCaptureError) as ei:
        code_id(make(Holder()))
    assert "'o'" in str(ei.value) and "o.lock" in str(ei.value) and "ignore_captures=['o']" in str(ei.value)

    rng = np.random.default_rng(0)

    def r(data, rng=rng):
        return data
    with pytest.raises(UnstableCaptureError, match=r"ignore_captures=\['rng'\]"):
        code_id(r)


# ---- S4: pandas and numpy inside containers

def test_dict_of_frames_and_lists_of_series_are_hashed_by_content():
    a = {"A": pd.DataFrame({"x": [1.0, 2.0]}), "B": pd.DataFrame({"x": [3.0]})}
    b = {"A": pd.DataFrame({"x": [1.0, 2.0]}), "B": pd.DataFrame({"x": [4.0]})}

    def make(v):
        def s(data):
            return v
        return s

    assert code_id(make(a)) == code_id(make({k: x.copy() for k, x in a.items()}))
    assert code_id(make(a)) != code_id(make(b))
    assert code_id(make([pd.Series([1.0])])) != code_id(make([pd.Series([2.0])]))
    assert code_id(make((a["A"], a["A"]))) == code_id(make((a["A"].copy(), a["A"].copy())))


def test_big_array_in_a_dict_is_fast():
    big = {"w": np.random.default_rng(0).normal(size=5_000_000)}

    def s(data, v=big):
        return v

    t = time.perf_counter()
    code_id(s)
    assert time.perf_counter() - t < 0.5


def test_multi_asset_dict_strategy_registers_and_runs(tmp_path, data):
    assets = {"A": data["ret"].copy(), "B": data["ret"] * 2}
    st = hs.Study("multi", data=data, root=tmp_path / "multi")

    @st.strategy
    def strat(d, k):
        return sum(v for v in assets.values()) * k

    res = st.run({"k": [1, 2]}, n_jobs=1, progress=False)
    assert res.honest().n_trials_raw == 2


# ---- S5: drift is a diagnostic naming the variable, results intact

_MEMO = '''
def make():
    memo = {}
    def strat(d, lookback):
        memo[lookback] = 1
        return d["ret"] * lookback
    return strat
'''


def test_int_key_memo_drift_names_the_variable_and_keeps_results(tmp_path, data):
    mod = load(tmp_path, "memo_mod", _MEMO)
    st = hs.Study("memo", data=data, root=tmp_path / "memo")
    st.strategy(mod.make())
    with pytest.warns(UserWarning, match=r"'memo'.*ignore_captures=\['memo'\]") as rec:
        res = st.run({"lookback": [2, 3]}, n_jobs=1, progress=False)
    assert len(rec) == 1 and res.honest().n_trials_raw == 2 and len(st.trials()) == 2
    assert "identity.capture_drift" in [d.code for d in res.honest().diagnostics]
