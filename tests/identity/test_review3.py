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


# ---- fourth review: edit between import and registration, lazy instance state, nits

_EDIT_SRC = "def helper(x):\n    return x + 1\n\n\ndef strat(d, k):\n    return d['ret'] * helper(k)\n"


def test_edit_after_import_but_before_registration_is_refused(tmp_path, data):
    mod = load(tmp_path, "edit_before_reg", _EDIT_SRC)
    Path(mod.__file__).write_text(_EDIT_SRC.replace("x + 1", "x + 2"))  # same size, same second
    with pytest.raises(StrategySourceError, match="edited after import; restart your session"):
        strategy_identity(mod.strat)
    s = hs.Study("eb", data=data, root=tmp_path / "eb")
    with pytest.raises(StrategySourceError, match="edited after import"):
        s.strategy(mod.strat)


def test_edit_of_a_helper_that_is_read_later_is_refused(tmp_path):
    mod = load(tmp_path, "edit_helper_later", "def helper(x):\n    return x + 1\n\n\ndef strat(d, k):\n    return helper(k)\n")
    cache: dict = {}
    Path(mod.__file__).write_text(Path(mod.__file__).read_text().replace("x + 1", "x + 9"))
    with pytest.raises(StrategySourceError, match="edited after import"):
        strategy_identity(mod.strat, source_cache=cache)  # strat itself is unchanged; its helper is not


def test_touching_a_file_without_changing_it_is_not_an_edit(tmp_path):
    import os
    mod = load(tmp_path, "touched_only", _EDIT_SRC)
    first = strategy_identity(mod.strat).code_id
    os.utime(mod.__file__, (time.time() + 50, time.time() + 50))
    Path(mod.__file__).write_text(_EDIT_SRC)  # same bytes, new mtime
    assert strategy_identity(mod.strat).code_id == first


def test_no_pyc_and_no_module_are_not_false_alarms(tmp_path):
    src = "import sys\nsys.dont_write_bytecode = True\n" + _EDIT_SRC
    mod = load(tmp_path, "nopyc_mod", src)
    assert strategy_identity(mod.strat).code_id
    ns: dict = {}
    code = compile("def f(d):\n    return d\n", str(tmp_path / "virtual.py"), "exec")
    exec(code, ns)  # a file name that is not a module: not checked (and, no file, not readable either)
    (tmp_path / "virtual.py").write_text("def f(d):\n    return d\n")
    assert strategy_identity(ns["f"]).code_id


def test_reload_then_new_identity_is_fine(tmp_path, monkeypatch):
    (tmp_path / "reload_mod.py").write_text(_EDIT_SRC)
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module("reload_mod")
    Path(mod.__file__).write_text(_EDIT_SRC.replace("x + 1", "x + 3"))
    importlib.invalidate_caches()
    importlib.reload(mod)
    assert strategy_identity(mod.strat).code_id


class _Lazy:
    def __init__(self):
        self.k = 2

    @functools.cached_property
    def kk(self):
        return self.k * 2

    def f(self, x):
        return x * self.kk


def test_cached_property_is_not_identity_or_drift(tmp_path, data):
    import warnings
    o = _Lazy()
    def make(o):
        def f(d):
            return o.f(1)
        return f

    before = code_id(make(o))
    _ = o.kk  # filled on first use
    assert "kk" in vars(o)
    assert code_id(make(o)) == before
    s = hs.Study("lazy", data=data, root=tmp_path / "lazy")
    o2 = _Lazy()

    @s.strategy
    def strat(d, k):
        return d["ret"] * o2.f(k)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.run({"k": [1, 2]}, n_jobs=1, progress=False)
        s.run({"k": [1, 2]}, n_jobs=1, progress=False)
    assert len(s.trials()) == 2


def test_instance_made_from_a_generic_alias():
    import typing
    T = typing.TypeVar("T")

    class Gen(typing.Generic[T]):
        def __init__(self):
            self.a = 1

    g = Gen[int]()
    assert "__orig_class__" in vars(g)

    def s(d, g=g):
        return g
    assert code_id(s)


def test_object_chain_depth_counts_one_per_object():
    class Node:
        def __init__(self, nxt=None):
            self.nxt = nxt

    n = None
    for _ in range(12):
        n = Node(n)

    def s(d, n=n):
        return n
    assert code_id(s)  # 12 nested objects are fine
    for _ in range(30):
        n = Node(n)
    with pytest.raises(Exception, match="objects captured by"):
        code_id(lambda d, n=n: n)


# ---- fifth review: the import check must never raise on an unedited file

_SETS_MOD = '''
def s1(x):
    return x in {"a"}


def s3(x):
    return x in {"a", "b", "c"}


def s8(x):
    return x in {"buy", "sell", "hold", "flat", "long", "short", "both", "none"}


def fz(x):
    return x in frozenset({"p", "q", "r", "s", "t"})


def tup(x):
    return x in (("a", "b"), frozenset({1, 2, 3, 4}))


class K:
    def m(self, x):
        return x in {"u", "v", "w", "y", "z"}

    def n(self, x):
        return x in {"k", "l", "m", "o", "p"}
'''

_CHECK = '''
import importlib, sys
from honestsweep.identity import strategy_identity
m = importlib.import_module("setsmod")
fns = [m.s1, m.s3, m.s8, m.fz, m.tup, m.K.m, m.K.n]
for f in fns:
    strategy_identity(f, source_cache={})
print("ok")
'''


@pytest.mark.parametrize("seed", list(range(24)))
def test_set_literals_never_raise_on_unedited_files(tmp_path, seed):
    (tmp_path / "setsmod.py").write_text(_SETS_MOD)
    (tmp_path / "check.py").write_text(_CHECK)
    for _ in range(2):  # the first import writes the pyc, the second loads it
        r = run_py(tmp_path / "check.py", cwd=tmp_path, PYTHONHASHSEED=seed, PYTHONPATH=str(tmp_path))
        assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("seed", [0, 1, 2, 5, 9])
def test_main_script_with_a_set_literal_never_raises(tmp_path, seed):
    script = ("from honestsweep.identity import strategy_identity\n" + _SETS_MOD +
              "\nfor f in [s1, s3, s8, fz, tup, K.m, K.n]:\n    strategy_identity(f, source_cache={})\nprint('ok')\n")
    (tmp_path / "script.py").write_text(script)
    r = run_py(tmp_path / "script.py", cwd=tmp_path, PYTHONHASHSEED=seed)
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("seed", [0, 2, 7])
def test_pytest_run_with_set_literals_never_raises(tmp_path, seed):
    (tmp_path / "setsmod.py").write_text(_SETS_MOD)
    (tmp_path / "test_sets.py").write_text(
        "from honestsweep.identity import strategy_identity\nimport setsmod as m\n\n\n"
        "def test_all():\n    for f in [m.s1, m.s3, m.s8, m.fz, m.tup, m.K.m, m.K.n]:\n"
        "        strategy_identity(f, source_cache={})\n")
    r = run_py("-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", tmp_path, tmp_path / "test_sets.py",
               cwd=tmp_path, PYTHONHASHSEED=seed, PYTHONPATH=str(tmp_path))
    assert r.returncode == 0 and "1 passed" in r.stdout, r.stdout + r.stderr


def test_a_syntax_warning_in_the_source_is_not_an_edit(tmp_path):
    (tmp_path / "warnmod.py").write_text('import re\n\n\ndef rx(s):\n    return re.match("\\d+", s)\n')
    (tmp_path / "check.py").write_text(
        "import warnings, importlib\nwith warnings.catch_warnings():\n    warnings.simplefilter('ignore')\n"
        "    m = importlib.import_module('warnmod')\n"
        "from honestsweep.identity import strategy_identity\nwarnings.simplefilter('error')\n"
        "strategy_identity(m.rx, source_cache={})\nprint('ok')\n")
    r = run_py("-W", "error", tmp_path / "check.py", cwd=tmp_path, PYTHONPATH=str(tmp_path))
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


def test_every_method_of_a_class_is_checked(tmp_path):
    src = ("class C:\n    def first(self, x):\n        return x + 1\n\n    def second(self, x):\n"
           "        return x + 2\n\n\nobj = C()\n")
    mod = load(tmp_path, "cls_members", src)
    Path(mod.__file__).write_text(src.replace("x + 2", "x + 3"))  # only the second method changes
    with pytest.raises(StrategySourceError, match="edited after import"):
        strategy_identity(lambda d, o=mod.obj: o.first(d))
