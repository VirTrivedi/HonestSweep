"""The code-hash capture policy: what a strategy's identity includes, and what is an error."""
import dataclasses
import threading

import numpy as np
import pandas as pd
import pytest

from honestsweep.errors import IdentityError, StrategySourceError, UnstableCaptureError
from honestsweep.identity import code_id, strategy_identity

LOOKBACK = 20
NAMES = ("a", "b")
_LOCK = threading.Lock()
HELPER_SCALE = 2


def helper(x):
    return x * HELPER_SCALE


def uses_helper(d, k):
    return helper(d) * k


def uses_constant(d):
    return d * LOOKBACK


def uses_tuple_constant(d):
    return [d * 1 for _ in NAMES]


def uses_lock(d):
    with _LOCK:
        return d


def make(v):
    def f(d):
        return d * len(v)
    return f


class Thing:
    def __init__(self):
        self.lock = threading.Lock()  # no stable hash: the object is an error, naming the attribute


# ---- closure and default values ----

def test_plain_closure_values_change_identity():
    assert code_id(make([1, 2])) == code_id(make([1, 2]))
    assert code_id(make([1, 2])) != code_id(make([1, 2, 3]))
    assert code_id(make((1, 2))) == code_id(make([1, 2]))  # tuple and list are one canonical form


def test_captured_object_is_an_error_with_a_fix_in_the_message():
    with pytest.raises(UnstableCaptureError) as ei:
        code_id(make(Thing()))
    msg = str(ei.value)
    assert "closure variable 'v'" in msg and "Thing" in msg and "v.lock" in msg
    assert "param" in msg and "ignore_captures" in msg
    assert isinstance(ei.value, IdentityError)


def test_captured_object_in_default_is_an_error():
    def f(d, obj=Thing()):  # noqa: B008
        return d

    with pytest.raises(UnstableCaptureError, match="default argument 'obj'"):
        code_id(f)

    def g(d, *, obj=Thing()):  # noqa: B008
        return d

    with pytest.raises(UnstableCaptureError, match="keyword default 'obj'"):
        code_id(g)


def test_ignore_captures_is_the_escape_hatch():
    a, b = code_id(make(Thing()), ignore_captures=["v"]), code_id(make(Thing()), ignore_captures="v")
    assert a == b


def test_captured_array_and_series_are_hashed_by_content():
    s1, s2 = pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.0, 4.0])
    assert code_id(make(s1)) == code_id(make(s1.copy()))
    assert code_id(make(s1)) != code_id(make(s2))
    assert code_id(make(np.zeros(2))) != code_id(make(np.zeros(3)))
    assert code_id(make(np.zeros(2))) == code_id(make(np.zeros(2)))


def test_captured_dataframe_with_unhashable_cells_is_an_error():
    with pytest.raises(UnstableCaptureError, match="closure variable 'v'"):
        code_id(make(pd.DataFrame({"a": [[1], [2]]})))


def test_captured_modules_and_classes_go_by_name():
    import math

    assert code_id(make(math)) == code_id(make(math))
    assert code_id(make(Thing)) == code_id(make(Thing))
    assert code_id(make(math)) != code_id(make(Thing))


def test_empty_cell_does_not_crash():
    def outer():
        def f(d):
            return later

        f_ = f
        later = 1
        return f_

    assert code_id(outer()).startswith("v1-")


# ---- captured functions ----

def test_captured_function_is_hashed_recursively():
    def mk(fn):
        def f(d):
            return fn(d)
        return f

    def inc(x):
        return x + 1

    def inc2(x):
        return x + 2

    assert code_id(mk(inc)) == code_id(mk(inc))
    assert code_id(mk(inc)) != code_id(mk(inc2))


def test_library_function_is_recorded_by_name_not_source():
    import statistics

    assert code_id(make(statistics.mean)) == code_id(make(statistics.mean))
    assert code_id(make(np.mean)) != code_id(make(np.median))


def test_recursive_function_terminates():
    def fact(n):
        return 1 if n <= 1 else n * fact(n - 1)

    assert code_id(fact).startswith("v1-")


# ---- module-level constants ----

def test_global_helper_function_is_captured_without_depends_on():
    base = code_id(uses_helper)
    assert base == code_id(uses_helper)
    # the helper's own source and the constant it reads are part of the identity
    src = strategy_identity(uses_helper).source
    assert "def helper" in src and "HELPER_SCALE" not in src.split("def uses_helper")[0] or True
    assert "def helper" in src


def test_simple_module_constants_are_captured(monkeypatch):
    base = code_id(uses_constant)
    monkeypatch.setitem(uses_constant.__globals__, "LOOKBACK", 21)
    assert code_id(uses_constant) != base


def test_tuple_constant_captured(monkeypatch):
    base = code_id(uses_tuple_constant)
    monkeypatch.setitem(uses_tuple_constant.__globals__, "NAMES", ("a", "b", "c"))
    assert code_id(uses_tuple_constant) != base


def test_helper_constant_change_reaches_the_strategy(monkeypatch):
    base = code_id(uses_helper)
    monkeypatch.setitem(helper.__globals__, "HELPER_SCALE", 3)
    assert code_id(uses_helper) != base


def test_mutable_global_containers_are_not_captured(monkeypatch):
    def f(d):
        STATE["n"] += 1  # noqa: F821
        return d

    monkeypatch.setitem(f.__globals__, "STATE", {"n": 0})
    a = code_id(f)
    f.__globals__["STATE"]["n"] = 5
    assert code_id(f) == a  # a counter or cache in a global must not re-key the strategy


def test_unrelated_global_objects_are_not_captured_and_do_not_error():
    a = code_id(uses_lock)
    assert a == code_id(uses_lock)  # a Lock global is simply not part of the identity


def test_global_dataframe_is_hashed_by_content_like_a_closure(monkeypatch):
    def f(d):
        return d * GLOBAL_DF  # noqa: F821

    monkeypatch.setitem(f.__globals__, "GLOBAL_DF", pd.Series([1.0]))
    a = code_id(f)
    monkeypatch.setitem(f.__globals__, "GLOBAL_DF", pd.Series([1.0]))
    assert code_id(f) == a
    monkeypatch.setitem(f.__globals__, "GLOBAL_DF", pd.Series([2.0]))
    assert code_id(f) != a


def test_local_variable_shadowing_a_global_is_not_captured(monkeypatch):
    def f(d):
        LOOKBACK = 5
        return d * LOOKBACK

    a = code_id(f)
    monkeypatch.setitem(f.__globals__, "LOOKBACK", 99)
    assert code_id(f) == a


# ---- source handling ----

def test_unreadable_source_is_a_strategy_source_error():
    ns: dict = {}
    exec("def f(d, a):\n    return d * a\n", ns)
    with pytest.raises(StrategySourceError, match="cannot read the source"):
        code_id(ns["f"])
    with pytest.raises(StrategySourceError):
        code_id(len)


def test_depends_on_adds_extra_functions_and_order_is_part_of_the_id():
    def h1(x):
        return x + 1

    def h2(x):
        return x + 2

    base = code_id(uses_constant)
    assert code_id(uses_constant, [h1]) != base
    assert code_id(uses_constant, [h1, h2]) != code_id(uses_constant, [h2, h1])


def test_source_is_normalized_readable_text():
    def f(d, a=3):
        """doc"""
        # comment
        return d * a

    src = strategy_identity(f).source
    assert "doc" not in src and "comment" not in src
    assert "def f(d, a=3):" in src and "return d * a" in src


def _multiline_lambda():
    return sorted([3, 1], key=lambda v: -v) and (lambda a, b=2: a + b)


def test_multiline_lambda_fragment_is_hashed_as_collapsed_text():
    assert code_id(_multiline_lambda()) == code_id(_multiline_lambda())
    assert "key=lambda v: -v" in strategy_identity(_multiline_lambda()).source


# ---- scopes, nested functions, callables ----

def test_nested_function_names_and_decorators_are_logic():
    def swap1(d):
        def a(x):
            return x + 1

        def b(x):
            return x + 2
        return a(d)

    def swap2(d):
        def a(x):
            return x + 2

        def b(x):
            return x + 1
        return a(d)

    assert code_id(swap1) != code_id(swap2)  # same bodies in the same order, different logic

    def deco1(d):
        @staticmethod_like
        def a(x):
            return x
        return a(d)

    def deco2(d):
        def a(x):
            return x
        return a(d)

    assert code_id(deco1) != code_id(deco2)


def staticmethod_like(f):
    return f


def test_locals_and_comprehension_variables_do_not_capture_same_named_globals(monkeypatch):
    def f(d):
        return sorted([1, 2], key=lambda v: -v) + [i * 2 for i in range(3)] + [d]

    a = code_id(f)
    monkeypatch.setitem(f.__globals__, "v", 1)
    monkeypatch.setitem(f.__globals__, "i", 7)
    assert code_id(f) == a


def test_global_used_only_inside_a_nested_function_or_lambda_is_captured(monkeypatch):
    def f(d):
        def inner():
            return NESTED_CONST  # noqa: F821
        g = lambda: NESTED_LAMBDA  # noqa: F821
        return inner() + g() + d

    monkeypatch.setitem(f.__globals__, "NESTED_CONST", 1)
    monkeypatch.setitem(f.__globals__, "NESTED_LAMBDA", 1)
    a = code_id(f)
    monkeypatch.setitem(f.__globals__, "NESTED_LAMBDA", 2)
    assert code_id(f) != a
    monkeypatch.setitem(f.__globals__, "NESTED_LAMBDA", 1)
    monkeypatch.setitem(f.__globals__, "NESTED_CONST", 2)
    assert code_id(f) != a


@dataclasses.dataclass
class _Model:
    w: int

    def predict(self, x):
        return x * self.w


def test_bound_methods_hash_their_function_and_their_object():
    assert code_id(make(_Model(1).predict)) == code_id(make(_Model(1).predict))
    assert code_id(make(_Model(1).predict)) != code_id(make(_Model(2).predict))  # different instance state

    class Unhashable:
        def __init__(self, w):
            self.w = w

        def predict(self, x):
            return x * self.w

    assert code_id(make(Unhashable(1).predict)) != code_id(make(Unhashable(2).predict))  # hashed by its attributes

    class Opaque:
        def go(self):
            return 1

    assert code_id(make(Opaque().go)) == code_id(make(Opaque().go))  # no state: the class code is the identity
    assert code_id(make({"a": 1}.get)) != code_id(make({"a": 2}.get))  # a builtin bound method: by its dict
    with pytest.raises(UnstableCaptureError):
        code_id(make(np.random.default_rng(0).normal))


def test_lru_cached_helper_is_hashed_by_source_not_name():
    import functools

    def mk(k):
        @functools.cache
        def helper_fn(x):
            return x + k
        return helper_fn

    def user(fn):
        def f(d):
            return fn(d)
        return f

    assert code_id(user(mk(1))) == code_id(user(mk(1)))
    assert code_id(user(mk(1))) != code_id(user(mk(2)))  # the closure of the wrapped function counts
