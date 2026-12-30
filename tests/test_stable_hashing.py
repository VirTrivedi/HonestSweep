"""Pinned hashes (computed on 0.1.0 main, before the phantom-trial fix) and unstable-repr handling."""
import dataclasses
import datetime
import decimal
import enum
import os
import pathlib
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.grid import expand_grid
from honestsweep.hashing import cache_key, canonical_params, code_hash


class Color(enum.Enum):
    RED = 1


@dataclasses.dataclass
class DC:
    a: int = 1


class Plain:
    pass


class Stable:
    def __repr__(self):
        return "Stable()"


# ---- pins: these literals were computed on main before the change; they must never move ----

PARAM_PINS = [
    ({"lookback": 5, "mult": 1.5, "name": "a", "flag": True, "n": None},
     '{"flag": true, "lookback": 5, "mult": 1.5, "n": null, "name": "a"}'),
    ({"a": [1, (2, 3), {"x": [4.5]}], "b": {"k": "v"}}, '{"a": [1, [2, 3], {"x": [4.5]}], "b": {"k": "v"}}'),
    ({"s": {8, 1, 3}}, '{"s": [8, 1, 3]}'),
    ({"t": (1, 2)}, '{"t": [1, 2]}'),
    ({"c": Color.RED}, '{"c": "<Color.RED: 1>"}'),
    ({"d": DC()}, '{"d": "DC(a=1)"}'),
    ({"d": datetime.date(2020, 1, 2), "t": datetime.datetime(2020, 1, 2, 3)},
     '{"d": "datetime.date(2020, 1, 2)", "t": "datetime.datetime(2020, 1, 2, 3, 0)"}'),
    ({"d": decimal.Decimal("1.5")}, '{"d": "Decimal(\'1.5\')"}'),
    ({"c": int}, '{"c": "<class \'int\'>"}'),
    ({"f": frozenset({1, 2})}, '{"f": "frozenset({1, 2})"}'),
    ({"t": pd.Timestamp("2020-01-01")}, '{"t": "Timestamp(\'2020-01-01 00:00:00\')"}'),
]


@pytest.mark.parametrize("params,expected", PARAM_PINS)
def test_canonical_params_pinned(params, expected):
    assert canonical_params(params) == expected


# repr(pathlib.Path) differs per OS, so the Path pin is per platform.
@pytest.mark.skipif(sys.platform == "win32", reason="PosixPath repr; Windows has its own pin below")
def test_path_param_pinned_posix():
    assert canonical_params({"p": pathlib.Path("a/b")}) == '{"p": "PosixPath(\'a/b\')"}'


@pytest.mark.skipif(sys.platform != "win32", reason="WindowsPath repr only exists on Windows")
def test_path_param_pinned_windows():
    assert canonical_params({"p": pathlib.Path("a/b")}) == '{"p": "WindowsPath(\'a/b\')"}'


def test_numpy_grid_values_pinned():
    p = expand_grid({"a": np.array([1, 2]), "b": [np.float64(0.5)]})[0]
    assert canonical_params(p) == '{"a": 1, "b": 0.5}'


def test_cache_key_pinned():
    assert cache_key("abc", "def", {"lookback": 5, "mult": 1.5}) == (
        "43bb448f1706f2cd46e29eb3e32fe2edfd5f7a2bfa07061ec3aa57c60fc7b144")


def strat_plain(data, lookback, mult=1.0):
    """doc"""
    return data * lookback * mult


def make(n, tag="x"):
    def inner(data, w):
        return data * n * w
    return inner


def helper(x):
    return x + 1


def with_default(data, w, k=3, *, z=2.5):
    return data * k * z


# ast.dump output differs between Python minor versions, so the code-hash pins are for 3.13.
@pytest.mark.skipif(sys.version_info[:2] != (3, 13), reason="code hash pins computed on Python 3.13")
def test_code_hash_pinned():
    assert code_hash(strat_plain) == "9a6a0629360c2467"
    assert code_hash(make(5)) == "3e5f2c68683c30c7"
    assert code_hash(make(7, tag="y")) == "ad7572609ada975f"
    assert code_hash(with_default) == "459c77f7ab415f8b"
    assert code_hash(strat_plain, [helper]) == "8f3f9d360207077a"


def test_closure_over_unhashable_object_is_stable_and_unchanged():
    # Non-plain closure values hash as null (unchanged behavior): no phantom trials from them.
    assert code_hash(make(Plain())) == code_hash(make(Plain()))
    assert code_hash(make(None)) == code_hash(make(Plain()))


# ---- unstable reprs raise ----

def test_object_grid_value_raises_naming_param():
    with pytest.raises(ValueError, match=r"param 'model'.*memory address.*stable"):
        expand_grid({"model": [Plain()], "lookback": [5]})


def test_nested_and_explicit_list_raise_with_path():
    with pytest.raises(ValueError, match=r"param 'cfg'\['k'\]\[1\]"):
        expand_grid([{"cfg": {"k": [1, Plain()]}}])
    with pytest.raises(ValueError, match=r"param 'x'\[0\]"):
        expand_grid({"x": [(Plain(), 1)]})


def test_function_and_lambda_values_raise():
    with pytest.raises(ValueError, match="param 'f'"):
        expand_grid({"f": [helper]})
    with pytest.raises(ValueError, match="param 'f'"):
        expand_grid({"f": [lambda x: x]})


def test_dataclass_holding_object_raises():
    @dataclasses.dataclass
    class Holder:
        o: object
    with pytest.raises(ValueError, match="param 'h'"):
        expand_grid({"h": [Holder(Plain())]})


def test_class_with_stable_repr_ok():
    out = expand_grid({"m": [Stable()]})
    assert canonical_params(out[0]) == '{"m": "Stable()"}'


@pytest.mark.parametrize("v", [Color.RED, DC(), pathlib.Path("x"), datetime.date(2020, 1, 1),
                               decimal.Decimal(2), int, np.float64(1.5), np.int64(3),
                               pd.Timestamp("2020-01-01"), "s", 1, 2.5, None, (1, 2), frozenset({1})])
def test_common_stable_types_accepted(v):
    expand_grid({"v": [v]})


def test_study_run_raises_before_any_trial(tmp_path):
    data = pd.DataFrame({"ret": np.zeros(30)}, index=pd.bdate_range("2020-01-01", periods=30))
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(lambda d, model: d["ret"])
    with pytest.raises(ValueError, match="param 'model'"):
        s.run({"model": [Plain()]}, n_jobs=1, progress=False)
    assert len(s.trials()) == 0


# ---- sets of strings are order-stable ----

def test_set_of_strings_sorted():
    assert canonical_params({"s": {"b", "a", "c"}}) == '{"s": ["a", "b", "c"]}'
    assert canonical_params({"s": frozenset({"b", "a"})}) == '{"s": ["a", "b"]}'
    assert canonical_params({"s": {("b", 1), ("a", 2)}}) == '{"s": [["a", 2], ["b", 1]]}'


# ---- across processes ----

def _run_py(code, seed):
    env = {**os.environ, "PYTHONHASHSEED": str(seed)}
    return subprocess.run([sys.executable, "-I", "-c", textwrap.dedent(code)], env=env,
                          capture_output=True, text=True, check=True).stdout.strip()


def test_cache_key_same_across_processes_with_string_sets():
    code = """
        from honestsweep.hashing import cache_key
        print(cache_key("c", "d", {"syms": {"AAPL", "MSFT", "GOOG", "XOM"}, "n": 3}))
    """
    assert len({_run_py(code, s) for s in (1, 2, 3, 12345)}) == 1


def test_second_process_hits_cache(tmp_path):
    script = tmp_path / "sweep.py"
    script.write_text(textwrap.dedent(f"""
        import sys, numpy as np, pandas as pd, honestsweep as hs
        data = pd.DataFrame({{"ret": np.random.default_rng(0).normal(0, .01, 60)}},
                            index=pd.bdate_range("2020-01-01", periods=60))
        s = hs.Study("t", data=data, root={str(tmp_path / "study")!r})
        @s.strategy
        def strat(d, syms, k):
            return d["ret"] * k
        s.run({{"syms": [{{"b", "a"}}, {{"x", "y", "z"}}], "k": [1, 2]}}, n_jobs=1, progress=False)
        print(len(s.trials()))
    """))
    outs = []
    for seed in (1, 99):
        env = {**os.environ, "PYTHONHASHSEED": str(seed)}
        outs.append(subprocess.run([sys.executable, str(script)], env=env, capture_output=True,
                                   text=True, check=True, cwd=tmp_path).stdout.strip().splitlines()[-1])
    assert outs == ["4", "4"]  # second process added no phantom trials
