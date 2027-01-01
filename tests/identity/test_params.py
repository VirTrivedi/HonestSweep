"""Params scheme p1: pinned canonical text, and the types that are refused."""
import dataclasses
import datetime
import decimal
import enum
import pathlib
import textwrap

import numpy as np
import pandas as pd
import pytest

from honestsweep.errors import IdentityError, UnstableParamError
from honestsweep.grid import expand_grid
from honestsweep.identity import cache_key, canonical_params
from tests.helpers.subprocess import run_py


class Color(enum.Enum):
    RED = 1


class Level(enum.IntEnum):
    LOW = 1


@dataclasses.dataclass
class DC:
    a: int = 1
    b: tuple = (1, 2)


class Plain:
    pass


# fixed inputs and the exact text p1 must produce; changing any of these is a scheme bump
PINS = [
    ({"lookback": 5, "mult": 1.5, "name": "a", "flag": True, "n": None},
     '{"flag":true,"lookback":5,"mult":1.5,"n":null,"name":"a"}'),
    ({"a": [1, (2, 3), {"x": [4.5]}], "b": {"k": "v"}}, '{"a":[1,[2,3],{"x":[4.5]}],"b":{"k":"v"}}'),
    ({"t": (1, 2)}, '{"t":[1,2]}'),
    ({"s": {8, 1, 3}}, '{"s":{"$set":[1,3,8]}}'),
    ({"s": frozenset({"b", "a"})}, '{"s":{"$set":["a","b"]}}'),
    ({"s": {("b", 1), ("a", 2)}}, '{"s":{"$set":[["a",2],["b",1]]}}'),
    ({"c": Color.RED}, '{"c":{"$enum":"tests.identity.test_params.Color.RED"}}'),
    ({"c": Level.LOW}, '{"c":{"$enum":"tests.identity.test_params.Level.LOW"}}'),
    ({"d": DC()},
     '{"d":{"$dataclass":"tests.identity.test_params.DC","fields":{"a":1,"b":[1,2]}}}'),
    ({"d": datetime.date(2020, 1, 2), "t": datetime.datetime(2020, 1, 2, 3)},
     '{"d":{"$date":"2020-01-02"},"t":{"$datetime":"2020-01-02T03:00:00"}}'),
    ({"t": datetime.datetime(2020, 1, 2, 3, tzinfo=datetime.timezone(datetime.timedelta(hours=2)))},
     '{"t":{"$datetime":"2020-01-02T01:00:00Z"}}'),
    ({"t": pd.Timestamp("2020-01-01")}, '{"t":{"$datetime":"2020-01-01T00:00:00"}}'),
    ({"d": decimal.Decimal("1.5")}, '{"d":{"$decimal":"1.5"}}'),
    ({"p": pathlib.PurePosixPath("a/b"), "w": pathlib.PureWindowsPath("a\\b")},
     '{"p":{"$path":"a/b"},"w":{"$path":"a/b"}}'),
    ({"x": float("nan"), "y": float("inf"), "z": -float("inf")},
     '{"x":{"$f":"nan"},"y":{"$f":"inf"},"z":{"$f":"-inf"}}'),
    ({"i": 1, "f": 1.0, "b": True}, '{"b":true,"f":1.0,"i":1}'),
    ({"z": -0.0}, '{"z":0.0}'),
    ({"n": np.int64(3), "f": np.float64(0.5), "b": np.bool_(True), "a": np.array([1, 2])},
     '{"a":[1,2],"b":true,"f":0.5,"n":3}'),
    ({"u": "é"}, '{"u":"\\u00e9"}'),
    ({"b": b"\x01\xff"}, '{"b":{"$bytes":"01ff"}}'),
]


@pytest.mark.parametrize("params,expected", PINS)
def test_canonical_params_pinned(params, expected):
    assert canonical_params(params) == expected


def test_pinned_cache_key():
    assert cache_key("v1-abc", "v1-def", {"lookback": 5, "mult": 1.5}) == (
        "v1-3a72f08b12264fa22d9f8846f5890dd910260eb74c1b2805c92efa80b76557c6")


def test_path_is_os_independent():
    assert canonical_params({"p": pathlib.PurePosixPath("C:/data/x")}) == canonical_params(
        {"p": pathlib.PureWindowsPath("C:/data/x")})


def test_int_float_bool_are_distinct_trials():
    assert len({canonical_params({"a": v}) for v in (1, 1.0, True)}) == 3
    assert len(expand_grid({"a": [1, 1.0, True]})) == 3


def test_tuple_and_list_are_the_same_trial():
    assert canonical_params({"a": (1, 2)}) == canonical_params({"a": [1, 2]})
    assert len(expand_grid({"a": [(1, 2), [1, 2]]})) == 1


def test_set_and_list_are_different_trials():
    assert canonical_params({"a": {1, 2}}) != canonical_params({"a": [1, 2]})


def test_dict_order_and_numpy_scalars_do_not_matter():
    assert canonical_params({"b": 1, "a": np.float64(0.5)}) == canonical_params({"a": 0.5, "b": np.int64(1)})


@pytest.mark.parametrize("bad, path", [
    (Plain(), "'m'"),
    (lambda x: x, "'m'"),
    (len, "'m'"),
    (int, "'m'"),
    ([1, Plain()], r"'m'\[1\]"),
    ({"k": (1, Plain())}, r"'m'\['k'\]\[1\]"),
    ({1: "x"}, "used as a dict key"),
    (np.array([object()], dtype=object), "dtype object"),
    (pd.DataFrame({"a": [1]}), "pandas"),
    ({"x": {Plain()}}, "'m'\\['x'\\]"),
])
def test_unsupported_values_raise_naming_param_path_and_type(bad, path):
    with pytest.raises(UnstableParamError, match=path) as ei:
        canonical_params({"m": bad})
    assert "stable canonical form" in str(ei.value)
    assert isinstance(ei.value, IdentityError) and isinstance(ei.value, ValueError)


def test_error_names_the_type():
    with pytest.raises(UnstableParamError, match=r"tests\.identity\.test_params\.Plain"):
        canonical_params({"model": Plain()})


def test_dataclass_holding_an_object_raises():
    @dataclasses.dataclass
    class Holder:
        o: object
    with pytest.raises(UnstableParamError, match=r"'h'\.o"):
        canonical_params({"h": Holder(Plain())})


def test_non_string_param_name_and_non_dict():
    with pytest.raises(UnstableParamError, match="names must be str"):
        canonical_params({1: 2})
    with pytest.raises(UnstableParamError, match="must be a dict"):
        canonical_params([("a", 1)])


def test_cyclic_value_is_rejected_not_recursed():
    a: list = []
    a.append(a)
    with pytest.raises(UnstableParamError, match="too deeply or cyclic"):
        canonical_params({"a": a})


def test_grid_expansion_uses_the_same_function_and_fails_before_any_trial():
    with pytest.raises(UnstableParamError, match="param 'model'"):
        expand_grid({"model": [Plain()], "lookback": [5]})
    with pytest.raises(UnstableParamError, match=r"param 'cfg'\['k'\]\[1\]"):
        expand_grid([{"cfg": {"k": [1, Plain()]}}])
    g = expand_grid({"a": [np.int64(1), 1], "b": [0.5]})
    assert [canonical_params(p) for p in g] == ['{"a":1,"b":0.5}']


def test_same_text_across_processes_with_string_sets():
    code = """
        from honestsweep.identity import cache_key
        print(cache_key("v1-c", "v1-d", {"syms": {"AAPL", "MSFT", "GOOG", "XOM"}, "n": 3}))
    """
    outs = {run_py("-s", "-c", textwrap.dedent(code), check=True, PYTHONHASHSEED=seed).stdout.strip()
            for seed in (1, 2, 3, 12345)}
    assert len(outs) == 1
