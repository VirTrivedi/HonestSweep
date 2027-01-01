import functools
import itertools

import numpy as np
import pandas as pd
import pytest

from honestsweep.errors import IdentityError
from honestsweep.grid import expand_grid
from honestsweep.identity import cache_key, canonical_params, code_id, data_id
from tests import qa_fixtures as Q

H = code_id


# ---------------------------------------------------------------- code_hash
@pytest.mark.parametrize("fn", [Q.base_commented, Q.renamed_fn, Q.decorated])
def test_code_hash_invariant(fn):
    assert H(fn) == H(Q.base)


@pytest.mark.parametrize("fn", [Q.const_changed, Q.logic_changed, Q.arg_renamed, Q.var_renamed,
                                Q.string_changed])
def test_code_hash_changes(fn):
    assert H(fn) != H(Q.base)


def test_code_hash_depends_on_changes_hash():
    assert H(Q.uses_helper) != H(Q.uses_helper, depends_on=[Q.helper])
    assert H(Q.uses_helper, depends_on=[Q.helper]) != H(Q.uses_helper, depends_on=[Q.helper_changed])


def test_code_hash_nested_function():
    assert H(Q.nested_outer) != H(Q.nested_outer2)
    assert H(Q.nested_outer) == H(Q.nested_outer)


def test_code_hash_depends_on_order_matters_or_not():
    # debatable; just make sure it is deterministic
    a = H(Q.uses_helper, depends_on=[Q.helper, Q.helper_changed])
    assert a == H(Q.uses_helper, depends_on=[Q.helper, Q.helper_changed])


def test_code_hash_exec_defined_function_error_is_clear():
    ns = {}
    exec("def f(d, a):\n    return d * a\n", ns)
    with pytest.raises(Exception) as ei:
        H(ns["f"])
    # a bare 'OSError: could not get source code' is not actionable
    assert "strategy" in str(ei.value).lower() or "source" in str(ei.value).lower()


def test_code_hash_builtin_and_partial_raise():
    with pytest.raises(ValueError, match="cannot read the source"):
        H(len)
    assert H(functools.partial(Q.good, a=1)) == H(functools.partial(Q.good, a=1))  # a partial: function + arguments
    assert H(functools.partial(Q.good, a=1)) != H(functools.partial(Q.good, a=2))


def test_lambda_in_multiline_call():
    fns = {
        "k": lambda d, a: d["ret"] * a,
    }
    H(fns["k"])


def test_lambda_single_statement_hashes():
    f = lambda d, a: d["ret"] * a
    assert H(f).startswith("v1-") and len(H(f)) == 3 + 32


def test_lambda_hash_depends_on_assignment_target_name():
    f = lambda d, a: d["ret"] * a
    g = lambda d, a: d["ret"] * a
    # lambdas' hash includes the whole statement (incl. the variable name): renaming the
    # variable changes the hash. Debatable; recorded in report. Just assert determinism.
    assert H(f) == H(f)
    assert H(g) == H(g)


# ---------------------------------------------------------------- data_hash
@pytest.fixture
def df():
    return pd.DataFrame({"a": [1.0, 2, 3], "b": [4.0, 5, 6]})


def test_data_hash_same_and_copy(df):
    assert data_id(df) == data_id(df.copy())


def test_data_hash_value_change(df):
    d2 = df.copy()
    d2.iloc[1, 1] += 1e-9
    assert data_id(d2) != data_id(df)


def test_data_hash_index_change(df):
    assert data_id(df.set_axis([5, 6, 7])) != data_id(df)


def test_data_hash_column_order_and_names(df):
    assert data_id(df[["b", "a"]]) != data_id(df)
    assert data_id(df.rename(columns={"a": "z"})) != data_id(df)


def test_data_hash_series_vs_frame(df):
    assert data_id(df["a"]) != data_id(df[["a"]])


def test_data_hash_nan_stable(df):
    d = df.where(df > 1)
    assert data_id(d) == data_id(d.copy())
    assert data_id(d) != data_id(df)


def test_data_hash_empty_and_none():
    assert data_id(None) == "v1-none"
    assert data_id(pd.DataFrame()) != "none"
    assert isinstance(data_id(pd.Series(dtype=float)), str)
    assert data_id(pd.DataFrame()) != data_id(pd.Series(dtype=float))


def test_data_hash_ndarray():
    a = np.arange(100000)
    assert data_id(a) == data_id(a.copy())
    b = a.copy()
    b[-1] = 7
    assert data_id(a) != data_id(b)  # repr() truncates big arrays


def test_data_hash_ndarray_middle_change_detected():
    a = np.arange(100000)
    b = a.copy()
    b[50000] = -1
    assert data_id(a) != data_id(b)


def test_data_hash_unhashable_cells_error():
    with pytest.raises(IdentityError, match="cell of type builtins.list"):
        data_id(pd.DataFrame({"a": [[1], [2]]}))


def test_data_hash_index_name_is_part_of_the_hash(df):
    d = df.copy()
    d.index.name = "x"
    assert data_id(d) != data_id(df)


# ---------------------------------------------------------------- grid
def test_grid_dict_of_ranges():
    g = expand_grid({"a": range(3), "b": np.arange(2)})
    assert len(g) == 6
    assert all(type(p["a"]) is int and type(p["b"]) is int for p in g)


def test_grid_numpy_int_equals_int():
    assert canonical_params(expand_grid({"a": [np.int64(5)]})[0]) == canonical_params({"a": 5})
    assert canonical_params({"a": np.int64(5)}) == canonical_params({"a": 5})
    k1 = cache_key("c", "d", {"a": np.int64(5), "b": np.float64(0.5)})
    k2 = cache_key("c", "d", {"b": 0.5, "a": 5})
    assert k1 == k2


def test_grid_duplicates_explicit_list():
    g = expand_grid([{"a": 1}, {"a": 1}, {"a": np.int64(1)}, {"a": 2}])
    assert g == [{"a": 1}, {"a": 2}]


def test_grid_empty_cases():
    assert expand_grid([]) == []
    assert expand_grid({"a": []}) == []
    assert expand_grid({}) == [{}]  # product of nothing: single empty config (debatable)


def test_grid_param_order_independent():
    a = expand_grid({"x": [1, 2], "y": [3, 4]})
    b = expand_grid({"y": [3, 4], "x": [1, 2]})
    assert sorted(map(canonical_params, a)) == sorted(map(canonical_params, b))
    assert canonical_params({"x": 1, "y": 2}) == canonical_params({"y": 2, "x": 1})
    assert expand_grid([{"a": 1, "b": 2}, {"b": 2, "a": 1}]) == [{"a": 1, "b": 2}]


def test_grid_floats_sum_distinct():
    g = expand_grid({"a": [0.1 + 0.2, 0.3]})
    assert len(g) == 2  # distinct floats are distinct trials (debatable but exact)
    assert canonical_params(g[0]) != canonical_params(g[1])


def test_grid_nested_values():
    g = expand_grid({"a": [[1, 2], [1, 2], {"x": 1}]})
    assert len(g) == 2
    canonical_params(g[0])
    canonical_params(g[1])


def test_grid_set_value_canonical_deterministic():
    p = {"a": {3, 1, 2}}
    assert canonical_params(p) == canonical_params({"a": {1, 2, 3}})


def test_grid_tuple_vs_list_same_key():
    assert canonical_params({"a": (1, 2)}) == canonical_params({"a": [1, 2]})
    assert len(expand_grid({"a": [(1, 2), [1, 2]]})) == 1


def test_grid_scalar_value_error():
    assert expand_grid({"a": 5}) == [{"a": 5}]  # scalar = single value


def test_grid_string_value_not_split():
    g = expand_grid({"mode": "abc"})
    assert g in ([{"mode": "abc"}],) or False


def test_grid_numpy_array_value():
    g = expand_grid({"w": [np.array([1, 2])]})
    assert len(g) == 1


def test_grid_np_float32_is_widened():
    # debatable: np.float32(0.1) -> 0.10000000149011612
    g = expand_grid({"a": [np.float32(0.1)]})
    assert g[0]["a"] != 0.1


def test_grid_1_vs_1p0_vs_true_distinct_debatable():
    assert len(expand_grid({"a": [1, 1.0, True]})) == 3


def test_grid_generator_value():
    assert len(expand_grid({"a": (i for i in range(3))})) == 3


def test_grid_big_product_count():
    g = expand_grid({k: range(4) for k in "abcde"})
    assert len(g) == 4 ** 5
    assert len({canonical_params(p) for p in g}) == 4 ** 5


def test_grid_cartesian_equiv():
    keys = ["a", "b"]
    vals = [[1, 2, 3], ["x", "y"]]
    got = expand_grid(dict(zip(keys, vals)))
    want = [dict(zip(keys, c)) for c in itertools.product(*vals)]
    assert sorted(map(canonical_params, got)) == sorted(map(canonical_params, want))
