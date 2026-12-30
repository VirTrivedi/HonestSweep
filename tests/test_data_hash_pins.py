"""data_hash pins: values were computed on main before the zero-copy buffer change.

Existing ledgers store data_hash and cache_key, so these must never change silently.
"""
import numpy as np
import pandas as pd
import pytest

from honestsweep.hashing import data_hash


def _cases():
    idx = pd.bdate_range("2020-01-01", periods=50)
    r = np.arange(50, dtype="float64") ** 0.5
    return {
     "series_float_dt": pd.Series(r, index=idx),
     "series_named_int_index": pd.Series(np.arange(20), name="x"),
     "frame_float": pd.DataFrame({"a": r, "b": r[::-1]}, index=idx),
     "frame_mixed": pd.DataFrame({"s": ["a","b","c","a"]*5, "i": np.arange(20), "f": np.linspace(0,1,20)}),
     "frame_category": pd.DataFrame({"c": pd.Categorical(["x","y","z","x"]*5), "f": np.linspace(0,1,20)}),
     "multiindex": pd.DataFrame({"x": np.arange(6.0)}, index=pd.MultiIndex.from_product([["A","B"],[1,2,3]], names=["s","n"])),
     "frame_nan": pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan]*3}),
     "frame_nonunique_cols": pd.DataFrame(np.arange(6.0).reshape(3,2), columns=["a","a"]),
     "empty_frame": pd.DataFrame({"a": []}),
     "ndarray_f64": r, "ndarray_2d_i32": np.arange(12, dtype="int32").reshape(3,4),
     "ndarray_noncontig": np.arange(12.0).reshape(3,4).T, "ndarray_object": np.array(["a",1,None],dtype=object),
     "ndarray_dt64": np.arange(5).astype("datetime64[D]"), "ndarray_empty": np.array([], dtype="float32"),
     "ndarray_0d": np.array(3.5), "ndarray_bool": np.array([True, False, True]),
     "none": None, "list": [1,2,3],
    }


PINS = {
    "series_float_dt": "7204f110c2c81297",
    "series_named_int_index": "f0c67e36224b8d78",
    "frame_float": "1952e0fd63a01437",
    "frame_mixed": "2a6029ef7e26101d",
    "frame_category": "546deb76c076029a",
    "multiindex": "f0965039a5e4b938",
    "frame_nan": "70c07d566a88facb",
    "frame_nonunique_cols": "fffbe8ce3403b6de",
    "empty_frame": "0eb5b8d6f81bc677",
    "ndarray_f64": "0e4a0f986c0dd176",
    "ndarray_2d_i32": "45ac535effc6d022",
    "ndarray_noncontig": "de0330852a541484",
    "ndarray_object": "f908ef1e3a54c317",
    "ndarray_dt64": "89d54c0255a70652",
    "ndarray_empty": "425e0551ce51e012",
    "ndarray_0d": "8d6571b9c35036ab",
    "ndarray_bool": "eff74e0044842090",
    "none": "none",
    "list": "a36b1f2c3f84522d",
}


@pytest.mark.parametrize("name", sorted(PINS))
def test_data_hash_pinned(name):
    assert data_hash(_cases()[name]) == PINS[name]


def test_data_hash_does_not_mutate_input():
    s = pd.Series(np.arange(10.0))
    before = s.copy()
    data_hash(s)
    pd.testing.assert_series_equal(s, before)
    a = np.arange(6.0).reshape(2, 3)
    a.setflags(write=False)  # read-only arrays must hash too
    assert data_hash(a) == data_hash(a.copy())
