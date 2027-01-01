"""Fixed input corpus for the data-identity pins (scheme d1)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def data_cases() -> dict:
    idx = pd.bdate_range("2020-01-01", periods=50)
    r = np.arange(50, dtype="float64") ** 0.5
    return {
        "series_float_dt": pd.Series(r, index=idx),
        "series_named_int_index": pd.Series(np.arange(20), name="x"),
        "frame_float": pd.DataFrame({"a": r, "b": r[::-1]}, index=idx),
        "frame_mixed": pd.DataFrame({"s": ["a", "b", "c", "a"] * 5, "i": np.arange(20),
                                     "f": np.linspace(0, 1, 20)}),
        "frame_category": pd.DataFrame({"c": pd.Categorical(["x", "y", "z", "x"] * 5),
                                        "f": np.linspace(0, 1, 20)}),
        "multiindex": pd.DataFrame({"x": np.arange(6.0)}, index=pd.MultiIndex.from_product(
            [["A", "B"], [1, 2, 3]], names=["s", "n"])),
        "frame_nan": pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan] * 3}),
        "frame_nonunique_cols": pd.DataFrame(np.arange(6.0).reshape(3, 2), columns=["a", "a"]),
        "frame_bool_null_str": pd.DataFrame({"b": [True, False, True], "s": ["x", None, "z"]}),
        "frame_tz": pd.DataFrame({"v": [1.0, 2.0, 3.0]}, index=pd.date_range(
            "2021-03-01", periods=3, freq="D", tz="America/New_York")),
        "frame_nullable_int": pd.DataFrame({"n": pd.array([1, None, 3], dtype="Int64")}),
        "empty_frame": pd.DataFrame({"a": []}),
        "ndarray_f64": r,
        "ndarray_2d_i32": np.arange(12, dtype="int32").reshape(3, 4),
        "ndarray_noncontig": np.arange(12.0).reshape(3, 4).T,
        "ndarray_object": np.array(["a", 1, None], dtype=object),
        "ndarray_dt64": np.arange(5).astype("datetime64[D]"),
        "ndarray_empty": np.array([], dtype="float32"),
        "ndarray_0d": np.array(3.5),
        "ndarray_bool": np.array([True, False, True]),
        "none": None,
        "tuple_of_frames": (pd.Series([1.0, 2.0]), pd.Series([3.0])),
        "dict_of_arrays": {"x": np.arange(3.0), "y": np.arange(2)},
    }
