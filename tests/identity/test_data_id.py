"""Data identity (scheme d1): content-based and independent of datetime unit and dtype width."""
import numpy as np
import pandas as pd
import pytest

from honestsweep.errors import IdentityError
from honestsweep.identity import data_id

needs_units = pytest.mark.skipif(not hasattr(pd.DatetimeIndex([]), "as_unit"),
                                 reason="DatetimeIndex.as_unit needs pandas >= 2.0")


@needs_units
def test_datetime_unit_does_not_change_the_id():
    idx = pd.bdate_range("2020-01-01", periods=5)
    ns = pd.DataFrame({"r": range(5)}, index=idx.as_unit("ns"))
    us = pd.DataFrame({"r": range(5)}, index=idx.as_unit("us"))
    s = pd.DataFrame({"r": range(5)}, index=idx.as_unit("s"))
    assert data_id(ns) == data_id(us) == data_id(s)
    assert data_id(ns.r) == data_id(us.r)


@needs_units
def test_datetime_column_unit_and_tz_aware_columns():
    ts = pd.Series(pd.date_range("2020-01-01", periods=3, tz="UTC"))
    assert data_id(pd.DataFrame({"t": ts.dt.as_unit("ns")})) == data_id(pd.DataFrame({"t": ts.dt.as_unit("us")}))
    utc = pd.DataFrame({"v": [1, 2, 3]}, index=pd.date_range("2020-01-01", periods=3, tz="UTC"))
    ny = utc.tz_convert("America/New_York")
    assert data_id(utc) != data_id(ny)  # same instants, different zone: different data


def test_object_and_string_dtype_of_the_same_text_agree():
    a = pd.DataFrame({"s": pd.Series(["x", "y", None], dtype=object)})
    b = pd.DataFrame({"s": pd.Series(["x", "y", None], dtype="string")})
    assert data_id(a) == data_id(b)
    assert data_id(a) != data_id(pd.DataFrame({"s": ["x", "y", "z"]}))


def test_int_width_does_not_matter_but_int_vs_float_does():
    a = np.arange(5)
    assert data_id(a.astype("int32")) == data_id(a.astype("int64"))
    assert data_id(a) != data_id(a.astype(float))
    assert data_id(pd.Series(a, dtype="int8")) == data_id(pd.Series(a, dtype="int64"))


def test_negative_zero_and_nan_payload_are_canonical():
    assert data_id(np.array([0.0, 1.0])) == data_id(np.array([-0.0, 1.0]))
    weird_nan = np.array([1.0, np.nan]).view("<u8").copy()
    weird_nan[1] = 0x7FF8000000000123
    assert data_id(np.array([1.0, np.nan])) == data_id(weird_nan.view("<f8"))


def test_names_order_and_index_are_part_of_the_id():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert data_id(df) != data_id(df[["b", "a"]])
    assert data_id(df) != data_id(df.rename(columns={"a": "z"}))
    assert data_id(df) != data_id(df.set_axis([1, 2]))
    assert data_id(df) != data_id(df.rename_axis("i"))
    assert data_id(df["a"]) != data_id(df[["a"]])
    assert data_id(df["a"]) != data_id(df["a"].rename("z"))


def test_none_empty_and_containers():
    assert data_id(None) == "v1-none"
    assert data_id(pd.DataFrame()) != data_id(None)
    a, b = pd.Series([1.0]), pd.Series([2.0])
    assert data_id({"a": a, "b": b}) == data_id({"b": b, "a": a})
    assert data_id((a, b)) != data_id((b, a))


def test_scalars_lists_and_object_cells_of_dates_decimals_periods():
    import datetime
    import decimal

    assert data_id([1, 2, 3]) == data_id([1, 2, 3]) != data_id([1, 2, 4])
    assert data_id(1) != data_id(1.0)
    df = pd.DataFrame({"d": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
                       "x": [decimal.Decimal("1.5"), decimal.Decimal("2")]})
    assert data_id(df) == data_id(df.copy())
    assert data_id(df) != data_id(df.assign(x=[decimal.Decimal("1.5"), decimal.Decimal("3")]))
    p = pd.Series([1.0, 2.0], index=pd.period_range("2020-01", periods=2, freq="M"))
    assert data_id(p) != data_id(p.set_axis(pd.period_range("2020-02", periods=2, freq="M")))


def test_categorical_nullable_and_bool_columns():
    c1 = pd.DataFrame({"c": pd.Categorical(["x", "y", "x"])})
    c2 = pd.DataFrame({"c": pd.Categorical(["x", "y", "y"])})
    assert data_id(c1) == data_id(c1.copy()) and data_id(c1) != data_id(c2)
    n1 = pd.DataFrame({"n": pd.array([1, None, 3], dtype="Int64")})
    n2 = pd.DataFrame({"n": pd.array([1, 0, 3], dtype="Int64")})
    assert data_id(n1) != data_id(n2)
    assert data_id(pd.Series([True, False])) != data_id(pd.Series([1, 0]))


def test_does_not_mutate_and_reads_readonly_arrays():
    s = pd.Series(np.arange(10.0))
    before = s.copy()
    data_id(s)
    pd.testing.assert_series_equal(s, before)
    a = np.arange(6.0).reshape(2, 3)
    a.setflags(write=False)
    assert data_id(a) == data_id(a.copy())
    assert data_id(a) != data_id(a.reshape(3, 2))
    assert data_id(a.T) == data_id(np.ascontiguousarray(a.T))


def test_unsupported_inputs_raise_instead_of_using_repr():
    with pytest.raises(IdentityError, match="list"):
        data_id(pd.DataFrame({"a": [[1], [2]]}))
    with pytest.raises(IdentityError, match="not a supported data type"):
        data_id(object())
    with pytest.raises(IdentityError, match="supported data type"):
        data_id({1, 2})
    with pytest.raises(IdentityError):
        data_id(pd.DataFrame({"c": np.array([1 + 2j])}))


@needs_units
def test_timestamps_outside_the_nanosecond_range_use_microseconds():
    raw = np.array(["1500-01-01", "2020-01-01"], dtype="datetime64[s]")
    wide = pd.DatetimeIndex(raw).as_unit("s")
    same = pd.DatetimeIndex(raw).as_unit("us")
    assert data_id(pd.Series([1.0, 2.0], index=wide)) == data_id(pd.Series([1.0, 2.0], index=same))
    assert data_id(pd.Series([1.0, 2.0], index=wide)) != data_id(pd.Series([1.0, 2.0], index=pd.DatetimeIndex(raw + np.timedelta64(1, "D")).as_unit("s")))
