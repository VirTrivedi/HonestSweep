"""Strategy variants used by the test_qa_* files (must live in a real module for getsource)."""
import numpy as np
import pandas as pd


def base(data, a, b=2):
    r = data["ret"]
    return r.rolling(a).mean().dropna() * b + 0.0001


def base_commented(data, a, b=2):
    """Docstring added."""
    # a comment
    r = data["ret"]

    return (
        r.rolling(a).mean().dropna() * b
        + 0.0001
    )   # trailing


def renamed_fn(data, a, b=2):
    r = data["ret"]
    return r.rolling(a).mean().dropna() * b + 0.0001


def _deco(f):
    return f


@_deco
def decorated(data, a, b=2):
    r = data["ret"]
    return r.rolling(a).mean().dropna() * b + 0.0001


def const_changed(data, a, b=2):
    r = data["ret"]
    return r.rolling(a).mean().dropna() * b + 0.0002


def logic_changed(data, a, b=2):
    r = data["ret"]
    return r.rolling(a).mean().dropna() * b - 0.0001


def arg_renamed(data, a, c=2):
    r = data["ret"]
    return r.rolling(a).mean().dropna() * c + 0.0001


def var_renamed(data, a, b=2):
    q = data["ret"]
    return q.rolling(a).mean().dropna() * b + 0.0001


def string_changed(data, a, b=2):
    r = data["ret"]
    return r.rolling(a).mean().dropna() * b + 0.0001 + 0 * len("x")


def helper(x):
    return x * 2


def helper_changed(x):
    return x * 3


def uses_helper(data, a):
    return helper(data["ret"]) * a


def nested_outer(data, a):
    def inner(x):
        return x * a

    return inner(data["ret"])


def nested_outer2(data, a):
    def inner(x):
        return x * a * 2

    return inner(data["ret"])


def good(data, a):
    return data["ret"] * (1 + a) + a * 1e-4


def good_b(data, a, b):
    return data["ret"] * (1 + a) + b * 1e-4


def fails_on_3(data, a):
    if a == 3:
        raise RuntimeError("boom")
    return data["ret"] * (1 + a) + a * 1e-4


def always_fails(data, a):
    raise ValueError("<script>alert(1)</script> & <b>x</b>")


def ret_nan(data, a):
    return data["ret"] * np.nan


def ret_inf(data, a):
    return data["ret"] * np.inf


def ret_empty(data, a):
    return data["ret"].iloc[:0]


def ret_const(data, a):
    return data["ret"] * 0 + 0.01


def ret_list(data, a):
    return list(data["ret"] * (1 + a))


def ret_np(data, a):
    return (data["ret"] * (1 + a)).values


def ret_df(data, a):
    return data[["ret"]]


def ret_str(data, a):
    return data["ret"].astype(str) + "x"


def ret_none(data, a):
    return None


def diff_index(data, a):
    return data["ret"].iloc[a:] * (1 + a / 10)


def disjoint_index(data, a):
    h = len(data) // 3
    return data["ret"].iloc[a * h:(a + 1) * h] * 2 + 1e-4


class Unpicklable(Exception):
    def __init__(self, fh):
        super().__init__("unpicklable")
        self.fh = fh


def raises_unpicklable(data, a):
    import threading
    raise Unpicklable(threading.Lock())


def make_data(n=300, seed=0, freq="B"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq=freq)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, n)}, index=idx)
