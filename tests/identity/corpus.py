# ruff: noqa: B006, F821, F841, RUF013, PLR0133, UP037, UP028, TRY203, RUF100, E731, E501, RUF012
"""The code-hash corpus: 81 functions on 3.13 (the original 65 plus wrapper, class and global cases) covering the constructs that made ``ast.dump`` and bytecode
differ across Python versions (moved from benchmarks/code_hash_cross_python.py).

Editing ANY function below, including whitespace, changes its pinned digest in
tests/identity/pins.py. The corpus is pinned, not regenerated, on purpose.
"""
from __future__ import annotations

import collections
import dataclasses
import enum
import os
import tempfile
from functools import cache, wraps
from typing import NamedTuple, TypedDict

import numpy as np

GLOBAL_THRESHOLD = 0.5
LOOKBACK = 20


def deco(f):
    @wraps(f)
    def inner(*a, **k):
        return f(*a, **k)
    return inner


def helper(x):
    return x * 2


def plain_sma(df, window=20):
    return df["close"].rolling(window).mean()


def plain_docstring(df, window=20):
    """Docstring is stripped before hashing."""
    # comment is dropped by the parser
    return df["close"].rolling(window).mean()


def plain_returns_tuple(df, a=1, b=2):
    s = df["close"]
    return s.shift(a), s.shift(b)


def plain_if_else(df, thr=0.0):
    r = df["close"].pct_change()
    if r.iloc[-1] > thr:
        return 1
    elif r.iloc[-1] < -thr:
        return -1
    else:
        return 0


def plain_loop(df, n=3):
    total = 0
    for i in range(n):
        total += df["close"].iloc[i]
    while total > 100:
        total -= 10
    return total


def plain_try(df, n=3):
    try:
        v = df["close"].iloc[n]
    except (KeyError, IndexError) as e:
        raise ValueError("bad") from e
    finally:
        pass
    return v


def plain_with(df, path="x"):
    with open(path) as f, open(path) as g:
        return f.read() + g.read()


def plain_assert_del(df, n=1):
    assert n > 0, "n must be positive"
    x = [1, 2, 3]
    del x[0]
    return x


def plain_numbers(df, n=1):
    return 0x10 + 0b11 + 1_000 + 1e3 + 2j + 3.14 + n


def plain_strings(df, n=1):
    return "a" "b" + 'c' + b"d".decode() + r"\n" + "\u00e9"


def plain_ops(df, n=1):
    a = -n ** 2 // 3 % 4 << 1 >> 1 & 3 | 4 ^ 5
    b = not (n and n or n)
    c = 1 < n <= 3 != 4
    d = n if n else -n
    e = ~n
    return a, b, c, d, e


def plain_subscripts(df, n=1):
    x = list(range(10))
    return x[1:], x[:n], x[::2], x[1:n:2], x[-1], df.iloc[:, 0]


def plain_global_ref(df, window=LOOKBACK):
    return df["close"].rolling(window).mean() > GLOBAL_THRESHOLD


def plain_calls_helper(df, n=1):
    return helper(n) + helper(helper(n))


def aug_ann_assign(df, n: int = 1) -> float:
    x: int = n
    x += 1
    y: float
    y = 2.0
    return x + y


def hints_complex(df: "pd.DataFrame", n: int | None = None, *tags: str, flag: bool = False,
                  **opts: dict[str, int]) -> list[float] | None:
    return None


def hints_generic_old(df, n: list[int] = None) -> dict[str, list[tuple[int, ...]]]:
    return {}


def star_args(df, *args, **kwargs):
    return len(args) + len(kwargs)


def pos_only_kw_only(df, a, /, b=2, *, c=3, d):
    return a + b + c + d


def star_unpack_calls(df, *args, **kwargs):
    xs = [*args, 1]
    d = {**kwargs, "k": 1}
    return max(*xs, **d), print(*args, sep="")


def default_mutable(df, weights=(0.2, 0.3), names=["a", "b"], cfg={"k": 1}):
    return weights, names, cfg


def kwdefaults(df, *, fast=5, slow=20):
    return fast - slow


def fstring_simple(df, n=1):
    return f"window={n}"


def fstring_spec_conv(df, n=1.23456, name="x"):
    return f"{n:.2f} {name!r} {name!s:>10} {n=}"


def fstring_nested(df, n=1, w=5):
    return f"{n:{w}.{w}} and {'inner'} and {f'{n}'}"


def fstring_in_call(df, n=1):
    return "".join(f"{i}," for i in range(n))


def walrus(df, n=3):
    if (m := df["close"].mean()) > n:
        return m
    return [y for x in range(n) if (y := x * 2) > 1]


def match_literal(df, mode="a"):
    match mode:
        case "a":
            return 1
        case "b" | "c":
            return 2
        case _:
            return 0


def match_structural(df, cmd=(1, 2)):
    match cmd:
        case (x, y) if x > y:
            return x
        case [x, *rest]:
            return len(rest)
        case {"k": v, **others}:
            return v
        case Point(x=0, y=0):
            return 0
        case str() as s:
            return s
        case None:
            return None
    return -1


def comp_list(df, n=5):
    return [x * 2 for x in range(n) if x % 2 == 0]


def comp_nested(df, n=5):
    return {k: [j for j in range(k)] for k in range(n)}, {x for x in range(n)}, \
        sum(x for x in range(n))


def comp_multi_for(df, n=3):
    return [(i, j) for i in range(n) for j in range(i) if i != j]


def lambda_inline(df, n=3):
    f = lambda x, y=2: x + y + n  
    return f(1)


def lambda_sorted(df, n=3):
    return sorted(range(n), key=lambda v: -v)


def lambda_default_arg(df, n=3):
    fs = [lambda x, i=i: x + i for i in range(n)]
    return fs[0](1)


def nested_def(df, n=3):
    def inner(x):
        return x + n
    return inner(1)


def nested_def_nonlocal(df, n=3):
    count = 0

    def bump():
        nonlocal count
        count += 1
    bump()
    return count


def nested_class(df, n=3):
    class Box:
        """doc"""
        x = n

        def get(self):
            return self.x
    return Box().get()


def uses_global_stmt(df, n=3):
    global GLOBAL_THRESHOLD
    GLOBAL_THRESHOLD = n
    return GLOBAL_THRESHOLD


def generator_fn(df, n=3):
    for i in range(n):
        yield i
    yield from range(n)


def decorated_inner(df, n=3):
    @deco
    def inner(x):
        return x
    return inner(n)


def decorated_with_args(df, n=3):
    @functools_cache(maxsize=None)
    def inner(x):
        return x
    return inner(n)


def functools_cache(maxsize=None):
    def d(f):
        return f
    return d


@deco
def decorated_top(df, n=3):
    return n


@deco
@deco
def decorated_stacked(df, n=3):
    return n


def raise_bare(df, n=3):
    try:
        return 1 / n
    except ZeroDivisionError:
        raise


def slicing_attr_chain(df, n=3):
    return df.groupby("a").agg({"b": "sum"}).reset_index().iloc[-n:]["b"].values[0]


def ellipsis_none_bool(df, n=3):
    x = ...
    return x, None, True, False


def starred_assign(df, n=3):
    first, *rest = range(n)
    (a, b), c = (1, 2), 3
    return first, rest, a, b, c


def chained_compare_in(df, n=3):
    return n in (1, 2) and n not in [3] and n is not None and n is None


def class_in_body_dataclass_like(df, n=3):
    pair = (n, n + 1)
    x, y = pair
    return {"x": x, "y": y}


def make_closure(window):
    def strat(df, k=1):
        return df["close"].rolling(window).mean() * k
    return strat


def make_closure_func_cell(helper_fn):
    def strat(df):
        return helper_fn(df)
    return strat


def make_closure_default_in_loop():
    return [lambda df, i=i: i for i in range(2)][1]


def plain_dedent_nested(df, n=3):
    def a():
        def b():
            return n
        return b
    return a()()


def long_signature(df, a=1, b=2, c=3, d=4, e=5, f=6, g=7, h=8, *, i=9, j=10, **k):
    return a + b + c + d + e + f + g + h + i + j


def global_and_builtin(df, n=3):
    return abs(min(max(n, 1), 5)) + len(df) + float("1") + int(2.0) + round(1.5)


def await_free_comprehension_in_default(df, w=tuple(range(3))):
    return [x * w[0] for x in range(2)]


# ---- added for hash scheme v1: scopes, nested functions, wrapped helpers ----
v = 100   # module-level names that the functions below must NOT capture when they are local
i = 200
NESTED_CONST = 7


def nested_swap_a(df, n=1):
    def a(x):
        return x + 1

    def b(x):
        return x + 2
    return a(n)


def nested_swap_b(df, n=1):
    def a(x):
        return x + 2

    def b(x):
        return x + 1
    return a(n)


def shadows_globals(df, n=3):
    key = lambda v: -v
    return sorted(range(n), key=key) + [i * 2 for i in range(n)]


def global_in_nested(df, n=3):
    def inner():
        return NESTED_CONST + n
    return inner()


@cache
def cached_helper(x):
    return x * 3


def calls_cached_helper(df, n=3):
    return cached_helper(n)


WEIGHTS = np.array([1.0, 2.0, 3.0])


class Scaler:
    k = 3

    def apply(self, x):
        return x * self.k


@dataclasses.dataclass
class PlainCfg:
    n: int = 3
    label: str = "a"

    def scaled(self, x):
        return x * self.n


@dataclasses.dataclass(frozen=True, order=True)
class FrozenCfg:
    n: int = 3


class NTuple(NamedTuple):
    a: int = 1
    b: float = 2.0

    def total(self):
        return self.a + self.b


FactoryTuple = collections.namedtuple("FactoryTuple", "a b", defaults=(1,))


class Mode(enum.Enum):
    FAST = 1
    SLOW = 2


class Typed(TypedDict):
    k: int


class AnnotatedClass:
    """Annotated class attributes: Python 3.14 stores them in a generated ``__annotate__``."""

    window: int = 20
    label: str = "x"
    weights: list[float] = []

    def go(self, x: int) -> int:
        return x + self.window


def uses_dataclass(df, n=3):
    return PlainCfg(n).scaled(df)


def uses_frozen_dataclass(df, n=3):
    return FrozenCfg(n) < FrozenCfg(n + 1)


def uses_namedtuple_class(df, n=3):
    return NTuple(n).total()


def uses_namedtuple_factory(df, n=3):
    return FactoryTuple(n)


def uses_enum_and_typeddict(df, n=3):
    t: Typed = {"k": n}
    return Mode.FAST.value + t["k"]


def uses_annotated_class(df, n=3):
    return AnnotatedClass().go(n)


class Twice:
    k = 1

    def go(self, x):
        return x + self.k


class Twice:  # noqa: F811  (redefined on purpose: Python 3.11/3.12 getsource would pick the first)
    k = 2

    def go(self, x):
        return x * self.k


def uses_redefined_class(df, n=3):
    return Twice().go(n)


def uses_project_class(df, n=3):
    return Scaler().apply(n)


def uses_global_array(df, n=3):
    return WEIGHTS * n


def make_wrapped_cost(bps):
    def cost(f):
        @wraps(f)
        def wrapper(*a, **k):
            return f(*a, **k) - bps / 1e4
        return wrapper

    @cost
    def strat(df, n=3):
        return n
    return strat


CORPUS_FUNCS = [
    plain_sma, plain_docstring, plain_returns_tuple, plain_if_else, plain_loop, plain_try,
    plain_with, plain_assert_del, plain_numbers, plain_strings, plain_ops, plain_subscripts,
    plain_global_ref, plain_calls_helper, aug_ann_assign, hints_complex, hints_generic_old,
    star_args, pos_only_kw_only, star_unpack_calls, default_mutable, kwdefaults,
    fstring_simple, fstring_spec_conv, fstring_nested, fstring_in_call, walrus,
    match_literal, match_structural, comp_list, comp_nested, comp_multi_for, lambda_inline,
    lambda_sorted, lambda_default_arg, nested_def, nested_def_nonlocal, nested_class,
    uses_global_stmt, generator_fn, decorated_inner, decorated_with_args, decorated_top,
    decorated_stacked, raise_bare, slicing_attr_chain, ellipsis_none_bool, starred_assign,
    chained_compare_in, class_in_body_dataclass_like, plain_dedent_nested, long_signature,
    global_and_builtin, await_free_comprehension_in_default,
    nested_swap_a, nested_swap_b, shadows_globals, global_in_nested, calls_cached_helper,
    uses_project_class, uses_global_array, uses_dataclass, uses_frozen_dataclass, uses_namedtuple_class,
    uses_namedtuple_factory, uses_enum_and_typeddict, uses_annotated_class, uses_redefined_class,
]


def _corpus():
    items = {f.__name__: f for f in CORPUS_FUNCS}
    items["closure_window_5"] = make_closure(5)
    items["closure_window_9"] = make_closure(9)
    items["closure_func_cell"] = make_closure_func_cell(helper)
    items["wrapped_cost_1"] = make_wrapped_cost(1)
    items["wrapped_cost_50"] = make_wrapped_cost(50)
    items["closure_loop_default"] = make_closure_default_in_loop()
    # Multi-line expression: the lambda's source fragment does not parse, so it is hashed as
    # whitespace-collapsed text.
    items["lambda_fragment_bytecode"] = sorted(
        [3, 1, 2],
        key=lambda v: -v) and (lambda a, b=2: a + b)
    return items




# Constructs that only exist on newer interpreters. Written to a temp file so
# inspect.getsource works, then compiled only if this interpreter accepts them.


GATED_SOURCES = {
    # (name, min_version): source
    "pep695_generic_fn": ((3, 12), "def pep695_generic_fn[T](df, x: T) -> T:\n    return x\n"),
    "pep695_bound": ((3, 12), "def pep695_bound[T: int, *Ts, **P](df, x: T) -> T:\n    return x\n"),
    "pep701_nested_quotes": ((3, 12), 'def pep701_nested_quotes(df, d={"a": 1}):\n    return f"{d["a"]}"\n'),
    "pep701_multiline_expr": ((3, 12), 'def pep701_multiline_expr(df, n=1):\n    return f"{\n        n + 1\n    }"\n'),
    "pep701_backslash": ((3, 12), 'def pep701_backslash(df, n=[1]):\n    return f"{"\\n".join(map(str, n))}"\n'),
    "except_star": ((3, 11), "def except_star(df, n=1):\n    try:\n        return n\n    except* ValueError as eg:\n        print(eg)\n    return 0\n"),
    "pep758_except_noparens": ((3, 14), "def pep758_except_noparens(df, n=1):\n    try:\n        return n\n    except ValueError, TypeError:\n        return 0\n"),
    "pep750_tstring": ((3, 14), 'def pep750_tstring(df, n=1):\n    return t"x={n}"\n'),
}


def _gated():
    out, unsupported = {}, []
    tmpdir = tempfile.mkdtemp(prefix="chx_")
    for name, (minver, src) in GATED_SOURCES.items():
        path = os.path.join(tmpdir, f"{name}.py")
        with open(path, "w") as fh:
            fh.write(src)
        try:
            code = compile(src, path, "exec")
        except SyntaxError:
            unsupported.append(name)
            continue
        ns: dict = {}
        exec(code, ns)  # noqa: S102 - our own corpus text
        out[name] = ns[name]
    return out, unsupported


