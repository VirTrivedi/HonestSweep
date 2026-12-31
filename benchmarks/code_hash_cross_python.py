# ruff: noqa: B006, F821, F841, RUF013, PLR0133, UP037, UP028, TRY203, RUF100, E731, E501
"""Measure how stable honestsweep's code_hash is across Python minor versions.

Stdlib only. Run it under each interpreter you have, save the JSON, then compare:

    python3.11 benchmarks/code_hash_cross_python.py > out-3.11.json
    python3.12 benchmarks/code_hash_cross_python.py > out-3.12.json
    python3 benchmarks/code_hash_cross_python.py --compare out-3.11.json out-3.12.json

Three schemes are hashed for every corpus function:

  v1   exactly what src/honestsweep/hashing.py does today (ast.dump of normalized source,
       bytecode fallback when the source fragment does not parse). Copied verbatim below;
       if honestsweep is importable the script asserts the copy matches the real code_hash.
  v2   candidate: a canonical AST walk that skips None / empty-list fields and whitelists
       nothing else, so fields that exist in only some versions vanish when empty.
  tok  candidate: sha256 of the token stream (comments, blanks, docstrings, the leading
       decorator stack and every `def` name removed). No parsing, so it survives AST changes, but it is
       sensitive to formatting choices that tokenize shows (parens, quotes, trailing commas).

Constructs that need newer syntax (PEP 695, PEP 701, PEP 750 ...) live in GATED_SOURCES and
are only compiled when the running interpreter accepts them; elsewhere they are reported
as "unsupported", never as a hash difference.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import io
import json
import os
import sys
import tempfile
import textwrap
import tokenize
from functools import wraps

# --------------------------------------------------------------------------------------
# v1: verbatim copy of the current implementation (src/honestsweep/hashing.py)
# --------------------------------------------------------------------------------------


def _strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return tree


def _bytecode_dump(fn):
    code = fn.__code__
    consts = [c for c in code.co_consts if not hasattr(c, "co_code")]
    return f"bytecode:{code.co_code.hex()}:{consts!r}:{code.co_names!r}"


def _normalized_tree(fn):
    """Parsed, docstring-stripped, decorator-stripped, renamed tree; None if it won't parse."""
    src = textwrap.dedent(inspect.getsource(fn))
    try:
        tree = _strip_docstrings(ast.parse(src))
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.decorator_list = []
            node.name = "_"
    return tree


def _source_dump_v1(fn):
    fn = inspect.unwrap(fn)
    tree = _normalized_tree(fn)
    if tree is None:
        return _bytecode_dump(fn)
    return ast.dump(tree)


def _plain(v):
    if isinstance(v, (bool, int, float, str, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        items = [_plain(x) for x in v]
        return items if all(x is not None or y is None for x, y in zip(items, v)) else None
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    return None


def _captured(fn):
    fn = inspect.unwrap(fn)
    cells = []
    for c in getattr(fn, "__closure__", None) or ():
        try:
            cells.append(_plain(c.cell_contents))
        except ValueError:
            cells.append(None)
    return json.dumps([cells, _plain(list(getattr(fn, "__defaults__", None) or ())),
                       _plain(getattr(fn, "__kwdefaults__", None) or {})],
                      sort_keys=True, default=str)


def _digest(body):
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def hash_v1(fn):
    return _digest(_source_dump_v1(fn) + _captured(fn))


# --------------------------------------------------------------------------------------
# v2: canonical AST walk, independent of ast.dump's version-specific formatting
# --------------------------------------------------------------------------------------


def _canon(node):
    if isinstance(node, ast.AST):
        parts = []
        for name, value in ast.iter_fields(node):
            if (value is None or value == []) and not (
                    isinstance(node, ast.Constant) and name == "value"):
                continue  # field absent in older versions / empty in newer ones
            if isinstance(node, ast.JoinedStr) and name == "values":
                # 3.12.2 emits a stray Constant('') after a nested format spec; later patch
                # releases do not. An empty literal chunk never carries meaning.
                value = [v for v in value
                         if not (isinstance(v, ast.Constant) and v.value == "")]
            parts.append(f"{name}={_canon(value)}")
        return f"{type(node).__name__}({','.join(parts)})"
    if isinstance(node, list):
        return "[" + ",".join(_canon(x) for x in node) + "]"
    return repr(node)


def _source_dump_v2(fn):
    fn = inspect.unwrap(fn)
    tree = _normalized_tree(fn)
    if tree is None:
        return _raw_text(fn)  # bytecode is never stable across minors
    return _canon(tree)


def hash_v2(fn):
    return _digest("v2:" + _source_dump_v2(fn) + _captured(fn))


# --------------------------------------------------------------------------------------
# tok: normalized token stream
# --------------------------------------------------------------------------------------

_SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
         tokenize.ENDMARKER}


def _raw_text(fn):
    """Fallback for source fragments that do not parse (e.g. a lambda inside a call).
    The tokenizer is not usable here: the pure-Python one (<=3.11) accepts fragments, the C
    one (3.12+) raises. Whitespace-collapsed text is the only thing that behaves the same."""
    return "raw:" + " ".join(inspect.getsource(fn).split())


def _fstring_merged(src, toks):
    """3.12 splits f-strings into FSTRING_START/MIDDLE/END; <=3.11 emits one STRING.
    Re-join the 3.12 form into the 3.11 form by slicing the source text."""
    starts = [0]
    for line in src.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    off = lambda pos: starts[pos[0] - 1] + pos[1]  
    fs_start = getattr(tokenize, "FSTRING_START", None)
    fs_end = getattr(tokenize, "FSTRING_END", None)
    out, depth, begin = [], 0, None
    for t in toks:
        if fs_start is not None and t.type == fs_start:
            if depth == 0:
                begin = t.start
            depth += 1
        elif fs_end is not None and t.type == fs_end:
            depth -= 1
            if depth == 0:
                out.append(("STRING", src[off(begin):off(t.end)]))
        elif depth == 0:
            out.append((tokenize.tok_name[t.type], t.string))
    return out


def _tokens(fn):
    src = textwrap.dedent(inspect.getsource(fn))
    out = []
    try:
        ast.parse(src)
    except SyntaxError:
        return _raw_text(fn)
    toks = [type("T", (), {"type": getattr(tokenize, n), "string": s})
            for n, s in _fstring_merged(src, list(tokenize.generate_tokens(io.StringIO(src).readline)))]
    # drop leading decorator lines, a leading docstring, and the function name
    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        if t.type == tokenize.OP and t.string == "@" and (i == 0 or toks[i - 1].type in
                                                          (tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT)):
            while i < n and toks[i].type != tokenize.NEWLINE:
                i += 1
            i += 1  # step over the NEWLINE so stacked decorators are all stripped
            continue
        break
    toks = toks[i:]
    after_def = False
    for j, t in enumerate(toks):
        if t.type in _SKIP:
            continue
        if t.type == tokenize.STRING and j > 0:
            prev = [x for x in toks[:j] if x.type not in (tokenize.NL, tokenize.COMMENT)]
            if prev and prev[-1].type in (tokenize.INDENT, tokenize.NEWLINE) and \
                    len(out) >= 1 and out[-1] == ":":
                # first statement of a block that is just a string: docstring
                nxt = [x for x in toks[j + 1:] if x.type not in (tokenize.COMMENT,)]
                if nxt and nxt[0].type == tokenize.NEWLINE:
                    continue
        if after_def and t.type == tokenize.NAME:
            out.append("_")
            after_def = False
            continue
        if t.type == tokenize.NAME and t.string == "def":
            after_def = True
        out.append(t.string)
    return " ".join(out)


def hash_tok(fn):
    return _digest("tok:" + _tokens(inspect.unwrap(fn)) + _captured(fn))


SCHEMES = {"v1": hash_v1, "v2": hash_v2, "tok": hash_tok}

# --------------------------------------------------------------------------------------
# Corpus. Everything here must parse on 3.11+.
# --------------------------------------------------------------------------------------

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
]


def _corpus():
    items = {f.__name__: f for f in CORPUS_FUNCS}
    items["closure_window_5"] = make_closure(5)
    items["closure_window_9"] = make_closure(9)
    items["closure_func_cell"] = make_closure_func_cell(helper)
    items["closure_loop_default"] = make_closure_default_in_loop()
    # Multi-line expression: the lambda's source fragment does not parse, so v1 falls back
    # to bytecode (the least portable path of all).
    items["lambda_fragment_bytecode"] = sorted(
        [3, 1, 2],
        key=lambda v: -v) and (lambda a, b=2: a + b)
    return items


# --------------------------------------------------------------------------------------
# Constructs that only exist on newer interpreters. Written to a temp file so
# inspect.getsource works, then compiled only if this interpreter accepts them.
# --------------------------------------------------------------------------------------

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


# --------------------------------------------------------------------------------------


def run():
    corpus = _corpus()
    gated, unsupported = _gated()
    corpus.update(gated)
    result = {"python": sys.version.split()[0], "schemes": {s: {} for s in SCHEMES},
              "unsupported": unsupported, "errors": {}}
    for name, fn in corpus.items():
        for scheme, h in SCHEMES.items():
            try:
                result["schemes"][scheme][name] = h(fn)
            except Exception as e:  # noqa: BLE001
                result["errors"][f"{scheme}:{name}"] = f"{type(e).__name__}: {e}"
    # Cross-check the verbatim v1 copy against the real implementation when available.
    try:
        from honestsweep.hashing import code_hash
        bad = [n for n, f in corpus.items()
               if n in result["schemes"]["v1"] and code_hash(f) != result["schemes"]["v1"][n]]
        result["v1_matches_real_code_hash"] = not bad
        result["v1_mismatches"] = bad
    except ImportError:
        result["v1_matches_real_code_hash"] = None
    return result


def _version_key(v):
    # numeric, so 3.12.10 sorts after 3.12.9
    return tuple(int(x) for x in v.split(".") if x.isdigit())


def compare(paths):
    """Print per-pair differences. Returns True only if nothing was hidden: no hashing
    errors, no failed v1 cross-check, and every pair had real comparisons."""
    runs = []
    for p in paths:
        with open(p) as fh:
            runs.append(json.load(fh))
    runs.sort(key=lambda r: _version_key(r["python"]))
    print(f"interpreters: {', '.join(r['python'] for r in runs)}\n")
    clean = True
    for r in runs:
        if r.get("errors"):
            clean = False
            print(f"ERRORS on {r['python']} (these functions are NOT compared):")
            for k, v in sorted(r["errors"].items()):
                print(f"  {k}: {v}")
        if r.get("unsupported"):
            print(f"unsupported on {r['python']} (skipped, not compared): "
                  f"{', '.join(r['unsupported'])}")
        if r.get("v1_matches_real_code_hash") is False:
            clean = False
            print(f"WARNING: v1 copy does not match real code_hash on {r['python']}: "
                  f"{r.get('v1_mismatches')}")
        elif r.get("v1_matches_real_code_hash") is None:
            print(f"note: v1 copy not cross-checked on {r['python']} (honestsweep not importable)")
    print()
    for scheme in SCHEMES:
        print(f"== scheme {scheme} ==")
        print(f"{'pair':<18}{'compared':>9}{'identical':>10}{'differ':>8}{'fraction':>10}{'skipped':>9}")
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                a, b = runs[i]["schemes"][scheme], runs[j]["schemes"][scheme]
                common = sorted(set(a) & set(b))
                diff = [n for n in common if a[n] != b[n]]
                skipped = len(set(a) ^ set(b))
                label = f"{runs[i]['python']} vs {runs[j]['python']}"
                frac = f"{len(diff) / len(common):.0%}" if common else "n/a"
                if not common:
                    clean = False
                print(f"{label:<18}{len(common):>9}{len(common) - len(diff):>10}"
                      f"{len(diff):>8}{frac:>10}{skipped:>9}")
        print()
    # per-function detail for minor-version pairs under v2 and tok
    for scheme in ("v2", "tok"):
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                a, b = runs[i]["schemes"][scheme], runs[j]["schemes"][scheme]
                diff = [n for n in sorted(set(a) & set(b)) if a[n] != b[n]]
                if diff:
                    print(f"{scheme} still differs {runs[i]['python']} vs {runs[j]['python']}: {diff}")
    if not clean:
        print("\nRESULT INCOMPLETE: errors, a failed v1 check, or an empty comparison above.")
    return clean


def main(argv):
    if len(argv) > 1 and argv[1] == "--compare":
        sys.exit(0 if compare(argv[2:]) else 1)
    json.dump(run(), sys.stdout, indent=1, sort_keys=True)
    print()


if __name__ == "__main__":
    main(sys.argv)
