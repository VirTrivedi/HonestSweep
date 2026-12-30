"""Hashes that define what counts as the same trial."""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import textwrap
from collections.abc import Callable

import numpy as np
import pandas as pd


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return tree


def _bytecode_dump(fn: Callable) -> str:
    code = fn.__code__
    consts = [c for c in code.co_consts if not hasattr(c, "co_code")]
    return f"bytecode:{code.co_code.hex()}:{consts!r}:{code.co_names!r}"


def _source_dump(fn: Callable) -> str:
    fn = inspect.unwrap(fn)
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError) as e:
        name = getattr(fn, "__qualname__", repr(fn))
        raise ValueError(
            f"cannot read the source of strategy {name!r} ({e}); define it in a .py file "
            "as a normal top-level function") from e
    try:
        tree = _strip_docstrings(ast.parse(src))
    except SyntaxError:
        # e.g. a lambda inside a multi-line expression: the source fragment doesn't parse
        return _bytecode_dump(fn)
    # Decorators are not strategy logic; drop them so adding @study.strategy doesn't matter.
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.decorator_list = []
            node.name = "_"  # renaming a function is not a logic change
    return ast.dump(tree)


def _plain(v):
    """JSON-safe form of simple values; None for anything whose repr could vary per process."""
    if isinstance(v, (bool, int, float, str, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        items = [_plain(x) for x in v]
        return items if all(x is not None or y is None for x, y in zip(items, v)) else None
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    return None


def _captured(fn: Callable) -> str:
    """Closure cell values and default arguments are logic too: make(5) != make(7)."""
    fn = inspect.unwrap(fn)
    cells = []
    for c in getattr(fn, "__closure__", None) or ():
        try:
            cells.append(_plain(c.cell_contents))
        except ValueError:  # empty cell
            cells.append(None)
    return json.dumps([cells, _plain(list(getattr(fn, "__defaults__", None) or ())),
                       _plain(getattr(fn, "__kwdefaults__", None) or {})], sort_keys=True, default=str)


def code_hash(fn: Callable, depends_on: list[Callable] | None = None) -> str:
    """Hash of normalized source: comments, whitespace and docstrings don't change it."""
    parts = [_source_dump(fn) + _captured(fn)]
    parts += [_source_dump(h) + _captured(h) for h in (depends_on or [])]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def data_hash(data) -> str:
    """Fast content hash of a DataFrame/Series (values and index)."""
    if data is None:
        return "none"
    h = hashlib.sha256()
    if isinstance(data, (pd.DataFrame, pd.Series)):
        # feed the uint64 buffer directly: same bytes as .tobytes() without a second copy
        h.update(pd.util.hash_pandas_object(data, index=True).to_numpy().view(np.uint8))
        if isinstance(data, pd.DataFrame):
            h.update(json.dumps([str(c) for c in data.columns]).encode())
    elif isinstance(data, np.ndarray):
        h.update(str(data.shape).encode() + str(data.dtype).encode())
        h.update(np.ascontiguousarray(data).reshape(-1).view(np.uint8)
                 if data.dtype != object else repr(data.tolist()).encode())
    else:
        h.update(repr(data).encode())
    return h.hexdigest()[:16]


def canonical_params(params: dict) -> str:
    return json.dumps(params, sort_keys=True, default=_default)


def _default(o):
    if hasattr(o, "item"):  # numpy scalar
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return repr(o)


def cache_key(code_h: str, data_h: str, params: dict) -> str:
    return hashlib.sha256(f"{code_h}|{data_h}|{canonical_params(params)}".encode()).hexdigest()
