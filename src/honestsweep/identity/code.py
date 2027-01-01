"""Strategy identity (scheme algorithm c1): normalized source plus everything the function captures.

What goes into ``code_hash``:

- the **source** of the function, parsed and walked as a canonical tree: comments, whitespace,
  docstrings, decorators, the function's own name and formatting do not matter; the walk skips
  empty fields and never depends on ``ast.dump`` or bytecode, so it is the same on Python 3.11-3.14.
  A source fragment that does not parse (a lambda inside a multi-line call) is hashed as
  whitespace-collapsed text instead: formatting-sensitive for that case only.
- **closure variables, default and keyword-only default values**, in canonical form (params
  algorithm p1; arrays and pandas objects by content). A captured value with no stable form is an
  error (``UnstableCaptureError``), never a silent null: two different captured objects must not
  count as one trial.
- **captured functions** (closure cells, and module-level helpers the function names) hashed the
  same way, recursively, cycle-safe. Functions that live in the standard library or in
  site-packages are recorded by name only: library versions are not part of the hash.
- **simple module-level constants** the function names: numbers, strings, bytes, None and tuples
  or frozensets of those. Other globals (lists and dicts, which are mutable state, DataFrames,
  models, classes, modules) are not captured; pass what matters as a param or a closure variable,
  or list a function in ``depends_on``.

``ignore_captures`` names variables to leave out (a logger, a lock: things that do not change the
strategy's output).
"""
from __future__ import annotations

import ast
import dis
import hashlib
import inspect
import json
import sys
import sysconfig
import textwrap
import types
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..errors import IdentityError, StrategySourceError, UnstableCaptureError, UnstableParamError
from .data import data_id
from .params import canonical_value
from .scheme import CODE_ID_HEX, tag

_MAX_HELPER_DEPTH = 16


@dataclass(frozen=True)
class StrategyIdentity:
    """A strategy's identity: the ``code_hash`` string and the normalized source it came from.

    ``source`` is human-readable (comments, docstrings and decorators removed; helpers the strategy
    calls are appended). It is kept in the ledger so a report can show what changed.
    """

    code_id: str
    source: str


# -- normalized tree -----------------------------------------------------------------------

def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]


def _canon(node) -> str:
    """Canonical text of an AST: field walk that skips None / [] fields and never uses ast.dump."""
    if isinstance(node, ast.AST):
        parts = []
        for name, value in ast.iter_fields(node):
            if (value is None or value == []) and not (isinstance(node, ast.Constant) and name == "value"):
                continue  # absent in older Pythons, empty in newer ones
            if isinstance(node, ast.JoinedStr) and name == "values":
                # CPython 3.12.2 emits a stray Constant('') after a nested format spec
                value = [v for v in value if not (isinstance(v, ast.Constant) and v.value == "")]
            parts.append(f"{name}={_canon(value)}")
        return f"{type(node).__name__}({','.join(parts)})"
    if isinstance(node, list):
        return "[" + ",".join(_canon(x) for x in node) + "]"
    return repr(node)


def _read_source(fn: Callable) -> str:
    try:
        return textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError) as e:
        name = getattr(fn, "__qualname__", repr(fn))
        raise StrategySourceError(
            f"cannot read the source of strategy {name!r} ({e}); define it in a .py file "
            "as a normal top-level function") from e


def _normalize(fn: Callable) -> tuple[str, str]:
    """(canonical text, readable source) of fn.

    Only the function itself loses its decorators and name: nested functions keep both, because a
    nested ``def a`` called as ``a(x)`` and a nested ``def b`` are different logic.
    """
    src = _read_source(fn)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        collapsed = " ".join(src.split())
        return "raw:" + collapsed, collapsed
    _strip_docstrings(tree)
    outer = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for node in outer:  # decorators are not strategy logic
        node.decorator_list = []
    readable = ast.unparse(tree)
    for node in outer:  # renaming the function is not a logic change
        node.name = "_"
    return "ast:" + _canon(tree), readable


# -- what counts as library code -----------------------------------------------------------

@lru_cache(maxsize=1)
def _library_roots() -> tuple[str, ...]:
    paths = sysconfig.get_paths()
    roots = {paths.get(k) for k in ("stdlib", "platstdlib", "purelib", "platlib")}
    return tuple(sorted({str(Path(p).resolve()) for p in roots if p}))


def _is_library(fn: types.FunctionType) -> bool:
    fname = getattr(fn.__code__, "co_filename", "")
    if not fname or fname.startswith("<"):
        return False
    try:
        path = str(Path(fname).resolve())
    except OSError:
        return False
    if "site-packages" in path or "dist-packages" in path:
        return True
    return any(path.startswith(r) for r in _library_roots())


def _is_library_module(module: str | None) -> bool:
    """True for builtins, the standard library and installed third-party packages."""
    if not module:
        return False
    top = module.split(".")[0]
    if top == "builtins" or top in sys.stdlib_module_names:
        return True
    f = getattr(sys.modules.get(top), "__file__", None)
    if not f:
        return False
    path = str(Path(f).resolve())
    return "site-packages" in path or "dist-packages" in path or any(path.startswith(r) for r in _library_roots())


def _qualname(obj) -> str:
    return f"{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', getattr(obj, '__name__', '?'))}"


# -- capture walker ------------------------------------------------------------------------

class _Walk:
    def __init__(self, ignore: frozenset[str]):
        self.ignore = ignore
        self.stack: list[int] = []
        self.memo: dict[int, str] = {}
        self.sources: list[tuple[str, str]] = []  # (qualname, readable source), first seen first

    # a value captured by closure / default / global
    def value(self, fn_name: str, name: str, v, where: str, depth: int) -> str | None:
        if callable(v) and hasattr(v, "__wrapped__"):  # functools.wraps, lru_cache ...
            v = inspect.unwrap(v)
        if isinstance(v, types.FunctionType):
            return self.function_ref(v, depth + 1, fn_name, name)
        if isinstance(v, types.ModuleType):
            return json.dumps({"$module": v.__name__})
        if isinstance(v, type):
            return json.dumps({"$class": _qualname(v)})
        if isinstance(v, (types.MethodType, types.BuiltinMethodType)):
            owner = getattr(v, "__self__", None)
            if owner is None or isinstance(owner, types.ModuleType):
                return json.dumps({"$ref": _qualname(v)})  # len, math.sqrt
            # a bound method is its function plus the object it is bound to: two models'
            # .predict are different code
            func = getattr(v, "__func__", None)
            fpart = (self.function_ref(func, depth + 1, fn_name, name) if isinstance(func, types.FunctionType)
                     else json.dumps({"$ref": _qualname(v)}))
            opart = self.value(fn_name, name, owner, where, depth + 1)
            return None if opart is None else json.dumps({"$method": [fpart, opart]})
        if isinstance(v, np.ufunc) or (callable(v) and hasattr(v, "__qualname__")
                                       and _is_library_module(getattr(v, "__module__", None))):
            return json.dumps({"$ref": _qualname(v)})  # library callables by name (np.mean ...)
        if isinstance(v, (np.ndarray, pd.DataFrame, pd.Series, pd.Index)):
            if where == "global":
                return None
            try:
                return json.dumps({"$data": data_id(v)})
            except IdentityError as e:
                raise UnstableCaptureError(_capture_msg(fn_name, name, where, v, str(e))) from e
        if where == "global" and not _is_simple_constant(v):
            return None  # other globals (mutable containers, objects) are not captured
        try:
            return canonical_value(v, name)
        except UnstableParamError as e:
            if where == "global":
                return None
            raise UnstableCaptureError(_capture_msg(fn_name, name, where, v, str(e))) from e

    def function_ref(self, fn: types.FunctionType, depth: int, owner: str = "?", name: str = "?") -> str:
        fn = inspect.unwrap(fn)
        if not isinstance(fn, types.FunctionType):
            return json.dumps({"$ref": _qualname(fn)})
        if _is_library(fn):
            return json.dumps({"$ref": _qualname(fn)})
        if depth > _MAX_HELPER_DEPTH:
            raise IdentityError(f"helper functions of {owner!r} nest deeper than {_MAX_HELPER_DEPTH} "
                                f"levels (at {_qualname(fn)}); simplify or use depends_on")
        return json.dumps({"$fn": self.digest(fn, depth)})

    def digest(self, fn: types.FunctionType, depth: int) -> str:
        key = id(fn)
        if key in self.memo:
            return self.memo[key]
        if key in self.stack:
            return "cycle"  # recursion: the function is already being hashed
        self.stack.append(key)
        try:
            d = self._digest(fn, depth)
        finally:
            self.stack.pop()
        self.memo[key] = d
        return d

    def _digest(self, fn: types.FunctionType, depth: int) -> str:
        norm, readable = _normalize(fn)
        self.sources.append((getattr(fn, "__qualname__", "?"), readable))
        code = fn.__code__
        qn = getattr(fn, "__qualname__", "?")
        caps: dict[str, dict[str, str]] = {"closure": {}, "defaults": {}, "globals": {}}

        def put(group: str, name: str, v, where: str):
            if name in self.ignore:
                return
            s = self.value(qn, name, v, where, depth)
            if s is not None:
                caps[group][name] = s

        for name, cell in zip(code.co_freevars, fn.__closure__ or ()):
            try:
                v = cell.cell_contents
            except ValueError:  # cell not filled yet (a name bound later, or self-recursion)
                caps["closure"][name] = '"<empty>"'
                continue
            put("closure", name, v, "closure variable")
        argnames = code.co_varnames[:code.co_argcount]
        defaults = fn.__defaults__ or ()
        for name, v in zip(argnames[len(argnames) - len(defaults):], defaults):
            put("defaults", name, v, "default argument")
        for name, v in (fn.__kwdefaults__ or {}).items():
            put("defaults", name, v, "keyword default")

        local = set(code.co_varnames) | set(code.co_freevars)
        for name in sorted(_global_names(code) - local):
            if name in fn.__globals__ and name not in self.ignore:
                put("globals", name, fn.__globals__[name], "global")
        body = json.dumps({"src": norm, **caps}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode()).hexdigest()


def _is_simple_constant(v) -> bool:
    """Immutable plain data: what counts as a module-level *constant* (lists and dicts do not:
    they are mutable state, and a counter or cache in one would re-key the strategy on every run)."""
    if v is None or isinstance(v, (bool, int, float, str, bytes)):
        return True
    if isinstance(v, (tuple, frozenset)):
        return all(_is_simple_constant(x) for x in v)
    return False


def _capture_msg(fn_name: str, name: str, where: str, v, detail: str) -> str:
    return (f"strategy {fn_name!r} captures {where} {name!r} (a {type(v).__module__}."
            f"{type(v).__qualname__}) that has no stable hash: {detail} "
            "Fix it by (a) passing the value as a param in the grid instead of capturing it, "
            "(b) building it inside the strategy, (c) capturing plain data (numbers, strings, "
            "tuples, arrays, DataFrames) or (d) if it cannot change the strategy's output "
            f"(a logger, a lock), exclude it with @study.strategy(ignore_captures=[{name!r}]).")


def _global_names(code: types.CodeType) -> set[str]:
    """Names the function loads as globals, including from nested functions, lambdas and classes.

    Read from ``LOAD_GLOBAL`` / ``LOAD_NAME`` instructions (their names only, never opcodes or
    bytecode), so a local or comprehension variable that shares a name with a module-level
    variable is not mistaken for it, whichever Python version compiled it.
    """
    names = {i.argval for i in dis.get_instructions(code)
             if i.opname in ("LOAD_GLOBAL", "LOAD_NAME") and isinstance(i.argval, str)}
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            names |= _global_names(c)
    return names


# -- public --------------------------------------------------------------------------------

def strategy_identity(fn: Callable, depends_on: Iterable[Callable] | None = None,
                      ignore_captures: Iterable[str] = ()) -> StrategyIdentity:
    """Identity of a strategy function (and optional extra helpers): see the module docstring.

    Raises StrategySourceError when the source cannot be read and UnstableCaptureError when a
    captured value has no stable hash.
    """
    if isinstance(ignore_captures, str):
        ignore_captures = [ignore_captures]
    walk = _Walk(frozenset(ignore_captures))
    inner = inspect.unwrap(fn)
    if not isinstance(inner, types.FunctionType):
        name = getattr(fn, "__qualname__", repr(fn))
        raise StrategySourceError(
            f"cannot read the source of strategy {name!r} (it is not a plain Python function); "
            "define it in a .py file as a normal top-level function")
    parts = [walk.digest(inner, 0)]
    for extra in depends_on or ():
        hi = inspect.unwrap(extra)
        if not isinstance(hi, types.FunctionType):
            raise StrategySourceError(f"cannot read the source of depends_on entry {extra!r}")
        parts.append(walk.digest(hi, 0))
    digest = hashlib.sha256(("honestsweep-code-c1\0" + "\0".join(parts)).encode()).hexdigest()
    src = "\n\n".join(f"# {qn}\n{s}" if i else s for i, (qn, s) in enumerate(walk.sources))
    return StrategyIdentity(tag(digest, CODE_ID_HEX), src)


def code_id(fn: Callable, depends_on: Iterable[Callable] | None = None,
            ignore_captures: Iterable[str] = ()) -> str:
    """``v1-`` + 128-bit hash of a strategy; see :func:`strategy_identity`."""
    return strategy_identity(fn, depends_on, ignore_captures).code_id

