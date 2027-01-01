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
  same way, recursively, cycle-safe. A decorated function is hashed layer by layer: every
  ``functools.wraps`` wrapper contributes its own source and captures (``@cost(1)`` and
  ``@cost(50)`` differ); only ``lru_cache``/``cache`` wrappers are skipped. Functions and classes
  that live in the standard library or in site-packages are recorded by name only: library
  versions are not part of the hash.
- **project classes** (defined in your code, not a library) the function names or captures:
  the normalized source of the class and of its methods, and of their bases. The module name is
  left out, so the same script run as ``__main__`` or imported, or moved to another file, keeps its id.
- **module-level constants and data** the function names: numbers, strings, bytes, None, tuples or
  frozensets of those, and arrays / Series / DataFrames by content. Other globals (lists, dicts,
  sets, models, partials, enum members, paths, attributes of a module) are not captured; the names
  are reported in ``StrategyIdentity.uncaptured`` (the ``identity.uncaptured_global`` diagnostic).
  Pass what matters as a param or a closure variable, or list a function in ``depends_on``.

``ignore_captures`` names variables of the strategy function itself to leave out (a logger, a lock:
things that do not change the strategy's output); a name that matches nothing is an error.

The source of each function is read once and kept (``source_cache``): editing the file after the
function was first hashed does not change the id, which would otherwise be recorded against code
that is not the code running. Captured values are re-read on every call.
"""
from __future__ import annotations

import ast
import dis
import functools
import hashlib
import importlib.machinery
import importlib.util
import inspect
import json
import linecache
import marshal
import os
import sys
import types
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..errors import IdentityError, StrategySourceError, UnstableCaptureError, UnstableParamError
from ._library import is_library_module, is_library_path, stable_type_name
from .data import data_id
from .params import canonical_value
from .scheme import CODE_ID_HEX, tag

_MAX_HELPER_DEPTH = 16
_MAX_INSTANCE_DEPTH = 32


@dataclass(frozen=True)
class StrategyIdentity:
    """A strategy's identity: the ``code_hash`` string and the normalized source it came from.

    ``source`` is human-readable (comments, docstrings and decorators removed; helpers the strategy
    calls are appended). It is kept in the ledger so a report can show what changed. ``uncaptured``
    lists the globals the strategy reads whose value is not in ``code_id`` (mutable containers,
    objects, project modules): a change to one of them does not change the id.
    """

    code_id: str
    source: str
    uncaptured: tuple[str, ...] = ()  # globals the function reads that are NOT part of code_id
    # digest of each captured value ("fn.group.name" -> sha): lets a run say WHICH capture changed
    capture_digests: dict[str, str] = field(default_factory=dict, compare=False, repr=False)
    capture_specs: dict[str, str] = field(default_factory=dict, compare=False, repr=False)  # key -> ignore_captures string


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


def _read_source(fn) -> str:
    # from the code object: inspect.getsource(function) follows __wrapped__ and would return the
    # source of the wrapped function instead of the wrapper's own
    target = fn.__code__ if isinstance(fn, types.FunctionType) else fn
    try:
        return inspect.getsource(target)
    except (OSError, TypeError) as e:
        name = getattr(fn, "__qualname__", repr(fn))
        raise StrategySourceError(
            f"cannot read the source of strategy {name!r} ({e}); define it in a .py file "
            "as a normal top-level function") from e


def _parse_source(src: str) -> ast.Module:
    """Parse a function or class as ``inspect.getsource`` returns it. An indented block (a method,
    a nested def) is parsed under ``if 1:`` instead of being dedented, so the text of a multi-line
    string inside it is left exactly as written."""
    if src[:1] in (" ", "\t"):
        return ast.Module(body=ast.parse("if 1:\n" + src).body[0].body, type_ignores=[])  # type: ignore[attr-defined]
    return ast.parse(src)


def _const_key(c):
    if isinstance(c, types.CodeType):
        return ("code", _code_sig(c))
    if isinstance(c, tuple):
        return ("t", tuple(_const_key(x) for x in c))
    if isinstance(c, frozenset):
        return ("f", tuple(sorted(repr(_const_key(x)) for x in c)))
    return (type(c).__name__, repr(c))


def _code_sig(code: types.CodeType) -> tuple:
    """What a code object is made of, without bytecode: its argument names, the names it loads
    (globals, attributes, free variables) and its constants, nested code included."""
    nargs = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
    # None and "" are left out: CPython 3.12.2 builds a stray empty string constant from some ASTs
    consts = [c for c in code.co_consts if c is not None and c != ""]
    return (code.co_varnames[:nargs],
            tuple(sorted((set(code.co_names) | set(code.co_freevars)) - {"__class__"})),
            tuple(sorted(repr(_const_key(c)) for c in consts)))


def _lambda_shape(fn) -> str:
    """Names and constants of a lambda: two lambdas on one source line read the same text, and
    this tells them apart."""
    return json.dumps(_code_sig(fn.__code__), sort_keys=True)


def _normalize(fn: Callable) -> tuple[str, str]:
    """(canonical text, readable source) of fn.

    Only the function itself loses its decorators and name: nested functions keep both, because a
    nested ``def a`` called as ``a(x)`` and a nested ``def b`` are different logic.
    """
    src = _read_source(fn)
    shape = ("|shape:" + _lambda_shape(fn)) if getattr(fn, "__name__", "") == "<lambda>" else ""
    try:
        tree = _parse_source(src)
    except SyntaxError:
        collapsed = " ".join(src.split())
        return "raw:" + collapsed + "|shape:" + _lambda_shape(fn), collapsed
    _strip_docstrings(tree)
    outer = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for node in outer:  # decorators are not strategy logic
        node.decorator_list = []
    readable = ast.unparse(tree)
    for node in outer:  # renaming the function is not a logic change
        node.name = "_"
    return "ast:" + _canon(tree) + shape, readable


def _class_candidates(tree: ast.Module, qualname: str) -> list:
    found = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                q = prefix + child.name
                if q == qualname:
                    found.append(child)
                visit(child, q + ".")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, prefix + child.name + ".<locals>.")
            else:
                visit(child, prefix)
    visit(tree, "")
    return found


def _read_class_source(cls: type) -> str:
    """The text of the class statement that created ``cls``. ``inspect.getsource`` takes the first
    class of that name on Python 3.11/3.12; this picks the right one of several definitions with
    ``__firstlineno__`` (3.13+) or the line numbers of the class's own methods, and refuses when it
    cannot tell."""
    qn = cls.__qualname__
    try:
        file = inspect.getsourcefile(cls) or inspect.getfile(cls)
        module = inspect.getmodule(cls, file)
        lines = linecache.getlines(file, module.__dict__) if module else linecache.getlines(file)
        if not lines:
            raise OSError("could not get source code")
        tree = ast.parse("".join(lines))
    except (OSError, TypeError, SyntaxError) as e:
        raise StrategySourceError(f"cannot read the source of class {qn!r} ({e})") from e

    def start(n):
        return min([n.lineno] + [d.lineno for d in n.decorator_list])

    cands = _class_candidates(tree, qn)
    if len(cands) > 1:
        first = vars(cls).get("__firstlineno__")
        chosen = [n for n in cands if start(n) == first] if first else []
        if not chosen:
            mlines = [f.__code__.co_firstlineno for m in vars(cls).values() for f in _member_functions(m)]
            chosen = [n for n in cands if any(start(n) <= ln <= n.end_lineno for ln in mlines)]
        if len(chosen) != 1:
            raise StrategySourceError(
                f"class {qn!r} is defined {len(cands)} times in {file} and honestsweep cannot tell which "
                "one the strategy uses; give the definitions different names")
        cands = chosen
    if not cands:
        raise StrategySourceError(f"cannot find the source of class {qn!r} in {file}")
    node = cands[0]
    return "".join(lines[start(node) - 1:node.end_lineno])


def _normalize_class(cls: type) -> tuple[str, str]:
    """(canonical text, readable source) of a project class. Decorators stay (``@dataclass(frozen=True)``
    changes behaviour); the class name does not."""
    src = _read_class_source(cls)
    try:
        tree = _parse_source(src)
    except SyntaxError:
        collapsed = " ".join(src.split())
        return "raw:" + collapsed, collapsed
    _strip_docstrings(tree)
    readable = ast.unparse(tree)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            node.name = "_"
    return "ast:" + _canon(tree), readable


# -- what counts as library code -----------------------------------------------------------

def _is_library(fn: types.FunctionType) -> bool:
    fname = getattr(fn.__code__, "co_filename", "")
    if fname.startswith("<"):
        # generated code (numpy 1.x wraps its functions in "<__array_function__ internals>"):
        # judge by the module the function claims to belong to; exec'd user code is not library
        mod = getattr(fn, "__module__", None)
        return bool(mod) and mod not in ("builtins", "__main__") and is_library_module(mod)
    return is_library_path(fname)


_LRU_TYPE = type(functools.lru_cache(maxsize=1)(lambda: None))


def _layers(v) -> list:
    """The object and everything it wraps (``__wrapped__``), outermost first, without lru_cache layers."""
    out: list = []
    seen: set[int] = set()
    while v is not None and id(v) not in seen and len(seen) < 64:
        seen.add(id(v))
        pf = None if isinstance(v, types.FunctionType) else getattr(v, "py_func", None)
        if isinstance(pf, types.FunctionType):  # numba dispatchers: transparent, their py_func is the code
            v = pf
            seen.add(id(v))
        if not isinstance(v, _LRU_TYPE):  # cosmetic: caching does not change the result
            out.append(v)
        v = getattr(v, "__wrapped__", None)
    return out


def _wrapper_like(v) -> bool:
    return hasattr(v, "__wrapped__") or isinstance(getattr(v, "py_func", None), types.FunctionType)


def _qualname(obj) -> str:
    return f"{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', getattr(obj, '__name__', '?'))}"


# -- capture walker ------------------------------------------------------------------------

class _Walk:
    def __init__(self, ignore: frozenset[str], source_cache: dict | None = None):
        self.ignore = ignore
        self.matched: set[str] = set()      # ignore_captures names that matched something
        self.uncaptured: set[str] = set()   # globals read but not part of the id
        self.module_names: dict[str, str] = {}  # uncaptured global name -> the project module it is
        self.digests: dict[str, str] = {}   # "fn.group.name" -> digest of what was captured
        self.specs: dict[str, str] = {}     # the same keys -> the exact ignore_captures string
        self.source_cache: dict = {} if source_cache is None else source_cache
        self.stack: list[int] = []
        self.memo: dict[int, str] = {}
        self.sources: list[tuple[str, str]] = []  # (qualname, readable source), first seen first
        self._record = True
        self._in_root = True       # are we inside the strategy function itself (for ignore hints)
        self._top: str | None = None  # the capture being processed, as the user names it
        self._top_value = None        # and its value
        self._busy: set[int] = set()  # objects being hashed (cycle guard for instance graphs)

    def _source(self, obj, klass: bool = False) -> tuple[str, str]:
        """Normalized (canonical, readable) source, read once per code object and then kept. The
        digest of the file it came from is recorded too (see ``check_source_files``)."""
        key = obj if klass else obj.__code__
        if key not in self.source_cache:
            path = inspect.getsourcefile(obj) if klass else obj.__code__.co_filename
            if path:
                _check_against_import(obj, path, klass, self.source_cache)  # an edit between import and now
            self.source_cache[key] = _normalize_class(obj) if klass else _normalize(obj)
            _note_file(self.source_cache, path)
        return self.source_cache[key]

    def _capture_error(self, fn_name: str, name: str, where: str, v, detail: str) -> UnstableCaptureError:
        top = self._top or name
        spec = top if self._in_root else f"{fn_name}.{top}"
        if name != top and name.startswith(top):  # inside an object or a container: say where
            detail = f"(at {name}) {detail}"
            v, name = self._top_value if self._top_value is not None else v, top
        e = UnstableCaptureError(_capture_msg(fn_name, name, where, v, detail, spec))
        e.spec = spec  # type: ignore[attr-defined]
        return e

    # a value captured by closure / default / global
    def value(self, fn_name: str, name: str, v, where: str, depth: int) -> str | None:
        if callable(v) and _wrapper_like(v):  # functools.wraps, lru_cache, numba dispatchers ...
            layers = _layers(v)
            if layers and isinstance(layers[-1], types.FunctionType):
                return self.function_ref(v, depth + 1, fn_name, name)
            v = layers[-1] if layers else v
        if isinstance(v, types.FunctionType):
            return self.function_ref(v, depth + 1, fn_name, name)
        if isinstance(v, types.ModuleType):
            if where == "global" and not is_library_module(v.__name__):
                self.uncaptured.add(name)  # a project module is recorded by name, not by content
                self.module_names[name] = v.__name__
            return json.dumps({"$module": v.__name__})
        if isinstance(v, type):
            if is_library_module(getattr(v, "__module__", None)):
                return json.dumps({"$class": stable_type_name(v)})
            return self.class_ref(v, depth + 1, fn_name, name)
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
        if isinstance(v, functools.partial):  # the function, then its bound arguments
            try:
                parts = [self.value(fn_name, f"{name}.func", v.func, where, depth + 1),
                         self.value(fn_name, f"{name}.arguments", [list(v.args), dict(v.keywords)],
                                    "partial argument" if where != "global" else "argument", depth + 1)]
            except UnstableCaptureError:
                if where == "global":
                    return None
                raise
            return None if None in parts else json.dumps({"$partial": parts})
        if isinstance(v, np.ufunc) or (callable(v) and hasattr(v, "__qualname__")
                                       and is_library_module(getattr(v, "__module__", None))):
            return json.dumps({"$ref": _qualname(v)})  # library callables by name (np.mean ...)
        if isinstance(v, (np.ndarray, pd.DataFrame, pd.Series, pd.Index)):
            try:
                return json.dumps({"$data": data_id(v)})
            except IdentityError as e:
                raise self._capture_error(fn_name, name, where, v, str(e)) from e
        if where == "global" and not _is_simple_constant(v):
            return None  # other globals (mutable containers, objects) are not captured
        try:
            canon = canonical_value(v, name, leaf=_data_leaf)
        except UnstableParamError as e:
            if where == "global":
                return None
            if _is_project_instance(v):  # a model / helper object: its class code and its attributes
                return self._instance_ref(v, fn_name, name, where, depth + 1)
            raise self._capture_error(fn_name, name, where, v, str(e)) from e
        tcls = type(v)
        if not is_library_module(getattr(tcls, "__module__", None)) and not isinstance(v, np.generic):
            # a dataclass / enum / namedtuple of a project class: its values AND its class code
            return json.dumps({"$inst": [canon, self.class_ref(tcls, depth + 1, fn_name, name)]})
        return canon

    def _instance_ref(self, v, fn_name: str, name: str, where: str, depth: int) -> str:
        """An instance of a project class: the class's code and each attribute, recursively. An
        attribute with no stable form is an error that names ``name.attribute``."""
        key = id(v)
        if key in self._busy:
            return json.dumps({"$obj": "cycle"})
        if depth > _MAX_INSTANCE_DEPTH:
            raise IdentityError(f"objects captured by {fn_name!r} nest deeper than {_MAX_INSTANCE_DEPTH} "
                                f"levels (at {name}); simplify, or exclude it with ignore_captures")
        self._busy.add(key)
        try:
            attrs = {}
            for k, x in sorted(_instance_vars(v).items()):
                if k in _SKIP_INSTANCE_ATTRS:
                    continue
                sv = self.value(fn_name, f"{name}.{k}", x, where, depth)  # one level per object
                attrs[k] = sv if sv is not None else '"<uncaptured>"'
            cls = self.class_ref(type(v), 1, fn_name, name)  # a class nests on its own, not with the object chain
            return json.dumps({"$obj": [cls, attrs]}, sort_keys=True, separators=(",", ":"))
        finally:
            self._busy.discard(key)

    def function_ref(self, fn, depth: int, owner: str = "?", name: str = "?") -> str:
        """A function with every wrapper layer it sits in: each layer contributes its own source
        and captures, so ``@cost(1)`` and ``@cost(50)`` are different even when the decorator
        uses ``functools.wraps``."""
        refs = []
        layers = _layers(fn)
        for layer in layers:
            if not isinstance(layer, types.FunctionType):
                if is_library_module(getattr(layer, "__module__", None)):
                    refs.append({"$ref": _qualname(layer)})
                else:  # a class-based decorator (update_wrapper on an instance): its class and state
                    refs.append({"$inst": self._instance_ref(layer, owner, name, "wrapper", depth + 1)})
                continue
            if _is_library(layer):
                ref: dict = {"$ref": _qualname(layer)}
                if layer is not layers[-1] and (layer.__closure__ or layer.__defaults__ or layer.__kwdefaults__):
                    # a library decorator that wraps something: what it closes over (cost(1) vs
                    # cost(50)) is part of the identity; its own code is recorded by name
                    ref["$caps"] = self.digest(layer, depth, library=True)
                refs.append(ref)
                continue
            if depth > _MAX_HELPER_DEPTH:
                raise IdentityError(f"helper functions of {owner!r} nest deeper than {_MAX_HELPER_DEPTH} "
                                    f"levels (at {_qualname(layer)}); simplify or use depends_on")
            refs.append({"$fn": self.digest(layer, depth)})
        return json.dumps(refs[0] if len(refs) == 1 else {"$wrapped": refs})

    def class_ref(self, cls: type, depth: int, owner: str, name: str) -> str:
        """A project class: the normalized source of the class body, its methods (with what they
        capture) and its project bases. Named without its module."""
        key = id(cls)
        if key in self.memo:
            return self.memo[key]
        if key in self.stack:
            return json.dumps({"$class": "cycle"})
        if depth > _MAX_HELPER_DEPTH:
            raise IdentityError(f"classes and helpers of {owner!r} nest deeper than {_MAX_HELPER_DEPTH} "
                                f"levels (at {cls.__qualname__}); simplify or use depends_on")
        self.stack.append(key)
        try:
            try:
                norm, readable = self._source(cls, klass=True)
            except _SourceEditedError:
                raise
            except StrategySourceError as e:
                if issubclass(cls, tuple) and hasattr(cls, "_fields"):  # collections.namedtuple("T", "a b")
                    try:
                        defaults = canonical_value(dict(getattr(cls, "_field_defaults", {})), "defaults")
                    except UnstableParamError:
                        defaults = "?"
                    norm = "namedtuple:" + json.dumps([list(cls._fields), defaults])
                    readable = f"# namedtuple {cls.__qualname__}{tuple(cls._fields)}"
                else:
                    raise self._capture_error(
                        owner, name, "class", cls, f"the source of class {cls.__qualname__} cannot be read "
                        f"({e}).") from e
            if self._record:
                self.sources.append((cls.__qualname__, readable))
            members: dict[str, str] = {}
            attrs: dict[str, str] = {}
            was = self._record
            self._record = False  # the class source above already shows its methods
            try:
                for mname, m in sorted(vars(cls).items()):
                    fs = _member_functions(m)
                    for f in fs:
                        members[mname + "/" + f.__name__] = self.function_ref(f, depth + 1, cls.__qualname__, mname)
                    if not fs:
                        self._class_attr(cls, mname, m, attrs)
                bases = [self.value(owner, name, b, "base class", depth + 1) for b in cls.__bases__
                         if b is not object]
            finally:
                self._record = was
            body = json.dumps({"src": norm, "members": members, "attrs": attrs, "bases": bases}, sort_keys=True, separators=(",", ":"))
            ref = json.dumps({"$class": hashlib.sha256(body.encode()).hexdigest()})
        finally:
            self.stack.pop()
        self.memo[key] = ref
        return ref

    def _class_attr(self, cls: type, name: str, m, attrs: dict) -> None:
        """A class-level value: simple constants and arrays are part of the class's hash, other
        public attributes are reported as uncaptured."""
        if isinstance(m, (staticmethod, classmethod, property, cls)):
            return  # functions handled above; enum members are defined by the class text
        dunder = name.startswith("__") and name.endswith("__")
        if isinstance(m, (np.ndarray, pd.DataFrame, pd.Series, pd.Index)):
            try:
                attrs[name] = data_id(m)
            except IdentityError:
                self.uncaptured.add(f"{cls.__qualname__}.{name}")
        elif _is_simple_constant(m):
            if not (dunder and name in _GENERATED_ATTRS):
                attrs[name] = canonical_value(m, name)
        elif not name.startswith("_"):
            self.uncaptured.add(f"{cls.__qualname__}.{name}")

    def digest(self, fn: types.FunctionType, depth: int, root: bool = False, library: bool = False) -> str:
        key = id(fn)
        if key in self.memo:
            return self.memo[key]
        if key in self.stack:
            return "cycle"  # recursion: the function is already being hashed
        self.stack.append(key)
        try:
            d = self._digest(fn, depth, root, library)
        finally:
            self.stack.pop()
        self.memo[key] = d
        return d

    def _digest(self, fn: types.FunctionType, depth: int, root: bool, library: bool = False) -> str:
        was_root, was_top = self._in_root, self._top
        self._in_root = root
        try:
            return self._digest_inner(fn, depth, root, library)
        finally:
            self._in_root, self._top = was_root, was_top

    def _digest_inner(self, fn: types.FunctionType, depth: int, root: bool, library: bool = False) -> str:
        if library:  # a library wrapper: its code by name, only what it captures is hashed
            norm = "lib:" + _qualname(fn)
        else:
            norm, readable = self._source(fn)
            if self._record:
                self.sources.append((getattr(fn, "__qualname__", "?"), readable))
        code = fn.__code__
        qn = getattr(fn, "__qualname__", "?")
        caps: dict[str, dict[str, str]] = {"closure": {}, "defaults": {}, "globals": {}}

        def ignored(name: str) -> bool:
            # ignore_captures: a bare name covers the strategy's own captures; "function.name" also
            # reaches a helper's (or a decorator layer's) variable, e.g. "memoized.cache"
            for spec in ((name,) if root else ()) + (f"{qn}.{name}",):
                if spec in self.ignore:
                    self.matched.add(spec)
                    return True
            return False

        def put(group: str, name: str, v, where: str):
            if ignored(name):
                return
            self._top, self._top_value = name, v
            s = self.value(qn, name, v, where, depth)
            if s is not None:
                caps[group][name] = s
                self.digests[f"{qn}.{group}.{name}"] = hashlib.sha256(s.encode()).hexdigest()[:16]
                self.specs[f"{qn}.{group}.{name}"] = name if root else f"{qn}.{name}"
            elif group == "globals":
                self.uncaptured.add(name)

        for name, cell in zip(code.co_freevars, fn.__closure__ or ()):
            if ignored(name):
                continue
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
        for name in sorted(set() if library else _global_names(code) - local):
            if name in fn.__globals__:
                put("globals", name, fn.__globals__[name], "global")
        body = json.dumps({"src": norm, **caps}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode()).hexdigest()


def _is_generated(f) -> bool:
    """True when the function under any wrapper was made by ``exec``/``eval`` (dataclass,
    namedtuple) or lives in a library (``dataclasses._replace`` appears as ``__replace__`` on 3.13
    only): none of it is the user's logic, and it must not make ids differ between Pythons."""
    inner = _layers(f)[-1]
    return isinstance(inner, types.FunctionType) and (
        inner.__code__.co_filename.startswith("<") or _is_library(inner))


_GENERATED_ATTRS = frozenset({"__module__", "__qualname__", "__doc__", "__firstlineno__", "__static_attributes__",
                              "__match_args__", "__slots__", "__hash__", "__orig_bases__"})
_GENERATED_FUNCS = frozenset({"__annotate__", "__annotate_func__", "__conditional_annotations__"})


def _member_functions(m) -> list[types.FunctionType]:
    """The plain functions behind a class attribute (methods, static/class methods, properties).
    Functions generated by ``dataclass`` / ``namedtuple`` / ``NamedTuple`` (their code lives in
    ``<string>``) and Python 3.14's ``__annotate__`` have no source: the class text covers them."""
    if isinstance(m, (staticmethod, classmethod)):
        m = m.__func__
    fs = [f for f in (m.fget, m.fset, m.fdel) if isinstance(f, types.FunctionType)] if isinstance(m, property) \
        else [m] if isinstance(m, types.FunctionType) else []
    return [f for f in fs if f.__name__ not in _GENERATED_FUNCS and not _is_generated(f)]


def _is_simple_constant(v) -> bool:
    """Immutable plain data: what counts as a module-level *constant* (lists and dicts do not:
    they are mutable state, and a counter or cache in one would re-key the strategy on every run)."""
    if v is None or isinstance(v, (bool, int, float, str, bytes)):
        return True
    if isinstance(v, (tuple, frozenset)):
        return all(_is_simple_constant(x) for x in v)
    return False


def _capture_msg(fn_name: str, name: str, where: str, v, detail: str, spec: str) -> str:
    return (f"strategy {fn_name!r} captures {where} {name!r} (a {type(v).__module__}."
            f"{type(v).__qualname__}) that has no stable hash: {detail} "
            "Fix it by (a) passing the value as a param in the grid instead of capturing it, "
            "(b) building it inside the strategy, (c) capturing plain data (numbers, strings, "
            "tuples, arrays, DataFrames) or (d) if it cannot change the strategy's output "
            f"(a logger, a lock), exclude it with @study.strategy(ignore_captures=[{spec!r}]) "
            "(a random generator's state does change the output: pass a seed instead).")


_SKIP_INSTANCE_ATTRS = frozenset({"__module__", "__name__", "__qualname__", "__doc__", "__wrapped__", "__dict__",
                                    "__orig_class__"})


def _lazy_names(cls: type) -> set[str]:
    """Names of ``functools.cached_property`` attributes: their values are filled in on first use
    and live in the instance ``__dict__``, so they are neither part of the identity nor drift."""
    return {k for c in cls.__mro__ for k, a in vars(c).items() if isinstance(a, functools.cached_property)}


def _instance_vars(v) -> dict:
    out = dict(getattr(v, "__dict__", None) or {})
    for k in _lazy_names(type(v)):
        out.pop(k, None)
    for klass in type(v).__mro__:
        slots = getattr(klass, "__slots__", ())
        for sl in ((slots,) if isinstance(slots, str) else slots):
            if sl not in ("__dict__", "__weakref__") and hasattr(v, sl):
                out[sl] = getattr(v, sl)
    return out


def _is_project_instance(v) -> bool:
    return (not isinstance(v, (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType))
            and not is_library_module(getattr(type(v), "__module__", None)))


def _data_leaf(v):
    """Arrays, Series, frames and indexes inside a captured container are hashed by content
    (no ``tolist()``: a dict holding a 5M-element array is as fast as the bare array)."""
    if isinstance(v, (np.ndarray, pd.DataFrame, pd.Series, pd.Index)):
        try:
            return {"$data": data_id(v)}
        except IdentityError as e:
            raise UnstableParamError(str(e)) from e
    return None


# -- the files the sources came from ---------------------------------------------------------

def _file_digest(path: str) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None  # not a file (a notebook cell, a string): nothing to compare


def _note_file(cache: dict, path: str | None) -> None:
    """Remember the digest of a source file the first time one of its functions is read. Reading
    another function of a file that changed since is refused: its text would not be the code that
    was imported."""
    if not path or path.startswith("<"):
        return
    key = ("file", path)
    now = _file_digest(path)
    if now is None:
        return
    if key in cache and cache[key] != now:
        raise _edited_error(path)
    cache.setdefault(key, now)


def _check_against_import(obj, path: str, klass: bool, cache: dict) -> None:
    """Raise if the file was edited after the module that holds ``obj`` was imported.

    Module loaded by the plain source loader: compile the file as it is now and look for the
    running function's code in it (same name, first line, bytecode and constants). A touched file
    with the same code is not an edit. Any other loader (pytest's assertion rewriting, import
    hooks that instrument code) compiles differently, so there the module's ``.pyc`` is used: it
    records the source's modification time and size, and when those differ from the file now and
    the pyc holds the running code, the edit is real. With no module, no usable pyc, or a pyc that
    is not what was loaded (``-B``, exec, notebooks, zip, frozen, sourceless) nothing is checked."""
    try:
        fns = [obj] if not klass else [
            f for m in vars(obj).values() for f in _member_functions(m) if isinstance(f, types.FunctionType)]
        for fn in fns:
            if isinstance(fn, types.FunctionType):
                _check_function(fn, path, cache)
    except StrategySourceError:
        raise
    except Exception:  # noqa: BLE001 - a check that cannot run is not an alarm
        return


def _check_function(fn: types.FunctionType, path: str, cache: dict) -> None:
    mod = sys.modules.get(getattr(fn, "__module__", None) or "")
    mfile = getattr(mod, "__file__", None)
    if not mfile or os.path.realpath(mfile) != os.path.realpath(path):
        return
    loader = getattr(getattr(mod, "__spec__", None), "loader", None) or getattr(mod, "__loader__", None)
    if type(loader) is importlib.machinery.SourceFileLoader:
        fresh = cache.get(("fresh", path))  # one compile per file (a later edit is caught by the digest)
        if fresh is None:
            try:
                with warnings.catch_warnings():  # -W error must not turn a SyntaxWarning into "edited"
                    warnings.simplefilter("ignore")
                    fresh = cache[("fresh", path)] = compile(Path(path).read_bytes(), path, "exec",
                                                             dont_inherit=True)
            except SyntaxError:
                raise _edited_error(path) from None
        if not _contains_code(fresh, fn.__code__):
            raise _edited_error(path)
        return
    cached = getattr(getattr(mod, "__spec__", None), "cached", None) or getattr(mod, "__cached__", None)
    if not cached:
        return
    with open(cached, "rb") as fh:
        head = fh.read(16)
        body = fh.read()
    if len(head) < 16 or head[:4] != importlib.util.MAGIC_NUMBER or int.from_bytes(head[4:8], "little") != 0:
        return  # hash-based pycs validate themselves at import
    st = os.stat(path)
    if (int.from_bytes(head[8:12], "little") == (int(st.st_mtime) & 0xFFFFFFFF)
            and int.from_bytes(head[12:16], "little") == (st.st_size & 0xFFFFFFFF)):
        return
    if _contains_code(marshal.loads(body), fn.__code__):
        raise _edited_error(path)


# CPython 3.12.0-3.12.2 compiles some nested f-strings with a stray empty-string constant that
# shifts the bytecode, and not always the same way twice; there the bytecode is left out of the key.
_LOOSE_BYTECODE = (3, 12, 0) <= sys.version_info[:3] < (3, 12, 3)


def _code_key(c: types.CodeType) -> tuple:
    """A code object by value: name, first line, names, constants (nested code the same way) and,
    except on the builds above, the bytecode. Code objects are not compared directly: their
    equality also covers line tables, which differ between two compiles of one text."""
    return (c.co_name, c.co_firstlineno, b"" if _LOOSE_BYTECODE else c.co_code, c.co_names,
            tuple(_value_key(k) for k in c.co_consts if k is not None and k != ""))


def _value_key(k) -> tuple:
    """A constant by value, independent of iteration order: a frozenset (``x in {"a", "b"}``) lists
    its elements in an order that changes with the hash seed and with a pyc round trip."""
    if isinstance(k, types.CodeType):
        return ("code", _code_key(k))
    if isinstance(k, tuple):
        return ("t", tuple(_value_key(x) for x in k))
    if isinstance(k, frozenset):
        return ("f", tuple(sorted(repr(_value_key(x)) for x in k)))
    return (type(k).__name__, repr(k))


def _contains_code(code: types.CodeType, target: types.CodeType) -> bool:
    want = _code_key(target)
    stack = [code]
    while stack:
        c = stack.pop()
        if (c.co_name, c.co_firstlineno) == want[:2] and _code_key(c) == want:
            return True
        stack.extend(k for k in c.co_consts if isinstance(k, types.CodeType))
    return False


class _SourceEditedError(StrategySourceError):
    """A source file changed since import (not 'the source cannot be read': never converted)."""


def _edited_error(path: str) -> StrategySourceError:
    return _SourceEditedError(
        f"source file {path} was edited after import; restart your session. honestsweep reads each "
        "function's source once and will not record the code that is running under the text of an "
        "edited file.")


def check_source_files(cache: dict) -> None:
    """Raise StrategySourceError when a source file read for the strategy changed since it was first read."""
    for key, digest in list(cache.items()):
        if isinstance(key, tuple) and key[:1] == ("file",) and _file_digest(key[1]) not in (None, digest):
            raise _edited_error(key[1])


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

def _root_parts(walk: _Walk, fn, depth: int = 0) -> list[str]:
    """Digests of what the registered object runs: a function with every wrapper layer, a
    ``functools.partial`` (its function, then its arguments), or a bound method (its function, then
    the object it is bound to)."""
    name = getattr(fn, "__qualname__", None) or getattr(getattr(fn, "func", None), "__qualname__", repr(fn))
    if depth > 4:
        raise StrategySourceError(f"cannot read the source of strategy {name!r} (nested partials or methods)")
    if isinstance(fn, functools.partial):
        args = walk.value(name, "arguments", [list(fn.args), dict(fn.keywords)], "partial argument", 0)
        return [*_root_parts(walk, fn.func, depth + 1), args or ""]
    if isinstance(fn, types.MethodType):
        owner = walk.value(name, "self", fn.__self__, "bound object", 0)
        return [*_root_parts(walk, fn.__func__, depth + 1), owner or ""]
    layers = _layers(fn)
    if not layers or not isinstance(layers[-1], types.FunctionType):
        raise StrategySourceError(
            f"cannot read the source of strategy {name!r} (it is not a plain Python function); "
            "define it in a .py file as a normal top-level function")
    out = []
    for x in layers:
        if isinstance(x, types.FunctionType):
            out.append(walk.digest(x, 0, root=True))
        else:  # a class-based decorator: its class and state
            out.append(walk._instance_ref(x, name, "wrapper", "wrapper", 1))
    return out


def strategy_identity(fn: Callable, depends_on: Iterable[Callable] | None = None,
                      ignore_captures: Iterable[str] = (), *,
                      source_cache: dict | None = None) -> StrategyIdentity:
    """Identity of a strategy function (and optional extra helpers): see the module docstring.

    ``source_cache`` (a dict the caller keeps) holds the normalized source of every function and
    class seen; pass the same dict on later calls to keep the source read the first time and refresh
    only what the function captures.

    Raises StrategySourceError when the source cannot be read, UnstableCaptureError when a
    captured value has no stable hash and IdentityError when ``ignore_captures`` names something
    the strategy does not capture.
    """
    if isinstance(ignore_captures, str):
        ignore_captures = [ignore_captures]
    ignore = frozenset(ignore_captures)
    walk = _Walk(ignore, source_cache)
    parts = _root_parts(walk, fn)  # the strategy and every decorator layer
    for extra in depends_on or ():
        ex = _layers(extra)
        if not ex or not all(isinstance(x, types.FunctionType) for x in ex):
            raise StrategySourceError(f"cannot read the source of depends_on entry {extra!r}")
        parts.extend(walk.digest(x, 0) for x in ex)
    unmatched = sorted(ignore - walk.matched)
    if unmatched:
        raise IdentityError(
            f"ignore_captures names {unmatched} but strategy {getattr(fn, '__qualname__', '?')!r} has no "
            "closure variable, default argument or global of that name (a typo?). It only covers the "
            "strategy function's own captures, not those of helpers it calls.")
    if source_cache is not None:
        check_source_files(source_cache)  # an edited file is refused, never hashed
    digest = hashlib.sha256(("honestsweep-code-c1\0" + "\0".join(parts)).encode()).hexdigest()
    src = "\n\n".join(f"# {qn}\n{s}" if i else s for i, (qn, s) in enumerate(walk.sources))
    depends_modules = {getattr(x, "__module__", None) for x in (depends_on or ())}
    uncaptured = {n for n in walk.uncaptured if walk.module_names.get(n) not in depends_modules - {None}}
    return StrategyIdentity(tag(digest, CODE_ID_HEX), src, tuple(sorted(uncaptured)), dict(walk.digests),
                            dict(walk.specs))


def code_id(fn: Callable, depends_on: Iterable[Callable] | None = None,
            ignore_captures: Iterable[str] = ()) -> str:
    """``v1-`` + 128-bit hash of a strategy; see :func:`strategy_identity`."""
    return strategy_identity(fn, depends_on, ignore_captures).code_id

