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
import __future__

import ast
import copy
import dis
import functools
import hashlib
import inspect
import json
import linecache
import textwrap
import types
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..errors import IdentityError, StrategySourceError, UnstableCaptureError, UnstableParamError
from ._library import is_library_module, is_library_path, stable_type_name
from .data import data_id
from .params import canonical_value
from .scheme import CODE_ID_HEX, tag

_MAX_HELPER_DEPTH = 16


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
    capture_digests: dict = field(default_factory=dict, compare=False, repr=False)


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
        return textwrap.dedent(inspect.getsource(target))
    except (OSError, TypeError) as e:
        name = getattr(fn, "__qualname__", repr(fn))
        raise StrategySourceError(
            f"cannot read the source of strategy {name!r} ({e}); define it in a .py file "
            "as a normal top-level function") from e


def _const_key(c):
    if isinstance(c, types.CodeType):
        return ("code", _code_sig(c))
    if isinstance(c, tuple):
        return ("t", tuple(_const_key(x) for x in c))
    if isinstance(c, frozenset):
        return ("f", tuple(sorted(repr(_const_key(x)) for x in c)))
    return (type(c).__name__, repr(c))


def _code_sig(code: types.CodeType, doc: str | None = None) -> tuple:
    """What a code object is made of, without bytecode: its argument names, the names it loads
    (globals, attributes, free variables) and its constants, nested code included. Two compiles of
    the same text on one interpreter give the same signature; an edited text does not."""
    nargs = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
    # None and "" are left out: CPython 3.12.2 builds a stray empty string constant from an AST
    # that the compiler does not make from the same text (see _canon)
    consts = [c for i, c in enumerate(code.co_consts)
              if c is not None and c != "" and not (i == 0 and doc is not None and c == doc)]
    return (code.co_varnames[:nargs],
            tuple(sorted((set(code.co_names) | set(code.co_freevars)) - {"__class__"})),  # super() in a method
            tuple(sorted(repr(_const_key(c)) for c in consts)))


def _find_code(code: types.CodeType, name: str):
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            if c.co_name == name:
                return c
            inner = _find_code(c, name)  # e.g. inside the scope PEP 695 generics create
            if inner is not None:
                return inner
    return None


def _verify_source(fn, tree: ast.Module) -> None:
    """Refuse source text that is not the code that is running (the file was edited after import)."""
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if len(nodes) != 1 or len(tree.body) != 1:
        return  # a lambda or a fragment: no def to compile on its own
    node = copy.deepcopy(nodes[0])
    ast.increment_lineno(node, fn.__code__.co_firstlineno - 1)  # class bodies store their line number
    node.decorator_list = []
    body = node.body  # only the function's own docstring is excluded from the live constants
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        node.body = body[1:] or [ast.Pass()]
    parts = fn.__qualname__.split(".")
    tree_to_compile = ast.Module([node], [])
    if len(parts) >= 2 and parts[-2] != "<locals>":  # a method: compile it inside a class, so that
        wrapper = ast.parse(f"class {parts[-2]}:\n    pass")  # __private names are mangled and
        wrapper.body[0].body = [node]  # type: ignore[attr-defined]  # super() gets its __class__
        tree_to_compile = wrapper
    try:
        flags = fn.__code__.co_flags & __future__.annotations.compiler_flag
        module = compile(ast.fix_missing_locations(tree_to_compile), "<verify>", "exec",
                         flags=flags, dont_inherit=True)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return
    compiled = _find_code(module, node.name)
    if compiled is not None and _code_sig(compiled) != _code_sig(fn.__code__, fn.__doc__):
        raise StrategySourceError(
            f"the source of {fn.__qualname__!r} on disk is not the code that is running (the file was "
            "edited after it was imported?). honestsweep will not record the running code under the "
            "edited text's hash: restart the process, or reload the module, and register again.")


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
        tree = ast.parse(src)
    except SyntaxError:
        collapsed = " ".join(src.split())
        return "raw:" + collapsed + "|shape:" + _lambda_shape(fn), collapsed
    _verify_source(fn, tree)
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
    return textwrap.dedent("".join(lines[start(node) - 1:node.end_lineno]))


def _normalize_class(cls: type) -> tuple[str, str]:
    """(canonical text, readable source) of a project class. Decorators stay (``@dataclass(frozen=True)``
    changes behaviour); the class name does not."""
    src = _read_class_source(cls)
    try:
        tree = ast.parse(src)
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
        if not isinstance(v, _LRU_TYPE):  # cosmetic: caching does not change the result
            out.append(v)
        v = getattr(v, "__wrapped__", None)
    return out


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
        self.source_cache: dict = {} if source_cache is None else source_cache
        self.stack: list[int] = []
        self.memo: dict[int, str] = {}
        self.sources: list[tuple[str, str]] = []  # (qualname, readable source), first seen first
        self._record = True

    def _source(self, obj, klass: bool = False) -> tuple[str, str]:
        """Normalized (canonical, readable) source, read once per code object and then kept."""
        key = obj if klass else obj.__code__
        if key not in self.source_cache:
            self.source_cache[key] = _normalize_class(obj) if klass else _normalize(obj)
        return self.source_cache[key]

    # a value captured by closure / default / global
    def value(self, fn_name: str, name: str, v, where: str, depth: int) -> str | None:
        if callable(v) and hasattr(v, "__wrapped__"):  # functools.wraps, lru_cache ...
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
        if isinstance(v, np.ufunc) or (callable(v) and hasattr(v, "__qualname__")
                                       and is_library_module(getattr(v, "__module__", None))):
            return json.dumps({"$ref": _qualname(v)})  # library callables by name (np.mean ...)
        if isinstance(v, (np.ndarray, pd.DataFrame, pd.Series, pd.Index)):
            try:
                return json.dumps({"$data": data_id(v)})
            except IdentityError as e:
                raise UnstableCaptureError(_capture_msg(fn_name, name, where, v, str(e))) from e
        if where == "global" and not _is_simple_constant(v):
            return None  # other globals (mutable containers, objects) are not captured
        try:
            canon = canonical_value(v, name)
        except UnstableParamError as e:
            if where == "global":
                return None
            raise UnstableCaptureError(_capture_msg(fn_name, name, where, v, str(e))) from e
        tcls = type(v)
        if not is_library_module(getattr(tcls, "__module__", None)) and not isinstance(v, np.generic):
            # a dataclass / enum / namedtuple of a project class: its values AND its class code
            return json.dumps({"$inst": [canon, self.class_ref(tcls, depth + 1, fn_name, name)]})
        return canon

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
                    continue
                raise UnstableCaptureError(_capture_msg(
                    owner, name, "wrapped callable", layer, "it wraps a callable that is not a plain function."))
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
            except StrategySourceError as e:
                if issubclass(cls, tuple) and hasattr(cls, "_fields"):  # collections.namedtuple("T", "a b")
                    try:
                        defaults = canonical_value(dict(getattr(cls, "_field_defaults", {})), "defaults")
                    except UnstableParamError:
                        defaults = "?"
                    norm = "namedtuple:" + json.dumps([list(cls._fields), defaults])
                    readable = f"# namedtuple {cls.__qualname__}{tuple(cls._fields)}"
                else:
                        raise UnstableCaptureError(_capture_msg(
                        owner, name, "class", cls, f"the source of class {cls.__qualname__} cannot be read "
                        f"({e}).")) from e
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
            s = self.value(qn, name, v, where, depth)
            if s is not None:
                caps[group][name] = s
                self.digests[f"{qn}.{group}.{name}"] = hashlib.sha256(s.encode()).hexdigest()[:16]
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


def _capture_msg(fn_name: str, name: str, where: str, v, detail: str) -> str:
    return (f"strategy {fn_name!r} captures {where} {name!r} (a {type(v).__module__}."
            f"{type(v).__qualname__}) that has no stable hash: {detail} "
            "Fix it by (a) passing the value as a param in the grid instead of capturing it, "
            "(b) building it inside the strategy, (c) capturing plain data (numbers, strings, "
            "tuples, arrays, DataFrames) or (d) if it cannot change the strategy's output "
            f"(a logger, a lock), exclude it with @study.strategy(ignore_captures=[{name!r}]); for a "
            f"variable of a helper function, name the function: ignore_captures=['{fn_name}.{name}'].")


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
    layers = _layers(fn)
    if not layers or not all(isinstance(x, types.FunctionType) for x in layers):
        name = getattr(fn, "__qualname__", repr(fn))
        raise StrategySourceError(
            f"cannot read the source of strategy {name!r} (it is not a plain Python function); "
            "define it in a .py file as a normal top-level function")
    parts = [walk.digest(x, 0, root=True) for x in layers]  # the strategy and every decorator layer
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
    digest = hashlib.sha256(("honestsweep-code-c1\0" + "\0".join(parts)).encode()).hexdigest()
    src = "\n\n".join(f"# {qn}\n{s}" if i else s for i, (qn, s) in enumerate(walk.sources))
    depends_modules = {getattr(x, "__module__", None) for x in (depends_on or ())}
    uncaptured = {n for n in walk.uncaptured if walk.module_names.get(n) not in depends_modules - {None}}
    return StrategyIdentity(tag(digest, CODE_ID_HEX), src, tuple(sorted(uncaptured)), dict(walk.digests))


def code_id(fn: Callable, depends_on: Iterable[Callable] | None = None,
            ignore_captures: Iterable[str] = ()) -> str:
    """``v1-`` + 128-bit hash of a strategy; see :func:`strategy_identity`."""
    return strategy_identity(fn, depends_on, ignore_captures).code_id

