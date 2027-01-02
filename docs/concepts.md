# What counts as a trial

The deflated Sharpe ratio is only as honest as the trial count N that goes into it. This page
says exactly what honestsweep counts as one trial, what it counts as the same trial, and, just
as important, what it cannot see. Every claim below has a snippet next to it, and every snippet is
run by the test suite (see [How this page is tested](#how-this-page-is-tested)), so the printed
output is what the current code does.

!!! note "Scope"
    This page describes honestsweep as released on `main`. The identity helpers used below
    (`code_id`, `data_id`, `cache_key`, `canonical_params`) live in `honestsweep.identity`; they
    produce the `code_hash`, `data_hash` and `cache_key` values stored in the ledger. They are what
    the engine uses internally; you do not need to call them in normal use, but calling them is
    the quickest way to see what changes a hash. Identity strings are versioned: every one starts
    with `v1-` (hash scheme 1, see [the ledger format](ledger-format.md#hash-scheme-v1)).

## The rule

A **trial** is a distinct *(code hash, canonical parameters)* pair. N, as used by `honest()`, is the
number of such pairs ever recorded in the study's ledger, **failed ones included**. The data hash
is part of the *cache key* (so new data reruns everything) but **not** part of the count (more on
that [below](#different-data-windows)).

In full, a trial is the distinct *(hash scheme, code id, params)* for which evaluation was
dispatched and an outcome was recorded, whether it succeeded, failed or timed out:

- failed trials count;
- `1` and `1.0` (and `True`) are different parameter values, so they are different trials;
- `force=True` reruns a configuration but never adds to N;
- a different data window does not add trials (a documented limit, with a warning: see
  [different data windows](#different-data-windows)).

Setup used by every example on this page: a small null-return data set and a one-line strategy.

<!-- runnable -->
```python
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from honestsweep import Study
from honestsweep.identity import cache_key, canonical_params, code_id, data_id, strategy_identity

rng = np.random.default_rng(0)
idx = pd.bdate_range("2020-01-01", periods=500)
data = pd.DataFrame({"ret": rng.normal(0, 0.01, 500)}, index=idx)


def run(study, fn, grid=None, **kw):
    """Register `fn` as the strategy and run the grid in-process (n_jobs=1 keeps docs simple)."""
    study.strategy(fn)
    return study.run(grid or {"k": [5, 10, 20]}, n_jobs=1, progress=False, **kw)


def v1(data, k):
    # first version
    return data["ret"].rolling(k).mean().shift(1).fillna(0)
```

Strategy functions must live in a `.py` file (honestsweep reads their source), which is why the
snippets here are run from a script rather than typed into a bare REPL. The docs test runs them
under `if __name__ == "__main__":`; do the same in your own scripts when you use `n_jobs > 1`
([why](troubleshooting.md#missing-if-__name__-__main__-guard)).

## What goes into `code_hash`

`code_id(fn, depends_on=None)` is `v1-` plus 32 hex digits of a SHA-256 over the **normalized AST**
of the strategy's source, its captured closure values and default arguments, the helper functions
it calls, and the simple module-level constants it reads. The walk does not use `ast.dump` or
bytecode, so the same source gives the same hash on Python 3.11, 3.12, 3.13 and 3.14.

### Normalized away: these do not change it

Comments, docstrings, whitespace and layout, the function's own name, and the decorator *text* on
the strategy (the decorator's own code and the values it closes over are hashed: see below).

<!-- runnable -->
```python
def v1_reformatted(data, k):
    """A docstring that was not there before."""
    return (
        data["ret"]  # comment
        .rolling(k).mean()
        .shift(1).fillna(0)
    )


def dec(fn):
    return fn


@dec
def v1_decorated(data, k):
    return data["ret"].rolling(k).mean().shift(1).fillna(0)


h = code_id(v1)
print("reformatted/docstring:", code_id(v1_reformatted) == h)
print("decorated:", code_id(v1_decorated) == h)
```

<!-- output -->
```text
reformatted/docstring: True
decorated: True
```

### Changes it: any real edit, even a no-op one

Changing a constant, an argument name, a type annotation, or even `0` to `0.0` produces a new hash.
That is deliberate: honestsweep cannot know that your edit was harmless, and it errs on the side
of counting.

<!-- runnable -->
```python
def v1_float_zero(data, k):
    return data["ret"].rolling(k).mean().shift(1).fillna(0.0)


def v1_renamed_arg(data, n):
    return data["ret"].rolling(n).mean().shift(1).fillna(0)


def v1_annotated(data, k: int):
    return data["ret"].rolling(k).mean().shift(1).fillna(0)


print("0 -> 0.0:", code_id(v1_float_zero) != h)
print("k -> n:", code_id(v1_renamed_arg) != h)
print("annotation:", code_id(v1_annotated) != h)
```

<!-- output -->
```text
0 -> 0.0: True
k -> n: True
annotation: True
```

### Closure values and default arguments are logic

A factory that builds `make(5)` and `make(7)` gives two different strategies, and so do two
different default arguments.

<!-- runnable -->
```python
def make(w):
    def f(data, k):
        return data["ret"].rolling(k).mean().shift(1).fillna(0) * w
    return f


def with_default(data, k, w=1):
    return data["ret"].rolling(k).mean().shift(1).fillna(0) * w


def with_other_default(data, k, w=2):
    return data["ret"].rolling(k).mean().shift(1).fillna(0) * w


print("make(5) vs make(5):", code_id(make(5)) == code_id(make(5)))
print("make(5) vs make(7):", code_id(make(5)) == code_id(make(7)))
print("w=1 vs w=2 default:", code_id(with_default) == code_id(with_other_default))
```

<!-- output -->
```text
make(5) vs make(5): True
make(5) vs make(7): False
w=1 vs w=2 default: False
```

Captured NumPy arrays and pandas objects are hashed by **content**. An instance of your own class is
hashed by its class code and its attributes. Anything that has no stable
form, such as a lock, a file handle or a random generator, is an **error**, not a silent skip: two
different captured objects must not count as one trial.

<!-- runnable -->
```python
import threading

from honestsweep.errors import UnstableCaptureError


def make_from(w):
    def f(data, k):
        return data["ret"].rolling(k).mean().shift(1).fillna(0) * w[0]
    return f


class Model:
    def __init__(self):
        self.lock = threading.Lock()  # a lock has no stable hash


print("list [1,2] vs [1,9]:", code_id(make_from([1, 2])) == code_id(make_from([1, 9])))
print("array [1,2] vs [1,9]:",
      code_id(make_from(np.array([1, 2]))) == code_id(make_from(np.array([1, 9]))))
try:
    code_id(make_from(Model()))
except UnstableCaptureError as e:
    print("UnstableCaptureError:", str(e).split(" that has")[0])
print("excluded by name:", code_id(make_from(Model()), ignore_captures=["w"]).startswith("v1-"))
```

<!-- output -->
```text
list [1,2] vs [1,9]: False
array [1,2] vs [1,9]: False
UnstableCaptureError: strategy 'make_from.<locals>.f' captures closure variable 'w' (a __main__.Model)
excluded by name: True
```

The error message lists the fixes: pass the value as a grid parameter, build it inside the
strategy, capture plain data instead, or, when the object cannot change the output (a logger, a
lock), exclude it with `@study.strategy(ignore_captures=["name"])`. The list covers the strategy
function's own closure variables, defaults and globals only (not those of helpers it calls), and a
name that matches none of them is an error, so a typo cannot silently leave something hashed.

### Helpers and constants the strategy reads are hashed

Functions your strategy calls by name, at any depth, and module-level constants it reads, are part
of its hash: edit a helper and `code_id(strategy)` moves. Functions that live in the standard
library or in site-packages are recorded by name only; their version is not part of the hash.

The line between "library" and "yours" is the file's path. A helper under `site-packages` (a
regular `pip install`) is recorded by name; the same file reached from a project path or an
editable install (`pip install -e`) is project code and is hashed by its source. So one helper can
give different ids in those two setups, and an edit to an installed copy under `site-packages` is
invisible to the hash. Vendor it into your project, or list it in `depends_on`, if its logic is
part of the strategy.

A `functools.partial` (captured, a default, a global, or the strategy itself) is its function plus
its bound arguments. A bound method is its function plus the object it is bound to. A numba
dispatcher (`@njit`, `@jit`, `@vectorize`: anything with a `py_func`) is transparent: its Python
source is hashed. A class-based decorator built with `functools.update_wrapper` is its class and
its attributes, plus the function it wraps. An instance of a project class that is not a
dataclass, enum or namedtuple is its class code plus its `vars()`, each value hashed as any
other capture (except `functools.cached_property` values, which are filled in on first use and are neither part of the id nor drift); an attribute with no stable form (a lock, a logger, a pool, a random generator) is
an `UnstableCaptureError` that names it and prints the `ignore_captures=[...]` to use. Dicts, lists
and tuples that hold arrays, Series or DataFrames (a `{symbol: df}` of assets) hash those by
content at the speed of the bare array.

<!-- runnable -->
```python
def helper_a(x):
    return x + 1


def helper_b(x):
    return x + 2


helper = helper_a


def uses_helper(data, k):
    return data["ret"].rolling(k).mean().shift(1).fillna(0) + helper(0) * 0


before = code_id(uses_helper)
helper = helper_b  # "edit" the helper
print("helper edited:", code_id(uses_helper) == before)


def outer(x):
    return inner(x)


inner = helper_a


def uses_outer(data, k):
    return data["ret"] * outer(k)


b1 = code_id(uses_outer)
inner = helper_b  # edit the helper's helper
print("edit one level down:", code_id(uses_outer) == b1)
```

<!-- output -->
```text
helper edited: False
edit one level down: False
```

What is *not* reachable by name is not seen: a function looked up in a registry, by `getattr`,
imported dynamically, or reached through an imported module (`signals.compute(d)` records only the
module name, so edits inside `compute` are invisible). List
those functions in `depends_on`; their source is then folded in (the order of the
list matters).

<!-- runnable -->
```python
REGISTRY = {"a": helper_a, "b": helper_b}


def picks(data, k, which="a"):
    return data["ret"] * REGISTRY[which](k)


r1 = code_id(picks)
r2 = code_id(picks, depends_on=list(REGISTRY.values()))
REGISTRY["a"] = lambda x: x + 100  # swap a registry entry
print("registry edited, not listed:", code_id(picks) == r1)
print("registry edited, listed in depends_on:",
      code_id(picks, depends_on=list(REGISTRY.values())) == r2)
```

<!-- output -->
```text
registry edited, not listed: True
registry edited, listed in depends_on: False
```

### Decorators, classes and module-level values

A decorated strategy is hashed layer by layer: the wrapper a decorator returns (written with
`functools.wraps` or not) contributes its own source and the values it closes over, so `@cost(1)`
and `@cost(50)` are different trials even though the strategy's text is identical. Only
`functools.lru_cache`/`cache` wrappers are ignored. A wrapper from an installed package is hashed
by name plus what it closes over (`libdec.cost(1)` versus `libdec.cost(50)`); a library decorator
that does not set `__wrapped__` is indistinguishable from a library function and is recorded by
name only.

A **project class** the strategy uses (defined in your code, not in the standard library or a
package) is hashed by the normalized source of its body and methods and of its project base
classes, and is named without its module: the same script run as `__main__` or imported, or moved
to another file, keeps its hash. Library classes are recorded by name. Simple class-level
constants and arrays (`k = 1`) are hashed with the class, an instance of a project dataclass, enum or
namedtuple carries its class's code with its values, and other public class attributes (a
`registry = {}`) are reported as uncaptured. Classes and functions generated by `dataclass`,
`namedtuple` and `NamedTuple` have no source: the class text (fields, defaults and decorator
arguments) covers them. A class reached as `module.Class` is recorded by name; so is a class whose
source cannot be read, which is an error unless you exclude it. Two definitions of one class name in
one file are told apart by `__firstlineno__` (Python 3.13+) or by their methods' line numbers; when
that is not possible you get an error that asks you to rename one.

A global the strategy reads is hashed when it is a simple constant (a number, string, bytes,
bool, `None`, or a tuple of those) or an array, Series or DataFrame (by content, as in a closure).
Other globals are **not** captured: lists, dicts and sets (mutable state: a counter or cache inside
one would otherwise re-key the strategy on every run), objects, enum members,
paths, and attributes of a module (`import config; config.WINDOW` records only the module name).
honestsweep lists the names it read but did not capture in an `identity.uncaptured_global`
diagnostic (`Honest.diagnostics`, the report, `honestsweep show`), and in
`StrategyIdentity.uncaptured`. Pass what matters as a grid parameter, a default argument or a
closure variable.

<!-- runnable -->
```python
SCALE = 1
BIG = pd.Series([1.0])


def reads_global(data, k):
    return data["ret"].rolling(k).mean().shift(1).fillna(0) * SCALE * BIG.iloc[0] * OPTIONS["w"]


OPTIONS = {"w": 1}
g1 = code_id(reads_global)
SCALE = 2
g2 = code_id(reads_global)
print("global SCALE 1 -> 2:", g2 == g1)
BIG = pd.Series([5.0])
g3 = code_id(reads_global)
print("global Series changed:", g3 == g2)
OPTIONS["w"] = 7
print("global dict changed:", code_id(reads_global) == g3)
print("reported as uncaptured:", strategy_identity(reads_global).uncaptured)
```

<!-- output -->
```text
global SCALE 1 -> 2: False
global Series changed: False
global dict changed: True
reported as uncaptured: ('OPTIONS',)
```

The third line is a blind spot (`True` means "treated as the same code"), which is why the name is
reported. See [what this does not detect](#what-this-does-not-detect).

### The source is read once

honestsweep reads each function's source the first time it hashes it and keeps that text for the
life of the process (the `Study`), re-reading only the values the function captures. Editing the
`.py` file while a session is running therefore cannot record the old code's returns under the new
code's hash: restart the process (or re-register the strategy in a new `Study`) to pick up an edit.
`Study.code_hash` and `Study.trial_key` use the same rule as `run()`, so they agree with what is
recorded. The bytes of every source file it read are remembered too, and checked again before a
`run()` writes anything to the ledger. If any of those files changed since it was first read,
honestsweep raises `StrategySourceError` ("source file ... was edited after import; restart your
session") rather than store the edited text against code that is still the old one. This is a
file-content check, not a comparison of compiled code, so it never raises for a file that did not
change (pytest's assert rewriting, private names, multi-line strings and lambda defaults are all
fine). An edit made after import but before the first read is caught too: when the module was
loaded by the plain source loader, the file is compiled again and the running function's code must
be in the result (a file that was only touched, with the same code, passes); for modules loaded by
another loader (pytest's assertion rewriting), the module's `.pyc` modification time and size are
compared instead. Code with no module file (`exec`, notebook cells, zip imports) or no usable
`.pyc` is not checked this way, and an edit that is undetectable there is the one limit left.

What this check does not see, by design, because a check that can raise on an unedited file is worse
than a documented miss: an edit to a function's default argument values, to decorators, to
annotations or to parameter names; edits to the attribute values of a class that has no methods (a
dataclass, enum or namedtuple: the values and decorator arguments are in the class text, which is
hashed, but not compared with the imported module); and, on CPython 3.12.0 to 3.12.2, any edit that
changes only the compiled operations and not the names or constants (`x + G` to `x - G`, `<` to
`>`, `and` to `or`), because those builds compile some nested f-strings inconsistently, so the
bytecode is left out of the comparison. Every method of a class that is read is checked, not just
the first.

Any byte change to a file that was already read raises, even a comment that cannot change
behaviour. Users of IPython's `autoreload` (or `importlib.reload`) should start a new `Study`
after a reload: a `Study` that already read the file keeps raising until then.

### State the strategy changes while it runs

The identity is a **snapshot per `run()`**: taken when the run starts and reused by `code_hash`,
`trial_key` and `results()` until the next explicit `run()`. A strategy that updates something it
captures (a memoize cache, a counter, a list it appends to) would otherwise get a different id
after its first run and rerun everything as new trials. The run therefore checks, when it ends,
that the strategy did not change what it captures; if it did, it returns the results as usual and
reports an `identity.capture_drift` warning (a Python `UserWarning` and a diagnostic in
`Honest.diagnostics`) that names the variable and the exact `ignore_captures=[...]` to use. The
trials are recorded under the snapshot; an exception would hide results that were already paid for.
Until the variable is excluded, the next `run()` sees a different id and reruns everything. Exclude such state with
`ignore_captures`: a bare name for the strategy's own variable, `"function.name"` for a helper's
(for example `ignore_captures=["memoized.cache"]`). Only in-process runs can notice this: a
strategy run in worker processes updates the worker's copy.

### Source that cannot be read

A strategy defined in a string, a REPL, or a notebook cell without source has no `inspect`able
source. Registering it fails loudly rather than hashing something meaningless:

<!-- runnable -->
```python
ns = {}
exec("def f(data, k): return data", ns)
try:
    code_id(ns["f"])
except ValueError as e:
    print("ValueError:", str(e).split(" (")[0])
```

<!-- output -->
```text
ValueError: cannot read the source of strategy 'f'
```

## What goes into `data_hash`

`data_id(data)` hashes the **values, the index and the column names** (and the columns' own name,
a categorical's `ordered` flag and a date index's frequency) of a DataFrame or Series
(or an array, or a dict or list of those) from canonical bytes: int64 for integers, float64 for
floats (with one NaN and `-0.0` equal to `0.0`), nanoseconds since the epoch for datetimes, UTF-8
for strings. It therefore does not depend on the pandas or NumPy version, or on whether the index
is `datetime64[ns]` (pandas 2) or `datetime64[us]` (pandas 3). Any real change is a different data
hash, including a dtype change between integer and float, row order, a shifted index and a
renamed column. A value with no canonical form (a Python object in an `object` column) is an
`IdentityError`, never hashed by `repr`.

<!-- runnable -->
```python
d = data_id(data)
nudged = data.copy()
nudged.iloc[0, 0] += 1e-12
print("identical copy:", data_id(data.copy()) == d)
print("one value nudged by 1e-12:", data_id(nudged) == d)
print("column renamed:", data_id(data.rename(columns={"ret": "r"})) == d)
print("float32:", data_id(data.astype("float32")) == d)
print("rows reversed:", data_id(data.iloc[::-1]) == d)
print("index shifted a day:", data_id(data.set_axis(idx + pd.Timedelta(days=1))) == d)
```

<!-- output -->
```text
identical copy: True
one value nudged by 1e-12: False
column renamed: False
float32: False
rows reversed: False
index shifted a day: False
```

The hash is computed **once, when the `Study` is constructed**. See the in-place mutation
[caveat](#data-changed-in-place-after-the-study-was-created).

## Parameters and the cache key

Parameters are canonicalized to JSON with sorted keys and no spaces before hashing and storing: key
order does not matter, NumPy scalars become plain Python numbers, tuples become lists, sets are
sorted, and paths, enum members, dates, `Decimal` and dataclasses get tagged, OS-independent
forms. `1`, `1.0` and `True` are **different** parameters, so they are different trials. A value
with no stable form (an arbitrary object, a function, a DataFrame) is **refused** with an
`UnstableParamError` that names the parameter and its type: there is no `repr` fallback.

<!-- runnable -->
```python
print(canonical_params({"b": 1, "a": np.int64(2)}))
print("key order irrelevant:", canonical_params({"a": 2, "b": 1}) == canonical_params({"b": 1, "a": 2}))
print("tuple becomes list:", canonical_params({"a": (1, 2)}))
print("1 vs 1.0 distinct:", canonical_params({"a": 1}) != canonical_params({"a": 1.0}))
try:
    canonical_params({"a": object()})
except ValueError as e:
    print(type(e).__name__, "-", str(e).split(",")[0])
```

<!-- output -->
```text
{"a":2,"b":1}
key order irrelevant: True
tuple becomes list: {"a":[1,2]}
1 vs 1.0 distinct: True
UnstableParamError - param 'a' has a value of type builtins.object
```

Do not put arbitrary objects in parameters: a model name (a string) is a parameter, a model object
is not. The same function canonicalizes parameters for the cache key and for de-duplicating the
grid, and it runs before any trial, so a bad value stops the sweep before it writes anything.

Grids are expanded before any of this: a dict is a Cartesian product, a scalar is a single value,
and duplicate configurations are removed.

<!-- runnable -->
```python
from honestsweep.grid import expand_grid

print(expand_grid({"k": [1, 1, 2], "w": 0.5}))
```

<!-- output -->
```text
[{'k': 1, 'w': 0.5}, {'k': 2, 'w': 0.5}]
```

The **cache key** is `v1-` plus the SHA-256 of the scheme, the code id, the data id and the
canonical parameters, joined by NUL bytes:

<!-- runnable -->
```python
import hashlib

params = {"k": 5}
ch, dh = code_id(v1), data_id(data)
manual = "v1-" + hashlib.sha256(
    f"honestsweep\0v1\0{ch}\0{dh}\0{canonical_params(params)}".encode()).hexdigest()
print("cache_key is sha256(scheme|code|data|params):", cache_key(ch, dh, params) == manual)
print("different params, different key:", cache_key(ch, dh, {"k": 6}) != cache_key(ch, dh, params))
```

<!-- output -->
```text
cache_key is sha256(scheme|code|data|params): True
different params, different key: True
```

## Counting in practice

### Reruns, comments and reverts add nothing; edits add a full grid

<!-- runnable -->
```python
def v1_comment_only(data, k):
    """Same logic, new docstring."""
    return data["ret"].rolling(k).mean().shift(1).fillna(0)  # edited comment


def v2(data, k):
    return data["ret"].rolling(k).mean().shift(1).fillna(0) * 2


s = Study("edits", data=data)
for label, fn in [("v1", v1), ("v1 rerun", v1), ("comment-only edit", v1_comment_only),
                  ("logic edit (v2)", v2), ("revert to v1", v1)]:
    res = run(s, fn)
    print(f"{label:18} ledger rows={len(s.trials())}  N={res.honest().n_trials_raw}")
print("distinct code versions in ledger:", s.trials()["code_hash"].nunique())
```

<!-- output -->
```text
v1                 ledger rows=3  N=3
v1 rerun           ledger rows=3  N=3
comment-only edit  ledger rows=3  N=3
logic edit (v2)    ledger rows=6  N=6
revert to v1       ledger rows=6  N=6
distinct code versions in ledger: 2
```

Editing the logic made all three configurations new trials (N went from 3 to 6) even though you
only "changed one thing". That is the point: edit-and-rerun is searching. Reverting does **not**
undo it. The earlier trials are still in the ledger and still counted, and the old version's
results are served from the cache.

Growing a grid works the same way: only the configurations that are new are run and counted.

<!-- runnable -->
```python
res = run(s, v1, {"k": [5, 10, 20, 30]})
print("after adding k=30: ledger rows =", len(s.trials()), " N =", res.honest().n_trials_raw)
```

<!-- output -->
```text
after adding k=30: ledger rows = 7  N = 7
```

The ledger persists on disk, so a brand-new `Study` object (or a new Python session) with the same
name picks up the history:

<!-- runnable -->
```python
print("reopened ledger rows:", len(Study("edits", data=data).trials()))
```

<!-- output -->
```text
reopened ledger rows: 7
```

### Failed trials count

Exceptions, empty or NaN/inf returns, and zero-volatility returns (a constant series, so Sharpe is
undefined) are all recorded with `status="failed"`. They stay in N: a configuration that crashed
was still something you tried, and you could have fixed it and rerun it. Dropping failures would
let you hide search effort.

<!-- runnable -->
```python
def fragile(data, k):
    if k == 1:
        raise ValueError("boom")
    if k == 2:
        return data["ret"] * 0  # constant zero: Sharpe is undefined
    return data["ret"].rolling(k).mean().shift(1).fillna(0)


f = Study("failures", data=data)
res = run(f, fragile, {"k": [1, 2, 3, 4]})
t = f.trials()
print(t["status"].tolist())
print([str(e).splitlines()[0] for e in t["error"].dropna()])
h1 = res.honest()
print("N =", h1.n_trials_raw, " ok trials used for variance/clustering =", h1.n_trials_ok)
```

<!-- output -->
```text
['failed', 'failed', 'ok', 'ok']
['ValueError: boom', 'zero or undefined volatility']
N = 4  ok trials used for variance/clustering = 2
```

Two numbers, two jobs: `n_trials_raw` is N for deflation (all four). `n_trials_ok` is how many
return series exist for estimating the variance of Sharpes, effective N and PBO.

Failed trials are **not cache hits**, so the next run retries them. The retry leaves another
ledger row, but N does not grow because the (code hash, params) pair is the same:

<!-- runnable -->
```python
res = run(f, fragile, {"k": [1, 2, 3, 4]})
print("ledger rows:", len(f.trials()), " failed rows:", int((f.trials()["status"] == "failed").sum()),
      " N =", res.honest().n_trials_raw)
```

<!-- output -->
```text
ledger rows: 6  failed rows: 4  N = 4
```

### `force=True`

`force=True` reruns configurations that already have an `ok` trial. A forced rerun is **not**
a new trial (N does not grow), but the **latest result wins**: a new `ok` row is appended, the
stored return series is overwritten, and `results()`, `honest()`, the report and the CLI all read
the latest `ok` row per configuration. The older rows stay in the ledger as history (visible in
`study.trials()` and `honestsweep export`), though their return series are gone.

<!-- runnable -->
```python
calls = {"n": 0}


def drifting(data, k):
    calls["n"] += 1  # a nondeterministic strategy: different output on every call
    return data["ret"].rolling(k).mean().shift(1).fillna(0) + 0.001 * calls["n"] * (data["ret"] > 0)


dr = Study("force", data=data)
res = run(dr, drifting, {"k": [5, 10]})
stored = res.best()["sharpe"]
rows = len(dr.trials())
res = run(dr, drifting, {"k": [5, 10]}, force=True)
print("strategy was called again:", calls["n"] == 4)
print("history rows appended:", len(dr.trials()) == 2 * rows)
print("one row per configuration on read:", len(res.ok()) == 2)
print("stored Sharpe replaced:", res.best()["sharpe"] != stored)
print("N unchanged:", res.honest().n_trials_raw == 2)
```

<!-- output -->
```text
strategy was called again: True
history rows appended: True
one row per configuration on read: True
stored Sharpe replaced: True
N unchanged: True
```

`force` on a configuration that previously **failed** reruns it as usual (failures are always
retried) and adds another ledger row, still without changing N:

<!-- runnable -->
```python
res = run(f, fragile, {"k": [1, 2, 3, 4]}, force=True)
print("ledger rows:", len(f.trials()), " N =", res.honest().n_trials_raw)
```

<!-- output -->
```text
ledger rows: 10  N = 4
```

### `reset(confirm=True)`

`study.reset(confirm=True)` is the only way to lower N. It moves the whole study folder aside
to `<study>.reset-<timestamp>` (nothing is deleted, so the old history can still be opened), starts a
new empty one in its place (so the cache is gone too) and writes a line to the new ledger's `events`
table saying where the history went. Declared external trials and annotations are carried over.
Without `confirm=True` it refuses.

<!-- runnable -->
```python
try:
    s.reset()
except ValueError as e:
    print("ValueError:", e)
s.reset(confirm=True)
print("rows after reset:", len(s.trials()))
print("files in the new returns folder:", len(list((s.root / "returns").glob("*.parquet"))))
print("events:", [m.split(" to ")[0] for (m,) in s.ledger.con.execute("SELECT message FROM events")])
print("N after rerunning one version:", run(s, v1).honest().n_trials_raw)
```

<!-- output -->
```text
ValueError: reset() moves the study history aside; pass confirm=True
rows after reset: 0
files in the new returns folder: 0
events: ['study reset: 7 distinct trials moved']
N after rerunning one version: 3
```

The reset is honest about being a reset, but a ledger consumer has to look at `events` to see it.
If you want to start over without the trail, nothing stops you; see the next section.

### What is cached and what is rerun

| Situation | Cache key | Result |
| --- | --- | --- |
| Same code, same data, same params, previous `ok` trial | found | loaded from Parquet, not rerun, not a new trial |
| Same, but the previous trial `failed` | not an `ok` hit | rerun every time; N unchanged after the first failure |
| Logic edited (non-normalized change) | new code hash | everything reruns; every config is a new trial |
| Comment, docstring, whitespace, decorator, function name edited | unchanged | all cache hits |
| A helper the strategy calls, or a simple module-level constant it reads, edited | new code hash | everything reruns; every config is a new trial |
| Data changed (any value, index, column, dtype) | new data hash | everything reruns, but N is not increased (see below) |
| Grid grows | new params only | only the new configurations run and count |
| `force=True` | ignored for `ok` hits | rerun, new `ok` row appended, stored returns replaced, N unchanged |

## What this does NOT detect

honestsweep counts the trials it runs. It does not, and cannot, count the ones it does not run.
Each item below is demonstrated, followed by the remedy that exists today.

### Trials run outside the ledger

Calling your strategy function directly (in a notebook, in a REPL, in another script that does
not use the same study) leaves no trace. Neither does trying a different strategy in another
study with a different name.

<!-- runnable -->
```python
before = len(s.trials())
v1(data, 7)
v1(data, 8)
print("direct calls change the ledger:", len(s.trials()) != before)
print("another study name starts at zero:", len(Study("same-idea-other-name", data=data).trials()))
```

<!-- output -->
```text
direct calls change the ledger: False
another study name starts at zero: 0
```

Remedy: run every configuration you look at through `study.run`, and keep **one study per
idea**. `honestsweep show <study>` (the CLI) prints the number of ledger rows, distinct trials and
code versions, which is a quick check that the count matches your memory of the work:

<!-- runnable -->
```python
import contextlib
import io

from honestsweep.cli import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    main(["show", "failures"])
print(buf.getvalue().splitlines()[0])
```

<!-- output -->
```text
failures: 10 ledger rows, 4 distinct trials, 6 failed, 1 code version(s)
```

### Data-snooping before the ledger

Everything you learned about the data before the first `study.run` (plots, a quick manual
backtest, a conversation with a colleague who has seen the results) shaped the strategy and is in
no ledger. The same goes for ideas you discarded in your head. There is no code remedy; the
mitigation is process: write down the hypothesis first, hold out data you have never looked at,
and treat a deflated Sharpe as an upper bound on how convincing a result is.

### Different data windows

N is the number of distinct (code hash, params) pairs, and the **data hash is not part of it**.
Run the same grid on ten different periods and N stays at the grid size, while the ledger holds
ten times as many rows. Picking the best period is a search that N does not see.

honestsweep does not count these windows, by design, but it warns: when the ledger holds the
same (code hash, params) trials on more than one data hash, `honest()` emits a `UserWarning`,
adds a line to `flags`, sets `n_data_windows` (the most data hashes seen for one trial) and
`n_trials_multi_window` (how many trials were run on more than one), and the report and
`honestsweep show` print the same notice. N itself is unchanged.

<!-- runnable -->
```python
import warnings

w = Study("windows", data=data.iloc[:250])
run(w, v1)
w2 = Study("windows", data=data.iloc[250:])
res = run(w2, v1)
t = w2.trials()
print("ledger rows:", len(t), " distinct data hashes:", t["data_hash"].nunique())
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    h2 = res.honest()
print("warned:", any("data windows" in str(c.message) for c in caught),
      " windows:", h2.n_data_windows)
print("N =", h2.n_trials_raw, " ok trials on current window =", h2.n_trials_ok)
```

<!-- output -->
```text
ledger rows: 6  distinct data hashes: 2
warned: True  windows: 2
N = 3  ok trials on current window = 3
```

Remedy: make the window a parameter, so each window is a trial. The strategy slices its own data:

<!-- runnable -->
```python
def windowed(data, k, start):
    d = data.iloc[start:]
    return d["ret"].rolling(k).mean().shift(1).fillna(0)


w3 = Study("windows-as-param", data=data)
res = run(w3, windowed, {"k": [5, 10], "start": [0, 100, 200]})
print("N =", res.honest().n_trials_raw)
```

<!-- output -->
```text
N = 6
```

(Trials with different start dates have different return indexes. PBO aligns them on the
overlapping dates, so see the [FAQ](faq.md) caveat about common indexes.)

### Strategy variants hidden in config files or the environment

If your strategy reads a YAML/JSON file, an environment variable, or a module-level object that
is not a simple constant (a DataFrame, a model), a change there does not change the code hash, so
you get stale cache hits and no new trials.

<!-- runnable -->
```python
Path("cfg.json").write_text(json.dumps({"scale": 1}))


def reads_config(data, k):
    scale = json.loads(Path("cfg.json").read_text())["scale"]
    return data["ret"].rolling(k).mean().shift(1).fillna(0) * scale


c = Study("config", data=data)
run(c, reads_config)
Path("cfg.json").write_text(json.dumps({"scale": 2}))  # a different strategy variant
res = run(c, reads_config)
print("ledger rows after editing the config:", len(c.trials()), " N =", res.honest().n_trials_raw)
```

<!-- output -->
```text
ledger rows after editing the config: 3  N = 3
```

Nothing reran: the second run was served from the cache, and the results are from the **old**
config. Remedies, in order of preference:

1. Make the knob a grid parameter, so it is a recorded trial dimension.
2. Load the config outside the strategy and pass it in through a closure or default argument;
   plain values and arrays there are hashed.

<!-- runnable -->
```python
def make_configured(cfg):
    def f(data, k):
        return data["ret"].rolling(k).mean().shift(1).fillna(0) * cfg["scale"]
    return f


print("closed-over config 1 vs 2 gives different hashes:",
      code_id(make_configured({"scale": 1})) != code_id(make_configured({"scale": 2})))
```

<!-- output -->
```text
closed-over config 1 vs 2 gives different hashes: True
```

`force=True` does not rescue this: it refreshes the stored results, but the count does not
change and the hidden input is still not recorded, so the rerun leaves no trace of why the
numbers moved.

### Parameters outside the grid

Anything you vary by hand that is not in the grid is invisible unless the hash can see it. Simple
module-level constants and the helpers you call are hashed (shown earlier); environment variables,
files, and globals that are objects are not. Remedy: put every degree of freedom in the grid, or in
a hashed closure or default argument, and list functions that are reached dynamically in
`depends_on`.

### Data changed in place after the Study was created

The data hash is taken when `Study(...)` is constructed. If you then mutate the DataFrame, the
ledger keeps recording the old hash.

<!-- runnable -->
```python
mutable = data.copy()
m = Study("mutated", data=mutable)
mutable.iloc[0, 0] += 1  # in-place edit after construction
print("study still holds the old data hash:", m.data_hash != data_id(mutable))
```

<!-- output -->
```text
study still holds the old data hash: True
```

Remedy: do not mutate data after building a `Study`; construct a new `Study` for the new data.

### Deleting the ledger

The ledger is plain files. Removing the folder, or pointing `HONESTSWEEP_HOME` somewhere else,
restarts the count silently (unlike `reset`, nothing is logged).

<!-- runnable -->
```python
c.ledger.close()
shutil.rmtree(c.root)
print("rows after deleting the folder:", len(Study("config", data=data).trials()))
```

<!-- output -->
```text
rows after deleting the folder: 0
```

Remedy: commit or archive the ledger folder, and treat it as part of the research record.

### Other limits

- Reading `os.environ`, files, random number generator state or the network is not seen by the code
  hash (library calls are recorded by name). Put such values in the grid or a captured variable.
- Two lambdas on one source line are told apart by their names and constants, not only by the
  line's text; a multi-line lambda is hashed from whitespace-collapsed text, so reformatting it
  makes a new id.
- A date index's frequency is part of the data hash: the same frame reloaded from CSV or parquet
  loses it and gets a different `data_hash` (a cache miss; N is not affected).
- `int64` and nullable `Int64` with the same values are different data. A `dateutil` time zone and
  the same zone by name (`"UTC"`) are different data; `pytz`/`zoneinfo` names are stable.
- Project dataclasses and enums used as **params** are keyed by their qualified name and field
  values, not their module: two unrelated `Config` dataclasses with equal fields give the same key.
- `ignore_captures` on a helper's variable removes that variable from the hash, including a helper
  function passed in that way: it then hides the helper's logic.

For Optuna, the `space(trial)` call shape and the required `n_trials` are deliberate; see the
[design notes](guide.md#design-notes).

The statistics (variance of trial Sharpes, effective N, PBO) use only successful trials on the
current data; the [FAQ](faq.md) lists the remaining caveats of the deflation itself.

## How this page is tested

`tests/test_docs_concepts.py` extracts the Python blocks of this page and runs them, so the page
cannot drift from the code. The convention, which you can use for other pages:

* `<!-- runnable -->` on the line before a `python` fence marks the block as runnable.
  Unmarked `python` blocks are illustrative only.
* `<!-- output -->` before a `text` fence declares the exact stdout of the block above it; the test
  compares it line by line.
* All runnable blocks execute in order in one script, so later blocks can reuse earlier names. The
  script is wrapped in `if __name__ == "__main__":`, runs with `n_jobs=1`, and uses a temporary
  `HONESTSWEEP_HOME` and working directory.
* Blocks print booleans, counts and short strings, never hashes or Sharpe ratios, so the
  documented output holds across machines and library versions.
