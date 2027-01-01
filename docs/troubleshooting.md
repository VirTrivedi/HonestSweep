# Troubleshooting

Every message on this page was produced by running the code in this repository (first captured
with honestsweep 0.1.0, Python 3.13 on macOS) and pasted unedited. Tracebacks are shortened to the lines that
matter. `tests/test_troubleshooting_doc.py` triggers several of these and checks that the quoted
text is still raised by the code and still appears on this page.

honestsweep itself never calls `warnings.warn`. Problems surface as exceptions, or as a `failed`
row in the ledger for a single trial. The one warning you may see comes from pandas and is
described under [Numbers look wrong](#numbers-look-wrong).

## My sweep crashes

### Missing `if __name__ == "__main__":` guard

Seen with `n_jobs` other than 1 on macOS and Windows, where worker processes are started with
`spawn` and re-import your script. Linux used `fork` by default before Python 3.14 and did not hit this in testing, but
Python 3.14 changed the Linux default to `forkserver`, which re-imports your script like `spawn`
does, so the guard is needed there too.

```text
        This probably means that you are not using fork to start your
        child processes and you have forgotten to use the proper idiom
        in the main module:

            if __name__ == '__main__':
                freeze_support()
                ...
...
concurrent.futures.process.BrokenProcessPool: A process in the process pool was terminated abruptly while the future was running or pending.
```

With `timeout=...` the same mistake shows up as:

```text
RuntimeError: timeout worker died during startup
```

**Cause.** The `Study(...)` and `study.run(...)` calls sit at the top level of the script, so each
worker re-runs them while importing it.

**Fix.** Put the `run` call under a guard. Defining the study and strategy at top level is fine.

```python
if __name__ == "__main__":
    res = study.run(grid, n_jobs=4)
```

### `cannot read the source of strategy ...`

```text
ValueError: cannot read the source of strategy 'g' (could not get source code); define it in a .py file as a normal top-level function
```

**Cause.** honestsweep hashes the strategy's source, and `inspect.getsource` cannot find it. This
happens for functions created with `exec`/`eval`, and for code typed into some interactive
shells.

**Fix.** Define the strategy in a `.py` file (or a notebook cell) as a normal `def`. A single-line
`lambda` in a file is accepted; a lambda whose source cannot be parsed on its own (for example
inside a multi-line expression) is hashed from its whitespace-collapsed text instead.

### `unknown backend`

```text
ValueError: unknown backend 'dask': choose 'local' or 'ray'
```

**Fix.** Use `backend="local"` (default) or `backend="ray"`.

### The Ray backend is not installed

```text
ImportError: the 'ray' backend requires Ray: pip install honestsweep[ray]
```

**Fix.** `pip install "honestsweep[ray]"`. The same applies to Optuna:
`ImportError: the Optuna adapter needs optuna: pip install honestsweep[optuna]`.

### `timeout` with the Ray backend

```text
ValueError: timeout is only supported by the 'local' backend
```

**Fix.** Drop `timeout` or use `backend="local"`.

### Invalid `timeout`

```text
ValueError: timeout must be a positive number of seconds or None, got 0
ValueError: timeout must be a positive number of seconds or None, got -1
ValueError: timeout must be a positive number of seconds or None, got '5'
```

**Fix.** Pass a positive number of seconds, or `None` for no limit.

### `sampler=` no longer exists

```text
TypeError: Study.run() no longer takes sampler=: adaptive search moved out of Study.run. Call honestsweep.adapters.optuna.run(study, optuna_study, space, n_trials, ...) instead.
```

**Fix.** Call `run(study, optuna_study, space, n_trials)` from `honestsweep.adapters.optuna`.
It has no `backend=`: it always runs on the local backend. `n_jobs=` (batch ask-and-tell) and
`timeout=` are supported. `n_trials=` left `Study.run` with `sampler=`.
Other mistakes with the Optuna adapter's `run`:

```text
ValueError: n_trials must be a positive integer when using an Optuna sampler
ValueError: optuna study must use direction='maximize' (objective is Sharpe)
TypeError: space must be a function space(trial) -> dict
```

Pass `n_trials=...`, create the Optuna study with `direction="maximize"`, and pass a function
`space(trial)` that returns the parameter dict as the first argument.

### Missing strategy or data

```text
RuntimeError: register a strategy with @study.strategy first
RuntimeError: Study needs data=... to run
```

**Fix.** Decorate your function with `@study.strategy` before calling `run`, and construct the
study with `Study(name, data=df)`.

### Invalid study name

```text
ValueError: invalid study name '': must be a plain folder name
ValueError: invalid study name 'a/b': must be a plain folder name
```

**Cause.** The name becomes a folder under `.honestsweep/` (or `$HONESTSWEEP_HOME`), so it cannot
be empty, `.`, `..`, or contain `/`, `\` or a NUL character.

### `database is locked`

```text
sqlite3.OperationalError: database is locked
```

Observed about 31 seconds after `study.run` started writing, while another connection held an
exclusive lock on `ledger.sqlite`. honestsweep waits 30 seconds for the lock before giving up.

**Cause.** Another process (for example a second sweep on the same study, or a SQLite client) has the ledger open for writing.

**Fix.** Close the other process, or run it against a different study name or
`HONESTSWEEP_HOME`. Do not put the ledger on a cloud-synced folder, and use a network filesystem from one machine only (see [network filesystems](ledger-format.md#network-filesystems)). Results already
written are kept; rerun the same grid to resume.

### `reset() moves the study history aside`

```text
ValueError: reset() moves the study history aside; pass confirm=True
```

**Fix.** `study.reset(confirm=True)`. This moves the whole study folder to `<study>.reset-<timestamp>` next to it (nothing is deleted) and starts a new, empty one; declared external trials and annotations are carried over.

## A trial fails but the sweep continues

A strategy error does not stop the sweep. The trial is stored with `status="failed"` and the
message in the `error` column (`study.trials()["error"]`). Failed trials count toward N and are
retried on the next run. The messages the harness itself adds:

```text
ValueError: strategy returned an empty series
ValueError: strategy returned 1 NaN values
ValueError: strategy returned inf values
zero or undefined volatility
```

An exception from your own code is recorded as `ExceptionType: message` followed by a short
traceback, for example `KeyError: 'nope'`. A timeout is recorded as `timeout after 30s`.

**Fix for NaN.** `shift`, `rolling` and `pct_change` produce leading NaNs. Use `.fillna(0)` or
drop them inside the strategy. **Fix for zero volatility.** A strategy that is flat (never
trades) has no Sharpe ratio; check the signal.

### `no successful trials`

```text
ValueError: no successful trials
```

Raised by `res.best()` and `res.honest()` when every trial for the current data failed. Look at
`study.trials()[["params", "status", "error"]]`.

## My cache never hits, or N keeps growing

N is the number of distinct (code hash, parameters) pairs ever run, failures included
([what counts as a trial](guide.md#what-counts-as-a-trial)). It grows for legitimate reasons:

- **You edited the strategy's logic.** Changing a constant counts, even one that cannot change
  the Sharpe ratio. Multiplying the returns by 0.5 and then by 0.6 gave this, same grid of two
  configurations each time:

    ```text
    growth: 2 ledger rows, 2 distinct trials, 0 failed, 1 code version(s)
    growth: 4 ledger rows, 4 distinct trials, 0 failed, 2 code version(s)
    ```

  Comments, docstrings, whitespace, the text of decorators on the strategy and the function name
  do not count (a decorator's own code and the values it closes over do).
- **You added parameter values.** Each new combination is a new trial. Old ones stay cached.
- **You edited a helper the strategy calls** (or one listed in `depends_on`), a module-level
  constant it reads, or a closure variable or default argument.
- **Some trials failed.** A failed trial is rerun on the next call, but the pair is counted once.
- **The data changed.** A new row, a different dtype or index gives new cache keys and everything
  reruns, although `honest()` still counts the whole ledger. See the
  [cache and resume](guide.md#cache-and-resume) section.
- **An Optuna sampler proposed new points.**

`honestsweep show <study>` prints the number of code versions seen, which tells you whether
edits are the reason.

### Python or pandas version changed

```text
UserWarning: study 'demo': this ledger was written under a different environment
(Python 3.12 -> 3.13): trial identities do not depend on these versions, so cached trials are
reused, but their stored returns were computed under the old environment and a rerun may give
slightly different numbers
```

honestsweep records the Python minor, pandas major, numpy major and its own version in the
ledger when the study gets its first trial. Opening the study under a different Python minor or
pandas major gives this warning once per process, and the same text appears in `honest().flags`,
in the report and as a `warning:` line in `honestsweep show`. Ledgers created before 0.2.0
record nothing and never warn.

Since 0.3.0 this is information, not a cache problem: `code_hash` (a canonical AST walk),
`data_hash` (canonical bytes, independent of the datetime unit) and `cache_key` are the same on
Python 3.11 to 3.14 and on pandas 2 and 3, so an upgrade does not rerun or re-count anything. The
warning stays because the *returns* already in the ledger were computed by the old libraries: a
rerun with `force=True` after an upgrade can differ in the last digits, or more if a library
changed behaviour. Ledgers written by honestsweep before 0.3.0 use an older hash format
(16-hex-digit hashes, Python-version dependent) and do not match new keys; start a new study.

### Stale cache after editing a global

The opposite problem: nothing reruns after you edit something the hash does not see. Simple
module-level constants the strategy reads (numbers, strings, tuples) and the helper functions it
calls **are** hashed: editing `SCALE = 1` to `SCALE = 5` is a new code version and reruns the
grid, and so does a global array, Series or DataFrame. What is not hashed is any other global: a
list, dict or set (mutable state), an object, an enum member, a module
attribute such as `config.WINDOW`, and anything read from files or the environment. The strategy's
`Honest.diagnostics` then carries an `identity.uncaptured_global` caution naming them. Editing those leaves the
cache untouched:

```text
== REF=[1]
best sharpe 0.08567360994996215 ledger rows 2
== REF=[5]
best sharpe 0.08567360994996215 ledger rows 2
```

**Cause.** Only the strategy's source, its closure values and default arguments, the functions it
calls, the simple constants it reads and the `depends_on` helpers are hashed.

**Fix.** Pass it as a parameter (`grid={"scale": [5]}`), make it a default argument or a closure
variable (plain data and arrays there are hashed), or run with `force=True` after changing it. A
forced rerun replaces the stored result (the latest `ok` row wins; the old row stays in the
ledger as history) and does not add to N, so the rerun is not counted as a new trial. A parameter
is the honest way, because it is then recorded and counted.

## Numbers look wrong

### Sharpe is `nan` or unexpectedly scaled

`periods_per_year` is only used to annualize. It is inferred from the index when you leave it
out (252 when the index is not a `DatetimeIndex`). A value that is not a finite number greater
than zero is rejected before anything runs:

```text
ValueError: periods_per_year must be a positive finite number (e.g. 252 for daily bars), got -5
```

This covers `0`, negatives, `nan`, `inf`, booleans and strings such as `'252'`. The same check
applies to the value stored in the ledger, so a hand-edited or corrupt `meta` row makes
`honestsweep report` exit with a message instead of a traceback.

**Fix.** Pass a positive integer such as 252 (daily bars), 52, 12, or 365 for crypto. The value
is stored in the ledger, and the CLI uses it for reports.

## CLI errors

```text
$ honestsweep show nope
honestsweep: no study 'nope' under /path/to/.honestsweep
```

**Cause.** The study name does not exist in the current `.honestsweep/` or `$HONESTSWEEP_HOME`.
The CLI looks relative to the directory you run it from. Run `honestsweep ls` to see what is
there. Exit status 1.

```text
$ honestsweep report failonly
warning: no successful trials; writing a report of the failures only (no statistics)
```

Exit status 0. Every trial in the study failed, so the report is a short page listing the
failures and N. `honestsweep show --json` exits 1 with `no successful trials`. See the
[failed trials](#a-trial-fails-but-the-sweep-continues) section.

Usage errors come from `argparse` with exit status 2:

```text
usage: honestsweep [-h] {ls,show,report} ...
honestsweep: error: the following arguments are required: cmd
honestsweep: error: argument cmd: invalid choice: 'bogus' (choose from ls, show, report)
honestsweep report: error: the following arguments are required: study
```

### `honestsweep` exits with SIGABRT: `terminate called without an active exception`

At the oldest supported dependency versions (for example pyarrow 14 with numpy 1.23), a Python
process that has used pyarrow can abort while exiting, with `terminate called without an active
exception` and exit status 134 (SIGABRT). It is intermittent (a few percent of runs under load in
our tests) and happens after the work is done. The cause is the teardown of Arrow's CPU thread
pool at interpreter exit. Raising the versions of our dependencies did not remove it.

The CLI now calls `pyarrow.set_cpu_count(1)` at start, which avoided the abort in every test run.
If you see this in your own process, for example a script or notebook that uses the library,
do the same before using the library, or set the environment variable:

```python
import pyarrow
pyarrow.set_cpu_count(1)
```

```text
$ OMP_NUM_THREADS=1 python my_sweep.py
```

The library and your strategy code run in your own process and are not changed by this.

## Identity errors

### `UnstableParamError`: a parameter value has no stable form

```text
UnstableParamError: param 'model' has a value of type sklearn.linear_model._base.LinearRegression,
which has no stable canonical form. Pass plain data instead ...
```

**Cause.** Parameters are turned into canonical JSON for the cache key. Numbers, strings, bools,
`None`, lists and tuples, dicts with string keys, sets, paths, enum members, dates, `Decimal` and
dataclasses of those are accepted; anything else (a model object, a function, a DataFrame) is
refused rather than hashed by its `repr`, which would differ in every process.

**Fix.** Pass a name (`"ridge"`) and build the object inside the strategy.

### `UnstableCaptureError`: the strategy captures something that cannot be hashed

```text
UnstableCaptureError: strategy 'make.<locals>.f' captures closure variable 'model' (a
sklearn.linear_model._base.LinearRegression) that has no stable hash: ... Fix it by (a) passing the
value as a param ...
```

**Cause.** A closure variable, default argument or keyword default is part of the code hash. Plain
data, arrays and DataFrames are hashed by content; an arbitrary object is refused instead of being
skipped, because two different captured objects would then count as the same trial.

**Fix.** Pass it as a grid parameter (by name), build it inside the strategy, or, if it cannot change
the output (a logger, a lock), exclude it: `@study.strategy(ignore_captures=["name"])`.

### `IdentityError` for the data

`Study(data=...)` accepts a DataFrame, Series, array, or a dict or list of those. A column that
holds arbitrary Python objects, or any other type, raises `IdentityError` rather than being hashed
by `repr`. Convert the column to numbers, strings or categories.

## Portability limits

These are known and documented. They matter when a ledger or a study moves between machines or
library versions.

### Library versions are not part of the identity

A function the strategy calls from the standard library or site-packages (`np.mean`, a function
from your installed indicator package) is recorded by name, not by source, and the library
version is not hashed. Upgrading the library does not re-key or recount your trials, even if its
behaviour changed. Use `force=True` to recompute after an upgrade you care about.

### Timestamps outside 1677-2262

Datetime columns are hashed as nanoseconds since the epoch. Values outside that range are hashed
as microseconds instead (still independent of the pandas version); outside the microsecond range
the data cannot be hashed and `IdentityError` is raised.

## Not covered

Errors from connecting to a Ray cluster (`ray_address`) come from Ray itself and were not
reproduced here because the Ray backend has not been run against a multi-node cluster.
