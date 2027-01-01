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
inside a multi-line expression) is hashed from its bytecode instead.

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

### `sampler=` with a backend or timeout

```text
ValueError: sampler= only supports backend='local' (got 'ray'): the Optuna adapter asks and tells trials from this process. For parallelism use n_jobs=N with the local backend; for a time limit use timeout=SECONDS.
```

**Fix.** Do not pass `backend=` other than `"local"` together with `sampler=`. `n_jobs=` (batch
ask-and-tell) and `timeout=` are supported with `sampler=`.
Other sampler mistakes:

```text
ValueError: n_trials must be a positive integer when using an Optuna sampler
ValueError: optuna study must use direction='maximize' (objective is Sharpe)
TypeError: with sampler=..., the first argument must be space(trial) -> dict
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
`HONESTSWEEP_HOME`. Do not put the ledger on a network or cloud-synced folder. Results already
written are kept; rerun the same grid to resume.

### `reset() wipes the study history`

```text
ValueError: reset() wipes the study history; pass confirm=True
```

**Fix.** `study.reset(confirm=True)`. This deletes the history and the stored returns.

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

  Comments, docstrings, whitespace, decorators and the function name do not count.
- **You added parameter values.** Each new combination is a new trial. Old ones stay cached.
- **You edited a helper listed in `depends_on`**, or a closure variable or default argument.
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
(Python 3.12 -> 3.13): code_hash, data_hash and cache_key may differ, so earlier cached trials
can run again and N can inflate
```

`code_hash` is built from `ast.dump`, whose text changes between Python minor versions
(3.11, 3.12 and 3.13 all differ; patch releases usually do not). `data_hash` depends on how
pandas serializes the data, which can change across a pandas major version. Either one changes
`cache_key`, so after an upgrade every configuration can miss the cache and run again, and
the rerun counts as a new `(code_hash, params)` pair, so N can roughly double and the deflated
Sharpe gets harsher for no real reason.

honestsweep records the Python minor, pandas major, numpy major and its own version in the
ledger when the study gets its first trial. Opening the study under a different Python minor or
pandas major gives the warning once per process, and the same text appears in `honest().flags`,
in the report and as a `warning:` line in `honestsweep show`. Ledgers created before 0.2.0
record nothing and never warn. Nothing about hashing changed: this is only a warning.

What to do: keep running a study under the interpreter and pandas that created it (a pinned
virtualenv or container), or accept that after the upgrade the old trials are no longer cache
hits and read N with that in mind. Check `honestsweep show <study>`: the number of code versions
jumping without any edit is the symptom. To start over deliberately, `reset(confirm=True)`
re-records the baseline.

### Stale cache after editing a global

The opposite problem: nothing reruns after you edit something the hash does not see. Editing a
module-level constant that the strategy reads (here `SCALE = 1` changed to `SCALE = 5`) left the
cache untouched:

```text
== SCALE=1
best sharpe 0.08567360994996215 ledger rows 2
== SCALE=5
best sharpe 0.08567360994996215 ledger rows 2
```

**Cause.** Only the strategy's source, its closure values and default arguments, and the
`depends_on` helpers are hashed. Global variables are not.

**Fix.** Pass it as a parameter (`grid={"scale": [5]}`), make it a default argument, or run with
`force=True` after changing it. A forced rerun replaces the stored result (the latest `ok` row
wins; the old row stays in the ledger as history) and does not add to N, so the rerun is not
counted as a new trial. A parameter is the honest way, because it is then recorded and counted.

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

## Portability limits

These are known and documented, not changed. They matter when a ledger or a study moves between
machines or library versions.

### `Path` parameters hash differently on Windows and POSIX

A `pathlib.Path` in a parameter grid is hashed by its `repr`, which is `PosixPath('/data/x')` on
Linux and macOS and `WindowsPath('C:/data/x')` on Windows. The same grid therefore gets different
cache keys on the two systems, and a ledger copied between them reruns those configurations.
Pass the path as a string (`str(path)`) if the ledger must be portable.

### Closures hash non-plain captured values as null

A closure variable or default argument is part of the code hash only if it is a plain value (a
number, string, bool, `None`, or a list, tuple or dict of those). Anything else, such as a NumPy
array, a DataFrame or your own object, is hashed as null. Two closures that capture different
non-plain objects get the same code hash, so the second can be a false cache hit and reuse the
first one's results. Pass such values as parameters, or list the helper in `depends_on`.

### `datetime64[ns]` and `datetime64[us]` indexes change the data hash

pandas 3 can produce `datetime64[us]` indexes where pandas 2 gives `datetime64[ns]`. The index
unit is part of `data_hash`, so the same data has a different `data_hash` and `cache_key` under
the two. Moving a ledger across a pandas major version causes silent cache misses: everything
reruns, and each configuration is counted again in the ledger. Convert the index to one unit
(for example `df.index = df.index.as_unit("ns")`) before creating the study to keep hashes stable.

## Not covered

Errors from connecting to a Ray cluster (`ray_address`) come from Ray itself and were not
reproduced here because the Ray backend has not been run against a multi-node cluster.
