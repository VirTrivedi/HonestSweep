# Ledger format

Every study keeps its history in a plain folder: one SQLite file with a row per trial, and one
Parquet file of per-period returns per successful trial. You can read it with `sqlite3` and
`pyarrow` or `pandas` without installing honestsweep. This page describes the format as of
honestsweep 0.3.x (the code on `main`). Ledgers written before 0.3.0 use the old hash format and are not reused by it (see [hash scheme v1](#hash-scheme-v1)).


## Folder layout

The root is the `HONESTSWEEP_HOME` environment variable, or `.honestsweep` in the current
working directory if it is unset (a relative path, so it depends on where you start Python).
Each study is one folder under it, named after the study:

```text
$HONESTSWEEP_HOME/
  demo/                     <- one study
    ledger.sqlite           <- the trial table, events, meta
    ledger.sqlite-wal       <- SQLite write-ahead log (exists while a connection is open)
    ledger.sqlite-shm       <- SQLite shared-memory index for the WAL
    returns/
      <cache_key>.parquet   <- one file per successful trial
```

`Study(name, root=...)` can put a study at any path; the layout inside that folder is the same.
The folder is created on first use. Studies never share files.

If you copy a ledger while a process is writing, copy the `-wal` and `-shm` files with the
database, or use `sqlite3 ledger.sqlite ".backup copy.sqlite"`. A copy of `ledger.sqlite` alone
can miss recent rows.

**Lost history is detected.** If `ledger.sqlite` has no trial rows but `returns/` holds Parquet
files, opening the study raises `LedgerError` instead of starting an empty study with N = 0. The
usual causes are a zero-byte or replaced `ledger.sqlite`, a dropped `trials` table, or a `-wal`
file deleted after a crash (the newest rows lived only in the WAL). Restore the database (with its
`-wal`) from a backup, or delete `returns/*.parquet` to start over on purpose. `Study.reset()`
leaves a state that opens fine. One exception avoids a false alarm: `Ledger.add` writes the Parquet before the row, so a second process opening a brand-new study in that gap would see a returns file and no rows. If the newest returns file is under 3 seconds old, the check waits up to 3 seconds for the first row to appear before raising; a file that old with no row is treated as lost history. The check cannot see a *partial* loss: if some rows survive,
orphan Parquet files are indistinguishable from the harmless ones left by a crash.

**Rows with an unsafe `cache_key` are skipped, not fatal.** A row whose `cache_key` is not a
short `[A-Za-z0-9_-]` token (possible in a merged or shared ledger) cannot name a returns file.
`Results` ignores such a row with a `UserWarning` and a flag in `honest().flags`; the row still
counts toward raw N, so the skip can only make the verdict more conservative.

## SQLite database

`ledger.sqlite` has these tables (the DDL below is the core of them).

```sql
CREATE TABLE trials (
  trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
  study TEXT, params TEXT, code_hash TEXT, data_hash TEXT, cache_key TEXT,
  status TEXT, error TEXT, n_obs INTEGER, sharpe REAL, mean REAL, std REAL,
  skew REAL, kurtosis REAL, started_at TEXT, finished_at TEXT, duration REAL,
  honestsweep_version TEXT, python_version TEXT, hostname TEXT,
  run_id INTEGER, grid_pos INTEGER, optuna_trial INTEGER
);
CREATE INDEX ix_cache ON trials(cache_key);
CREATE TABLE events (ts TEXT DEFAULT CURRENT_TIMESTAMP, message TEXT);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
```

The `PRAGMA table_info(trials)` output from a real ledger (see
[how this page was produced](#how-the-examples-on-this-page-were-produced)):

```text
cid  name                 type     notnull  dflt_value  pk
---  -------------------  -------  -------  ----------  --
0    trial_id             INTEGER  0                    1
1    study                TEXT     0                    0
2    params               TEXT     0                    0
3    code_hash            TEXT     0                    0
4    data_hash            TEXT     0                    0
5    cache_key            TEXT     0                    0
6    status               TEXT     0                    0
7    error                TEXT     0                    0
8    n_obs                INTEGER  0                    0
9    sharpe               REAL     0                    0
10   mean                 REAL     0                    0
11   std                  REAL     0                    0
12   skew                 REAL     0                    0
13   kurtosis             REAL     0                    0
14   started_at           TEXT     0                    0
15   finished_at          TEXT     0                    0
16   duration             REAL     0                    0
17   honestsweep_version  TEXT     0                    0
18   python_version       TEXT     0                    0
19   hostname             TEXT     0                    0
20   run_id               INTEGER  0                    0
21   grid_pos             INTEGER  0                    0
22   optuna_trial         INTEGER  0                    0
```

There are no `NOT NULL`, `UNIQUE` or foreign-key constraints besides the primary key. Several
rows can share a `cache_key` (see [guarantees](#what-is-and-is-not-guaranteed)).

### Table `trials`

One row per trial attempt that was recorded: a successful run, a failed run, or a rerun of a
failed configuration.

| Column | Type | Meaning |
| --- | --- | --- |
| `trial_id` | INTEGER | Primary key, `AUTOINCREMENT`. Strictly increasing, never reused, not even after `reset()`. Row order is insertion order, which for a parallel sweep is completion order. |
| `study` | TEXT | Study name, repeated on every row. |
| `params` | TEXT | The configuration as canonical JSON (scheme p1, see [hash scheme v1](#hash-scheme-v1)): keys sorted, no spaces, for example `{"hold":5,"lookback":20}`. Numpy scalars are stored as plain numbers, tuples as arrays, and sets, paths, enums, dates and dataclasses as tagged objects such as `{"$set":[1,2]}`. A value with no stable form is refused before the trial runs; nothing is stored as a `repr`. |
| `code_hash` | TEXT | `v1-` plus 32 hex characters: a SHA-256 of the normalized strategy source (comments, docstrings, whitespace and the function's own name are ignored; the code and captured values of every decorator layer are hashed), its closure values and default arguments, the helper functions and project classes it uses, the simple module-level constants and arrays it reads, plus any `depends_on` functions. Scheme c1. |
| `data_hash` | TEXT | `v1-` plus 32 hex characters: a SHA-256 of canonical bytes of the data's values, index and column names, the columns' own name, a date index's frequency and a categorical's `ordered` flag (scheme d1). `v1-none` if the study had no data. |
| `cache_key` | TEXT | `v1-` plus the full 64-character SHA-256 of the scheme, `code_hash`, `data_hash` and `params` (67 characters in all). Names the Parquet file. Indexed by `ix_cache`. |
| `status` | TEXT | `ok` or `failed`. A trial whose returns have zero or undefined volatility is recorded as `failed` with `error = 'zero or undefined volatility'`, and no Parquet file is written. |
| `error` | TEXT | For `failed` rows, the exception type, message and the last part of the traceback (up to about 500 characters of it). `NULL` for `ok` rows. |
| `n_obs` | INTEGER | Number of return observations. `NULL` for failed rows with an exception. |
| `sharpe` | REAL | Per-period Sharpe ratio: `mean / std` with `ddof=1`. Not annualized. `NULL` for failed rows (a not-a-number Sharpe is stored as `NULL`). |
| `mean` | REAL | Mean of the per-period returns. |
| `std` | REAL | Sample standard deviation (`ddof=1`) of the returns. `NULL` when undefined. |
| `skew` | REAL | Sample skewness of the returns (`scipy.stats.skew`). |
| `kurtosis` | REAL | Non-excess (Pearson) kurtosis (`scipy.stats.kurtosis(..., fisher=False)`), so a normal distribution gives 3. |
| `started_at` | TEXT | ISO 8601 UTC timestamp with offset, such as `2026-12-29T23:27:01.123456+00:00`. Currently equal to `finished_at`: both are set when the parent process receives the result. |
| `finished_at` | TEXT | Same format. Time the parent recorded the result. |
| `duration` | REAL | Seconds the trial function took, measured in the worker. This is the real timing. |
| `honestsweep_version` | TEXT | Package version that wrote the row (renamed from `sweeplab_version`, see [migrations](#column-migration-history)). |
| `python_version` | TEXT | `platform.python_version()` of the parent process. |
| `hostname` | TEXT | `socket.gethostname()` of the parent process. |
| `run_id` | INTEGER | Sweep number: each `Study.run` call takes `MAX(run_id) + 1` (1 for an empty table). `NULL` on rows written before this column existed. |
| `grid_pos` | INTEGER | Position of the configuration in that sweep's expanded grid, so run order does not depend on completion order. Always 0 for trials from the Optuna adapter. `NULL` on old rows. |
| `optuna_trial` | INTEGER | Optuna's trial number, for rows made through `study.run(space, sampler=..., n_trials=...)`. `NULL` otherwise. Set by an `UPDATE` right after the row is inserted. |

### Table `events`

A free-text log. `ts` defaults to `CURRENT_TIMESTAMP` (UTC, `YYYY-MM-DD HH:MM:SS`, no offset).

| Column | Type | Meaning |
| --- | --- | --- |
| `ts` | TEXT | When the event was logged. |
| `message` | TEXT | Event text. |

Events written today: `study reset: history wiped`, logged by `Study.reset(confirm=True)`; `run N: this ledger was written under a different environment ...`, logged by a run under a changed Python or pandas (see `meta`); and
`external trials added: N (reason)`, logged by `Study.add_external_trials`. A ledger that was never reset and had no external trials added has an empty `events` table. Because
`reset()` empties `trials` but keeps `events`, this table is how you can tell that a history was
wiped.

### Table `meta`

Key-value settings, with `value` always stored as text.

| Column | Type | Meaning |
| --- | --- | --- |
| `key` | TEXT | Primary key. |
| `value` | TEXT | Value, as a string. |

Only one key is written today: `periods_per_year`, the number of return periods per year used to
annualize Sharpe ratios. It is set at the end of every `Study.run` (to the `periods_per_year`
argument, or inferred from the data's index, falling back to 252), so it reflects the latest run.
The `honestsweep report` command reads it. The ledger does not store the annualized Sharpe;
annualize with `sharpe * sqrt(periods_per_year)`.

Written only when the ledger gets its first trial, and never overwritten (`INSERT OR IGNORE`),
are the environment keys. They say which software created the study:

| Key | Example | Meaning |
| --- | --- | --- |
| `env_python` | `3.12` | Python major.minor. |
| `env_honestsweep` | `0.2.1` | honestsweep version. |
| `env_pandas` | `2` | pandas major version. |
| `env_numpy` | `2` | numpy major version. |

When a `Study` is opened under a different Python minor or pandas major than `env_python` /
`env_pandas`, honestsweep emits a `UserWarning`, adds a line to `honest().flags` and the report,
and prints a `warning:` line in `honestsweep show`; a run under the mismatch also logs an event.
`env_honestsweep` and `env_numpy` are recorded for reference and never compared. A ledger
created before these keys existed has none of them, and no warning: its history cannot be
attributed to one environment, and nothing is added to it afterwards. `Study.reset(confirm=True)`
deletes them, so the next run records a new baseline. The `trials` table also keeps the exact
`python_version` and `honestsweep_version` of each row. A read-only ledger is never written to.
See [Python or pandas version changed](troubleshooting.md#python-or-pandas-version-changed).

### Table `external_trials`

Trials you ran elsewhere and declared with `Study.add_external_trials(n, reason)`. They count
toward N. The table is append-only: triggers abort every `UPDATE` and `DELETE`, a `CHECK`
requires `n > 0` and a non-blank `reason`, and `Study.reset()` leaves it alone. (Anyone with
write access to the file can still drop the triggers; they guard against accidents, not
against tampering.)

| Column | Type | Meaning |
| --- | --- | --- |
| `id` | INTEGER | Primary key, `AUTOINCREMENT`. |
| `ts` | TEXT | When the entry was added (`CURRENT_TIMESTAMP`, UTC). |
| `n` | INTEGER | Number of extra trials. Always positive. |
| `reason` | TEXT | Where they were run. Never blank. |

### Table `annotations`

Notes and tags attached to a trial with `Study.annotate()`. They live apart from `trials`, whose
rows are never modified. Also append-only (update and delete are aborted by triggers).

| Column | Type | Meaning |
| --- | --- | --- |
| `id` | INTEGER | Primary key, `AUTOINCREMENT`. |
| `ts` | TEXT | When the note was added (`CURRENT_TIMESTAMP`, UTC). |
| `cache_key` | TEXT | The `cache_key` of the annotated trial. Not enforced as a foreign key: a note survives `reset()` and can point at a key that no longer exists in `trials`. |
| `note` | TEXT | The note text. |
| `tags` | TEXT | A JSON list of tag strings, `[]` by default. |

### Table `code_versions`

The normalized source of every strategy version that was run, written once per `code_hash`
(`INSERT OR IGNORE`). It lets a report or a later tool show what changed between two code
versions. **The strategy's source text is stored in the study folder**: do not share or commit a
ledger whose strategy you want private.

| Column | Type | Meaning |
| --- | --- | --- |
| `code_hash` | TEXT | Primary key; the `code_hash` of the `trials` rows it belongs to. |
| `source` | TEXT | The function's source with comments, docstrings and decorators removed and reformatted by `ast.unparse`; helpers the strategy calls follow, each under a `# name` line. |
| `first_seen` | TEXT | `CURRENT_TIMESTAMP` (UTC) of the first run that used this version. |

### Index

| Index | On | Used for |
| --- | --- | --- |
| `ix_cache` | `trials(cache_key)` | Cache lookups before every sweep (`has_ok`). |
| `ix_annotations_key` | `annotations(cache_key)` | Looking up the notes of a trial. |

The ledger also has SQLite's own `sqlite_sequence` table, created by `AUTOINCREMENT`. There is
no index on `(code_hash, params)`, which is what the trial count is based on, so counting trials
scans the table. That is fast at the sizes honestsweep is tested at.

### PRAGMAs and connection settings

| Setting | Value | Where |
| --- | --- | --- |
| `journal_mode` | `WAL` | Executed on every open; the mode is stored in the file, so it stays `wal` for any reader. |
| busy timeout | 30 seconds | `sqlite3.connect(..., timeout=30)`. A per-connection setting, not stored in the file: your own connection starts at 5 seconds in Python's `sqlite3` and 0 in the `sqlite3` shell. |
| `user_version` | 0 (never set) | There is no schema version number. The schema is detected by looking at `PRAGMA table_info(trials)`. |

On open, if the very first setup hits `database is locked` (several processes creating the same
new study), honestsweep retries up to 50 times with a growing sleep of 0.1 s upward before
giving up. Each write is its own transaction. Readers do not block writers in WAL mode, so
reading a ledger while a sweep runs is safe.

**Read-only storage.** If the study folder or `ledger.sqlite` is not writable (an archive, a
read-only mount), honestsweep opens the database with SQLite's `immutable=1`, so `ls`, `show`,
`export`, `report` and `Results` work. `mode=ro` is not enough: a WAL database needs to create
its `-shm` file. Because `immutable=1` skips locking and ignores the WAL, the open is refused
(`LedgerError`) when a non-empty `-wal` file exists; open the study once on writable storage, or
copy it there, to merge the log. Anything that writes (`run` on uncached configs, annotations,
external trials) raises `PermissionError` naming the ledger. Do not mount a ledger read-only
while another process is still writing to it.

## Hash scheme v1

Identity strings (`code_hash`, `data_hash`, `cache_key`) are pure functions of *content*: they do
not depend on the Python minor version, pandas or NumPy version, operating system or process.
Each carries the scheme version as a prefix (`v1-`), so a future scheme cannot silently merge or
split trial histories: rows of different schemes never compare equal, and N is the number of
distinct `(code_hash, params)` pairs, which includes the prefix. Changing any algorithm requires
a new scheme number; the pinned-digest tests in `tests/identity` fail otherwise.

| Algorithm | Input | Canonical form |
| --- | --- | --- |
| **p1** params | a dict | JSON, sorted keys, no spaces, ASCII; a user dict with a `$`-prefixed key is wrapped as `{"$dict":{...}}` so it cannot collide with a tag; floats by shortest round-trip repr with `-0.0` as `0.0`; `NaN`/`inf` as `{"$f":"nan"}`; `1`, `1.0` and `true` stay distinct; tuples as arrays; sets as `{"$set":[...]}` sorted; `Path` as `{"$path": posix string}`; enums, dates, datetimes (UTC), `Decimal`, dataclasses as tagged objects. Anything else raises `UnstableParamError` naming the param path and type. |
| **c1** code | a function | a canonical walk of the normalized AST (no `ast.dump`, no bytecode), the canonical form of every closure cell, default and keyword default, each helper function it names (recursively, every `functools.wraps` decorator layer included), each project class it names (body, methods and project bases, named without the module), and each module-level constant or array/Series/DataFrame it reads (numbers, strings, bytes, `None` or tuples of those, or data by content). Other globals are not hashed and are listed in the `identity.uncaptured_global` diagnostic. A source fragment that does not parse is hashed as whitespace-collapsed text. A captured value with no stable form raises `UnstableCaptureError`. Library functions are recorded by name, not source. |
| **d1** data | DataFrame, Series, array (or a dict/list of them) | per column and per index level: a type tag and little-endian bytes (int64, float64, datetimes as int64 nanoseconds since the epoch, UTF-8 strings, categoricals as categories plus codes); column names, the columns' own name, index names, a DatetimeIndex's frequency, a categorical's `ordered` flag and order included. |
| cache key | the three ids | `"v1-" + sha256("honestsweep\0v1\0" + code_hash + "\0" + data_hash + "\0" + params).hexdigest()` |

Measured: the c1 digests of a 74-function corpus (plain code, closures, f-strings including nested
format specs, walrus, `match`, comprehensions, lambdas, decorators, nested functions, PEP 695 and
PEP 701 syntax) are identical on CPython 3.11.15, 3.12.2 (whose parser emits a stray empty f-string
chunk that c1 ignores), 3.12.9 and 3.13.3; the old `ast.dump` based hash differed for 97-100% of
them between minors. The d1 digests of the data corpus are identical on pandas 1.5.3, 2.3.3 and
3.1.2. Python 3.14 is checked by the CI matrix running the same pinned digests (not measured
locally). Both corpora live in `tests/identity`.

Limits that remain: a strategy whose source cannot be read cannot be hashed
(`StrategySourceError`); a multi-line lambda is formatting-sensitive; library versions are not
part of the code hash; data changed in place after the `Study` was built is not seen; a data
window does not add trials (a diagnostic says so); the source of each function is read once per
process, and an edited file is refused; state a strategy mutates while it runs
(a memoize cache) is reported at the end of the run as an `identity.capture_drift` warning that names
the variable, unless excluded with `ignore_captures`; source files that changed since they were first
read raise `StrategySourceError` before any ledger row is written; globals that are lists, dicts, sets or objects, class attributes that
are not constants, module attributes, `os.environ`, files and random state are not hashed (the
first kinds are reported by the `identity.uncaptured_global` diagnostic); a date index's frequency
is in `data_hash`, so a CSV round trip that drops it changes the hash.

`Study.reset(confirm=True)` also clears `code_versions`, so the strategy source does not outlive the
history.

**Ledgers from before 0.3.0** hold 16-hex-digit hashes in the old format. They are read as they
are, but their keys never match new ones, so a study that continues an old ledger reruns every
configuration and counts it again. Start a new study for 0.3.0.

## Parquet returns files

Each `ok` trial has one file, `returns/<cache_key>.parquet`, where `<cache_key>` is the full
67-character `cache_key` from the `trials` row (`v1-` and 64 hex digits). It is written with
`returns.rename("returns").to_frame().to_parquet(path)`, so:

* one data column, named `returns`, of type `double` (float64);
* the index is the strategy's own index. For a datetime index it is stored as a column named
  `__index_level_0__` (or the index's name if it has one), with the timestamp resolution pandas
  uses (`datetime64[us]` in the example below; older pandas versions use `ns`). A plain
  integer `RangeIndex` is stored only in the Parquet metadata, with no index column;
* the values are finite and never empty: the trial is marked failed otherwise.

Failed trials have no file. The files are written by pandas through pyarrow with default
options (engine `pyarrow`, Snappy compression), so any Parquet reader works.

Returns are per period, not annualized and not cumulative.

## Column migration history

The format has no version number, so history is kept in code: on every open, `Ledger.__init__`
inspects `PRAGMA table_info(trials)` and upgrades older tables in place.

| Change | Commit | What the code does |
| --- | --- | --- |
| Initial schema, with `run_id` and `grid_pos` columns in the `CREATE TABLE` and an `ALTER TABLE ... ADD COLUMN` for ledgers that lacked them | `127076e` (MVP) | Adds any of `run_id`, `grid_pos` that are missing, as `INTEGER`. Old rows keep `NULL`. |
| `optuna_trial` | `2e13d53` (Optuna adapter) | Adds `optuna_trial INTEGER` the same way. |
| `external_trials` and `annotations` tables, indexes and triggers | trial annotations PR (#20) | Created with `CREATE ... IF NOT EXISTS` every time the ledger is opened, so an older ledger gains them (empty) on first open by a newer honestsweep. |
| `sweeplab_version` renamed to `honestsweep_version` | `076b083` (project rename, in 0.1.0) | If `sweeplab_version` exists and `honestsweep_version` does not, runs `ALTER TABLE trials RENAME COLUMN sweeplab_version TO honestsweep_version`. |

Practical consequences:

* A ledger from before the rename is upgraded the next time honestsweep opens it. If you read it
  with `sqlite3` first, the column is still called `sweeplab_version`.
* Migration only touches the `trials` table. The project rename also changed the default home
  directory from `.sweeplab` (and the variable `SWEEPLAB_HOME`) to `.honestsweep`
  (`HONESTSWEEP_HOME`). Nothing moves old data: to keep an old ledger, move its folder or point
  `HONESTSWEEP_HOME` at it.
* Rows written before `run_id` and `grid_pos` existed have `NULL` there. Result ordering treats a
  missing `run_id` as 0 and a missing `grid_pos` as the `trial_id`.
* There is no downgrade path. An older honestsweep that opens a newer ledger works only as long
  as no required column is missing: it inserts a fixed list of columns and ignores extra ones.

## What is and is not guaranteed

Guaranteed by the code:

* **Rows are only inserted.** Normal operation never rewrites or deletes a trial row, and a
  failed or repeated attempt becomes a new row instead of overwriting the old one. There are two
  exceptions, both by design: the Optuna adapter sets `optuna_trial` on the row it just
  inserted, and `Study.reset(confirm=True)` deletes every `trials` row and every Parquet file
  (and logs an event).
* **Only the parent process writes.** Workers (local process pool, timeout workers, or Ray) only
  compute and send results back; the process that called `Study.run` inserts the rows and
  writes the Parquet files.
* **An `ok` row has its Parquet file.** The file is written first and the row second, so a
  reader that sees an `ok` row will find the file (unless something outside honestsweep deleted
  it; a missing file makes the configuration run again).
* **Concurrent studies are safe to open.** Several processes can use the same study folder at
  once. SQLite locking serializes the writes.
* **`trial_id` is monotonic**, even across `reset()`.

Not guaranteed:

* **Tamper evidence.** Anyone with write access can edit or delete rows and files. There are no
  checksums, signatures or triggers. N is only as honest as the people and processes using the
  ledger.
* **No duplicate `ok` rows per `cache_key`.** Two processes sweeping the same configuration at
  the same moment can both run it and both insert an `ok` row. A missing Parquet file also
  causes a second `ok` row. Counting rules below ignore these duplicates; the Parquet file is
  the same name and is overwritten.
* **Orphan Parquet files.** A Parquet file can exist without a row (if the process died between
  the two writes). Orphans do not affect N. The Parquet write itself is atomic (temp file in the
  same folder, `fsync`, then `os.replace`), so a crash leaves no partial `<cache_key>.parquet`.
* **Forced reruns append.** `run(..., force=True)` on a configuration that already has an `ok`
  row inserts a new `ok` row and overwrites the Parquet file; readers take the latest `ok` row
  per `cache_key`. Older rows keep their metrics but their returns are gone.
* **Real start times.** `started_at` equals `finished_at`; use `duration`.
* **Stable text formats.** `error` is whatever Python produced, and `params` for objects with no
  JSON form falls back to `repr`.
* **A schema version.** See [migrations](#column-migration-history).

## How N is derived

N, the trial count used for deflation, is computed from `trials` by `Results.honest()` as
`n_trials_raw`:

> the number of distinct `(code_hash, params)` pairs in the whole table, plus the sum of `n` over
> `external_trials`.

In SQL:

```sql
SELECT (SELECT COUNT(*) FROM (SELECT DISTINCT code_hash, params FROM trials))
     + (SELECT COALESCE(SUM(n), 0) FROM external_trials);
```

It counts failed rows, every `data_hash` and every sweep. It does not count repeated rows for the
same pair, which is why the example ledger below has 12 rows but N = 9. A cache hit adds no row,
and a retry of a failed configuration adds a row but no new pair. `n_trials_ok` is a different
number: the successful trials on the current data (deduplicated by `cache_key`), which is what
the variance, effective N and PBO use.

## Reading a ledger without honestsweep

The examples below were run against the ledger described in the next section. Open it read-only
so you cannot change it by accident.

### sqlite3 command line

```console
$ sqlite3 -readonly home/demo/ledger.sqlite "PRAGMA journal_mode;"
wal
$ sqlite3 -header -column home/demo/ledger.sqlite "SELECT * FROM meta;"
key               value
----------------  -----
periods_per_year  252
```

List the trials (hash columns shortened):

```console
$ sqlite3 -header -column home/demo/ledger.sqlite \
    "SELECT trial_id, params, status, n_obs, round(sharpe,4) AS sharpe, run_id, grid_pos,
            substr(cache_key,1,10) AS cache_key FROM trials;"
trial_id  params                     status  n_obs  sharpe   run_id  grid_pos  cache_key 
--------  -------------------------  ------  -----  -------  ------  --------  ----------
1         {"hold":1,"lookback":5}    ok      295    -0.0588  1       0         v1-1d8351b
2         {"hold":1,"lookback":10}   ok      290    -0.0879  1       1         v1-f430099
3         {"hold":1,"lookback":20}   ok      280    0.0051   1       2         v1-01fa8bb
4         {"hold":5,"lookback":5}    ok      295    0.0442   1       3         v1-cf35fd9
5         {"hold":5,"lookback":10}   ok      290    -0.0378  1       4         v1-304f9a2
6         {"hold":5,"lookback":20}   ok      280    0.0987   1       5         v1-3c63d64
7         {"hold":99,"lookback":5}   failed                  1       6         v1-ce861a7
8         {"hold":99,"lookback":10}  failed                  1       7         v1-16ed937
9         {"hold":99,"lookback":20}  failed                  1       8         v1-5d22a29
10        {"hold":99,"lookback":5}   failed                  2       6         v1-ce861a7
11        {"hold":99,"lookback":10}  failed                  2       7         v1-16ed937
12        {"hold":99,"lookback":20}  failed                  2       8         v1-5d22a29
```

Rows 10 to 12 are the failed configurations retried by the second `run` call (run 2). The first
sweep's six `ok` rows were cache hits the second time, so they were not recorded again.

Count N and the statuses:

```console
$ sqlite3 -header -column home/demo/ledger.sqlite \
    "SELECT COUNT(*) AS n_raw FROM (SELECT DISTINCT code_hash, params FROM trials);"
n_raw
-----
9
$ sqlite3 -header -column home/demo/ledger.sqlite \
    "SELECT status, COUNT(*) FROM trials GROUP BY status;"
status  COUNT(*)
------  --------
failed  6
ok      6
```

Best trials by Sharpe, one row per configuration:

```console
$ sqlite3 home/demo/ledger.sqlite \
    "SELECT params, round(sharpe,4) FROM trials WHERE status='ok'
     GROUP BY cache_key ORDER BY sharpe DESC LIMIT 3;"
{"hold":5,"lookback":20}|0.0987
{"hold":5,"lookback":5}|0.0442
{"hold":1,"lookback":20}|0.0051
```

### Python with sqlite3, pandas and pyarrow

```python
import json, sqlite3
import pandas as pd
import pyarrow.parquet as pq

root = "home/demo"
con = sqlite3.connect(f"file:{root}/ledger.sqlite?mode=ro", uri=True)
print(con.execute("SELECT value FROM meta WHERE key='periods_per_year'").fetchone())

trials = pd.read_sql_query("SELECT * FROM trials ORDER BY trial_id", con)
n_raw = trials[["code_hash", "params"]].drop_duplicates().shape[0]
print("rows:", len(trials), "N (raw):", n_raw)

ok = trials[trials.status == "ok"].drop_duplicates("cache_key")
best = ok.loc[ok.sharpe.idxmax()]
print(json.loads(best.params), round(best.sharpe, 4))

path = f"{root}/returns/{best.cache_key}.parquet"
print(pq.read_schema(path))
r = pd.read_parquet(path)["returns"]
print(r.dtype, r.index.dtype, len(r))
print(r.head(3))
print(round(r.mean() / r.std(ddof=1), 4))   # equals the stored per-period Sharpe

# T x N matrix of every successful trial, aligned on the common dates
wide = pd.concat({k: pd.read_parquet(f"{root}/returns/{k}.parquet")["returns"]
                  for k in ok.cache_key}, axis=1, join="inner").dropna()
print(wide.shape)
```

Output:

```text
('252',)
rows: 12 N (raw): 9
{'hold': 5, 'lookback': 20} 0.0987
returns: double
__index_level_0__: timestamp[us]
-- schema metadata --
pandas: '{"index_columns": ["__index_level_0__"], "column_indexes": [{"na' + 471
float64 datetime64[us] 280
2020-01-29    0.000081
2020-01-30   -0.002756
2020-01-31    0.012941
Name: returns, dtype: float64
0.0987
(280, 6)
```

The `n_raw` of 9 matches what `Results.honest().n_trials_raw` reports for this study.

### How the examples on this page were produced

Python 3.13, pandas 3.1.2, pyarrow 27.0.0, SQLite 3.45.3, honestsweep 0.3.0 (development version) in a fresh virtual
environment. The ledger came from this script (a 300-day random walk, three lookbacks by three
hold periods, where `hold == 99` always raises, run twice):

```python
import numpy as np, pandas as pd, honestsweep as hs

def momentum(data, lookback, hold):
    if hold == 99:
        raise ValueError("bad hold")
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(1)
    sig = sig.iloc[::hold].reindex(r.index).ffill()
    return (sig * r).dropna()

rng = np.random.default_rng(1)
idx = pd.bdate_range("2020-01-01", periods=300)
data = pd.DataFrame({"ret": rng.normal(0, 0.01, 300)}, index=idx)
s = hs.Study("demo", data=data)          # with HONESTSWEEP_HOME=home
s.strategy(momentum)
s.run({"lookback": [5, 10, 20], "hold": [1, 5, 99]}, n_jobs=1, progress=False)
s.run({"lookback": [5, 10, 20], "hold": [1, 5, 99]}, n_jobs=1, progress=False)
```

Hashes, timestamps and exact returns differ on other machines and library versions; the shapes,
column names and counts do not.
