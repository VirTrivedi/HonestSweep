# Ledger format

Every study keeps its history in a plain folder: one SQLite file with a row per trial, and one
Parquet file of per-period returns per successful trial. You can read it with `sqlite3` and
`pyarrow` or `pandas` without installing honestsweep. This page describes the format as of
honestsweep 0.3.x and 0.4.x (the code on `main`), ledger format 1 in both. Ledgers written before 0.3.0 (honestsweep 0.1 and 0.2) cannot be opened by 0.3: they have no format version and use the old hash format. honestsweep refuses them with a clear error and never migrates them (see [format version and manifest](#format-version-and-manifest)).


## Folder layout

The root is the `HONESTSWEEP_HOME` environment variable, or `.honestsweep` in the current
working directory if it is unset (a relative path, so it depends on where you start Python).
Each study is one folder under it, named after the study:

```text
$HONESTSWEEP_HOME/
  demo/                     <- one study
    manifest.json           <- format name and version, hash schemes, who created the folder
    ledger.sqlite           <- the trial table, events, meta
    ledger.sqlite-wal       <- SQLite write-ahead log (exists while a connection is open)
    ledger.sqlite-shm       <- SQLite shared-memory index for the WAL
    returns/
      <cache_key>.<sha256[:16]>.parquet   <- one file per successful trial row
    returns-pruned/         <- only after `honestsweep prune --apply` (0.5.0): <UTC timestamp>/ folders of moved files
```

`Study(name, root=...)` can put a study at any path; the layout inside that folder is the same.
The folder is created on first use. Studies never share files.

If you copy a ledger while a process is writing, copy the `-wal` and `-shm` files with the
database, or use `sqlite3 ledger.sqlite ".backup copy.sqlite"`. A copy of `ledger.sqlite` alone
can miss recent rows.

**Lost history is detected.** `manifest.json` records (`first_write_done`) that the study has committed
at least one trial. If `ledger.sqlite` then has no trial rows, opening the study raises `LedgerLostHistoryError` (a `LedgerError`) instead of starting an empty study with N = 0. The
usual causes are a zero-byte or replaced `ledger.sqlite`, a dropped `trials` table, or a `-wal`
file deleted after a crash (the newest rows lived only in the WAL). Restore the database (with its
`-wal`) from a backup, or delete `manifest.json` and `returns/*.parquet` to start over on purpose. `Study.reset()`
leaves a state that opens fine. A process killed during the study's *first* trial, after its returns file
was written but before its row was committed, leaves a file and no row, and `first_write_done` still false:
that study opens normally and the file is a harmless orphan (`Ledger.verify()` lists it). The check cannot
see a *partial* loss: if some rows survive, orphan Parquet files are indistinguishable from the harmless
ones left by a crash.

**Rows with an unsafe `cache_key` are skipped, not fatal.** A row whose `cache_key` is not a
short `[A-Za-z0-9_-]` token (possible in a merged or shared ledger) cannot name a returns file.
`Results` ignores such a row with a `UserWarning` and a flag in `honest().flags`; the row still
counts toward raw N, so the skip can only make the verdict more conservative.

## SQLite database

`ledger.sqlite` has these tables (the DDL below is the core of them). `proposals` (new in 0.5.0) is described [separately](#table-proposals) because an older ledger does not have it.

```sql
CREATE TABLE trials (
  trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
  study TEXT, params TEXT, code_hash TEXT, data_hash TEXT, cache_key TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('ok', 'failed')), error TEXT, n_obs INTEGER,
  sharpe REAL, mean REAL, std REAL, skew REAL, kurtosis REAL, started_at TEXT, finished_at TEXT,
  duration REAL, honestsweep_version TEXT, python_version TEXT, hostname TEXT,
  run_id INTEGER, grid_pos INTEGER, optuna_trial INTEGER,
  writer_id TEXT NOT NULL, seq INTEGER NOT NULL,
  failure_kind TEXT CHECK (failure_kind IN ('strategy', 'timeout', 'infra', 'undefined_vol')),
  returns_sha256 TEXT,
  UNIQUE (writer_id, seq)
);
CREATE INDEX ix_cache ON trials(cache_key);
CREATE TRIGGER trials_no_update BEFORE UPDATE ON trials
  BEGIN SELECT RAISE(ABORT, 'trials is append-only'); END;
CREATE TRIGGER trials_no_delete BEFORE DELETE ON trials
  BEGIN SELECT RAISE(ABORT, 'trials is append-only'); END;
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
5    cache_key            TEXT     1                    0
6    status               TEXT     1                    0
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
23   writer_id            TEXT     1                    0
24   seq                  INTEGER  1                    0
25   failure_kind         TEXT     0                    0
26   returns_sha256       TEXT     0                    0
```

`cache_key`, `status`, `writer_id` and `seq` are `NOT NULL`; `status` is `ok` or `failed`; `(writer_id, seq)` is unique. There are no foreign keys. Several rows can share a `cache_key` (see [guarantees](#what-is-and-is-not-guaranteed)). Triggers abort every `UPDATE` and `DELETE` on `trials`.

### Table `trials`

One row per trial attempt that was recorded: a successful run, a failed run, or a rerun of a
failed configuration.

| Column | Type | Meaning |
| --- | --- | --- |
| `trial_id` | INTEGER | Primary key, `AUTOINCREMENT`. Strictly increasing and never reused within a study folder (`reset()` starts a new folder, whose ids begin again at 1). Row order is insertion order, which for a parallel sweep is completion order. |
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
| `honestsweep_version` | TEXT | Package version that wrote the row. |
| `python_version` | TEXT | `platform.python_version()` of the parent process. |
| `hostname` | TEXT | `socket.gethostname()` of the parent process. |
| `run_id` | INTEGER | Sweep number: each `Study.run` call takes the next number from a counter kept in `meta` (1 for a new study). |
| `grid_pos` | INTEGER | Position of the configuration in that sweep's expanded grid, so run order does not depend on completion order. Position within the batch for trials from the Optuna adapter. |
| `optuna_trial` | INTEGER | Optuna's trial number, for rows made through `honestsweep.adapters.optuna.run(study, optuna_study, space, n_trials)`. `NULL` otherwise. Set when the row is inserted. |
| `writer_id` | TEXT | A random id of the process-level store that wrote the row (one per opened `Ledger`). With `seq` it identifies a row across ledgers, so two ledgers can be merged without renumbering. |
| `seq` | INTEGER | The row's number among the rows of its `writer_id`: 1, 2, 3 ... (gaps are possible). |
| `failure_kind` | TEXT | Why a `failed` row failed: `strategy` (the function raised), `timeout`, `infra` (the worker process died) or `undefined_vol` (zero or undefined volatility). `NULL` for `ok` rows. |
| `returns_sha256` | TEXT | SHA-256 of the row's Parquet file as written. `NULL` on failed rows. Reads and `Ledger.verify()` check it. |

### Table `events`

A free-text log. `ts` defaults to `CURRENT_TIMESTAMP` (UTC, `YYYY-MM-DD HH:MM:SS`, no offset).

| Column | Type | Meaning |
| --- | --- | --- |
| `ts` | TEXT | When the event was logged. |
| `message` | TEXT | Event text. |

Events written today: `study reset: <n> distinct trials moved to <folder>`, logged by `Study.reset(confirm=True)` in the new study's log; `run N: this ledger was written under a different environment ...`, logged by a run under a changed Python or pandas (see `meta`); and
`external trials added: N (reason)`, logged by `Study.add_external_trials`. A ledger that was never reset and had no external trials added has an empty `events` table. Because
`reset()` carries `events` over to the new study folder, this table is how you can tell that a history was
moved aside.

### Table `meta`

Key-value settings, with `value` always stored as text.

| Column | Type | Meaning |
| --- | --- | --- |
| `key` | TEXT | Primary key. |
| `value` | TEXT | Value, as a string. |

Only one key is written today: `periods_per_year`, the number of return periods per year used to
annualize Sharpe ratios. It is set at the start of every `Study.run`, after the arguments are validated (to the `periods_per_year`
argument, or inferred from the data's index, falling back to 252), so it reflects the latest run.
The `honestsweep report` command reads it. The ledger does not store the annualized Sharpe;
annualize with `sharpe * sqrt(periods_per_year)`.

Written only when the ledger gets its first trial, and never overwritten (`INSERT OR IGNORE`),
are the environment keys. They say which software created the study:

| Key | Example | Meaning |
| --- | --- | --- |
| `env_python` | `3.12` | Python major.minor. |
| `env_honestsweep` | `0.4.0` | honestsweep version. |
| `env_pandas` | `2` | pandas major version. |
| `env_numpy` | `2` | numpy major version. |

When a `Study` is opened under a different Python minor or pandas major than `env_python` /
`env_pandas`, honestsweep emits a `UserWarning`, adds a line to `honest().flags` and the report,
and prints a `warning:` line in `honestsweep show`; a run under the mismatch also logs an event.
`env_honestsweep` and `env_numpy` are recorded for reference and never compared. A ledger
created before these keys existed has none of them, and no warning: its history cannot be
attributed to one environment, and nothing is added to it afterwards. `Study.reset(confirm=True)`
starts a new folder, so the next run records a new baseline. The `trials` table also keeps the exact
`python_version` and `honestsweep_version` of each row. A read-only ledger is never written to.
See [Python or pandas version changed](troubleshooting.md#python-or-pandas-version-changed).

### Table `external_trials`

Trials you ran elsewhere and declared with `Study.add_external_trials(n, reason)`. They count
toward N. The table is append-only: triggers abort every `UPDATE` and `DELETE`, a `CHECK`
requires `n > 0` and a non-blank `reason`, and `Study.reset()` copies it into the new study folder. (Anyone with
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
rows are never modified. Also append-only (update and delete are aborted by triggers); `Study.reset()` copies them into the new study folder.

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

### Table `proposals`

Added in honestsweep 0.5.0, additively: the ledger stays **format 1**. One row records that a set of
configurations was proposed to be run next (the proposal feature of 0.5.0) and what it was derived
from, so an auditor can see which trials were chosen after looking at which results. It is written
before the proposed trials run, so an interrupted run still shows its intent; which trials actually
ran is read from `trials`. It never adds a trial and never changes N. Suggestions and robustness
results are not recorded: they are functions of the ledger. The table is append-only
(update and delete are aborted by triggers), and `Study.reset()` does **not** copy it, because it
refers to trials of the history that moved aside.

```sql
CREATE TABLE proposals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT DEFAULT CURRENT_TIMESTAMP,
  kind TEXT NOT NULL,
  run_id INTEGER,
  basis TEXT NOT NULL,
  configs TEXT NOT NULL,
  options TEXT NOT NULL DEFAULT '{}'
);
CREATE TRIGGER proposals_no_update BEFORE UPDATE ON proposals
  BEGIN SELECT RAISE(ABORT, 'proposals is append-only'); END;
CREATE TRIGGER proposals_no_delete BEFORE DELETE ON proposals
  BEGIN SELECT RAISE(ABORT, 'proposals is append-only'); END;
```

(honestsweep runs these as `CREATE TABLE IF NOT EXISTS` and `CREATE TRIGGER IF NOT EXISTS`.)

| Column | Type | Meaning |
| --- | --- | --- |
| `id` | INTEGER | Primary key, `AUTOINCREMENT`. |
| `ts` | TEXT | When the proposal was recorded (`CURRENT_TIMESTAMP`, UTC). |
| `kind` | TEXT | The kind of proposal, such as `refine`, `extend` or `coarse_to_fine`. |
| `run_id` | INTEGER | The `run_id` of the run that executed it (the same number as in `trials.run_id`); `NULL` if it was not run by honestsweep. |
| `basis` | TEXT | JSON object (plain JSON only: a value that has no JSON form is refused, never turned into text): what it was derived from (`n_trials` at the time, `last_trial_id`, `code_hash`, `data_hash`, the centre `cache_key`, `stage`). |
| `configs` | TEXT | JSON list of `{"cache_key", "params", "reason"}`, one per proposed configuration. |
| `options` | TEXT | JSON object with the options used, `{}` by default. |

**Where the table exists.** A study created by 0.5.0 has it from the start. A ledger written by 0.4.x
does not, and honestsweep does **not** add it when it opens the ledger: `show`, `report`, `export`
and read-only opens change nothing. The table (and its two triggers) is created inside the write
transaction of the first proposal that is recorded. `Store.proposals()` returns an empty frame when
the table is absent. It is not in the list of tables a format-1 ledger must have, so a ledger without it is valid.

**How origin is derived (not stored).** A configuration's origin is `optuna` if its newest ok row has
an `optuna_trial` (a key that has only failed rows is judged by its newest row instead); otherwise `proposed` if a proposal lists its `cache_key` and the key's first row
in `trials` has a `trial_id` greater than that proposal's `basis.last_trial_id` (a configuration that was
already in the ledger when it was proposed keeps its earlier origin); otherwise `grid`.

**What honestsweep 0.4.x does with it.** 0.4.x checks only that the tables it knows are present and
ignores any other table, so it opens a ledger that has `proposals`, reads the same trials and
computes the same verdict; the proposals are invisible to it. A 0.4.x `run` into such a study works,
and its trials are simply not labelled as proposed. A 0.4.x `reset` moves `proposals` aside together with the old history.

### Index

| Index | On | Used for |
| --- | --- | --- |
| `ix_cache` | `trials(cache_key)` | Cache lookups before every sweep (`has_ok`). |
| `ix_annotations_key` | `annotations(cache_key)` | Looking up the notes of a trial. |
| `sqlite_autoindex_trials_1` | `trials(writer_id, seq)` | SQLite's index for the `UNIQUE (writer_id, seq)` constraint. |

The ledger also has SQLite's own `sqlite_sequence` table, created by `AUTOINCREMENT`. There is
no index on `(code_hash, params)`, which is what the trial count is based on, so counting trials
scans the table. That is fast at the sizes honestsweep is tested at.

### PRAGMAs and connection settings

| Setting | Value | Where |
| --- | --- | --- |
| `journal_mode` | `WAL` | Set when the study is created; the mode is stored in the file, so it stays `wal` for any reader. `delete` (a rollback journal) when the study folder is on a detected network filesystem, see [network filesystems](#network-filesystems). |
| busy timeout | 30 seconds | `sqlite3.connect(..., timeout=30)`. A per-connection setting, not stored in the file: your own connection starts at 5 seconds in Python's `sqlite3` and 0 in the `sqlite3` shell. |
| `user_version` | 1 | The ledger format version, see [format version and manifest](#format-version-and-manifest). |

Each write is its own `BEGIN IMMEDIATE` transaction. Opening a ledger retries a locked database (several processes creating the same new study) with a growing sleep, for at most 60 seconds in all; a write waits at most 30 seconds for the lock. After that honestsweep raises `LedgerBusyError`, naming the file, instead of waiting longer. Readers do not block writers in WAL mode, so
reading a ledger while a sweep runs is safe.

**Read-only storage.** If the study folder or `ledger.sqlite` is not writable (an archive, a
read-only mount), honestsweep opens the database with SQLite's `immutable=1`, so `ls`, `show`,
`export`, `report` and `Results` work. `mode=ro` is not enough: a WAL database needs to create
its `-shm` file. Because `immutable=1` skips locking and ignores the WAL, the open is refused
(`LedgerError`) when a non-empty `-wal` file exists; open the study once on writable storage, or
copy it there, to merge the log. Anything that writes (`run` on uncached configs, annotations,
external trials) raises `LedgerReadOnlyError` (a `PermissionError`) naming the ledger. Do not mount a ledger read-only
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

`Study.reset(confirm=True)` moves the old folder, `code_versions` included, aside, so the new study starts without the strategy source; it stays in the moved folder.

**Ledgers from before 0.3.0** hold 16-hex-digit hashes in the old format and have no format version. honestsweep 0.3 refuses to open them (`LedgerVersionError`); start a new study.

## Parquet returns files

Each `ok` trial row has one file, `returns/<cache_key>.<sha256[:16]>.parquet`, where `<cache_key>` is the full
67-character `cache_key` from the `trials` row (`v1-` and 64 hex digits) and the second part is the first 16
hex digits of the file's SHA-256, which the row stores in full in `returns_sha256`. The name carries the content, so a
file is never overwritten with different bytes: a forced rerun, or the loser of a race between two processes,
writes a new file, and only the row that was inserted points at it. (A row without a hash, such as one merged in
from elsewhere, uses `<cache_key>.parquet`.)

**Disk growth.** Every forced rerun (`force=True`) of an `ok` configuration adds one returns file and nothing deletes the old one (about 25 KB each for a daily series of a few thousand points), and a lost race or a crash between the file and its row leaves one more. `Ledger.verify()` reports them: `superseded` for files of older rows that a forced rerun replaced, `orphans` for files no row refers to; neither is an error. Since 0.5.0, `honestsweep prune <study>` (`Ledger.prune`) moves them to `returns-pruned/<UTC timestamp>/` inside the study folder (outside `returns/`, so the lost-history check, which counts `returns/*.parquet`, is unaffected), or deletes them with `--delete`; no row is changed and a file the newest `ok` row of any cache key refers to is never touched. Moving a superseded file discards the returns of the older run (its row stays, append-only); the moved folder can be copied back to `returns/` to restore them. Any unreferenced `*.parquet` in `returns/` counts as an orphan, your own files included, and `--delete` cannot be undone. The age guard is the only protection against a writer on a network filesystem or a host with a skewed clock. `verify()` lists a superseded file only while it is still in `returns/`. Versions 0.3.0 and 0.4.0 have no pruning; delete them by hand if you must, only those `verify()` lists. The file holds what
`returns.rename("returns").to_frame().to_parquet(path)` gives (0.3.0 wrote it that way; 0.4.0 builds the same schema and pandas metadata in memory), except that 0.4.0 turns dictionary encoding off (see below). So:

* one data column, named `returns`, of type `double` (float64);
* the index is the strategy's own index. For a datetime index it is stored as a column named
  `__index_level_0__` (or the index's name if it has one), with the timestamp resolution pandas
  uses (`datetime64[us]` in the example below; older pandas versions use `ns`). A plain
  integer `RangeIndex` is stored only in the Parquet metadata, with no index column;
* the values are finite and never empty: the trial is marked failed otherwise.

Failed trials have no file. The SHA-256 of each file's bytes is stored in `trials.returns_sha256`, and reading a trial's returns checks it (and the row count `n_obs`), so a file that was edited or truncated after it was written is refused instead of read. Files are written through pyarrow with Snappy compression, so any Parquet reader works. Since 0.4.0 they are written without dictionary encoding (values are almost all distinct, so the files are about 13% smaller). The format version stays 1 and 0.3.0 reads these files. A forced rerun in 0.4.0 of a key that a 0.3.0 ledger already holds therefore writes a file with a different checksum (and name), and `verify` lists the older file as superseded.

Returns are per period, not annualized and not cumulative.

## Format version and manifest

`PRAGMA user_version` of `ledger.sqlite` is the format version: **1** in honestsweep 0.3. The same
number, with the hash scheme ids, is in `manifest.json`, written atomically in the
transaction that creates the database and rewritten atomically once more, when the first trial
row is committed (`first_write_done`):

```json
{
  "format": "honestsweep-ledger",
  "schema_version": 1,
  "hash_schemes": [1],
  "created_by": "honestsweep 0.3.0",
  "created_at": "2027-01-01T12:00:00.000000+00:00",
  "first_write_done": true
}
```

On open, honestsweep checks both:

| Found | Result |
|---|---|
| a newer `user_version` or `schema_version` | `LedgerVersionError`: "written by a newer honestsweep, upgrade". Nothing is changed. |
| tables but `user_version` 0 (a 0.1 or 0.2 ledger) | `LedgerVersionError`: not supported, start a new study. There is no migration code. |
| `manifest.json` missing, unreadable, or for another format | `LedgerCorruptError` naming the file |
| a table missing (`meta`, `events` ...) | `LedgerCorruptError` naming the table. A missing `trials` table next to returns files is `LedgerLostHistoryError`. |
| a file that is not a SQLite database | `LedgerCorruptError` |

The `proposals` table of 0.5.0 did not change the format: it is additive, it is not required to be
present, and a 0.4.x reader ignores it (see [table `proposals`](#table-proposals)). A change that
made a new table or column required, or changed what a trial means, would be format 2.

A future format change will add a migration registry that runs in one transaction and never on a
read-only open; version 1 has none.

## Network filesystems

SQLite's WAL mode needs shared memory between the processes using the database, which a network
mount does not provide.

* **Local filesystems** (ext4, APFS, NTFS ...) are fully supported for several processes using one
  study at once. SQLite's write lock serializes them.
* **A network filesystem** (NFS, SMB/CIFS, sshfs ...) is supported for **one machine at a time**.
  When honestsweep opens a study it detects such a mount (Linux: `/proc/mounts`; macOS: `mount`;
  Windows: UNC paths and remote drives), uses a rollback journal (`journal_mode=delete`) instead of
  WAL, and reports a `store.network_fs` diagnostic (a `UserWarning`). Do not sweep the same study
  from several machines: locking over a network is not reliable, and there are no cross-machine
  leases in 0.3. Detection is best effort; if it misses a mount, nothing changes.
* `Study.reset` moves the folder; a handle that was open on the old folder is refused at its next write (`LedgerError`: reset or moved while open) instead of writing into the wrong place. Do not reset while other processes use the study. On Windows the move fails with a `LedgerError` (after a short bounded retry) while any other handle or process has a file of the study open, or the folder is the current directory; close them and retry.
* Several drivers on one host do not coordinate which configurations to run: two sweeps of the same
  grid can both compute a configuration. The ledger keeps one `ok` row per `cache_key` anyway.

## What is and is not guaranteed

Guaranteed by the code:

* **Rows are only inserted.** A trigger aborts every `UPDATE` and `DELETE` on `trials` (and on `external_trials`, `annotations` and `proposals`), and a
  failed or repeated attempt becomes a new row instead of overwriting the old one. There is no
  exception: `Study.reset(confirm=True)` does not delete rows, it moves the whole study folder to
  `<study>.reset-<timestamp>` and starts a new one (the event log records it). The triggers guard against
  accidents; anyone with write access can still drop them.
* **Only the parent process writes.** Workers (local process pool, timeout workers, or Ray) only
  compute and send results back; the process that called `Study.run` inserts the rows and
  writes the Parquet files.
* **An `ok` row has its Parquet file.** The file is written first and the row second, so a
  reader that sees an `ok` row will find the file (unless something outside honestsweep deleted
  it; a missing file makes the configuration run again).
* **Concurrent studies are safe to open.** Several processes can use the same study folder at
  once. SQLite locking serializes the writes.
* **`trial_id` is monotonic** within a study folder.
* **Returns files are checked.** Each ok row stores the SHA-256 of its file; `Ledger.verify()` and every read compare against it.

Not guaranteed:

* **Tamper evidence.** Anyone with write access can edit or delete rows and files (the checksums
  and triggers catch accidents, not a person who rewrites both the file and its row). N is only as honest
  as the people and processes using the ledger.
* **No duplicate `ok` rows per `cache_key`.** Two processes sweeping the same configuration at
  the same moment can both run it and both insert an `ok` row. A missing Parquet file also
  causes a second `ok` row. Counting rules below ignore these duplicates; each row's file has its
  own content-addressed name, so neither overwrites the other's.
* **Orphan Parquet files.** A Parquet file can exist without a row (the process died between
  the two writes, or lost a race). Orphans do not affect N and never make a row's checksum wrong,
  because no file is overwritten. The Parquet write itself is atomic (temp file in the same folder,
  `fsync`, `os.replace`, then `fsync` of the folder), so a crash leaves no partial file.
* **Forced reruns append.** `run(..., force=True)` on a configuration that already has an `ok`
  row inserts a new `ok` row pointing at a new Parquet file; readers take the latest `ok` row
  per `cache_key`. Older rows keep their metrics and, since files are never overwritten, their
  returns (the older files are history; they are not deleted).
* **Real start times.** `started_at` equals `finished_at`; use `duration`.
* **Stable text formats.** `error` is whatever Python produced, and `params` for objects with no
  JSON form falls back to `repr`.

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

path = f"{root}/returns/{best.cache_key}.{best.returns_sha256[:16]}.parquet"
print(pq.read_schema(path))
r = pd.read_parquet(path)["returns"]
print(r.dtype, r.index.dtype, len(r))
print(r.head(3))
print(round(r.mean() / r.std(ddof=1), 4))   # equals the stored per-period Sharpe

# T x N matrix of every successful trial, aligned on the common dates
wide = pd.concat({r.cache_key: pd.read_parquet(f"{root}/returns/{r.cache_key}.{r.returns_sha256[:16]}.parquet")["returns"]
                  for r in ok.itertuples()}, axis=1, join="inner").dropna()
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
