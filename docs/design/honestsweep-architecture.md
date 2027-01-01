# Design: honestsweep 0.3.0 target architecture

![Layered architecture: layers L0 to L7, the adapters and the import rules](architecture.svg)

*The target layering and the import rules (section 5.1). Module names and the report/results placement differ as built: see "As built versus the target" in the Status section. Arrows point from importer to imported. The diagram is also available as a standalone file: [architecture.svg](architecture.svg).*

## Status

This is a living design document. It records the target architecture for 0.3.0, the decisions
that were taken, what has been built so far, and what remains. Sections 1 to 9 describe the
problem, the audit of the code as it stood at v0.2.0 (before any of the work below) and the
options considered; they are kept as the rationale. For the code as it is on `main` today, read
[Architecture](../architecture.md). Where this document and the code disagree about details of
something already merged, the code and its tests win.

### Decisions (accepted by the maintainer)

Three decisions came first (section 1.4): the public API may break in 0.3.0; 0.1.0 and 0.2.0
ledgers need not be readable; a versioned hash scheme is in scope. Ten more were put as questions
with a recommended default (section 10), and the maintainer accepted the defaults:

| # | Decision | Rationale |
|---|---|---|
| Q1 | A trial is a distinct `(hash_scheme, code_id, params)` that was dispatched and recorded; failed trials and infrastructure failures count; `1`, `1.0` and `True` stay distinct; `force=True` never adds to N | Conservative: no code path may under-count N |
| Q2 | Local filesystems fully supported for several driver processes; network filesystems single-host only, detected and given a rollback-journal fallback plus a diagnostic; no cross-driver leases | WAL does not work on network filesystems; a lease is a control plane for a rare case whose only cost is duplicate compute |
| Q3 | The verdict never silently uses a corrected statistic. `Evidence`/`Policy`/`SharpeSE` split ships with only the iid policy; corrected policies are opt-in, named, recorded, and validated against a published example | The default must not change what "survives deflation" means without a changelog entry |
| Q4 | An unhashable captured closure or default is an error, not a silent `null`; captured functions are hashed recursively; simple module-level constants are captured | Silent `null` makes two different captures hash equal, which under-counts N |
| Q5 | Store the normalized source of each distinct code id in the ledger | Enables "what changed" in the report and a later rehash; the privacy cost (source lands in the study folder) is documented |
| Q6 | Errors also inherit the builtin they replace for one release; `Honest.flags` stays as a derived property for one release; everything else breaks cleanly | A softer break where it is cheap |
| Q7 | Remove `Study.run(sampler=...)`; the Optuna adapter becomes a function over a public `Study` API | Removes the study to adapter import cycle and the private `_run_id` backdoor |
| Q8 | Report templates use stdlib `string.Template` and package data | No new dependency (jinja2 would be one) |
| Q9 | `reset(confirm=True)` moves the old study folder aside instead of deleting rows and files | History stays recoverable and the logged event is real |
| Q10 | The report shows clusters as k x k representatives plus a capped trial-level view (about 300 columns) and a paginated trials table | The full N x N heatmap is unusable at 5k trials and fatal at 10k |

### Implemented so far

| PR | State | What |
|---|---|---|
| #86 | merged | Error tree (`errors.py`) and one diagnostics channel (`diagnostics.py`); `tests/test_import_rules.py` (section 6.e, layer L0) |
| #91 | merged | `identity/` package: hash scheme v1 (p1 params, c1 code, d1 data, `v1-` cache keys), public `code_hash`, `data_hash`, `trial_key`, additive `code_versions` table (section 6.c, layer L1) |
| #96 | merged | `store/` package: storage format 1 (`manifest.json`, `PRAGMA user_version`), `Store` protocol, append-only `trials` (a trigger refuses UPDATE and DELETE of attempt rows), content-addressed returns files `returns/<cache_key>.<sha16>.parquet`, `first_write_done` lost-history check, `reset()` moves the folder aside |
| #93 | merged | `analysis/`: immutable `Snapshot`, `Evidence` (measurements), `Policy` and `Verdict` (`ThresholdPolicyV1`, the iid policy), `SharpeSE` interface, `Honest` derived from them |
| #94 | merged | `report/` package: `string.Template` templates and package data, capped cluster heatmap, paginated trials table, reads the analysis layer |
| #97 | merged | `backends/` (`Backend` protocol, `TrialOutcome`, local and Ray), `recording.py`, `ppy.py`, `progress.py`; `Study` slimmed to an orchestrator; `Study.run(sampler=, n_trials=)` removed; failure kinds `strategy`, `timeout`, `infra` |
| #98 | merged | Optuna adapter `honestsweep.adapters.optuna.run` over the public `Study.run_proposed` seam (`run_optuna` kept as a deprecated alias); CLI on public APIs only; `honestsweep verify` |
| PR 8 (this PR) | draft | Close-out: mypy `ignore_errors` overrides removed and the errors fixed; import rules are hard (empty allowlists); `__version__` in the leaf module `_version.py`; this status update |

Smaller fixes and test, CI and docs hygiene PRs also landed (for example #85 `n_jobs` semantics and
grid dedupe by cache key, #84 docs deduplication); they are not part of the layering work.

### Roadmap

Each step left `main` green. The order followed the layering: lower layers first.

| Step | Layer | Scope | Status |
|---|---|---|---|
| 1 | L0 | Errors and diagnostics | merged (#86) |
| 2 | L1 | Identity, hash scheme v1 | merged (#91) |
| 3 | L2 | Storage: `Store` protocol, manifest and `user_version`, append-only trigger on `trials`, migration shims and old-ledger back-compat removed | merged (#96) |
| 4 | L3, L5 | Execution: `Backend` protocol, `TrialOutcome.kind`, `recording.py`; `Study` slimmed, `sampler=` removed | merged (#97) |
| 5 | L4 | Analysis: `Snapshot`, `Evidence`, verdict `Policy` (v1 policy, `SharpeSE` interface) | merged (#93) |
| 6 | L5, L7 | Optuna adapter and CLI on public APIs; `verify` command | merged (#98) |
| 7 | L6 | Report package with templates and capped heatmap | merged (#94) |
| 8 | all | mypy overrides removed, import rules hard, `_version.py` | this PR |

### As built versus the target in sections 5 and 6

The target names and layer numbers below were a plan. The merged code differs in these ways; the
code and `tests/test_import_rules.py` (which holds the real layer table) win.

| Target | As built |
|---|---|
| `storage/` (`catalog`, `returns_store`, `integrity`, `ledger`) | `store/` (`sqlite_parquet`, `returns`, `integrity`, `manifest`, `layout`, `schema`, `protocol`, `connection`, `fs`, `env`) |
| `execution/` | `backends/` (`base`, `worker`, `local`, `pool`, `serial`, `ray`, `njobs`) |
| `analysis/results.py` (Results view) | `results.py` at the top level: `Results` builds a `Snapshot` and calls `analysis/` |
| `report` at L6, above `Results` | `report` sits at layer 4, below `results` (layer 5): `Results.report()` calls it, and it reads a duck-typed `Results` and the analysis layer, so no import goes upward. `study` and `adapters` are layer 6 as a result |
| `_version.py` (L0), R5 | done: `honestsweep/_version.py`, re-exported by `__init__` |
| Import rules R1, R2, R5, R6 as a test | enforced with no allowlist: a violation fails `tests/test_import_rules.py` |

### Not done (known limits after PR 8)

* **Infra auto-retry.** Section 9 proposed one automatic retry of an `infra` failure. Nothing
  retries: a lost worker is recorded as a failed trial of kind `infra`, counts in N, and a later
  `run()` reruns it.
* **Cross-driver leases.** Several drivers running the same grid can compute the same trial twice.
  N is unaffected (set semantics); there is no lease or claim table.
* **Corrected-SE policies.** Only the iid policy exists. The `SharpeSE` interface is in place;
  autocorrelation-corrected standard errors are not wired into a policy (Q3).
* **Orphan pruning.** Returns files left by a crash between the Parquet write and the row insert,
  or by a forced rerun, are not deleted or counted.
* **Network filesystems.** The detection and rollback-journal fallback exist, but they have only
  been tested against simulated mounts, not on a real NFS or SMB mount. Windows behavior of
  `reset()` with open handles is documented but was not run in CI on a real share.
* **Ray** has no per-trial `timeout=`, and the Ray backend has been run only in the single-node CI
  job.
* **Formatting.** `ruff format` is not enforced and the tree is not ruff-format clean
  (`.pre-commit-config.yaml` says so); PR 8 did not reformat it.

### Conventions used in this document

All timings and sizes in section 2 were measured on a single development machine (macOS with APFS,
Python 3.13, pandas 3.1, pyarrow 27, SQLite 3.49). Treat the write and hashing costs as lower
bounds: fsync is cheaper on macOS than on Linux ext4 or a network filesystem, and nothing was
measured on Linux, NFS or a Ray cluster. Numbers derived from them (writer ceilings, report memory)
are extrapolations. Section 6.c describes the plan for the hash scheme; the merged code and its
tests are authoritative for exact encodings.

---

## 1. Problem and scope

honestsweep is a library, not a service. "Users" are quant researchers calling it from notebooks,
scripts and a small CLI. A "request" is a sweep (`Study.run`) or a read (`Results.honest`, report, CLI).
There are no network endpoints, so the design loop maps like this: API = Python API + CLI + on-disk
format; storage = ledger folder; async/workers = execution backends; observability = diagnostics.

One-sentence restatement: run a user-supplied strategy over a parameter grid (or an Optuna-proposed
sequence), permanently record every distinct trial and its return series, and report the best result
together with statistics that deflate it for how many things were tried.

### 1.1 Functional requirements (core features, 4)

F1. Run: expand a grid (or accept Optuna proposals), evaluate trials in parallel (local pool, Ray), isolate per-trial failures, optional per-trial timeout, resume after interruption via cache.
F2. Record: append-only permanent ledger (row per attempt) plus one returns file per successful trial; external-trial declarations and annotations; explicit confirmed reset.
F3. Judge: N (trial count), effective N, PSR, DSR, PBO, MinTRL, plain-language verdict and diagnostics from the ledger alone.
F4. Present: self-contained HTML report, CLI (`ls`, `show`, `export`, `report`), CSV/JSON export.

### 1.2 Non-functional requirements

| # | Requirement | Number / statement |
|---|---|---|
| N1 | Honesty invariants | N never decreases through normal use; no code path silently under-counts; verdict rule changes are explicit, versioned and visible |
| N2 | Scale | up to ~50k trials per study (target), ~10k comfortable; T (observations) 2.5k to 25k typical, 250k extreme |
| N3 | Concurrency | several processes may share one study folder; one driver process normally owns a sweep; Ray workers do not touch the ledger |
| N4 | Durability | a crash at any point leaves a ledger that opens, counts all recorded trials and re-runs only unrecorded ones |
| N5 | Reproducibility | identical (code, data, params) yields the identical identity key on every supported Python (3.11-3.14), pandas (2, 3), numpy, OS |
| N6 | Install | no server, no config file; `pip install` and it works; no new dependency without approval |
| N7 | Maintainability | acyclic layered imports; mypy clean with no `ignore_errors`; one error hierarchy; one diagnostics channel |
| N8 | Evolvability | on-disk schema version; hash scheme version; verdict policy version; public API surface explicit |

### 1.3 Explicitly out of scope

Search algorithms (Optuna's job), a backtest engine, data download, cloud provisioning, a server or dashboard, tamper-proofing against a malicious user with file access (documented as non-goal), reading 0.1.0/0.2.0 ledgers, multi-study cross-queries, distributed lease coordination between several driver processes (see 6.a, deferred).

### 1.4 Decisions made before the design

D1. The public API may break in 0.3.0.
D2. 0.1.0/0.2.0 ledgers need not be readable: no migration code; `tests/test_backcompat_ledger.py` and its fixture can go.
D3. A versioned hash scheme (code_hash / data_hash / cache_key) is in scope.

Consequence of D2: the schema-version policy (6.b) starts at version 1 with an empty migration registry, and a ledger without a version stamp is refused with a clear error, not auto-upgraded.

---

## 2. Scale estimates

Method: per-unit costs were measured with a throwaway script on one machine (macOS APFS, Python 3.13, pandas 3.1.2, pyarrow 27.0.0, SQLite 3.49.1), then multiplied. They are order-of-magnitude figures and lower bounds: fsync on macOS is cheaper than on Linux ext4 or a network filesystem (assume 3-10x higher on a network filesystem).

### 2.1 Volumes

| Quantity | Assumption | Result |
|---|---|---|
| Trials per study | 10k comfortable, 50k target, 100k stress | N_trials |
| Ledger row | ~15 columns of text/real, params ~60 B, 16+16+64 hex hashes, two ISO timestamps (~32 B each), version strings; plus `ix_cache` | ~450-600 B/row; 50k rows ~ 25-30 MB. Not a concern |
| Returns Parquet file | float64 + datetime index, snappy; measured 18.9 B/obs (47 KB at T=2,500; 471 KB at T=25,000) | 10k trials: 0.47 GB (T=2.5k) to 4.7 GB (T=25k). 50k trials: 2.4 GB to 23.5 GB |
| Parquet file count | one per ok trial in one flat `returns/` dir | 50k files fine on ext4/APFS; directory listing on NFS and `reset()` globbing get slow past ~100k. Packing is the next-order-of-magnitude move (section 8) |
| Failed trials | no file, row only | rows only |
| Cache check | per config: one indexed SQL lookup + Parquet footer read (measured 0.06-0.1 ms) | 50k configs ~ 5-10 s of pure cache checking per `run`, plus 2x because `Ledger.add` re-checks (`ledger.py:252-254`) |

### 2.2 Hashing cost (measured)

| Hash | Cost | Verdict |
|---|---|---|
| data_hash (`hash_pandas_object`, 2 cols) | 0.5-1.6 ms at T=2.5k-25k, 5 ms at T=250k | negligible, once per Study construction |
| code_hash (ast.parse + dump of one function) | sub-millisecond | negligible, once per registration |
| cache_key per config (canonical JSON + sha256) | ~10-20 microseconds | 50k configs ~ 1 s; computed twice per config in `Study.run` (`study.py:269` and `:290`) and a third time per config in the Optuna adapter. Cache them once per sweep |

Conclusion: hashing cost does not constrain the design. Only hashing correctness (stability across versions) matters.

### 2.3 Writer rates

Per ok trial the single writer does: Parquet write + fsync (measured 1.0 ms at T=2.5k, 2.8 ms at T=25k) + one SQLite transaction (measured ~15k small inserts/s with default synchronous on macOS; assume 1-3k/s on Linux ext4 with real fsync). So one driver sustains roughly 150-400 ok trials/s on Linux local disk (Parquet-bound), 20-100/s on NFS.

Demand: workers x (1 / trial seconds). 64 cores at 50 ms/trial = 1,280 trials/s. That exceeds a single driver's write ceiling by 3-8x, so for fast strategies on a cluster **the driver is the bottleneck**, not the workers. For 1 s trials at 64 cores demand is 64/s, comfortably under. Rule of thumb: the driver is the limit when trial duration < (n_workers / ~250) seconds.

Several concurrent drivers on one local filesystem: the SQLite write lock is held ~0.1 ms per transaction, so even 50 drivers do not contend meaningfully; the Parquet write happens outside the lock. Contention is therefore not the concern on a local disk. The concerns are (a) duplicated compute when two drivers sweep the same grid (no claim mechanism) and (b) network filesystems (6.a).

### 2.4 Read and report memory

| Operation | Size at N=2k | N=10k | N=50k |
|---|---|---|---|
| `Results.returns_matrix` (T=2.5k, float64, `concat(axis=1, join="inner").dropna()`) | 40 MB | 200 MB (peak 2-3x during concat) | 1 GB (peak 2-3 GB) |
| same at T=25k | 400 MB | 2 GB | 10 GB |
| N x N correlation (`mat.corr()`, float64) | 32 MB | 800 MB | 20 GB |
| N x N Plotly heatmap embedded in HTML (JSON ~8-10 B/cell) | ~35 MB HTML | ~1 GB HTML (unusable) | impossible |
| Loading N Parquet files for the matrix (0.9-1.6 ms each, sequential) | 3 s | 15 s | 80 s local; minutes on NFS |
| Trials table in the HTML report (one `<tr>` per trial) | fine | ~5 MB | ~25 MB, sluggish sort |

Findings: (1) the report's cluster heatmap (`report/__init__.py:159-162`) builds the full N x N matrix; it is unusable around N=5k and fatal at 10k, which is well inside the 50k target. (2) `effective_n_clustering` already caps the clustering fit at 2,000 sampled columns (`stats/effective_n.py:84`, `max_trials=2000`) but the report recomputes the full correlation (`mat.corr()`) anyway, and `honest()` and `report()` each load all returns files (twice). (3) CSCV runs at most 5,000 combinations (`stats/cscv.py:35`), so its cost is bounded.

What the numbers force: a bounded-size analysis input (cap or sample columns for heatmap and clustering; represent clusters by k x k), one load of the returns matrix per analysis, and a snapshot object so `honest()` and `report()` share it.

---

## 3. API (entry points)

Today's public surface, from `src/honestsweep/__init__.py` (exports only `Study`, `stats`, `__version__`) versus docs (`docs/api.md`, README) and what users actually reach for:

| Surface | Reality | Problem |
|---|---|---|
| `Study(name, data, root)`, `Study.open`, `.strategy`, `.run`, `.results`, `.honest`, `.trials`, `.annotate`, `.annotations`, `.add_external_trials`, `.external_trials`, `.reset` | all public | `run()` takes 11 parameters incl. `sampler`, `n_trials`, private `_run_id` (`study.py:238-240`) |
| `Study.ledger`, `Study._code_hash`, `Study._data_hash`, `Study._fn` | semi-private but used by CLI, Optuna adapter, tests | the CLI assigns `s._data_hash = ...` (`cli.py:140,162,176`); adapter reads `study.ledger.con` (`adapters/optuna.py:91-95,124`) |
| `Results`, `Honest` | importable only from `honestsweep.results`; not in `__all__` | `Honest` is the main result type yet is not a documented public export |
| `honestsweep.stats.*` | public, 14 names | `AUTOCORR_VIF_FLAG` imported from `stats.core` outside `__all__` (`cli.py:161`, `results.py:37`) |
| `honestsweep.hashing.*`, `grid.expand_grid`, `ledger.Ledger`, `ledger.LedgerError` | importable, undocumented stability | `LedgerError` is the only exception users may need to catch, and it is not exported |

Target 0.3.0 API (proposal, see 6.f):

```python
import honestsweep as hs
study = hs.Study("momentum", data=prices, root=None)         # open or create
@study.strategy(depends_on=[helper])                         # unchanged contract
def momentum(data, lookback, hold) -> pd.Series: ...
res = study.run(grid, *, backend="local", n_jobs=-1,         # keyword-only after grid
                timeout=None, periods_per_year=None,
                force=False, progress=None)                  # -> hs.Results
res.honest(policy="v1") -> hs.Honest                         # frozen dataclass
res.report("report.html")
honestsweep.adapters.optuna.run(study, optuna_study, space, n_trials=50)  # adapter is a function, not a Study.run mode
hs.errors.*  (HonestSweepError and subclasses)
hs.stats.*   (pure functions)
```

Contract notes: `run` is idempotent per (code, data, params) key (re-running a grid is a cache hit); `force=True` appends a new attempt row and keeps N unchanged; the returned `Results` is a read-only view over an immutable snapshot taken at call time. The CLI contract (`ls`, `show`, `show --json`, `export`, `report`, exit codes 0/1/2) stays; its internals stop touching private attributes.

---

## 4. Current-state audit (v0.2.0, before the work in the Status section)

### 4.1 Module dependency graph (generated by reading imports)

Edges are "A imports B". `(lazy)` = import inside a function. `(dyn)` = duck-typed use without an import. Third-party imports omitted except where they matter.

```text
honestsweep/__init__.py   ->  stats, study            (also defines __version__ BEFORE importing study)
study.py     ->  __init__(__version__), backends.local, grid, hashing, ledger, results, stats
             ->  (lazy) adapters.optuna, backends.ray
results.py   ->  stats, ledger(_SAFE_KEY, private), stats.core(AUTOCORR_VIF_FLAG, not in __all__)
             ->  (lazy) report
report/__init__.py -> __init__(__version__), stats, results(autocorr_message)
ledger.py    ->  (lazy) __init__(__version__)         [inside current_env(), ledger.py:422]
grid.py      ->  hashing
hashing.py   ->  (nothing internal)
backends/local.py  -> (nothing internal)
backends/ray.py    -> backends.local(evaluate)
adapters/optuna.py -> (lazy) backends.local(check_timeout), hashing(cache_key)
                   -> (dyn) Study: study._code_hash, study._data_hash, study.ledger.con, study.run(..., _run_id=)
cli.py       ->  __init__(__version__), ledger(home), study
             ->  (lazy) results, stats.core
stats/*      ->  stats.core only (cscv -> core); no internal package imports
```

Cycles (the real ones):

1. **study <-> adapters.optuna**: `Study.run(sampler=...)` lazily imports the adapter (`study.py:251`); the adapter calls back into `study.run`, `study.ledger.con`, `study._code_hash`, `study._data_hash` (`adapters/optuna.py:81,86,91,123,124`). Import-time acyclic only because of the lazy import; conceptually a two-way dependency.
2. **results <-> report**: `Results.report` lazily imports `report` (`results.py:262`); `report` imports `results.autocorr_message` at module level (`report/__init__.py:14`).
3. **package root <-> everything that wants `__version__`**: `study`, `report`, `cli`, and `ledger.current_env` import `from . import __version__`, which works only because `__init__.py` assigns `__version__` before importing `study`. A reorder of that file breaks the package.
4. **results <-> study (duck-typed)**: `Results(study, ppy)` reads `study.ledger` and `study._data_hash` and `study.external_trials()` (`results.py:114,119,179`); `Study.results()` builds `Results`. Not an import cycle, but Results cannot exist without a live Study; hence the CLI hack of poking `_data_hash` into a Study opened without data.

Private-name leaks across modules: `results.py:11` imports `ledger._SAFE_KEY`; `report` and `cli` import message builders from `results`; `study.reset` writes SQL through `self.ledger.con` (`study.py:229-230`).

### 4.2 Responsibilities per module (as built) and where each known issue lives

| Module (lines) | Actual responsibilities | Smell |
|---|---|---|
| `ledger.py` (426) | DDL for 5 tables + 3 triggers (`:19-58`); ad-hoc column migrations (`:114-120`); open/retry-on-lock loop (`:109-126`); read-only/immutable open and WAL check (`:129-144`); lost-history detection with a 3 s race grace (`:73,146-176`); insert protocol and per-key race handling (`:237-268`); atomic Parquet write with Windows retry (`:212-235`); Parquet validation (`:343-353`); run_id allocator (`:276-294`); external trials, annotations, events, meta; environment record and warnings (`:373-426`) | the known "does too much": 8 responsibilities in one class, `ignore_errors` for mypy (`pyproject.toml:70-76`) |
| `study.py` (325) | study identity + folder; strategy registration + hashing; trial reference resolution; `results()`; `reset()`; the 130-line `run()` doing validation, grid expansion, cache pre-check, backend dispatch, outcome-to-row conversion (including moments/Sharpe computation, `:296-318`), progress bar, periods-per-year inference, meta write; frequency inference table (`:30-75`); progress env resolution (`:78-95`); a process-global warning dedupe set (`:98`) | god-function; stats computation and row schema knowledge inside the orchestrator |
| `results.py` (263) | ppy validation; `Honest` dataclass; message builders; trial-view building (dedupe, ordering, unsafe-key skip); returns matrix; best; autocorrelation; the whole `honest()` pipeline incl. verdict string and flag building (`:174-259`) | read-side orchestrator + policy + presentation text in one function |
| `hashing.py` (162) | code/data/params/cache_key | version-fragile algorithms (see 4.4) |
| `backends/local.py` (213) | `evaluate` (shared by all backends), serial/pool/timeout executors, error text | acceptable; `evaluate` should live in a neutral worker module |
| `adapters/optuna.py` (127) | ask/tell loop, batch handling, direct SQL | reaches into ledger |
| `report/__init__.py` (292) | HTML, CSS, JS strings, Plotly figure building, panel summaries, failure-only report | one module; no templates (the original project plan suggested a `report/` package with templates and plot builders) |
| `stats/` (core 202, effective_n 246, cscv 103) | pure functions | clean; the original layout plan had one file per statistic, current grouping is acceptable, see 6.d |
| `cli.py` (181) | arg parsing, rendering, re-derives warnings | recomputes flags (`:147-163`) instead of printing the shared diagnostics |

### 4.3 Invariants the code relies on

| # | Invariant | Where enforced | Strength |
|---|---|---|---|
| I1 | `trials` rows are insert-only | convention; only `Ledger.add` inserts; exceptions: `Study.reset` DELETE (`study.py:229`), adapter UPDATE of `optuna_trial` (`adapters/optuna.py:91-95`) | weak: no trigger on `trials` (triggers exist only on `external_trials`, `annotations`, `ledger.py:50-57`) |
| I2 | external trials and annotations are append-only | SQLite triggers + CHECK | strong against accidents |
| I3 | N = distinct `(code_hash, params)` over all rows (any data_hash, any status) + sum(external) | recomputed in `Results.honest` (`results.py:180`) and again, separately, in `cli.py:149` | strong semantic, duplicated implementation; no SQL index on the pair |
| I4 | at most one *new* ok row per `cache_key` under a race | `Ledger.add` re-check inside `BEGIN IMMEDIATE` (`ledger.py:259-265`); duplicates are still possible by `replace=True` and by a missing Parquet | best effort; harmless to N |
| I5 | an ok row has a usable Parquet file | Parquet written before row, atomically (`:212-235`); `has_ok` validates footer (`:343`) | strong; note `docs/ledger-format.md` says the opposite (it still claims non-atomic writes), the doc is stale |
| I6 | cache hit = existing ok row whose file validates | `Ledger.has_ok` | strong |
| I7 | latest ok row wins per cache_key; ordering by (run_id, grid_pos, trial_id) | `Results.trials` (`results.py:130-135`) | strong; reproducible regardless of completion order |
| I8 | history loss is detected (rows empty but Parquet files exist) | `_check_not_emptied` (`ledger.py:146`) | partial by its own admission; a 3 s timing heuristic guards the first-write race |
| I9 | cache_key is a path-safe token | `_SAFE_KEY` regex check at path build (`:66,195`) | strong |
| I10 | one writer process per sweep (workers never write) | structure of backends | strong, and it defines the throughput ceiling (2.3) |
| I11 | verdict uses raw-N DSR and PBO only; effective-N DSR is diagnostic | `results.py:217,222,247` hard-coded thresholds 0.95 / 0.5 | strong but implicit, no named policy |
| I12 | Optuna cache hits add no row and no N | adapter + cache | strong |
| I13 | `data_hash` is taken once at `Study.__init__`; in-place mutation is undetected | documented (`docs/concepts.md`) | known limit |

Not invariants but assumed: all hash functions are stable across environments (false, 4.4); a trial that was evaluated is recorded (false when a sweep is killed mid-flight: results of in-flight trials are lost, bounded by n_jobs, and the researcher never sees them either, so honesty is preserved; recorded as a non-goal).

### 4.4 Where each known issue lives

| Issue | Evidence |
|---|---|
| ledger.py does too much | 4.2. Four seams exist inside it: schema/migrations, connection/locking, Parquet returns store, integrity checks |
| No schema version | `PRAGMA user_version` never set; schema detected by `PRAGMA table_info` (`ledger.py:114-120`); keys added to `meta` ad hoc (`last_run_id`, `periods_per_year`, `env_*`); `docs/ledger-format.md` says so under "Column migration history" |
| code_hash varies by Python minor | `hashing.py:51` `ast.dump(tree)` (format changes: `type_params=[]` in 3.12, `show_empty` in 3.13) and `:26-29,45` bytecode fallback (`co_code` changes every minor). Measured in a cross-version corpus study (its corpus now lives in `tests/identity/corpus.py`): 97-100% of corpus hashes differ across minors; patch releases can also differ (3.12.2 vs 3.12.9). A canonical field walk (v2) gives 0 differences on 5 interpreters (3.11-3.13); 3.14 unmeasured |
| code_hash capture gaps | `_captured` (`hashing.py:66-76`) keeps only JSON-like closure/default values and turns anything else into `null` (a captured DataFrame, object, or another function is invisible); module-level globals and imported helpers are not captured unless listed in `depends_on` (documented in `docs/concepts.md`, "Module-level constants are not captured") |
| data_hash varies across pandas 2 vs 3 | `hashing.py:93` `hash_pandas_object` hashes the internal int64 of a datetime index, so `datetime64[ns]` (pandas 2) and `[us]` (pandas 3) differ for identical timestamps; also depends on pandas' hashing internals (not a contract) and object-column handling |
| params canonicalization gaps | `canonical_params` (`hashing.py:105-127`): `Path`, enums, dataclasses fall to `repr` (OS-specific); sets of numbers keep "historical" unsorted order (`:124-126`); `1` vs `1.0` vs `True` are distinct keys (different trials, possibly intended); tuple and list collide (same JSON); NaN encodes as `NaN` |
| Study/Results/adapter couplings and cycle | 4.1 items 1, 2, 4 |
| inconsistent error types | `LedgerError(RuntimeError)` `ledger.py:87`; `PermissionError` for read-only writes `ledger.py:180`; `ValueError` for invalid cache key `:196`, unreadable source `hashing.py:38`, unstable params `:151`; `RuntimeError` for "no strategy registered" `study.py:257`, pool death `backends/local.py:62`, worker startup `:146`; `KeyError`/`TypeError`/`ValueError` in `_resolve_trial` `study.py:184-201`; `FileNotFoundError` in `Study.open` `:124`. 59 raise sites. Callers cannot catch "any honestsweep failure" |
| warnings and flags duplicate | env mismatch: `warnings.warn` at open (`study.py:112`), ledger event (`:278`), flag (`results.py:232`), CLI print (`cli.py:147`). Data windows: flag + `warnings.warn` (`results.py:238-241`) + CLI print (`cli.py:153-156`). Unsafe keys: `warnings.warn` (`results.py:126`) + flag (`:226`). Autocorrelation: flag + report banner + CLI print, three formatters. The process-global `_WARNED` set (`study.py:98`) exists purely to dedupe |
| mypy ignore_errors | `pyproject.toml:70-76` ignores `honestsweep.ledger`, `honestsweep.study`, `honestsweep.stats.cscv`; comment says "known errors in modules that open PRs are still editing", now stale |
| layout deviates from the original plan | `stats/` is core/cscv/effective_n (plan: one file per statistic); `report/` is one 292-line `__init__.py` with inline CSS/JS/HTML strings (plan: templates + plot builders); the plan's `ledger.py` became the god module |
| PSR/DSR assume iid | `stats/core.py` psr/dsr use skew/kurtosis only; detection exists (lag-1, 20-lag VIF, `AUTOCORR_VIF_FLAG`) and only produces a caution flag (`results.py:235-237`) |
| verdict rule and N | I3, I11 |

Additional findings not in the original list of known issues:

- A1. The 50k-trial target breaks the report (2.4) before it breaks storage.
- A2. `Results.trials` and `honest()` each call `ledger.trials()` (`SELECT *`) several times per `honest()` (all_trials at `results.py:178`, again via `ok()` -> `trials`, again in `report`), so a snapshot is not consistent across calls even though a comment claims "same snapshot" (`results.py:185`).
- A3. `Study.run` computes `cache_key` twice per config and the adapter a third time (2.2).
- A4. `docs/ledger-format.md` says Parquet writes are not atomic and "duplicate ok rows" are possible; the code is atomic now. Doc drift; a test guards the doc, so fix both together.
- A5. N undercounts in-flight trials on a killed sweep (4.3, accepted, documented).
- A6. The Optuna adapter's `UPDATE trials SET optuna_trial=...` (`:91-95`) mutates rows after insertion and races with any other reader; `optuna_trial` and `grid_pos` semantics ("always 0 for Optuna") are a hack for a column that belongs on the insert.
- A7. Ray backend: n_jobs is an in-flight cap, `ray.put(data)` once, per-trial `fn` is re-serialized per task (`backends/ray.py:53`), no timeout support; worker loss is recorded as a failed trial with duration 0.0 (`:64`), which also counts toward N. Infra failures and strategy failures are indistinguishable in the ledger.
- A8. `Study.run(force=True)` and `reset()` are the only deliberate departures from append-only; `reset` physically deletes returns files.
- A9. Ledger writes `started_at == finished_at` (parent receive time), so the schema carries a misleading column.

### 4.5 Duplicated logic

N computation (I3) in `results.py:180` and `cli.py:149`; message builders for the same diagnostics in `results.py`, `cli.py`, `report`; two `_check_name` copies (`study.py:74`, `cli.py:17`); the `periods_per_year` resolution lives in `study.py` (inference) and `results.py` (validation) and `cli.py` (meta read); `evaluate` is defined in `backends/local.py` but is the contract of all backends.

---

## 5. High-level design (target)

### 5.1 Layering

Strict one-way layers. A module may import only from layers below it (and its own layer's siblings only where stated). Enforced by a single test that parses imports (`tests/test_import_rules.py`), not by convention.

```text
L7  cli/                   argparse + rendering only
L6  report/                templates/ (html, css, js), charts.py, panels.py, build.py  -> reads Evidence, never a Study
L5  study.py               Study (write-side orchestrator); optuna adapter is a sibling at L5, depends on Study's public Runner protocol
    adapters/optuna.py     (sibling of study; depends on L5 public API only, nothing imports it)
L4  analysis/              snapshot.py (immutable Snapshot), results.py (Results view), evidence.py, verdict.py (policies), honest.py
L3  execution/             base.py (Backend protocol, TrialTask, TrialOutcome), worker.py (evaluate), local.py, ray.py ; recording.py (outcome -> TrialRecord)
L2  storage/               layout.py, schema.py (DDL, schema_version, migrations registry), catalog.py (SQLite trials/events/meta/external/annotations),
                           returns_store.py (Parquet write/read/validate), integrity.py (lost-history, env record), ledger.py (thin facade composing the above, owns the Store protocol)
L1  identity/              canonical.py (params JSON), code.py, data.py, scheme.py (HASH_SCHEME, cache_key composition)   |  grid.py  |  stats/ (pure)
L0  errors.py, diagnostics.py, _version.py, types (TrialKey, TrialRecord dataclasses; no I/O)
```

Import rules (testable):

R1. Imports go strictly downward; no cycles; `stats` and `identity` import nothing above L1 (and `stats` nothing from `identity`).
R2. Only `storage/` imports sqlite3 or pyarrow.parquet; only `report/` imports plotly; only `execution/ray.py` imports ray; only `adapters/optuna.py` imports optuna. Optional deps are imported lazily inside the owning module.
R3. `Study` is the only writer to storage in a sweep. `analysis/` takes a read-only `Snapshot`; it never holds a `Study` and never opens a connection.
R4. Adapters and backends depend on small protocols (`Backend`, and for Optuna a `Runner` with `run_configs`, `best_sharpe_for`), never on `Study` internals or SQL.
R5. `__version__` lives in `_version.py` (L0); nothing imports it from the package root.
R6. Public names are exactly those re-exported in `honestsweep/__init__.py` and `honestsweep/stats/__init__.py` (6.f); everything else is underscore-private or in a `_`-prefixed module.

### 5.2 Components and the requirement each satisfies

| Component | Satisfies | One-line contract |
|---|---|---|
| `identity/` | N5, N8 | `trial_identity(fn, data, params, scheme=HASH_SCHEME) -> TrialKey(scheme, code_id, data_id, params_json, cache_key)` pure, no I/O |
| `storage/` | N3, N4, I1-I9 | `Store` protocol: `open(root, mode)`, `append_attempt(record, returns|None)`, `has_ok(key)`, `snapshot() -> Snapshot`, `next_run_id()`, `append_external`, `append_annotation`, `log_event`, `schema_version`; one implementation (SQLite+Parquet) in 0.3.0 |
| `execution/` | F1, 2.3 | `Backend.run(fn, data, tasks) -> Iterator[TrialOutcome]`; outcomes carry `kind in {ok, strategy, timeout, infra}` so infra failures are distinguishable |
| `recording.py` | I3, N1 | single place that turns an outcome into a `TrialRecord` (metrics, status); moves the Sharpe/moments code out of `Study.run` |
| `analysis/snapshot.py` | A2, 2.4 | one consistent read of trials + external total + meta, plus lazy returns access with a bounded loader |
| `analysis/verdict.py` | I11, 6.g | `Verdict = policy(Evidence)`; policy id recorded on `Honest` |
| `analysis/honest.py` | F3 | builds `Evidence` (N, stats, diagnostics) from a `Snapshot`; no text formatting |
| `diagnostics.py` | 6.e | `Diagnostic(code, severity, message, data)`; one list on `Honest.diagnostics`; CLI/report/warnings are renderers |
| `report/` | F4, 2.4 | renders `Evidence`; heatmap capped; templates are package data read with `importlib.resources` and filled with `string.Template` (no jinja2, which would be a new dependency) |

### 5.3 Data flow of a sweep (target)

```text
Study.run(grid)
  1. validate args (errors.UsageError)                       [L5]
  2. configs = expand_grid(grid)                             [L1]
  3. keys   = [trial_identity(...) for each config]          [L1, once per config]
  4. todo   = [c for c in configs if not store.has_ok(key)]  [L2, one batched lookup: SELECT cache_key WHERE status='ok' AND cache_key IN (...), then footer validation]
  5. run_id = store.next_run_id()                            [L2]
  6. for outcome in backend.run(fn, data, todo):             [L3]
        record = recording.to_record(outcome, key, run_id, grid_pos)
        store.append_attempt(record, returns)                [L2, parent only]
  7. store.set_meta("periods_per_year", ppy)
  8. return Results(store.snapshot(), data_id, ppy)          [L4]
```

Compared with today: step 4 becomes one batched query instead of N point lookups; step 6 can batch row commits (group commit every k trials or 200 ms) because the Parquet is already durable before the row; `Results` is built from a snapshot instead of a Study.

---

## 6. Option space, trade-offs and recommendations

Format per decision: options, then solves / worsens / change-it-when, then recommendation. "Dep?" flags any option that would need a new dependency (none may be added without asking).

### 6.a Storage layer split and concurrent-writer model

Facts that shape this :

- The trial set is a **grow-only set** keyed by `(code_id, params)` plus attempts. N is a set cardinality; duplicates of the same attempt are harmless to N; ordering matters only for display (`run_id`, `grid_pos`). So the data is naturally conflict-free (G-Set); strong consistency is not required for N. The only things that want a total order are `trial_id` (display) and `run_id` allocation.
- Writers are few (one driver per sweep), readers many; volume is 50k rows. This is nowhere near a database-scale problem. The hard parts are crash-safety and filesystem semantics, not throughput.
- Ray workers do not write; a Ray cluster does not itself create the multi-node-writes-to-a-shared-file problem. That arises only when several driver processes on different hosts share a ledger over a network filesystem.

Split (independent of backend choice): `schema`, `catalog` (rows), `returns_store` (Parquet), `integrity`, `layout`; `Ledger` stays only as a facade so callers keep one object. Interface is a `Store` protocol so a second implementation is possible without touching L3-L6.

Backend options:

| Option | Dep? | Solves | Worsens | Change it when |
|---|---|---|---|---|
| A. SQLite (WAL) + Parquet per trial, behind `Store` (today's model, cleaned up) | no | transactional inserts, indexed lookups, one file for rows, triggers for append-only; well understood; measured 15k inserts/s | WAL needs shared memory: **unsupported on network filesystems** (SQLite docs); one writer lock; concurrent-driver duplicate compute; `immutable=1` read-only hack | NFS/SMB shared by several drivers becomes a requirement |
| B. Per-writer append-only segments (JSONL or small Parquet, one file per writer id, only that writer appends; readers union all segments, dedupe by key) with a rebuildable local index | no (stdlib json or pyarrow) | no cross-process locking at all; works on NFS (each file has one writer, readers see a prefix, rename is atomic); naturally mergeable across machines (copy segments = set union); fits G-Set semantics | reads scan all segments (50k lines parse in ~0.1-0.3 s, fine) but need an in-memory/derived index; `trial_id` and `run_id` become (writer, seq); append-only is by convention (no triggers); more custom code to get right (torn last line, fsync) | single-host usage dominates and SQLite's simplicity wins |
| C. Directory of files, one record file per attempt (`records/<cache_key>/<attempt-uuid>.json`) | no | each record is atomic by rename; trivially NFS-safe; easy to inspect | 50k+ tiny files (slow listing on NFS), no queries without an index, still need an index file | tiny studies only |
| D. Parquet-only dataset (records as Parquet part files, hive-style, plus returns files) | no (pyarrow present) | single technology; columnar scan fast; mergeable by copy | row-at-a-time appends mean many small part files and compaction; no constraints | rows become analytic-scale (millions) |
| E. DuckDB | **yes, new dependency** | fast SQL over Parquet, one engine for both | single-writer process lock (worse than SQLite for multi-process); new heavy dep; not warranted at 50k rows | analytics over millions of trials |

Recommendation (default, accepted as Q2): **A for 0.3.0, behind the `Store` protocol, with a stated filesystem policy**: local POSIX filesystems and Windows NTFS are supported for concurrent drivers; a network filesystem is supported only for *single-host* use or read-only; at open, detect a network mount where cheap (on Linux parse `/proc/mounts` for nfs/cifs/smb/fuse types; elsewhere skip) and either refuse concurrent use or emit a `storage.network_fs` diagnostic and fall back to `journal_mode=DELETE` (rollback journal, no shm) with a documented warning that locking over NFS is not guaranteed. Design the record schema (`TrialRecord` carries `(writer_id, seq)` in addition to the autoincrement id) so that B can be added later as a second `Store` without a format break. If multi-host shared-NFS writing is a hard requirement, B should be the primary store, not A. That is the one decision that changes the foundation; hence it is Q2.

Concurrent-driver duplicate work: a claim/lease table (lease with visibility timeout, at-least-once with idempotent write keyed by cache_key = effectively-once) would stop two drivers from computing the same cache_key. Recommendation: **do not build it in 0.3.0.** N is unaffected by duplicates (I4), the cost is only wasted compute, and a lease needs heartbeats and expiry handling, which is a control plane for a problem the docs can state ("do not run the same grid from two processes"). Revisit when the storage backend is B (leases then live in per-key claim files).

Driver write ceiling (2.3): options are (1) batch row commits (cheap, +2-3x), (2) let workers write their own Parquet to the final path and return only metadata (offloads the driver; requires workers to share the filesystem; breaks for Ray multi-node without shared storage), (3) accept. Recommendation: (1) now; (2) only as an opt-in for shared-filesystem clusters later.

### 6.b Schema versioning policy

Options and trade-offs:

| Option | Solves | Worsens | Change it when |
|---|---|---|---|
| 1. `PRAGMA user_version` as the single integer schema version, plus a `meta` row `format` = `honestsweep-ledger` | atomic with the DB file, readable by `sqlite3` without honestsweep, standard | integer only | never needed more for SQLite |
| 2. `meta.schema_version` key only | easy to read | not atomic with DDL; can drift | none |
| 3. Version in a sidecar `LEDGER_VERSION` file | works for non-SQLite stores | extra file can desync | store backend B/C/D |
| 4. No version, detect by introspection (today) | no code | every change guesses; no downgrade guard | n/a |

Recommendation: **1 with a store-level manifest**: `ledger.sqlite` `user_version = 1` and a `manifest.json` in the study folder (`format`, `schema_version`, `hash_scheme`, `created_by`, `created_at`) written atomically at creation; the manifest is also what the future non-SQLite stores read. Policy:

- Integer, monotonically increasing, one per on-disk change (a DDL change, a Parquet column change, a new meta key that readers depend on).
- Opening: version == supported -> proceed; version > supported -> `LedgerVersionError` "written by a newer honestsweep, upgrade"; version < supported -> in 0.3.0 only version 1 exists, so a missing or 0 version is `LedgerVersionError` "pre-0.3.0 ledger, not supported" (per D2; no auto-upgrade, no ALTER TABLE).
- Future migrations: a registry `{from_version: callable}` that runs inside one transaction, is never run implicitly on a read-only open, and is exercised by a fixture ledger per released version (the pattern of the deleted backcompat test, kept going forward from version 1).
- Extensible-without-version rule: new optional `meta` keys with default behaviour are allowed without a bump; anything that changes the meaning of existing rows needs a bump.
- Hash scheme and verdict policy are versioned separately (6.c, 6.g) and recorded in the manifest and per row.
- The 0.1.0 fixture test, the old-name column rename code (`ledger.py:115-117`) and the three `ADD COLUMN` shims (`:118-120`) are deleted.

### 6.c Hash scheme v1

Principles: identity must be a pure function of *semantic content*, independent of interpreter, library, OS and process; the scheme is versioned and every key carries its version; a scheme change never silently merges or splits histories; an unrecognized scheme is an error, not a guess.

**Composition (all schemes):**

```
cache_key  = "v1-" + sha256( b"honestsweep\x00v1\x00" + code_id + b"\x00" + data_id + b"\x00" + params_canon_bytes ).hexdigest()
code_id    = "c1:" + 32 hex      (c1 = code scheme 1)
data_id    = "d1:" + 32 hex      (d1 = data scheme 1; "d1:none" when there is no data)
params     = canonical JSON, scheme "p1"
```

`cache_key` stays path-safe (`[A-Za-z0-9_-]`, so I9 still holds; the `v1-` prefix is part of the file name). Digest lengths: keep 128 bits for code/data ids (the birthday bound at 1e5 items is ~1e-29; today's 64-bit truncation gives ~1e-10, acceptable but tighter than needed) and the full 256 bits for cache_key. The ledger stores `hash_scheme` (integer 1) on every row, and N identity is `(hash_scheme, code_id, params_canon)`; rows of different schemes never compare equal. Since D2 drops old ledgers, there is no dual-lookup, `code_hash_v2` column or phase plan; the canonical-walk algorithm measured in the cross-version study becomes the v1 scheme. A future scheme 2 means: new rows carry 2, readers treat scheme-1 and scheme-2 rows as disjoint identities, and a diagnostic (`hash.mixed_schemes`) says N may double-count.

**Params (p1):** canonical JSON with sorted keys, `ensure_ascii`, separators without spaces, `allow_nan=False` replaced by explicit tags: floats via shortest round-trip repr; `NaN`/`inf` as the strings tagged `{"$f":"nan"}`; numpy scalars via `.item()`; `bool` stays `true/false` and is distinct from `1` (Python semantics, documented); `int` vs `float` stay distinct (`1` != `1.0`, documented: widening would silently merge trials; recommend keep distinct, see Q1); tuples and lists both -> JSON array (documented collision); sets and frozensets -> sorted array of canonical elements (sort by canonical JSON of each element, deterministic for numbers and strings; today's unsorted numeric sets go); `Path`/`PurePath` -> `{"$path": posix string}` (OS-independent); `Enum` -> `{"$enum": "Module.Class.NAME"}`; `datetime/date/Timestamp` -> ISO 8601 UTC tagged; `Decimal` -> tagged string; dataclasses -> tagged dict of fields; anything else is **rejected** (`UnstableParamError`) instead of the `repr` fallback (`hashing.py:127`) because a repr is not a contract. The existing `check_stable_params` memory-address guard (`hashing.py:133-158`) becomes unnecessary, since unknown types are refused outright and the error message tells the user what to pass.

**Code (c1)** (builds on the cross-version study, which measured the canonical walk at 0 differences on 3.11/3.12/3.13 and recommended it over token streams):

- Input: `inspect.getsource` of `fn` and each `depends_on` helper, dedented, parsed with `ast.parse`; unreadable source remains an error (`StrategySourceError`), not a bytecode fallback.
- Normalization: strip docstrings (module/class/function), strip decorators on every function, rename every function to `_` (kept from v1 of today); additionally normalize type annotations away? Recommendation: **keep annotations** (they are code to a reader and rarely change alone; stripping them risks merging real edits). 
- Serialization: a generic canonical walk over `ast.iter_fields`, skipping fields whose value is `None` or `[]`, never `Constant.value`; node type name + ordered fields; drop empty-string chunks inside `JoinedStr` (the 3.12.2 parser bug); this makes the output independent of the `ast.dump` format and of new empty fields in future Pythons. Python-version-dependent syntax (PEP 695 generics, t-strings) simply produces different trees only for code that uses them.
- The multi-line-lambda case (`hashing.py:41-45`, fragment does not parse): instead of bytecode, hash **whitespace-collapsed source text** of the fragment (measured stable across versions, which bytecode is not). Documented as "formatting-sensitive for that case only".
- Captured values (closure cells, defaults, kwdefaults): serialized with the same p1 canonicalizer; **policy change:** a captured value that is not canonicalizable is an error (`UnstableCaptureError`, naming the variable and how to fix: pass it as a param or via `depends_on`) instead of silently `null` (`hashing.py:56-63`). Silent null means two different captured DataFrames hash equal, which silently *under-counts* N: this is the only hash weakness that violates N1 directly, so it is promoted to an error. Captured functions are hashed recursively via the same code_id (cycle-guarded) so closures over helpers are covered without `depends_on`. Escape hatch: `@study.strategy(capture="ignore:name1,name2")` or explicit `fingerprint=` hook, to be designed in implementation.
- Globals and imports: not captured by default (documented). Optional `depends_on` accepts functions, and in 0.3.0 also modules? Recommend functions only; module-level constants referenced by the function body that are numbers/strings/tuples are captured by walking `fn.__code__.co_names` against `fn.__globals__` (only canonicalizable constants; skip modules/classes/functions; functions resolved recursively). This closes the largest documented gap ("module-level constants are not captured") without capturing the world. Trade-off: more code to maintain; a constant moved into params changes N by design. Decided as Q4.
- CI: pinned-hash test snapshot for the benchmark corpus run across the full Python matrix (3.11-3.14), as that study proposed; the 3.14 row is unmeasured today.

**Data (d1):**

- Goal: canonical bytes independent of pandas/numpy version and datetime unit.
- Algorithm: build a canonical column-wise byte stream with pyarrow-free numpy only: for each column (and the index): type tag string (`i8`, `f8`, `bool`, `ts`, `str`, `cat`, `obj`), then little-endian bytes. Datetimes are always converted to **int64 nanoseconds since epoch** (`.astype("datetime64[ns]").view("int64")`, raising if out of range) with the timezone name tagged, so pandas 2 `[ns]` and pandas 3 `[us]` agree. Floats as float64 little-endian with NaN canonicalized to one payload and -0.0 to 0.0. Strings/objects: length-prefixed UTF-8 (a Python loop, slower; documented, vectorised path for categoricals). Column names and order as a JSON header; index names ignored? (recommend included). Compared with `hash_pandas_object`: that one is fast (0.5-5 ms) and a vectorized siphash but it is an implementation detail of pandas, not a stability contract. The canonical-bytes version costs one memory pass (numpy view + sha256 at ~1 GB/s: 250k x 2 x 8 B = 4 MB = a few ms, same order). String columns are the slow case (e.g. 1M strings ~ 0.3-1 s once per Study); acceptable.
- Non-pandas inputs: numpy arrays by (shape, dtype.str normalized to little-endian, contiguous bytes); other objects: refuse `repr` (`hashing.py:100-101` today hashes `repr`) unless the user supplies `data_fingerprint=`; tuple/dict of the above composed recursively. This also fixes the in-place-mutation blind spot only if the user calls `study.rehash_data()`; stays a documented limit (I13).
- Tests: pin d1 digests on frames constructed with `[ns]` and `[us]` units and compare; the current `tests/test_data_hash_pins.py` is the seed.

**Where hashes are computed:** `identity/` only. The Study asks `trial_identity(...)` and stores the `TrialKey`. Hash scheme version constants live in `identity/scheme.py` with a changelog comment; changing any algorithm without bumping the scheme fails a pinned-digest test.

Alternatives considered for code identity: normalized *source tokens* (formatting-sensitive, inflates N, tokenizer changed in 3.12), *bytecode* (changes every minor), *AST via ast.dump* (changes every minor), *AST via canonical walk* (chosen). A content-addressed strategy snapshot (store source text in the ledger) would make rehash possible later; recommend storing the normalized source text of each distinct `code_id` in a `code_versions(code_id, source, first_seen)` table. Cost: tiny; benefit: report can show "what changed", enables future rehash under a new scheme. Decided as Q5 (privacy: strategy source lands in the ledger).

### 6.d Module layering and boundaries

Decision: **modular monolith, single package, single process.** No service split is warranted: one team, no differential scaling, no independent deploy. The seams below are import boundaries enforced by a test, not network seams; each could become a plugin later.

Where Study ends and Results/Report begin: Study owns *writes and identity* (register strategy, run, annotate, external trials, reset). `Results` owns *reads*: constructed from a `Snapshot` (immutable pandas frames loaded once, plus a returns loader) and a `data_id`, so `Results` no longer needs a Study. The CLI constructs `Results.from_store(store, data_id="latest")`, so the private `_data_hash` assignment (cli.py:140,162,176) disappears. `Study.results()` is sugar over the same constructor.

Plugins behind small interfaces:

- Backends: `Backend` protocol (`name`, `supports_timeout`, `run(fn, data, tasks, n_jobs, timeout) -> Iterator[TrialOutcome]`) registered in a dict; `local` and `ray` implement it; adding Dask is one file. No entry-points machinery (YAGNI).
- Adapters: `adapters/optuna.py` exposes `run(study, optuna_study, space, n_trials, ...)`. `Study.run` no longer accepts `sampler=`; this removes the study -> adapter import and the cycle, and removes the `_run_id` backdoor (the adapter gets `Study.run_configs(configs, run_id=...)`, a public method returning the `Results` plus per-config outcomes). `best_sharpe_for(params)` comes from a public `Study.lookup(params)` rather than SQL.

Module-size targets: no module over ~300 lines; `Study.run` split into `plan_sweep`, `execute`, `record`, `finish` helpers.

Layout reconciliation: the original plan's per-statistic files are not worth a rename of working code; recommendation is keep `stats/core.py` but split along its real seams if it grows (`sharpe.py/psr.py/dsr.py/mintrl.py`), and split `report/` into `templates/`, `charts.py`, `panels.py`, `build.py` because that is where size and mixing of concerns actually live. Do not spend a PR matching file names to the original plan.

### 6.e Error taxonomy and diagnostics policy

**Errors** (`honestsweep/errors.py`, all exported through `honestsweep.errors`):

```
HonestSweepError(Exception)
 +- UsageError(HonestSweepError, ValueError)          bad arguments / state the caller can fix (invalid name, ppy, timeout, no strategy registered, no data)
 +- IdentityError(HonestSweepError, ValueError)       StrategySourceError, UnstableParamError, UnstableCaptureError
 +- LedgerError(HonestSweepError)                     base for storage
 |    +- LedgerVersionError                           unsupported / newer / missing version
 |    +- LedgerLostHistoryError                       rows empty but returns exist
 |    +- LedgerReadOnlyError(LedgerError, PermissionError)   write attempted on read-only storage
 |    +- LedgerCorruptError                           unreadable meta, unsafe keys in strict mode
 +- ExecutionError(HonestSweepError)                  WorkerPoolError (pool died), BackendUnavailableError (ray missing; also ImportError)
 +- AnalysisError(HonestSweepError, ValueError)       NoSuccessfulTrialsError, InsufficientDataError
```

Rules: public functions raise only `HonestSweepError` subclasses for honestsweep-originated failures (optionally also inheriting the builtin that existing callers expect during the break, for `ValueError`/`PermissionError`/`ImportError`); `KeyError` for `annotate(unknown_key)` becomes `UsageError`; builtin exceptions from strategies stay inside trial error strings; the CLI maps `UsageError` -> exit 2, other `HonestSweepError` -> exit 1, programming errors propagate with a traceback. Multiple inheritance from builtins is a deliberate compromise to make the break softer; a pure `HonestSweepError` was the alternative (Q6).

**Diagnostics: one channel.** `Diagnostic(code: str, severity: "info|caution|warning", message: str, data: Mapping)` objects are produced in one place each (storage emits `env.mismatch`, `keys.invalid_skipped`; analysis emits `n.few_trials`, `autocorr.high`, `windows.multi`, `n.external`, `dsr.effective_diagnostic_only`, `stats.undefined`; execution emits `trial.infra_failures`). They are collected on `Honest.diagnostics` (replacing `flags: list[str]`; `flags` kept as a derived property of messages for one release as the softer break (Q6)). Renderers:

- `Honest.__str__`/`show`/CLI/report render the list; the CLI stops recomputing (`cli.py:147-163`).
- `warnings.warn` is emitted from exactly one function, `diagnostics.emit_warnings(diags, once_per=...)`, only for severity `warning`, using the stdlib dedupe (`warnings` registry with a stable `category`+message) instead of the process-global `_WARNED` set; library code elsewhere never calls `warnings.warn`. Policy: **a diagnostic is a flag; a flag of severity `warning` is also a Python warning; informational ones are not.** Opening a study emits storage diagnostics through the same function. The ledger `events` table logs only things that change the ledger (reset, external trials added, run started with environment mismatch), not display messages.

### 6.f Public API surface

Options: (1) leave modules importable and rely on docs; (2) explicit `__all__` plus underscore-prefixed internal modules; (3) a facade `honestsweep.api`. Recommendation: **2**.

Public (documented, semver from 0.3.0): `Study`, `Results`, `Honest`, `Diagnostic`, `stats` (subpackage with its current 14 names; `AUTOCORR_VIF_FLAG` moves into the autocorrelation policy and is not exported), `errors` (subpackage), `optuna` adapter module `honestsweep.adapters.optuna.run` (also re-exported as `honestsweep.optuna_run`? Recommend no alias), `__version__`. Private (underscore prefix or documented as internal): `storage`, `identity` (except `trial_identity`/`HASH_SCHEME` exposed read-only for tooling as `honestsweep.identity`), `execution`, `analysis` internals, `report` internals (public `Results.report(path)` and `write_report(results, path)`), `cli` internals (the console script is the interface).

Naming: `n_trials_raw` -> keep (documented in guide and JSON output; this is the shape `show --json` users depend on); add `schema_version` and `verdict_policy` and `hash_scheme` fields to the JSON output. Rename `honest()` params only if needed. `Study.run` keyword-only after `grid`. A test asserts `set(honestsweep.__all__)` and `set(honestsweep.stats.__all__)` equal the documented lists in `docs/api.md` (the repo already has `tests/test_api_docs.py`).

### 6.g Verdict and statistics extension point (iid problem)

Problem: PSR and DSR use the iid-returns standard-error formula (skew/kurtosis corrected). For serially correlated returns they are overconfident; today the code detects this (lag-1, VIF) and only attaches a caution (`results.py:235-237`).

Design: separate *evidence* (numbers), *policy* (the rule) and *wording*.

```text
Evidence  (frozen dataclass): n_raw, n_ok, n_eff, sr, T, skew, kurt, var_sharpe, dsr_raw, dsr_eff, pbo, psr, mintrl, acf1, vif, n_windows, ...
Policy    (protocol): id: str; decide(evidence) -> Verdict(label, reasons[list[Diagnostic codes]])
Verdict   (frozen): label in {survives, likely_overfit, undefined}, policy_id, thresholds
```

- Default policy `v1-iid-raw-n`: exactly today's rule (DSR with raw N < 0.95 or PBO > 0.5 -> likely overfit; non-finite -> undefined). Thresholds are policy parameters stored on the verdict, not literals in `honest()`. This makes I11 explicit and testable (the null-sweep tests become policy tests).
- Extension point for the iid correction is **at the Sharpe standard-error estimator**, not at the verdict: `SharpeSE` protocol `se(returns_summary) -> float`, implementations `iid_nonnormal` (today's Mertens-type denominator in `psr`) and later `ar1` (Lo 2002 style autocorrelation adjustment) or HAC/block-bootstrap. `stats.psr/dsr` keep their pure signatures; new keyword `se_model=` or a sibling `psr_adjusted`. The `ReturnsSummary` (sr, T, skew, kurt, acf at lags) is computed once per best trial from its Parquet; storing `ac1` and `vif` per trial row (two nullable columns) would let analysis rank/flag without loading files, an optional schema-1 addition.
- A corrected policy is a **new named policy** (`v2-ar1-adjusted`), opt-in via `honest(policy=...)`, recorded on `Honest.verdict.policy_id` and printed in the report and CLI. The default never changes silently; changing the default policy is a breaking change with a CHANGELOG entry (it changes what "survives deflation" means).
- Recommendation for 0.3.0: ship the `Evidence`/`Policy` split, the `v1` policy and the `SharpeSE` interface with only the iid implementation; do not ship a corrected statistic until validated against a published example (principle: every statistic is tested against a reference). Q3 decided whether a corrected statistic may ever drive the verdict.

### 6.h Execution, observability, caching, ids, blobs (remaining building blocks)

- **Caching (by cache_key):** the cache is the ledger itself (cache = "ok row + valid Parquet"). Semantics to keep: hit requires the file to validate (footer: columns + row count); `force` appends a new attempt and does not change N; failed rows are never hits (retried on next run, which adds a row but no pair). Change: batch the lookup (5.3 step 4) and cache the `has_ok` set in memory during one sweep. No external cache tier is needed (50k lookups = seconds).
- **Sequencer (ids):** `trial_id` AUTOINCREMENT is fine under SQLite (single file serializes); `run_id` comes from a counter under `BEGIN IMMEDIATE` (`ledger.py:276`). Keep; add `writer_id` (random UUID per process) and a per-writer `seq` to every record so a future segment store (6.a B) or merging two ledgers needs no re-id. Display order stays `(run_id, grid_pos)`. Distributed snowflake ids are not needed (single logical writer per sweep).
- **Blob store (per-trial Parquet):** keep Parquet files with the atomic temp-write + fsync + `os.replace` (already right). Policy additions: sharded directory only when file count crosses ~100k (`returns/ab/<key>.parquet`, decided at schema version bump), optional float32 or index-dedup packing is a storage optimization for the next order of magnitude, content hash of the Parquet (sha256) stored on the row for integrity (cheap, catches bit rot and truncated copies). Parquet write options pinned (compression, `store_schema`/index unit written as int64 ns UTC) so files do not differ by pandas version (the ns-vs-us index unit in `docs/ledger-format.md` is a reader-visible inconsistency).
- **Task scheduling / leases:** see 6.a; backends are pull-model by construction (the local pool and Ray both pull tasks from a driver-held queue). Failure classes in `TrialOutcome.kind` give retry policy: `infra` (worker lost) was planned to be retried once automatically before recording (not implemented: it is recorded immediately, like `strategy` and `timeout`, and never auto-retried). Whether `infra` counts toward N (it is "tried") is Q1: it counts.
- **Observability:** this is a library: the "flags/warnings/events" are the observability story. Add: structured per-sweep summary (counts: configs, cached, run, ok, strategy_error, timeout, infra_error; wall time; driver write time vs worker time) logged to `events` and returned on `Results.last_run` (lets users see the driver-bound case from 2.3); optional `logging` logger `honestsweep` for debug (stdlib, no dependency). No metrics endpoint, no tracing.
- **Skipped as not applicable (single-library design):** dns, load-balancing, content-delivery, messaging-streaming (no async transport beyond the executor), distributed-search, distributed-logging (stdlib logging suffices), sharded-counters (no hot counter; `last_run_id` increments once per sweep), api-design in the HTTP sense (done as Python/CLI contract in section 3), caching tiers.

---

## 7. Data model (target, storage version 1)

Folder (`<home>/<study>/`):

```text
manifest.json              {format, schema_version=1, hash_scheme=1, created_by, created_at}
ledger.sqlite              rows (journal_mode WAL on local FS; DELETE on detected network FS)
returns/<cache_key>.parquet   one per ok trial (cache_key = "v1-" + hex, path-safe)
```

SQLite (`user_version=1`):

```sql
trials(
  trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
  writer_id TEXT NOT NULL, seq INTEGER NOT NULL,           -- global uniqueness for future merge
  hash_scheme INTEGER NOT NULL,
  code_id TEXT NOT NULL, data_id TEXT NOT NULL, params TEXT NOT NULL, cache_key TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('ok','failed')),
  failure_kind TEXT CHECK (failure_kind IN ('strategy','timeout','infra','undefined_vol')),
  error TEXT, n_obs INTEGER, sharpe REAL, mean REAL, std REAL, skew REAL, kurtosis REAL,
  ac1 REAL, vif REAL,                                      -- optional, for 6.g
  returns_sha256 TEXT,                                     -- integrity of the Parquet
  recorded_at TEXT NOT NULL, duration REAL,
  honestsweep_version TEXT, python_version TEXT, hostname TEXT,
  run_id INTEGER NOT NULL, grid_pos INTEGER NOT NULL, optuna_trial INTEGER,
  UNIQUE (writer_id, seq)
);
CREATE INDEX ix_cache ON trials(cache_key);
CREATE INDEX ix_identity ON trials(hash_scheme, code_id, params);       -- N = COUNT(DISTINCT ...)
CREATE TRIGGER trials_no_update BEFORE UPDATE ON trials BEGIN SELECT RAISE(ABORT,'trials is append-only'); END;
CREATE TRIGGER trials_no_delete BEFORE DELETE ON trials WHEN (SELECT value FROM meta WHERE key='resetting')IS NOT '1'
  BEGIN SELECT RAISE(ABORT,'trials is append-only'); END;               -- reset is the one sanctioned delete
code_versions(code_id TEXT PRIMARY KEY, source TEXT NOT NULL, first_seen TEXT NOT NULL)   -- optional, Q5
external_trials(...)  annotations(...)  events(...)  meta(key,value)   -- as today, triggers kept
```

Changes from today: `optuna_trial` is set at insert (the adapter passes it through the public run method, removing the post-hoc UPDATE and the "grid_pos always 0" hack); `started_at/finished_at` collapse to `recorded_at` plus `duration` (today's two equal columns mislead); `failure_kind` separates infra from strategy failures; N is `COUNT(*) FROM (SELECT DISTINCT hash_scheme, code_id, params FROM trials)` + external sum, implemented once in `storage.catalog.count_trials()` and used by every caller including the CLI; the append-only trigger on `trials` closes I1's weak spot (reset flips a meta flag inside its transaction; this is accident-protection, not tamper-proofing).

Returns Parquet: one column `returns` float64; index written as int64 nanoseconds UTC (datetime) or int64 range; pinned compression; schema metadata kept so any reader works.

---

## 8. Key decisions and trade-offs (summary)

| Decision | Solves | Worsens | Change it when |
|---|---|---|---|
| Modular monolith with import-rule test (6.d) | cycles, coupling, mypy debt, testability; zero distribution cost | discipline needed; one big PR series | a module needs an independent release cadence (stats as its own package) |
| `Store` protocol + SQLite/Parquet impl (6.a A) | one clean seam, keeps simple install, G-Set data needs no strong consistency | NFS multi-driver unsupported; two-file durability protocol stays | shared-NFS multi-host writers are required -> segment store B |
| `user_version` + manifest, no migrations in 0.3.0 (6.b) | no ad-hoc columns; downgrade guard; honest "not supported" errors | old ledgers unusable (accepted, D2) | first schema change after 0.3.0 |
| Hash scheme v1 with prefixed keys and canonical walks (6.c) | cross-version identity; N stops doubling on upgrade; unknown params refused | any error on exotic params/captures; scheme bump needed for any later algorithm change; all existing hashes change | a Python/pandas release breaks a pinned-digest test |
| Capture error instead of silent null (6.c) | closes the only under-count path in identity | users must restructure closures capturing DataFrames/objects | user prefers warn-only (Q4) |
| Single diagnostics channel (6.e) | no duplicate flag/warning/CLI text; testable | breaking `flags: list[str]` | none expected |
| `Results` from `Snapshot`, not `Study` (6.d) | consistent reads, no private pokes, bounded memory | refactor of `results.py`, CLI, report | n/a |
| Verdict as named policy (6.g) | explicit invariant; safe place for corrected stats | one more concept | policy proliferation |
| No leases/claims in 0.3.0 (6.a) | no control plane for a rare case | duplicate compute if two drivers sweep one grid | multi-driver sweeps become normal |
| Report heatmap capped, one matrix load (2.4) | report works at 50k trials | clusters shown as k x k, not trial x trial | users need full resolution -> separate export |

Breaking point of the design as proposed: the single driver write ceiling (about 150-400 ok trials/s on local Linux disk) and the per-trial-file layout at ~100k+ files; both are known and have a named next move.

---

## 9. Failure modes and degradation

| Dependency / failure | What breaks | Degradation and recovery |
|---|---|---|
| Driver crash between Parquet write and row insert | orphan Parquet | harmless: no row, no N change; next run recomputes and overwrites atomically; `integrity` reports orphan count as an info diagnostic |
| Crash mid-Parquet write | temp file `.tmp` | invisible to globs; cleaned on next open |
| Two drivers, same grid | duplicate compute, maybe two ok rows | N unaffected (set semantics); latest-ok-wins on read; documented; no stampede because there is no retry loop |
| SQLite busy / locked | writes wait up to 30 s, 50 first-open retries | bounded; surfaces `LedgerBusyError` (subclass of LedgerError) with advice; never silent retry loops beyond the bound; jittered backoff already in place |
| Network FS | WAL unsafe | detection -> diagnostic and rollback-journal mode; documented unsupported for concurrent drivers (policy 6.a) |
| `ledger.sqlite` lost/replaced | N silently resets | `LedgerLostHistoryError` (kept, I8); with the manifest present and a missing/zero-row DB the check no longer needs the 3 s timing heuristic if `manifest.json` records `first_write_done` (set after the first committed trial) |
| Partial copy (db without -wal) | missing recent rows | documented; `honestsweep verify` command (new, small) cross-checks rows vs files vs `returns_sha256` |
| Worker killed / OOM / Ray node loss | trial lost | recorded as `infra` failure kind; counted per Q3; sweep continues. (Planned auto-retry once is not implemented; see "Not done".) |
| Strategy hangs | worker blocked | `timeout=` kills the worker (local only; Ray has no timeout, documented gap, A7) |
| Report on huge N | memory blowup | capped heatmap, bounded matrix load; diagnostic `report.truncated` |
| Read-only storage | cannot write | explicit `LedgerReadOnlyError`; `immutable=1` open stays; refused if non-empty WAL (kept) |
| Hash scheme / schema mismatch | wrong identity | refused with a named error; never guessed |
| Python/pandas upgrade | (today) N doubles | with scheme v1: stable; the `env_python/env_pandas` mismatch diagnostic can be demoted to info, and recorded env stays for forensics |

Retry policy: there is no automatic retry of strategies (they may be non-idempotent or expensive). The design proposed one retry for infra failures only; that is not implemented, so nothing retries. This avoids retry amplification by construction.

---

## 10. Decision record: questions and accepted defaults

These were put to the maintainer in priority order (what changes the foundation first). The recorded default of each was accepted; see the Status section for the summary.

Q1. **What counts as a trial; does an infra failure count?** Default: a trial is a distinct `(hash_scheme, code_id, params)` for which evaluation was dispatched and an outcome (ok, strategy error, timeout, infra failure) was recorded; failed ones count (conservative, current behaviour); data window does not create new trials (current, documented limit with a diagnostic). Also confirm `1` vs `1.0` stay distinct params, and that `force=True` never adds N.

Q2. **Supported filesystems and the concurrent-writer model.** Default: local filesystems fully supported for several driver processes; network filesystems single-host only (detected, rollback-journal fallback, diagnostic); no cross-driver leases. If shared-NFS multi-host writers are a requirement, say so: the primary store should then be per-writer segments (6.a B), which is a larger and different foundation.

Q3. **May the verdict ever use a corrected statistic?** Default: no in 0.3.0. Ship the `Evidence`/`Policy`/`SharpeSE` split with only the iid policy; any corrected policy is opt-in, named, recorded on the verdict, validated against a published example before release; the default policy never changes silently.

Q4. **Capture policy for the code hash.** Default: an unhashable captured closure/default value is an error (not silent `null`), captured functions are hashed recursively, simple module-level constants referenced by the function are captured, other globals are not (documented). Alternative: keep silent `null` plus a diagnostic (weaker honesty; under-counts N when two captured objects differ).

Q5. **Strategy source in the ledger.** Default: store the normalized source of each distinct `code_id` (enables "what changed" in the report and a future rehash). Privacy trade-off: strategy source lands in the study folder, which users may commit or share.

Q6. **Breaking-change softness.** Default: errors multiply-inherit the builtin they replace for one release; `Honest.flags` stays as a derived property for one release; everything else breaks cleanly. Alternative: pure break.

Q7. **`Study.run(sampler=...)` removal.** Default: remove; the Optuna adapter becomes `hs.adapters.optuna.run(study, optuna_study, space, n_trials)`. Alternative: keep a thin deprecated shim for one release.

Q8. **Template engine.** Default: stdlib `string.Template` + package-data templates (no jinja2). Jinja2 was considered but would be a new dependency; needs your approval if wanted.

Q9. **Reset semantics.** Default: keep `reset(confirm=True)` as the single sanctioned delete, but move the old folder aside (`<study>.reset-<timestamp>/`) instead of deleting rows and files, so the history is recoverable and the event is real. Alternative: delete as today (the original plan's wording: the event logs that history was wiped).

Q10. **Report scope at scale.** Default: cluster heatmap shown as k x k of cluster representatives plus a capped trial-level view (<= 300 columns sampled), trial table paginated to 2,000 rows with a download link to the CSV. Alternative: keep full detail and accept a size warning.

Dependency flags: no option above requires a new dependency except DuckDB (6.a E, rejected) and jinja2 (Q8, rejected). `string.Template`, `importlib.resources`, `json`, `hashlib`, `sqlite3`, `logging` are stdlib.

---

## 11. Scale evolution

Current bottleneck (after the 0.3.0 changes): the single driver's per-trial write cost (Parquet write + fsync, ~150-400 trials/s local, lower on NFS) for fast strategies on many workers; for analysis, the T x N returns matrix memory (200 MB at N=10k, T=2.5k; 1 GB at 50k).

Signals: oldest unrecorded outcome lag (driver queue depth), driver CPU vs worker utilization, `Results.last_run` write-time fraction > 30%, matrix load time > 30 s.

Next order of magnitude (500k trials / 100x trial rate):

1. Row commits batched (done); Parquet written by workers to shared storage, driver records only rows (offload).
2. Pack returns: one Parquet file per k trials (columnar segments, e.g. 256 columns per file) instead of per trial; cuts file count 100-250x, makes `returns_matrix` a column read, and removes the NFS small-file penalty. Needs schema version 2 and a migration entry (the first real use of the registry).
3. Analysis on a sampled/streamed matrix (clustering already caps at 2,000 columns); compute correlation blockwise; store per-trial moments so only the best trial's file is read for VIF.
4. Move rows to the segment store (6.a B) or a real server database only if multi-host writing becomes routine.
5. Multi-region or sharding is not a reasonable rung for this library; do not build it.

---

## 12. Audit against the target (what has to change, mapped to files)

| Current | Gap vs target | Priority |
|---|---|---|
| `hashing.py` (done in #91, in review) | rewrite into `identity/` with schemes p1/c1/d1, scheme-prefixed keys, no repr fallback, capture errors; pinned-digest CI matrix | P0 (everything else keys off identity) |
| `ledger.py` | split into storage modules, manifest + `user_version`, delete migration shims, append-only trigger on `trials`, batched has_ok, writer_id/seq, failure_kind, returns sha | P0 |
| `errors.py`, `diagnostics.py` (new) | create; replace the 59 raise sites; route 8 warning/flag/CLI duplicates through one channel | P0 |
| `study.py` | shrink to orchestrator; extract `recording.py`, ppy inference module, progress helper; remove `sampler=` and `_run_id`; no raw SQL (`reset` at `:229`) | P1 |
| `results.py` | `Snapshot` + `Results.from_store`; `honest()` -> `Evidence` + policy; text formatting out | P1 |
| `adapters/optuna.py` | use public run/lookup; set `optuna_trial` at insert | P1 |
| `backends/` | `Backend` protocol, `TrialOutcome.kind`, move `evaluate` to `execution/worker.py`; Ray timeout gap documented | P1 |
| `report/` | package split with templates; capped heatmap; consume `Evidence` | P1 (P0 for 10k+ users) |
| `cli.py` | no private pokes; render diagnostics; `verify` command | P2 |
| `pyproject.toml:70-76` | delete mypy overrides, fix errors module by module | P1 with each split |
| `tests/test_backcompat_ledger.py` + fixture | delete (D2); add `test_import_rules.py`, `test_schema_version.py`, hash pin matrix | P0 |
| `docs/ledger-format.md`, `docs/architecture.md` | rewrite for the new format; fix stale atomicity claims (A4) | with each PR |

Open risk carried from the design review: the c1 capture policy (an error on uncanonicalizable captures) is the most user-visible behavioural change and may be too strict for real strategies; it should be tried against the repository's examples before it is frozen. The three known weakest spots are scale evolution (nothing measured on Linux, NFS or Ray), the unmeasured Python 3.14 hash row, and the filesystem policy (Q2).

The PR order is the roadmap table in the Status section.
