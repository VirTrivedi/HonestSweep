from __future__ import annotations

import functools
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Self, TypeVar

import numpy as np
import pandas as pd

from . import diagnostics as dg
from ._version import __version__
from .backends import get_backend
from .backends.base import check_timeout
from .backends.njobs import pool_was_slower, resolve_n_jobs
from .diagnostics import Channel
from .errors import (
    MissingDataError,
    StrategyNotRegisteredError,
    StudyNotFoundError,
    UnknownTrialError,
    UnstableCaptureError,
    UsageError,
    UsageTypeError,
)
from .grid import expand_grid
from .identity import (
    StrategyIdentity,
    TrialKey,
    canonical_params,
    check_source_files,
    data_id,
    strategy_identity,
    trial_key,
)
from .ppy import check_periods_per_year, resolve_ppy, sweep_ppy
from .progress import SweepProgress, resolve_progress
from .recording import Recorder
from .results import Results
from .store import DB_NAME, Ledger, home

_F = TypeVar("_F", bound=Callable[..., Any])


def _reject_removed_keywords(fn: _F) -> _F:
    """``sampler=`` / ``n_trials=`` left ``Study.run``: raise a TypeError that says where they went.

    A wrapper rather than a ``**kwargs`` catch-all, so ``inspect.signature(Study.run)`` (it follows
    ``__wrapped__``) and IDEs show only the real parameters. Any other unknown keyword falls
    through to Python's own TypeError."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        for name in ("sampler", "n_trials"):
            if name in kwargs:
                raise TypeError(
                    f"Study.run() no longer takes {name}=: adaptive search moved out of Study.run. Call "
                    "honestsweep.adapters.optuna.run(study, optuna_study, space, n_trials, ...) instead.")
        return fn(*args, **kwargs)
    return wrapper  # type: ignore[return-value]


def _check_name(name: str) -> None:
    if not name or name in (".", "..") or any(c in name for c in "/\\\0"):
        raise UsageError(f"invalid study name {name!r}: must be a plain folder name")


class Study:
    def __init__(self, name: str, data=None, root: str | Path | None = None):
        if root is None:
            _check_name(name)
        self.name = name
        self.data = data
        self.root = Path(root) if root else home() / name
        self.ledger = Ledger(self.root)
        self._diag_seen: set = set()  # warnings already shown for this Study (see diagnostics.Channel)
        for d in (self.ledger.env_diagnostic(), *self.ledger.diagnostics):
            Channel().emit(d, once=dg._SEEN, scope=str(self.root.resolve()), context=f"study {name!r}: ")
        self._fn: Callable | None = None
        self._identity: StrategyIdentity | None = None
        self._hash_opts: tuple[list, list] = ([], [])
        self._source_cache: dict = {}  # normalized sources, read once: see identity.code
        self._identity_diag: dg.Diagnostic | None = None
        self._drift_diag: dg.Diagnostic | None = None
        self._share_diag: dg.Diagnostic | None = None  # run.share_data_fallback of the last run that ran trials
        self._pool_diag: dg.Diagnostic | None = None  # run.pool_overhead of the last run that ran trials
        self._identity_final = False  # True once a run/results/property took the per-run snapshot
        self._data_hash = data_id(data) if data is not None else None
        # the Results that honest() reuses between calls: ((code_id, data_hash, ppy), Results). It
        # re-reads the ledger itself when the ledger signature changes (see Results.snapshot)
        self._honest_results: tuple | None = None

    @classmethod
    def open(cls, name: str, data=None, root: str | Path | None = None) -> Study:
        if root is None:
            _check_name(name)
        root = Path(root) if root else home() / name
        if not (root / DB_NAME).exists():
            raise StudyNotFoundError(f"no study {name!r} under {root.parent}")
        return cls(name, data=data, root=root)

    # -- lifecycle -------------------------------------------------------------
    def close(self) -> None:
        """Close the ledger's database connection. Safe to call twice. The study cannot be used
        afterwards (reopen it with ``Study.open``); ``with Study(...) as s:`` closes it for you."""
        self._honest_results = None
        self.ledger.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- strategy registration -------------------------------------------------
    def strategy(self, fn: Callable | None = None, *, depends_on: list[Callable] | None = None,
                 ignore_captures: list[str] | None = None):
        """Register the strategy (a decorator). Its identity (``code_hash``) is computed here and
        raises ``StrategySourceError`` / ``UnstableCaptureError`` if it cannot be hashed stably.
        ``ignore_captures`` names closure variables or defaults that do not affect the output."""
        def register(f: Callable):
            cache: dict = {}
            identity = strategy_identity(f, depends_on, ignore_captures or (), source_cache=cache)
            self._fn = f
            self._source_cache = cache
            self._hash_opts = (list(depends_on or ()), list(ignore_captures or ()))
            self._identity = identity
            self._identity_final = False
            self._identity_diag = dg.uncaptured_globals(identity.uncaptured)
            return f
        return register(fn) if fn is not None else register

    def _refresh_identity(self) -> None:
        """Take the identity snapshot: recompute it from the values the strategy captures now.

        It is first computed when the strategy is registered (so an unhashable capture fails
        early). A helper defined further down the file is only visible later, so the first
        ``run()``/``results()``/property access takes a new snapshot, and every explicit ``run()``
        takes one at its start. Between those points the snapshot is frozen: ``code_hash``,
        ``trial_key`` and ``results()`` all use the one the last run recorded, even if the
        strategy mutates something it captured while it ran (that is reported at the end of the
        run). The source text of each function is kept from the first time it was read, so editing
        the file while this process runs cannot record the old code's returns under new text."""
        if self._fn is not None:
            depends_on, ignore = self._hash_opts
            self._identity = strategy_identity(self._fn, depends_on, ignore, source_cache=self._source_cache)
            self._identity_diag = dg.uncaptured_globals(self._identity.uncaptured)
            self._identity_final = True

    def _ensure_identity(self) -> None:
        if self._fn is not None and not self._identity_final:
            self._refresh_identity()

    def _check_no_drift(self) -> dg.Diagnostic | None:
        """After a run: did the strategy change what it captures (a memoize cache, a counter)?

        That is a diagnostic and a Python warning, not an exception: the sweep is complete and
        recorded, and an exception would hide the results the user just paid for. The trials are
        under the snapshot taken before the run; a later run() would see the new state and rerun
        everything, which the message says, with the exact ``ignore_captures`` to use."""
        before, fn = self._identity, self._fn
        if before is None or fn is None:
            return None
        depends_on, ignore = self._hash_opts
        try:
            after = strategy_identity(fn, depends_on, ignore, source_cache=self._source_cache)
        except UnstableCaptureError as e:  # what it captures became unhashable (a memo with int keys)
            spec: str | None = getattr(e, "spec", None)
            return dg.capture_drift([spec] if spec else [], [spec] if spec else [])
        if after.code_id == before.code_id:
            return None
        keys = sorted(k for k in set(before.capture_digests) | set(after.capture_digests)
                      if before.capture_digests.get(k) != after.capture_digests.get(k))
        maybe = [after.capture_specs.get(k) or before.capture_specs.get(k) for k in keys]
        specs = [x for x in maybe if x]
        return dg.capture_drift(specs, specs)

    # -- identity (public, read-only) ------------------------------------------------
    @property
    def code_hash(self) -> str | None:
        """Identity of the registered strategy (``v1-...``), or None before ``@study.strategy``."""
        self._ensure_identity()
        return None if self._identity is None else self._identity.code_id

    @property
    def data_hash(self) -> str | None:
        """Identity of the study's data (``v1-...``), or None when opened without data."""
        return self._data_hash

    @property
    def strategy_source(self) -> str | None:
        """Normalized source of the registered strategy (and the helpers it calls), or None."""
        self._ensure_identity()
        return None if self._identity is None else self._identity.source

    def trial_key(self, params: dict) -> TrialKey:
        """Identity of one trial of the registered strategy on this study's data.

        ``.cache_key`` is the key of its ledger row and returns file. Raises
        ``StrategyNotRegisteredError`` / ``MissingDataError`` when either is missing and
        ``UnstableParamError`` for a param value without a stable form.
        """
        if self._identity is None:
            raise StrategyNotRegisteredError("register a strategy with @study.strategy first")
        if self._data_hash is None:
            raise MissingDataError("Study needs data=... to compute a trial's identity")
        self._ensure_identity()
        return trial_key(self._identity.code_id, self._data_hash, params)

    # -- ledger ----------------------------------------------------------------
    def trials(self) -> pd.DataFrame:
        """The whole ledger, one row per recorded run (failed and superseded code included)."""
        return self.ledger.trials()

    def external_trials(self) -> pd.DataFrame:
        """Trials recorded as run elsewhere (see add_external_trials): id, ts, n, reason."""
        return self.ledger.external_trials()

    def add_external_trials(self, n: int, reason: str) -> int:
        """Record that `n` more trials were run outside this study (another notebook, a manual
        search...). They count toward N when deflating. Entries are cumulative and permanent:
        there is no way to remove or reduce them, not even by reset(). Returns the new total."""
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            raise UsageTypeError(f"n must be a positive int, got {type(n).__name__}")
        if n <= 0:
            raise UsageError(f"n must be a positive int, got {n}; external trials can only be added")
        if not isinstance(reason, str) or not reason.strip():
            raise UsageError("reason is required: say where the extra trials were run")
        self.ledger.add_external(int(n), reason.strip())
        self.ledger.log_event(f"external trials added: {int(n)} ({reason.strip()})")
        return self.ledger.external_total()

    def annotations(self) -> pd.DataFrame:
        """All notes and tags: id, ts, cache_key, note, tags (list). Append-only."""
        return self.ledger.annotations()

    def annotate(self, cache_key_or_params, note: str, tags=None) -> str:
        """Attach a note (and optional tags) to an existing trial, given its cache_key or its
        params dict. Stored apart from the trial rows, which are never modified. Returns the
        cache_key annotated."""
        if not isinstance(note, str) or not note.strip():
            raise UsageError("note is required and must be a non-empty string")
        if tags is None:
            tag_list = []
        elif isinstance(tags, str):
            tag_list = [tags]
        else:
            try:
                tag_list = list(tags)
            except TypeError:
                raise UsageTypeError("tags must be a string or a list of strings") from None
        if not all(isinstance(t, str) and t.strip() for t in tag_list):
            raise UsageError("tags must be non-empty strings")
        tag_list = [t.strip() for t in tag_list]
        key = self._resolve_trial(cache_key_or_params)
        self.ledger.add_annotation(key, note.strip(), tag_list)
        return key

    def _resolve_trial(self, ref) -> str:
        if isinstance(ref, str):
            if not self.ledger.has_key(ref):
                raise UnknownTrialError(f"no trial with cache_key {ref!r} in this study")
            return ref
        if isinstance(ref, dict):
            keys = self.ledger.keys_for_params(canonical_params(ref))
            if self._identity is not None and self._data_hash is not None:
                own = self.trial_key(ref).cache_key
                if own in keys:
                    return own
            if not keys:
                raise UnknownTrialError(f"no trial with params {ref!r} in this study")
            if len(keys) > 1:
                raise UsageError(f"params {ref!r} match {len(keys)} trials (different code or data); "
                                 "pass the cache_key instead")
            return keys[0]
        raise UsageTypeError("expected a cache_key string or a params dict, got " + type(ref).__name__)

    @property
    def run_diagnostics(self) -> tuple[dg.Diagnostic, ...]:
        """Diagnostics about how the last ``run()`` that ran trials executed (the info
        ``run.pool_overhead`` and ``run.share_data_fallback``). They describe timing on this machine, so they are kept out of
        ``Results.honest()``, which depends only on the ledger."""
        return tuple(d for d in (self._pool_diag, self._share_diag) if d is not None)

    @staticmethod
    def _check_pool_overhead(backend: str, n_jobs, timeout, n_todo: int, durations: list[float],
                             parent_s: float, wall_s: float) -> dg.Diagnostic | None:
        """``run.pool_overhead`` if this run used the local process pool and was probably slower than
        running the same trials in-process. Only measured facts: the trials' own times, the time spent
        recording them, the run's wall time. ``"auto"`` decides for itself, so it is never flagged."""
        if backend != "local" or timeout is not None or n_jobs == "auto":
            return None
        workers = min(resolve_n_jobs(n_jobs), n_todo)
        if workers <= 1 or not pool_was_slower(durations, parent_s, wall_s):
            return None
        return dg.pool_overhead(resolve_n_jobs(n_jobs), statistics.median(durations), wall_s,
                                sum(durations) + parent_s, len(durations))

    def _checked_ppy(self) -> int:
        """The checks every ``results()``/``honest()`` makes; returns the stored or inferred ppy."""
        if self._fn is None:
            raise StrategyNotRegisteredError("no strategy registered: register one with @study.strategy "
                               "(the same function you ran) before calling results()")
        if self.data is None:
            raise MissingDataError("Study needs data=... to select the trials of the current data; "
                               "reopen with Study.open(name, data=...)")
        self._ensure_identity()
        assert self._identity is not None and self._data_hash is not None  # _fn and data are set
        if not self.ledger.has_ok_rows(self._identity.code_id, self._data_hash):
            raise ValueError("nothing cached for this strategy and data: call study.run(grid) first")
        return resolve_ppy(self.ledger, self.data)

    def results(self) -> Results:
        """Results for the registered strategy, built from the cache. Runs nothing."""
        return Results(self, self._checked_ppy())

    def honest(self, S: int = 16, seed: int = 0):
        """Shortcut for ``study.results().honest(S, seed)``. The Results behind it is kept between calls
        (it re-reads the ledger when trials are added, and is dropped by ``reset()`` and ``close()``),
        so a second call with other arguments does not read the Parquet files again."""
        ppy = self._checked_ppy()
        # code_hash and data_hash are redundant with the snapshot's ledger signature; kept as a defence
        key = (self.code_hash, self._data_hash, ppy)
        if self._honest_results is None or self._honest_results[0] != key:
            self._honest_results = (key, Results(self, ppy))
        return self._honest_results[1].honest(S=S, seed=seed, _depth=1)

    def reset(self, confirm: bool = False) -> Path:
        """Start the study over. The whole study folder is moved aside to ``<study>.reset-<timestamp>``
        (nothing is deleted, so the history stays recoverable) and a new, empty one takes its
        place; its path is returned. Declared external trials, annotations and the event log are
        carried over. Do not reset while another process has the study open."""
        if not confirm:
            raise UsageError("reset() moves the study history aside; pass confirm=True")
        self._honest_results = None
        return self.ledger.reset()

    # -- running ---------------------------------------------------------------
    @_reject_removed_keywords
    def run(self, grid, backend: str = "local", n_jobs: int | str | None = None, periods_per_year: int | None = None,
            force: bool = False, progress: bool | None = None, timeout: float | None = None,
            ray_address: str | None = None, share_data: bool = False) -> Results:
        return self._run(grid, backend=backend, n_jobs=n_jobs, periods_per_year=periods_per_year, force=force,
                         progress=progress, timeout=timeout, ray_address=ray_address, new_snapshot=True, share_data=share_data)

    def run_proposed(self, configs: Sequence[dict], *, n_jobs: int | str | None = None,
                     periods_per_year: int | None = None, force: bool = False, progress: bool | None = None,
                     timeout: float | None = None, optuna_trials: Mapping[str, int] | None = None,
                     new_snapshot: bool = True) -> Results:
        """Run an explicit list of configs that an external optimizer proposed (local backend).

        This is the supported entry point for adapters such as ``honestsweep.adapters.optuna.run``;
        ``run(grid)`` is for grids. Each config goes through the same cache, ledger and failure
        isolation as ``run``. ``optuna_trials`` maps a config's ``cache_key`` to the Optuna trial
        number that proposed it; it is stored in the row's ``optuna_trial`` column when the row is
        inserted. ``new_snapshot=False`` keeps the strategy identity of the previous call instead of
        re-reading what the strategy captures, and skips the capture-drift check: an adapter that
        calls this once per batch passes True for the first batch only.
        """
        return self._run(list(configs), backend="local", n_jobs=n_jobs, periods_per_year=periods_per_year,
                         force=force, progress=progress, timeout=timeout, ray_address=None,
                         optuna_trials=optuna_trials, new_snapshot=new_snapshot)

    def _run(self, grid, *, backend: str, n_jobs: int | str | None, periods_per_year: int | None, force: bool,
             progress: bool | None, timeout: float | None, ray_address: str | None,
             new_snapshot: bool, optuna_trials: Mapping[str, int] | None = None,
             share_data: bool = False) -> Results:
        progress = resolve_progress(progress)
        # reject 0, -2, bool etc. up front, for every backend; "auto" only for local without a timeout
        resolve_n_jobs(n_jobs, allow_auto=backend == "local" and timeout is None)
        if periods_per_year is not None:
            periods_per_year = check_periods_per_year(periods_per_year)
        if not isinstance(share_data, bool):
            raise UsageError(f"share_data must be True or False, got {share_data!r}")
        if share_data and backend != "local":
            raise UsageError("share_data=True is only supported by the 'local' backend (Ray already shares "
                             "the data through its object store)")
        if n_jobs is None:
            n_jobs = -1
        if self._fn is None:
            raise StrategyNotRegisteredError("register a strategy with @study.strategy first")
        if self.data is None:
            raise MissingDataError("Study needs data=... to run")
        runner = get_backend(backend, ray_address=ray_address)
        check_timeout(timeout)
        if timeout is not None and not runner.capabilities.supports_timeout:
            raise UsageError("timeout is only supported by the 'local' backend")
        if new_snapshot:
            self._refresh_identity()  # one snapshot per explicit run (the Optuna adapter takes it once per call)
        else:
            self._ensure_identity()
        identity, dh = self._identity, self._data_hash
        assert identity is not None and dh is not None  # a strategy and data are set (checked above)
        ch = identity.code_id
        configs = expand_grid(grid)
        tkeys = [trial_key(ch, dh, p) for p in configs]  # once per config
        check_source_files(self._source_cache)  # no ledger row for code whose file changed since import
        self.ledger.add_code_version(ch, identity.source)
        # record it now, so a sweep that is interrupted still leaves the factor it was run with
        ppy = sweep_ppy(periods_per_year, self.data)
        self.ledger.set_meta("periods_per_year", ppy)
        hits = set() if force else self.ledger.has_ok_many(k.cache_key for k in tkeys)
        todo = [(i, p) for i, p in enumerate(configs) if tkeys[i].cache_key not in hits]
        run_id = self.ledger.next_run_id()
        self.ledger.record_env()
        if (msg := self.ledger.env_warning()) and todo:
            self.ledger.log_event(f"run {run_id}: {msg}")
        recorder = Recorder(study=self.name, code_id=ch, data_id=dh, run_id=run_id, version=__version__,
                            keys=tkeys, optuna_trials=optuna_trials)
        bar = SweepProgress(self.name, len(configs), len(configs) - len(todo), enabled=progress)
        outcomes = None
        durations: list[float] = []
        parent_s = 0.0  # time this process spent recording trials: serial whatever n_jobs is
        t_run = time.perf_counter()
        try:
            extra = {"share_data": True} if share_data else {}
            outcomes = runner.run(self._fn, self.data, todo, n_jobs=n_jobs, timeout=timeout, **extra)
            for outcome in outcomes:
                t0 = time.perf_counter()
                durations.append(outcome.duration)
                rec = recorder.record(outcome)
                # a forced rerun of an ok config appends a new ok row and overwrites the Parquet:
                # the latest ok row wins on read. N is unchanged, it counts distinct (code_hash, params).
                self.ledger.add(rec.row, rec.returns, replace=force and rec.ok)
                bar.advance(failed=not rec.ok)
                parent_s += time.perf_counter() - t0
            wall_s = time.perf_counter() - t_run
            if todo:
                self._pool_diag = self._check_pool_overhead(backend, n_jobs, timeout, len(todo), durations,
                                                            parent_s, wall_s)
                if self._pool_diag is not None:
                    self.ledger.log_event(f"run {run_id}: {self._pool_diag.message}")
                reason = getattr(runner, "share_fallback", None)
                self._share_diag = dg.share_data_fallback(reason) if reason else None
                if self._share_diag is not None:
                    self.ledger.log_event(f"run {run_id}: {self._share_diag.message}")
        finally:
            close = getattr(outcomes, "close", None)  # generators have it; the protocol says Iterator
            if close is not None:
                close()  # stop/cancel in-flight trials now, not when the traceback is freed
            bar.close()
        if new_snapshot:
            self._drift_diag = self._check_no_drift()
            Channel().emit(self._drift_diag, once=self._diag_seen, scope=self.name)
        return Results(self, ppy)

