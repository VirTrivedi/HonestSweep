from __future__ import annotations

import contextlib
import os
import platform
import socket
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import __version__
from . import diagnostics as dg
from .backends.local import check_timeout, run_local
from .backends.njobs import resolve_n_jobs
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
from .results import Results, check_periods_per_year, periods_per_year_from_meta
from .stats import moments, sharpe
from .stats.core import is_constant
from .store import DB_NAME, Ledger, home


def _now() -> str:
    return datetime.now(UTC).isoformat()


_PPY = [  # (regex on the leading letters of the pandas freq string, periods per year)
    (r"^(MIN|T)$", 252 * 24 * 60), (r"^(S)$", 252 * 24 * 3600), (r"^(H)$", 252 * 24),
    (r"^(BQ|BQE|BQS|Q|QE|QS)$", 4), (r"^(BY|BYE|BYS|BA|BAS|Y|YE|YS|A|AS)$", 1),
    (r"^(BM|BME|BMS|M|ME|MS|SM|SME|SMS)$", 12), (r"^(W)$", 52), (r"^(B|C)$", 252), (r"^(D)$", 365),
]


def _infer_freq_str(idx) -> str | None:
    """pd.infer_freq as a frequency string, whether pandas returns a str or an offset.

    pandas 3.1 warns (Pandas4Warning) that infer_freq will return an offset. Opting in to the
    future behaviour silences it, and .freqstr gives back the same string as before.
    """
    try:
        pd.get_option("future.infer_freq_returns_offset")
        ctx = pd.option_context("future.infer_freq_returns_offset", True)
    except (KeyError, AttributeError, LookupError):  # older pandas, or option removed
        ctx = contextlib.nullcontext()
    with ctx:
        freq = pd.infer_freq(idx)
    if freq is None:
        return None
    return freq if isinstance(freq, str) else freq.freqstr


def _infer_ppy(idx) -> int:
    if isinstance(idx, pd.DatetimeIndex) and len(idx) > 2:
        try:
            freq = _infer_freq_str(idx)
        except (ValueError, TypeError):
            freq = None
        if freq:
            import re
            m = re.match(r"^\d*([A-Za-z]+)", freq)
            base = m.group(1).upper() if m else ""
            mult = int(re.match(r"^(\d*)", freq).group(1) or 1)
            for pat, ppy in _PPY:
                if re.match(pat, base):
                    return max(1, round(ppy / mult))
        days = (idx[-1] - idx[0]).days or 1
        return max(1, round((len(idx) - 1) / days * 365.25))
    return 252


def resolve_ppy(ledger, data):
    """The annualization factor for a study: the value recorded in the ledger meta, else inferred
    from the data index (252 when there is no data). The one resolver for the API and the CLI."""
    ppy = periods_per_year_from_meta(ledger.get_meta("periods_per_year"), None)
    if ppy is None:
        ppy = _infer_ppy(data.index if hasattr(data, "index") else None)
    return ppy


def _failure_kind(err: str | None) -> str:
    """Why a trial failed, from the backend's error text: a timeout, a dead worker, else the strategy."""
    if err and err.startswith("timeout after"):
        return "timeout"
    if err and err.startswith("worker process died"):
        return "infra"
    return "strategy"


def _check_name(name: str) -> None:
    if not name or name in (".", "..") or any(c in name for c in "/\\\0"):
        raise UsageError(f"invalid study name {name!r}: must be a plain folder name")

def _resolve_progress(progress: bool | None) -> bool:
    """Explicit argument > HONESTSWEEP_PROGRESS env var (0/1) > auto (stderr is a TTY or a notebook)."""
    if progress is not None:
        return bool(progress)
    env = os.environ.get("HONESTSWEEP_PROGRESS", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    ipy = sys.modules.get("IPython")
    shell = ipy.get_ipython() if ipy is not None and hasattr(ipy, "get_ipython") else None
    # match by name anywhere in the MRO so subclasses (e.g. Colab's Shell) count as notebooks
    if shell is not None and any(c.__name__ == "ZMQInteractiveShell" for c in type(shell).__mro__):
        return True
    try:
        return bool(sys.stderr.isatty())
    except (AttributeError, ValueError):
        return False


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
        self._identity_final = False  # True once a run/results/property took the per-run snapshot
        self._data_hash = data_id(data) if data is not None else None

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
        before = self._identity
        depends_on, ignore = self._hash_opts
        try:
            after = strategy_identity(self._fn, depends_on, ignore, source_cache=self._source_cache)
        except UnstableCaptureError as e:  # what it captures became unhashable (a memo with int keys)
            spec = getattr(e, "spec", None)
            return dg.capture_drift([spec] if spec else [], [spec] if spec else [])
        if after.code_id == before.code_id:
            return None
        keys = sorted(k for k in set(before.capture_digests) | set(after.capture_digests)
                      if before.capture_digests.get(k) != after.capture_digests.get(k))
        specs = [after.capture_specs.get(k) or before.capture_specs.get(k) for k in keys]
        specs = [x for x in specs if x]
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

    def results(self) -> Results:
        """Results for the registered strategy, built from the cache. Runs nothing."""
        if self._fn is None:
            raise StrategyNotRegisteredError("no strategy registered: register one with @study.strategy "
                               "(the same function you ran) before calling results()")
        if self.data is None:
            raise MissingDataError("Study needs data=... to select the trials of the current data; "
                               "reopen with Study.open(name, data=...)")
        self._ensure_identity()
        t = self.ledger.trials()
        cached = t[(t["code_hash"] == self._identity.code_id) & (t["data_hash"] == self._data_hash)
                   & (t["status"] == "ok")]
        if cached.empty:
            raise ValueError("nothing cached for this strategy and data: call study.run(grid) first")
        return Results(self, resolve_ppy(self.ledger, self.data))

    def honest(self, S: int = 16, seed: int = 0):
        """Shortcut for ``study.results().honest(S, seed)``."""
        return self.results().honest(S=S, seed=seed, _depth=1)

    def reset(self, confirm: bool = False) -> Path:
        """Start the study over. The whole study folder is moved aside to ``<study>.reset-<timestamp>``
        (nothing is deleted, so the history stays recoverable) and a new, empty one takes its
        place; its path is returned. Declared external trials, annotations and the event log are
        carried over. Do not reset while another process has the study open."""
        if not confirm:
            raise UsageError("reset() moves the study history aside; pass confirm=True")
        return self.ledger.reset()

    # -- running ---------------------------------------------------------------
    def run(self, grid, backend: str = "local", n_jobs: int | None = None, periods_per_year: int | None = None,
            force: bool = False, progress: bool | None = None, timeout: float | None = None,
            ray_address: str | None = None, sampler=None, n_trials: int | None = None,
            _run_id: int | None = None, _refresh: bool = True,
            _optuna_trials: dict[str, int] | None = None) -> Results:
        progress = _resolve_progress(progress)
        resolve_n_jobs(n_jobs)  # reject 0, -2, bool etc. up front, for every backend
        if periods_per_year is not None:
            periods_per_year = check_periods_per_year(periods_per_year)
        if sampler is not None:  # adaptive search: `grid` is the Optuna space callable
            if backend != "local":
                raise UsageError(
                    f"sampler= only supports backend='local' (got {backend!r}): the Optuna adapter "
                    "asks and tells trials from this process. For parallelism use n_jobs=N with "
                    "the local backend; for a time limit use timeout=SECONDS.")
            from .adapters.optuna import run_optuna
            return run_optuna(self, sampler, grid, n_trials, periods_per_year=periods_per_year,
                              force=force, progress=progress, n_jobs=n_jobs, timeout=timeout)
        if n_jobs is None:
            n_jobs = -1
        if self._fn is None:
            raise StrategyNotRegisteredError("register a strategy with @study.strategy first")
        if self.data is None:
            raise MissingDataError("Study needs data=... to run")
        if backend not in ("local", "ray"):
            raise UsageError(f"unknown backend {backend!r}: choose 'local' or 'ray'")
        check_timeout(timeout)
        if backend == "ray" and timeout is not None:
            raise UsageError("timeout is only supported by the 'local' backend")
        if _refresh:
            self._refresh_identity()  # one snapshot per explicit run (the Optuna adapter takes it once per call)
        else:
            self._ensure_identity()
        ch, dh = self._identity.code_id, self._data_hash
        configs = expand_grid(grid)
        tkeys = [trial_key(ch, dh, p) for p in configs]  # once per config
        check_source_files(self._source_cache)  # no ledger row for code whose file changed since import
        self.ledger.add_code_version(ch, self._identity.source)
        # record it now, so a sweep that is interrupted still leaves the factor it was run with
        ppy = periods_per_year if periods_per_year is not None else _infer_ppy(
            self.data.index if hasattr(self.data, "index") else None)
        self.ledger.set_meta("periods_per_year", ppy)
        hits = set() if force else self.ledger.has_ok_many(k.cache_key for k in tkeys)
        todo = [(i, p) for i, p in enumerate(configs) if tkeys[i].cache_key not in hits]
        cached = len(configs) - len(todo)
        failed = done = 0
        run_id = _run_id if _run_id is not None else self.ledger.next_run_id()
        self.ledger.record_env()
        if (msg := self.ledger.env_warning()) and todo:
            self.ledger.log_event(f"run {run_id}: {msg}")
        bar = tqdm(total=len(configs), disable=not progress, desc=self.name, file=sys.stderr)
        bar.update(cached)
        results = None
        try:
            if backend == "ray":
                from .backends.ray import run_ray
                results = run_ray(self._fn, self.data, todo, address=ray_address, n_jobs=n_jobs)
            else:
                results = run_local(self._fn, self.data, todo, n_jobs, timeout)
            for idx, ret, err, dur in results:
                key = tkeys[idx].cache_key
                finished = _now()
                row = {"study": self.name, "params": tkeys[idx].params_json, "code_hash": ch,
                           "data_hash": dh, "cache_key": key, "started_at": finished, "finished_at": finished,
                           "duration": dur, "run_id": run_id, "grid_pos": idx,
                           "optuna_trial": (_optuna_trials or {}).get(key), "honestsweep_version": __version__,
                           "python_version": platform.python_version(), "hostname": socket.gethostname()}
                if ret is None:
                    row.update(status="failed", error=err, failure_kind=_failure_kind(err))
                    failed += 1
                    self.ledger.add(row)
                else:
                    sd = float(ret.std(ddof=1)) if len(ret) > 1 else float("nan")
                    mu = float(ret.mean())
                    skew, kurt = moments(ret.values)
                    # the shared, constant-series-aware Sharpe: a flat series whose std is
                    # round-off noise (not exactly 0) must not get a ~1e15 Sharpe
                    sr = sharpe(ret.values)
                    flat = bool(is_constant(sd, np.sqrt(np.mean(ret.values ** 2)))) if np.isfinite(sd) else False
                    row.update(status="ok", n_obs=len(ret), mean=mu, std=sd, sharpe=sr,
                               skew=skew, kurtosis=kurt)
                    if flat or not np.isfinite(sr):
                        row.update(status="failed", error="zero or undefined volatility", failure_kind="undefined_vol")
                        failed += 1
                        self.ledger.add(row)
                    else:
                        # a forced rerun of an ok config appends a new ok row and overwrites
                        # the Parquet: the latest ok row wins on read. N is unchanged, it
                        # counts distinct (code_hash, params).
                        self.ledger.add(row, ret, replace=True) if force else self.ledger.add(row, ret)
                        done += 1
                bar.set_postfix(done=done, cached=cached, failed=failed)
                bar.update(1)
        finally:
            if results is not None:
                results.close()  # stop/cancel in-flight trials now, not when the traceback is freed
            bar.close()
        if _refresh:
            self._drift_diag = self._check_no_drift()
            Channel().emit(self._drift_diag, once=self._diag_seen, scope=self.name)
        return Results(self, ppy)
