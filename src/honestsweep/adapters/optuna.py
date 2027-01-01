"""Optuna adapter: Optuna proposes configurations, honestsweep runs, caches and logs them.

Usage::

    study.run(space, sampler=optuna_study, n_trials=50)   # or run_optuna(...) directly

``space(trial) -> dict`` calls ``trial.suggest_*`` and returns the strategy parameters.
Each proposed config goes through the normal ``Study.run`` path (cache, ledger, failure
isolation). A config already in the ledger is a cache hit: no new trial is recorded, its stored
per-period Sharpe is told to Optuna again. A failed trial (strategy error or undefined
volatility) is told to Optuna as FAIL. Optuna's trial number is stored in the ledger's
``optuna_trial`` column for trials that actually ran; cache hits create no new row.

Caveat: adaptive search makes trials less independent, since later proposals depend on earlier
results. The raw trial count therefore overstates how many independent bets were made, which is
why the effective N reported by ``honest()`` matters more here than for a grid.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

from ..errors import BackendUnavailableError, UsageError, UsageTypeError


def _import_optuna():
    try:
        import optuna
    except ImportError as e:
        raise BackendUnavailableError("the Optuna adapter needs optuna: pip install honestsweep[optuna]") from e
    return optuna


def _resolve_batch(n_jobs) -> int:
    import os
    if n_jobs is None:
        return 1
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs == 0 or n_jobs < -1:
        raise UsageError(f"n_jobs must be a positive integer or -1 (all CPUs), got {n_jobs!r}")
    return (os.cpu_count() or 1) if n_jobs == -1 else n_jobs


def run_optuna(study, optuna_study, space: Callable, n_trials: int | None, *,
               periods_per_year: int | None = None, force: bool = False, progress: bool | None = None,
               n_jobs: int | None = None, timeout: float | None = None):
    """Run ``n_trials`` ask/tell rounds of ``optuna_study`` through ``study``. Returns Results.

    The told objective is the per-period Sharpe, so the Optuna study should maximize.
    ``n_jobs`` > 1 asks Optuna for that many trials at once, evaluates them in parallel on the local
    process pool, then tells them all (batch ask-and-tell); the default of 1 is fully sequential.
    ``timeout`` is a per-trial limit in seconds; a trial past it is recorded as failed.
    """
    optuna = _import_optuna()
    if not callable(space):
        raise UsageTypeError("with sampler=..., the first argument must be space(trial) -> dict")
    if n_trials is None or n_trials < 1:
        raise UsageError("n_trials must be a positive integer when using an Optuna sampler")
    if optuna_study.direction != optuna.study.StudyDirection.MAXIMIZE:
        raise UsageError("optuna study must use direction='maximize' (objective is Sharpe)")
    batch = _resolve_batch(n_jobs)
    from ..backends.local import check_timeout
    from ..hashing import cache_key
    check_timeout(timeout)
    fail = optuna.trial.TrialState.FAIL
    res = None
    remaining = n_trials
    while remaining > 0:
        asked: list[tuple[Any, dict]] = []   # (optuna trial, params), not yet told
        try:
            for _ in range(min(batch, remaining)):
                trial = optuna_study.ask()
                try:
                    params = dict(space(trial))
                except BaseException:  # incl. KeyboardInterrupt: don't leave the asked trial RUNNING
                    optuna_study.tell(trial, state=fail)
                    raise
                asked.append((trial, params))
            remaining -= len(asked)
            # a config proposed twice in one batch is run once; both Optuna trials get its result
            unique: dict[str, tuple[int, dict]] = {}
            for trial, params in asked:
                k = cache_key(study._code_hash, study._data_hash, params)
                unique.setdefault(k, (trial.number, params))
            configs = [p for _, p in unique.values()]
            run_id = study.ledger.next_run_id()
            try:
                res = study.run(configs, n_jobs=min(batch, len(configs)),
                                periods_per_year=periods_per_year, force=force,
                                progress=progress, timeout=timeout, _run_id=run_id)
            finally:
                # also on KeyboardInterrupt: rows already written get their optuna_trial
                with study.ledger.con:
                    for pos, (num, _) in enumerate(unique.values()):
                        study.ledger.con.execute(
                            "UPDATE trials SET optuna_trial=? WHERE run_id=? AND grid_pos=?",
                            (num, run_id, pos))
            while asked:  # pop as told, so cleanup below never re-tells a finished trial
                trial, params = asked[0]
                sharpe = _sharpe_for(study, params)
                if sharpe is None:
                    optuna_study.tell(trial, state=fail)
                else:
                    optuna_study.tell(trial, sharpe)
                asked.pop(0)
        finally:
            # error or interrupt: never leave trials RUNNING in the Optuna study. Configs that
            # finished before the interruption are told their result; the rest are told FAIL
            # (they have no ledger row, so the ledger trial count is unaffected).
            for trial, params in asked:
                with contextlib.suppress(Exception):  # cleanup must not mask the original error
                    try:
                        sharpe = _sharpe_for(study, params)
                    except Exception:  # noqa: BLE001 - e.g. params that cannot be canonicalised
                        sharpe = None
                    if sharpe is None:
                        optuna_study.tell(trial, state=fail)
                    else:
                        optuna_study.tell(trial, sharpe)
    return res


def _sharpe_for(study, params: dict) -> float | None:
    from ..hashing import cache_key
    key = cache_key(study._code_hash, study._data_hash, params)
    r = study.ledger.con.execute(
        "SELECT sharpe FROM trials WHERE cache_key=? AND status='ok' ORDER BY trial_id DESC LIMIT 1",
        (key,)).fetchone()
    return None if r is None else float(r[0])
