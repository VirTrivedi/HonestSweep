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

from collections.abc import Callable


def _import_optuna():
    try:
        import optuna
    except ImportError as e:
        raise ImportError("the Optuna adapter needs optuna: pip install honestsweep[optuna]") from e
    return optuna


def run_optuna(study, optuna_study, space: Callable, n_trials: int | None, *,
               periods_per_year: int | None = None, force: bool = False, progress: bool | None = None):
    """Run ``n_trials`` ask/tell rounds of ``optuna_study`` through ``study``. Returns Results.

    The told objective is the per-period Sharpe, so the Optuna study should maximize.
    """
    optuna = _import_optuna()
    if not callable(space):
        raise TypeError("with sampler=..., the first argument must be space(trial) -> dict")
    if n_trials is None or n_trials < 1:
        raise ValueError("n_trials must be a positive integer when using an Optuna sampler")
    if optuna_study.direction != optuna.study.StudyDirection.MAXIMIZE:
        raise ValueError("optuna study must use direction='maximize' (objective is Sharpe)")
    res = None
    for _ in range(n_trials):
        trial = optuna_study.ask()
        try:
            params = dict(space(trial))
        except Exception:
            optuna_study.tell(trial, state=optuna.trial.TrialState.FAIL)
            raise
        run_id = study.ledger.next_run_id()
        res = study.run([params], n_jobs=1, periods_per_year=periods_per_year, force=force,
                        progress=progress)
        with study.ledger.con:
            study.ledger.con.execute("UPDATE trials SET optuna_trial=? WHERE run_id=?",
                                     (trial.number, run_id))
        sharpe = _sharpe_for(study, params)
        if sharpe is None:
            optuna_study.tell(trial, state=optuna.trial.TrialState.FAIL)
        else:
            optuna_study.tell(trial, sharpe)
    return res


def _sharpe_for(study, params: dict) -> float | None:
    from ..hashing import cache_key
    key = cache_key(study._code_hash, study._data_hash, params)
    r = study.ledger.con.execute(
        "SELECT sharpe FROM trials WHERE cache_key=? AND status='ok' ORDER BY trial_id LIMIT 1",
        (key,)).fetchone()
    return None if r is None else float(r[0])
