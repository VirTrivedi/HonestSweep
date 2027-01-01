"""From a backend's ``TrialOutcome`` to the ledger row (and returns) that records it.

The one place that knows the row schema of a trial and how a result becomes one: the per-trial
statistics, the ``failed`` status for a strategy error, a timeout, a lost worker, or a series with
zero or undefined volatility, and the ``failure_kind`` that says which. ``Study.run`` only writes
what this returns, so the write path is the same for every backend.
"""
from __future__ import annotations

import platform
import socket
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import NamedTuple

import numpy as np
import pandas as pd

from .backends.base import OutcomeKind, TrialOutcome
from .identity import TrialKey
from .stats import moments, sharpe
from .stats.core import is_constant

# how a trial ended (backend side) -> the ledger's failure_kind
FAILURE_KIND: dict[OutcomeKind, str] = {"strategy": "strategy", "timeout": "timeout", "infra": "infra"}
UNDEFINED_VOL_ERROR = "zero or undefined volatility"


class TrialRecord(NamedTuple):
    row: dict                   # the ledger row: what ``Ledger.add`` takes
    returns: pd.Series | None   # the returns to store, for an ``ok`` row; None for a failed one

    @property
    def ok(self) -> bool:
        return self.returns is not None


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Recorder:
    """Builds the ledger rows of one run. Create it once per run; ``record`` once per outcome.

    ``keys`` are the run's trial keys by grid position (``outcome.idx``); ``optuna_trials`` maps a
    cache key to the Optuna trial number that proposed it. ``version`` is honestsweep's version.
    """

    def __init__(self, *, study: str, code_id: str, data_id: str, run_id: int, version: str,
                 keys: Sequence[TrialKey], optuna_trials: Mapping[str, int] | None = None):
        self.study, self.code_id, self.data_id, self.run_id = study, code_id, data_id, run_id
        self.keys = keys
        self.optuna_trials = optuna_trials or {}
        self._env = {"honestsweep_version": version, "python_version": platform.python_version(),
                     "hostname": socket.gethostname()}

    def record(self, outcome: TrialOutcome) -> TrialRecord:
        key = self.keys[outcome.idx]
        finished = _now()
        row = {"study": self.study, "params": key.params_json, "code_hash": self.code_id,
               "data_hash": self.data_id, "cache_key": key.cache_key, "started_at": finished,
               "finished_at": finished, "duration": outcome.duration, "run_id": self.run_id,
               "grid_pos": outcome.idx, "optuna_trial": self.optuna_trials.get(key.cache_key),
               **self._env}
        ret = outcome.returns
        if ret is None:
            error, kind = outcome.error, FAILURE_KIND.get(outcome.kind, "infra")
            if outcome.kind == "ok":  # a backend bug: it claims success but returned nothing
                error = "backend reported an ok trial without returns"
            row.update(status="failed", error=error, failure_kind=kind)
            return TrialRecord(row, None)
        sd = float(ret.std(ddof=1)) if len(ret) > 1 else float("nan")
        skew, kurt = moments(ret.values)
        # the shared, constant-series-aware Sharpe: a flat series whose std is
        # round-off noise (not exactly 0) must not get a ~1e15 Sharpe
        sr = sharpe(ret.values)
        flat = bool(is_constant(sd, np.sqrt(np.mean(ret.values ** 2)))) if np.isfinite(sd) else False
        row.update(status="ok", n_obs=len(ret), mean=float(ret.mean()), std=sd, sharpe=sr,
                   skew=skew, kurtosis=kurt)
        if flat or not np.isfinite(sr):
            row.update(status="failed", error=UNDEFINED_VOL_ERROR, failure_kind="undefined_vol")
            return TrialRecord(row, None)
        return TrialRecord(row, ret)
