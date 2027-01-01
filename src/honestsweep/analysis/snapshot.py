"""An immutable, consistent read of one study's ledger, and the counting functions on it."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..diagnostics import Diagnostic
from ..errors import NoSuccessfulTrialsError


def n_trials(all_trials: pd.DataFrame, n_external: int = 0) -> int:
    """N, the multiple-testing count: distinct ``(code_hash, params)`` over every ledger row (any
    data hash, any status, failures included) plus the external trials. The one definition."""
    return int(all_trials.drop_duplicates(["code_hash", "params"]).shape[0]) + int(n_external)


def data_window_stats(trials: pd.DataFrame) -> tuple[int, int]:
    """(most data hashes seen for one (code_hash, params), number of pairs seen on more than one).

    N does not grow with data windows; this only measures how much of the ledger is the same
    trials rerun on different data.
    """
    if trials.empty:
        return 1, 0
    per_pair = trials.groupby(["code_hash", "params"])["data_hash"].nunique()
    return int(per_pair.max()), int((per_pair > 1).sum())


def best_trial(ok: pd.DataFrame, ppy: float) -> dict:
    """The highest-Sharpe row of ``ok`` (successful trials) as a plain dict."""
    if ok.empty:
        raise NoSuccessfulTrialsError("no successful trials")
    row = ok.loc[ok["sharpe"].idxmax()]
    return {"params": json.loads(row["params"]), "sharpe": float(row["sharpe"]),
            "sharpe_annualized": float(row["sharpe"] * np.sqrt(ppy)),
            "cache_key": row["cache_key"], "trial_id": int(row["trial_id"])}


@dataclass(eq=False)
class Snapshot:
    """Everything the analysis needs, read from the ledger once.

    ``all_trials`` is the raw ledger table; ``trials`` is the current-data view (unsafe cache keys
    dropped, latest ok row wins per cache key, in run order, with ``sharpe_annualized``). Returns
    files are read lazily through ``returns`` and each is read at most once per snapshot.
    """

    all_trials: pd.DataFrame
    trials: pd.DataFrame
    n_external: int
    ppy: float
    data_hash: str | None
    invalid_rows: int = 0
    invalid_keys: frozenset = frozenset()
    env_diagnostic: Diagnostic | None = None
    study_diagnostics: tuple[Diagnostic, ...] = ()  # identity notes the Study holds (uncaptured globals, capture drift)
    _loader: Callable[[str], pd.Series] | None = None
    _returns: dict = field(default_factory=dict, repr=False)

    @property
    def ok(self) -> pd.DataFrame:
        t = self.trials
        return t[t["status"] == "ok"].reset_index(drop=True)

    @property
    def n_trials(self) -> int:
        return n_trials(self.all_trials, self.n_external)

    def returns(self, cache_key: str) -> pd.Series:
        if cache_key not in self._returns:
            if self._loader is None:
                raise KeyError(cache_key)
            self._returns[cache_key] = self._loader(cache_key)
        return self._returns[cache_key]

    def returns_matrix(self) -> pd.DataFrame:
        cols = {k: self.returns(k) for k in self.ok["cache_key"]}
        if not cols:
            return pd.DataFrame()
        return pd.concat(cols, axis=1, join="inner").dropna()
