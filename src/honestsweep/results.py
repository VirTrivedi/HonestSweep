from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd

from . import diagnostics as dg
from .analysis import (
    DEFAULT_POLICY,
    Evidence,
    Honest,
    Policy,
    Robustness,
    Snapshot,
    Suggestion,
    autocorr_diagnostic,
    autocorr_measure,
    autocorr_message,
    best_trial,
    build_honest,
    compute_evidence,
    compute_robustness,
    compute_suggestion,
    data_window_stats,
)
from .analysis.origin import ADAPTIVE_ORIGINS, derive_origin
from .diagnostics import Channel
from .ppy import check_periods_per_year, periods_per_year_from_meta
from .store import is_safe_key

__all__ = ["Honest", "Results", "autocorr_diagnostic", "autocorr_message", "check_periods_per_year",
           "data_window_stats", "periods_per_year_from_meta"]



class Results:
    """View of a study's current-data trials, deduplicated by cache_key (latest ok row wins), in run order.

    Reads the ledger into one immutable ``Snapshot`` (table loaded once, each returns file read at
    most once) and reuses it until the ledger changes; ``evidence()`` and ``honest()`` are derived
    from that snapshot only.
    """

    def __init__(self, study, periods_per_year: int = 252, data_hash: str | None = None):
        self.study = study
        # the data identity whose trials to show: default the study's own (the CLI passes the
        # latest recorded one when it opens a study without data)
        self._data_hash_arg = data_hash
        self.ppy = check_periods_per_year(periods_per_year)
        self._snap: Snapshot | None = None
        self._snap_sig: tuple | None = None
        self._evidence: dict = {}    # (S, seed) -> Evidence, for the current snapshot
        self._honest: dict = {}      # (S, seed, policy object) -> Honest
        self._skipped: set = set()   # unsafe cache_keys already warned about

    @property
    def data_hash(self) -> str | None:
        return self._data_hash_arg if self._data_hash_arg is not None else self.study.data_hash

    def _study_diagnostics(self) -> tuple:
        """What the strategy's identity says about itself: globals it reads but does not hash, and
        state it changed during the last run."""
        return tuple(d for d in (getattr(self.study, "_identity_diag", None),
                                 getattr(self.study, "_drift_diag", None)) if d is not None)

    # -- the snapshot: the one place the ledger is read -----------------------------------------
    def snapshot(self) -> Snapshot:
        """The current read of the ledger; rebuilt only when the ledger, the data hash or ``ppy`` changed."""
        sig = (self.study.ledger.signature(), self.data_hash, self.ppy, self._study_diagnostics())
        if self._snap is None or self._snap_sig != sig:
            self._snap = self._load_snapshot()
            self._snap_sig = sig
            self._evidence.clear()
            self._honest.clear()
        return self._snap

    def _load_snapshot(self) -> Snapshot:
        ledger = self.study.ledger
        all_t = ledger.trials()
        df = all_t[all_t["data_hash"] == self.data_hash]
        bad = pd.Series([not is_safe_key(k) for k in df["cache_key"]],
                        index=df.index, dtype=bool)
        invalid_rows = 0
        invalid_keys: frozenset = frozenset()
        if bad.any():  # a shared or merged ledger can hold a key that is not a safe file name
            invalid_rows = int(bad.sum())
            invalid_keys = frozenset(repr(k) for k in df.loc[bad, "cache_key"])
            fresh = invalid_keys - self._skipped
            if fresh:
                self._skipped |= fresh
                Channel().emit(dg.invalid_keys(invalid_rows, fresh))
            df = df[~bad]
        df = df.assign(_ok=(df["status"] == "ok").astype(int))
        df = df.sort_values(["_ok", "trial_id"], ascending=[False, False]).drop_duplicates("cache_key")  # latest ok row wins
        # run order: by sweep, then by position in that sweep's grid (not completion order,
        # which varies with n_jobs), so the running-best/SR0 curve is reproducible
        df = df.assign(_run=df["run_id"].fillna(0), _pos=df["grid_pos"].fillna(df["trial_id"]))
        df = df.sort_values(["_run", "_pos", "trial_id"]).drop(columns=["_ok", "_run", "_pos"])
        df = df.reset_index(drop=True)
        df["sharpe_annualized"] = df["sharpe"] * np.sqrt(self.ppy)
        return Snapshot(all_trials=all_t, trials=df, n_external=ledger.external_total(),
                        ppy=self.ppy, data_hash=self.data_hash, invalid_rows=invalid_rows,
                        invalid_keys=invalid_keys, env_diagnostic=ledger.env_diagnostic(), study_diagnostics=self._study_diagnostics(),
                        _loader=ledger.load_returns,
                        _values_loader=getattr(ledger, "load_returns_values", None))

    # -- data ------------------------------------------------------------------
    @property
    def all_trials(self) -> pd.DataFrame:
        return self.snapshot().all_trials

    @property
    def trials(self) -> pd.DataFrame:
        return self.snapshot().trials

    def ok(self) -> pd.DataFrame:
        return self.snapshot().ok

    def n_trials(self) -> int:
        """N: distinct (code_hash, params) ever run, failures and other data hashes included, plus external trials."""
        return self.snapshot().n_trials

    def returns_matrix(self) -> pd.DataFrame:
        return self.snapshot().returns_matrix()  # a copy; the snapshot keeps its own

    def best(self) -> dict:
        snap = self.snapshot()
        return best_trial(snap.ok, snap.ppy)

    def best_returns(self) -> pd.Series:
        return self.snapshot().returns(self.best()["cache_key"])

    def autocorrelation(self, cache_key: str | None = None) -> tuple[float | None, float | None]:
        """(lag-1 autocorrelation, 20-lag VIF) of the given trial's returns (default: the best trial's);
        None where undefined. Raises if there is no successful trial and no ``cache_key`` is given."""
        snap = self.snapshot()
        if cache_key is None:
            cache_key = best_trial(snap.ok, snap.ppy)["cache_key"]
        return autocorr_measure(snap.returns(cache_key).to_numpy(dtype=float))

    # -- statistics ------------------------------------------------------------
    def evidence(self, S: int = 16, seed: int = 0, *, _depth: int = 0) -> Evidence:
        """The measured numbers (cached until the ledger changes). Warns about data windows once per study."""
        snap = self.snapshot()
        if (S, seed) not in self._evidence:
            ev = compute_evidence(snap, S=S, seed=seed)
            self._evidence[(S, seed)] = ev
            # it is in ev.diagnostics; here it also becomes a Python warning, once per study, that
            # points at the caller of evidence()/honest() (``_depth`` counts wrappers in between)
            for d in ev.diagnostics:
                if d.code == "windows.multi":
                    Channel().emit(d, once=getattr(self.study, "_diag_seen", None), stacklevel=2 + _depth)
        return self._evidence[(S, seed)]

    def honest(self, S: int = 16, seed: int = 0, policy: Policy = DEFAULT_POLICY, *, _depth: int = 0) -> Honest:
        """Evidence plus the policy's verdict as the flat ``Honest`` view (cached until the ledger changes).

        The cache is keyed on the policy object itself, so two different policies never share an entry."""
        ev = self.evidence(S, seed, _depth=_depth + 1)
        key = (S, seed, policy)
        if key not in self._honest:
            self._honest[key] = build_honest(ev, policy.decide(ev))
        return self._honest[key]

    def robustness(self, *, neighbourhood: Literal["axial", "full"] = "axial", include_adaptive: bool = False,
                   scale: Mapping[str, Literal["linear", "log"]] | None = None) -> Robustness:
        """How fast the best configuration's Sharpe falls away when its parameters move: a diagnostic, never
        a correction (it is not in ``honest()`` and changes no number there).

        Memoised on the snapshot by these options, and dropped when the ledger changes. Raises
        ``NoSuccessfulTrialsError`` only when no trial succeeded; a study without a parameter
        neighbourhood returns mode ``"none"`` with a ``robust.not_applicable`` diagnostic.
        """
        return compute_robustness(self.snapshot(), neighbourhood=neighbourhood,
                                  include_adaptive=include_adaptive, scale=scale,
                                  adaptive_keys=self._adaptive_keys())

    def suggest(self, *, min_coverage: float = 0.5, max_sharpe_loss: float | None = 0.25,
                neighbourhood: Literal["axial", "full"] = "axial", include_adaptive: bool = False,
                S: int = 16, seed: int = 0) -> Suggestion:
        """A selection among configurations that already ran: the one whose neighbourhood has the highest mean
        Sharpe, with the reasons. It is in-sample and was chosen from the N trials counted by ``honest()``: it
        is not an independent result, has no PSR or DSR of its own, and the verdict on it is the sweep's, unchanged.
        It changes no number, adds no trial and writes nothing; it is memoised on the snapshot by its options.

        Raises ``NoSuccessfulTrialsError`` when no trial succeeded. A sweep that does not survive deflation still
        returns a pick, with the ``suggest.sweep_not_surviving`` caution. The rule is in
        ``honestsweep.analysis.suggest`` and docs/statistics.md; trying several option values is a forking path
        the library cannot count. ``S`` and ``seed`` only choose which cached evidence supplies ``selected_from_n``
        and the sweep's verdict.
        """
        for _ in range(3):        # evidence and snapshot must come from one read of the ledger
            snap = self.snapshot()
            h = self.honest(S, seed, _depth=1)
            ev = h.evidence
            assert ev is not None
            if ev.n_trials_raw == snap.n_trials and ev.n_trials_ok == len(snap.ok):
                break
        assert ev is not None and h.verdict_result is not None
        return compute_suggestion(snap, ev, h.verdict_result, min_coverage=min_coverage,
                                  max_sharpe_loss=max_sharpe_loss, neighbourhood=neighbourhood,
                                  include_adaptive=include_adaptive, S=S, seed=seed,
                                  adaptive_keys=self._adaptive_keys(snap))

    def _adaptive_keys(self, snap: Snapshot | None = None) -> frozenset:
        """Cache keys whose origin is adaptive (``optuna`` or ``proposed``), derived from the ledger's trials
        and proposals by ``derive_origin``; a ledger without a proposals table has no ``proposed`` keys."""
        origin = derive_origin((snap or self.snapshot()).all_trials, self.study.ledger.proposals())
        return frozenset(origin.index[origin.isin(ADAPTIVE_ORIGINS)])

    def report(self, path: str = "report.html") -> str:
        from .report import write_report
        return write_report(self, path)
