"""An immutable, consistent read of one study's ledger, and the counting functions on it."""
from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import stats as st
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
class _Raw:
    """The trials' returns as read for the matrix: one row per trial, ``indexes[gid[j]]`` its index."""

    indexes: list
    gid: list
    rows: list          # 1-D float64 arrays (views of ``block`` while all trials share one index)
    block: np.ndarray | None
    pos: dict           # cache_key -> position in ``rows``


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
    study_diagnostics: tuple = ()  # identity diagnostics of the study's strategy (uncaptured globals, drift)
    _loader: Callable[[str], pd.Series] | None = None
    _values_loader: Callable[[str], tuple | None] | None = None   # cache_key -> (values, index_meta, index_table)
    _returns: dict = field(default_factory=dict, repr=False)
    _raw: _Raw | None = field(default=None, repr=False)        # what the matrix read loaded, for ``returns``
    _matrix: pd.DataFrame | None = field(default=None, repr=False)
    _memo: dict = field(default_factory=dict, repr=False)     # analysis results, computed once per snapshot
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @property
    def ok(self) -> pd.DataFrame:
        t = self.trials
        return t[t["status"] == "ok"].reset_index(drop=True)

    @property
    def n_trials(self) -> int:
        return n_trials(self.all_trials, self.n_external)

    def returns(self, cache_key: str) -> pd.Series:
        with self._lock:
            if cache_key not in self._returns:
                if self._raw is not None and cache_key in self._raw.pos:
                    r = self._raw  # already read for the matrix: no second file read
                    j = r.pos[cache_key]
                    self._returns[cache_key] = pd.Series(r.rows[j].copy(), index=r.indexes[r.gid[j]], name="returns")
                elif self._loader is None:
                    raise KeyError(cache_key)
                else:
                    self._returns[cache_key] = self._loader(cache_key)
            return self._returns[cache_key]

    def peek_returns(self, cache_key: str) -> pd.Series:
        """One trial's returns without recording them in the snapshot's per-key cache.

        ``returns`` fills ``_returns``, and a non-empty ``_returns`` turns the fast matrix read off
        (``_read_block``), which would change how a later ``honest()`` builds its matrix. Diagnostics
        that read a few series before (or without) the matrix use this instead: it serves what is
        already loaded and otherwise reads the file once, leaving the snapshot as it was.
        """
        with self._lock:
            if cache_key in self._returns:
                return self._returns[cache_key]
            if self._raw is not None and cache_key in self._raw.pos:
                r = self._raw
                j = r.pos[cache_key]
                return pd.Series(r.rows[j].copy(), index=r.indexes[r.gid[j]], name="returns")
            if self._loader is None:
                raise KeyError(cache_key)
            return self._loader(cache_key)

    def matrix(self) -> pd.DataFrame:
        """The T x n_ok returns matrix (shared and read-only by convention; ``returns_matrix`` gives a copy).
        Built once per snapshot."""
        with self._lock:
            if self._matrix is None:
                self._matrix = self._build_matrix()
            return self._matrix

    def returns_matrix(self) -> pd.DataFrame:
        return self.matrix().copy()

    def _build_matrix(self) -> pd.DataFrame:
        keys = list(self.ok["cache_key"])
        if not keys:
            return pd.DataFrame()
        raw = self._read_block(keys)
        if raw is None:  # unusual files, or nothing to read them with: the general path
            cols = {k: self.returns(k) for k in keys}
            return pd.concat(cols, axis=1, join="inner").dropna()
        self._raw = raw
        common = raw.indexes[0]
        for ix in raw.indexes[1:]:  # what pd.concat(join="inner") does with the indexes
            common = common.intersection(ix)
        if len(raw.indexes) == 1:
            arr = raw.block  # n x T, the transpose of which is the frame pd.concat(axis=1) builds
        else:
            where = [ix.get_indexer(common) for ix in raw.indexes]
            arr = np.empty((len(keys), len(common)), dtype=np.float64)
            for j, row in enumerate(raw.rows):
                arr[j] = row[where[raw.gid[j]]]
        arr.setflags(write=False)  # the matrix is shared by the memoised analyses: no in-place edits
        return pd.DataFrame(arr.T, index=common, columns=pd.Index(keys), copy=False).dropna()

    def _read_block(self, keys: list):
        """Every trial's returns read straight into numpy (one preallocated n x T array while all trials
        share an index), or ``None`` when that is not possible: no values loader, some series already
        loaded, a file that is not plain float64, or an index with repeated labels (pandas aligns those)."""
        if self._values_loader is None or self._returns:
            return None
        import pyarrow as pa
        n = len(keys)
        groups: list = []           # distinct stored indexes: (meta, arrow table of the index columns, first row of values)
        gid: list[int] = []
        rows: list = []
        block = None
        for j, k in enumerate(keys):
            got = self._values_loader(k)
            if got is None:
                return None
            values, meta, table = got
            g = next((i for i, (m, t, _) in enumerate(groups) if m == meta and t.equals(table)), None)
            if g is None:
                groups.append((meta, table, values))
                g = len(groups) - 1
            if len(groups) == 1:    # everything so far shares one index: fill the preallocated array
                if block is None:
                    block = np.empty((n, len(values)), dtype=np.float64)
                block[j] = values
                rows.append(block[j])
            else:
                rows.append(values)
            gid.append(g)
        indexes = []
        for meta, table, first in groups:
            # the index, built by the same pandas reader as before, from a table shaped like the file
            tbl = pa.table({"returns": first})
            for name in table.schema.names:
                tbl = tbl.append_column(table.schema.field(name), table.column(name))
            ix = tbl.replace_schema_metadata(table.schema.metadata).to_pandas().index
            if not ix.is_unique:
                return None
            indexes.append(ix)
        return _Raw(indexes=indexes, gid=gid, rows=rows, block=block if len(groups) == 1 else None,
                    pos={k: j for j, k in enumerate(keys)})

    def memo(self, key, compute: Callable):
        """``compute()`` once per snapshot under ``key``; later callers (honest, report) share it."""
        with self._lock:
            if key not in self._memo:
                self._memo[key] = compute()
            return self._memo[key]

    def cscv(self, S: int, seed: int) -> st.CSCVResult:
        return self.memo(("cscv", S, seed), lambda: _frozen_cscv(st.cscv(self.matrix(), S=S, seed=seed)))

    def clustering(self, seed: int) -> tuple[int, np.ndarray, np.ndarray]:
        """``effective_n_clustering`` on the matrix: (k, labels, order)."""
        return self.memo(("clusters", seed), lambda: _frozen_clusters(st.effective_n_clustering(self.matrix(), seed=seed)))

    def n_eff_simple(self) -> float:
        return self.memo(("n_eff_simple",), lambda: float(st.effective_n_fallback(self.matrix())))


def _frozen_cscv(r: st.CSCVResult) -> st.CSCVResult:
    for a in (r.logits, r.is_sharpe, r.oos_sharpe):
        a.setflags(write=False)
    return r


def _frozen_clusters(c: tuple) -> tuple[int, np.ndarray, np.ndarray]:
    k, labels, order = c
    labels, order = np.asarray(labels), np.asarray(order)
    labels.setflags(write=False)
    order.setflags(write=False)
    return int(k), labels, order
