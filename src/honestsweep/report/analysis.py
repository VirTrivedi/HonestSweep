"""Everything the report needs from a study, computed once.

``collect`` reads the ledger tables and the returns matrix one time and runs CSCV and the
clustering one time; sections reuse the result.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import stats as st
from .adapter import num
from .constants import MAX_HEATMAP_CLUSTERS, MAX_TRIAL_COLUMNS


@dataclass
class Clusters:
    k: int
    labels: np.ndarray        # cluster label per column of the returns matrix
    order: np.ndarray         # column positions sorted by cluster label


@dataclass
class ReportData:
    name: str
    ppy: int
    trials: pd.DataFrame      # every trial on the current data, run order
    ok: pd.DataFrame
    mat: pd.DataFrame         # T x n_ok returns matrix
    best_returns: pd.Series
    best_n_obs: float | None
    external_reasons: str     # "n: reason; ..." for externally recorded trials, "" if none
    cscv: st.CSCVResult | None
    clusters: Clusters | None
    notes: list[str] = field(default_factory=list)   # truncation notes shown in the report

    @property
    def ann(self) -> float:
        return float(np.sqrt(self.ppy))


def collect(res, seed: int = 0) -> ReportData:
    """Load tables and returns once; run CSCV and clustering once. Requires a successful trial."""
    trials = res.trials
    ok = trials[trials["status"] == "ok"].reset_index(drop=True)
    mat = res.returns_matrix()
    best = res.best()
    best_n = ok.loc[ok["trial_id"] == best["trial_id"], "n_obs"]
    ext = res.study.external_trials()
    cscv = st.cscv(mat, S=16, seed=seed) if mat.shape[1] >= 2 and len(mat) >= 4 else None
    clusters = None
    if mat.shape[1] >= 3 and len(mat) >= 10:
        k, labels, order = st.effective_n_clustering(mat, seed=seed)
        clusters = Clusters(int(k), np.asarray(labels), np.asarray(order))
    return ReportData(
        name=res.study.name, ppy=res.ppy, trials=trials, ok=ok, mat=mat,
        best_returns=res.study.ledger.load_returns(best["cache_key"]),
        best_n_obs=num(best_n.iloc[0]) if len(best_n) else None,
        external_reasons="; ".join(f"{r.n}: {r.reason}" for r in ext.itertuples()),
        cscv=cscv, clusters=clusters)


def cluster_heatmap_data(data: ReportData, max_clusters: int = MAX_HEATMAP_CLUSTERS):
    """k x k correlation of cluster representatives: (corr, axis labels, note or None).

    Clusters are in label order. If there are more than ``max_clusters`` (the clustering caps k
    at 50, so this is a safety net), the largest ones are kept and the note says so.
    """
    assert data.clusters is not None
    labels = data.clusters.labels
    sizes = pd.Series(labels).value_counts()
    keep = sorted(sizes.sort_values(ascending=False, kind="stable").index[:max_clusters].tolist())
    reps = st.cluster_representatives(data.mat, labels)[keep]
    corr = reps.corr().to_numpy()
    names = [f"c{c} (n={int(sizes[c])})" for c in keep]
    note = (f"Cluster heatmap shows the {len(keep)} largest of {len(sizes)} clusters."
            if len(keep) < len(sizes) else None)
    return corr, names, note


def trial_sample(data: ReportData, max_columns: int = MAX_TRIAL_COLUMNS):
    """Trial-level view: positions into ``data.mat`` in cluster order, capped at ``max_columns``.

    Over the cap, positions are taken evenly along the cluster-ordered list (deterministic,
    proportional to cluster size); returns (positions, note or None).
    """
    assert data.clusters is not None
    order = data.clusters.order
    if len(order) <= max_columns:
        return order, None
    pick = np.unique(np.linspace(0, len(order) - 1, max_columns).round().astype(int))
    return order[pick], (f"Trial-level correlation shows {len(pick)} of {len(order)} trials "
                         "(evenly spaced in cluster order); the cluster heatmap covers all trials.")
