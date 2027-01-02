"""Where each configuration came from: ``grid``, ``optuna`` or ``proposed`` (derived, never stored).

Pure: takes the ``trials`` frame and the ``proposals`` frame of a ledger (``Store.trials()`` and
``Store.proposals()``) and returns one label per ``cache_key``. Design: docs/design/0.5.0.md 5.3.

* ``optuna``: the newest ok row of the key has a non-null ``optuna_trial`` (a key with no ok row:
  its newest row).
* ``proposed``: some proposal lists the key and the key's FIRST row (any status) has a ``trial_id``
  greater than that proposal's ``basis.last_trial_id``. A configuration already in the ledger when it
  was proposed keeps its earlier origin, and a cache hit or a forced rerun does not relabel it.
* ``grid``: everything else. A ledger written by 0.4.x has no proposals, so it is ``grid`` or ``optuna``.

Labels never change a count: N is still the distinct ``(code_hash, params)`` pairs.
"""
from __future__ import annotations

import pandas as pd

ORIGINS = ("grid", "optuna", "proposed")
ADAPTIVE_ORIGINS = ("optuna", "proposed")


def derive_origin(trials: pd.DataFrame, proposals: pd.DataFrame | None = None) -> pd.Series:
    """``Series`` indexed by ``cache_key`` (order of first appearance) with values from ``ORIGINS``."""
    if trials.empty:
        return pd.Series([], index=pd.Index([], name="cache_key"), dtype=object, name="origin")
    t = trials.sort_values("trial_id", kind="stable")
    keys = pd.Index(t["cache_key"].drop_duplicates(), name="cache_key")
    first_id = t.groupby("cache_key", sort=False)["trial_id"].min()
    ok = t[t["status"] == "ok"]
    newest = t.groupby("cache_key", sort=False).tail(1).set_index("cache_key")["optuna_trial"]
    newest_ok = ok.groupby("cache_key", sort=False).tail(1).set_index("cache_key")["optuna_trial"]
    # a key with an ok row is judged by its newest ok row, else by its newest row
    judged = newest_ok.reindex(keys).where(keys.isin(newest_ok.index), newest.reindex(keys))
    optuna = judged.notna()

    proposed = pd.Series(False, index=keys)
    if proposals is not None and not proposals.empty:
        first = first_id.reindex(keys)
        for basis, configs in zip(proposals["basis"], proposals["configs"], strict=True):
            last = basis.get("last_trial_id") if isinstance(basis, dict) else None
            if isinstance(last, bool) or not isinstance(last, (int, float)):
                continue  # a malformed basis cannot prove anything
            listed = pd.Index([c.get("cache_key") for c in configs if isinstance(c, dict)])
            hit = keys.isin(listed) & (first.to_numpy() > last)
            proposed |= pd.Series(hit, index=keys)

    out = pd.Series("grid", index=keys, dtype=object, name="origin")
    out[proposed] = "proposed"
    out[optuna] = "optuna"
    return out


def n_adaptive(origin: pd.Series) -> int:
    """How many configurations were not plain grid: ``optuna`` plus ``proposed``."""
    return int(origin.isin(ADAPTIVE_ORIGINS).sum())


__all__ = ["ADAPTIVE_ORIGINS", "ORIGINS", "derive_origin", "n_adaptive"]
