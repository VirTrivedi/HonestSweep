from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping

from .hashing import canonical_params, check_stable_params


def _py(v):
    if hasattr(v, "tolist"):  # numpy scalar or array
        return v.tolist()
    return v


def _values(v):
    if isinstance(v, (str, bytes)) or not hasattr(v, "__iter__") or hasattr(v, "keys"):
        return [v]  # a scalar (or string/dict) is a single value, not an iterable of values
    return list(v)


def expand_grid(grid: Mapping[str, Iterable] | list[dict]) -> list[dict]:
    """Cartesian product of dict values, or pass through an explicit list of param dicts."""
    if isinstance(grid, Mapping):
        keys = sorted(grid)
        combos = itertools.product(*[_values(grid[k]) for k in keys])
        out = [{k: _py(v) for k, v in zip(keys, c)} for c in combos]
    else:
        out = [{k: _py(v) for k, v in p.items()} for p in grid]
    for p in out:
        check_stable_params(p)
    seen, uniq = set(), []
    for p in out:
        s = canonical_params(p)  # the same key cache_key() hashes, so equal configs run once
        if s not in seen:
            seen.add(s)
            uniq.append(p)
    return uniq
