"""Cache keys and the trial identity record."""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from .code import code_id as _code_id
from .data import data_id as _data_id
from .params import canonical_params
from .scheme import HASH_SCHEME, PREFIX


@dataclass(frozen=True)
class TrialKey:
    """Everything that identifies one trial: what the ledger stores in its hash columns."""

    scheme: int
    code_id: str
    data_id: str
    params_json: str
    cache_key: str


def cache_key(code_id: str, data_id: str, params: Mapping | str) -> str:
    """``v1-`` + sha256 hex of (code id, data id, canonical params); path-safe, 67 characters.

    ``params`` is a params dict or its already-canonical text (:func:`canonical_params`).
    """
    pj = params if isinstance(params, str) else canonical_params(params)
    h = hashlib.sha256(f"honestsweep\0v{HASH_SCHEME}\0{code_id}\0{data_id}\0{pj}".encode())
    return PREFIX + h.hexdigest()


def trial_key(code_id: str, data_id: str, params: Mapping) -> TrialKey:
    pj = canonical_params(params)
    return TrialKey(HASH_SCHEME, code_id, data_id, pj, cache_key(code_id, data_id, pj))


def trial_identity(fn: Callable, data, params: Mapping, *, depends_on: Iterable[Callable] | None = None,
                   ignore_captures: Iterable[str] = ()) -> TrialKey:
    """Identity of one trial computed from scratch (pure, no I/O); for tooling and tests."""
    return trial_key(_code_id(fn, depends_on, ignore_captures), _data_id(data), params)
