"""Trial identity: what makes two trials "the same trial" (hash scheme v1).

Pure functions, no I/O. ``code_id`` / ``data_id`` / ``cache_key`` strings are prefixed ``v1-``.
See ``docs/ledger-format.md`` for the scheme. Public names: ``HASH_SCHEME``, ``canonical_params``,
``code_id``, ``data_id``, ``cache_key``, ``trial_identity``, ``TrialKey``, ``StrategyIdentity``.
"""
from .code import StrategyIdentity, check_source_files, code_id, strategy_identity
from .data import data_id
from .keys import TrialKey, cache_key, trial_identity, trial_key
from .params import canonical_params, canonical_value
from .scheme import HASH_SCHEME, PREFIX

__all__ = [
    "HASH_SCHEME", "PREFIX", "StrategyIdentity", "TrialKey", "cache_key", "canonical_params",
    "canonical_value", "check_source_files", "code_id", "data_id", "strategy_identity", "trial_identity", "trial_key",
]
