import re

from honestsweep.identity import (
    HASH_SCHEME,
    PREFIX,
    TrialKey,
    cache_key,
    canonical_params,
    trial_identity,
)


def strat(d, k=1):
    return d * k


def test_prefix_and_shapes():
    assert HASH_SCHEME == 1 and PREFIX == "v1-"
    k = cache_key("v1-c", "v1-d", {"a": 1})
    assert re.fullmatch(r"v1-[0-9a-f]{64}", k)  # path-safe: the ledger's key pattern accepts it


def test_accepts_dict_or_canonical_text_and_binds_every_part():
    p = {"a": 1, "b": [1, 2]}
    k = cache_key("v1-c", "v1-d", p)
    assert k == cache_key("v1-c", "v1-d", canonical_params(p))
    assert k != cache_key("v1-c2", "v1-d", p)
    assert k != cache_key("v1-c", "v1-d2", p)
    assert k != cache_key("v1-c", "v1-d", {**p, "a": 2})
    assert cache_key("v1-ab", "v1-c", p) != cache_key("v1-a", "v1-bc", p)  # parts are delimited


def test_trial_identity_is_pure_and_complete():
    import numpy as np
    import pandas as pd

    data = pd.DataFrame({"r": np.arange(5.0)})
    t = trial_identity(strat, data, {"k": 2})
    assert isinstance(t, TrialKey) and t.scheme == 1
    assert t.code_id.startswith("v1-") and t.data_id.startswith("v1-")
    assert t.params_json == '{"k":2}'
    assert t == trial_identity(strat, data.copy(), {"k": 2})
    assert t.cache_key == cache_key(t.code_id, t.data_id, t.params_json)
    assert t.cache_key != trial_identity(strat, data, {"k": 3}).cache_key
