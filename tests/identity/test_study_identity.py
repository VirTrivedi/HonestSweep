"""How Study uses the identity layer: public API, refresh, counting rules, source in the ledger."""
import importlib.util
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.errors import (
    MissingDataError,
    StrategyNotRegisteredError,
    UnstableCaptureError,
    UnstableParamError,
)
from honestsweep.identity import canonical_params
from tests.helpers.subprocess import run_py


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 200)}, index=pd.bdate_range("2020-01-01", periods=200))


def strat(d, k):
    return d["ret"] * k


def flaky(d, k):
    if k == 2:
        raise ValueError("boom")
    return d["ret"] * k


def _load(tmp_path, source, name="f"):
    path = tmp_path / f"mod_{abs(hash(source))}.py"
    path.write_text(textwrap.dedent(source))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def test_public_identity_api(tmp_path, data):
    s = hs.Study("i", data=data, root=tmp_path / "i")
    assert s.code_hash is None and s.strategy_source is None and s.data_hash.startswith("v1-")
    with pytest.raises(StrategyNotRegisteredError):
        s.trial_key({"k": 1})
    s.strategy(strat)
    k = s.trial_key({"k": 1})
    assert k.cache_key.startswith("v1-") and k.code_id == s.code_hash and k.data_id == s.data_hash
    assert k.params_json == '{"k":1}'
    assert s.strategy_source.startswith("def strat(d, k):")
    nodata = hs.Study("n", root=tmp_path / "n")
    nodata.strategy(strat)
    with pytest.raises(MissingDataError):
        nodata.trial_key({"k": 1})
    assert nodata.data_hash is None


def test_registration_fails_early_on_an_unhashable_capture(tmp_path, data):
    def make(o):
        def f(d, k):
            return d["ret"] * len(o) * k
        return f

    s = hs.Study("e", data=data, root=tmp_path / "e")
    with pytest.raises(UnstableCaptureError):
        s.strategy(make(object()))
    assert s.code_hash is None  # nothing was registered
    s.strategy(ignore_captures=["o"])(make(object()))
    assert s.code_hash is not None


def test_run_sees_a_constant_changed_or_a_helper_defined_after_registration(tmp_path, data):
    mod = _load(tmp_path, '''
        import honestsweep as hs

        def make(study):
            @study.strategy
            def f(d, k):
                return d["ret"] * k * SCALE * later(1)

            return f

        SCALE = 1

        def later(x):
            return x
    ''')
    s = hs.Study("r", data=data, root=tmp_path / "r")
    mod.make(s)
    first = s.code_hash
    s.run({"k": [1, 2]}, n_jobs=1, progress=False)
    assert s.code_hash == first and len(s.trials()) == 2
    mod.SCALE = 2  # edit a module constant and run again in the same session
    res = s.run({"k": [1, 2]}, n_jobs=1, progress=False)
    assert s.code_hash != first
    assert len(s.trials()) == 4 and res.honest().n_trials_raw == 4
    assert len(s.ledger.code_versions()) == 2


def test_strategy_source_is_stored_once_per_code_version_and_reset_clears_it(tmp_path, data):
    s = hs.Study("c", data=data, root=tmp_path / "c")
    s.strategy(strat)
    s.run({"k": [1, 2]}, n_jobs=1, progress=False)
    s.run({"k": [3]}, n_jobs=1, progress=False)
    cv = s.ledger.code_versions()
    assert len(cv) == 1 and cv["code_hash"][0] == s.code_hash and "def strat" in cv["source"][0]
    s.reset(confirm=True)
    assert s.ledger.code_versions().empty  # the source does not outlive the history


def test_what_counts_as_a_trial(tmp_path, data):
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(flaky)
    res = s.run({"k": [1, 2, 3]}, n_jobs=1, progress=False)  # k=2 fails: it still counts
    assert res.honest().n_trials_raw == 3
    res = s.run({"k": [1, 2, 3]}, n_jobs=1, progress=False, force=True)  # force never adds
    assert res.honest().n_trials_raw == 3
    res = s.run({"k": [1.0]}, n_jobs=1, progress=False)  # 1 and 1.0 are different trials
    assert res.honest().n_trials_raw == 4


def test_unstable_param_stops_the_sweep_before_any_trial(tmp_path, data):
    class Plain:
        pass

    s = hs.Study("p", data=data, root=tmp_path / "p")
    s.strategy(lambda d, model: d["ret"])
    with pytest.raises(UnstableParamError, match="param 'model'"):
        s.run({"model": [Plain()]}, n_jobs=1, progress=False)
    assert len(s.trials()) == 0


def test_second_process_hits_the_cache_whatever_the_hash_seed(tmp_path):
    script = tmp_path / "sweep.py"
    script.write_text(textwrap.dedent(f"""
        import numpy as np, pandas as pd, honestsweep as hs
        data = pd.DataFrame({{"ret": np.random.default_rng(0).normal(0, .01, 60)}},
                            index=pd.bdate_range("2020-01-01", periods=60))
        s = hs.Study("t", data=data, root={str(tmp_path / "study")!r})
        @s.strategy
        def strat(d, syms, k):
            return d["ret"] * k
        s.run({{"syms": [{{"b", "a"}}, {{"x", "y", "z"}}], "k": [1, 2]}}, n_jobs=1, progress=False)
        print(len(s.trials()), s.code_hash, s.data_hash)
    """))
    outs = [run_py(script, check=True, cwd=tmp_path, PYTHONHASHSEED=seed).stdout.strip().splitlines()[-1]
            for seed in (1, 99)]
    assert outs[0].split()[0] == "4" and outs[0] == outs[1]  # no phantom trials, same ids


def test_canonical_params_is_what_the_ledger_stores(tmp_path, data):
    s = hs.Study("l", data=data, root=tmp_path / "l")
    s.strategy(strat)
    s.run({"k": [1, 2]}, n_jobs=1, progress=False)
    assert list(s.trials()["params"]) == [canonical_params({"k": 1}), canonical_params({"k": 2})]
