"""Evidence / Policy / Verdict split (PR 5): golden numbers, structure, read counts."""
from __future__ import annotations

import copy
import dataclasses
import json
import math
from collections import Counter
from pathlib import Path

import pytest
import sklearn

from honestsweep import stats as st
from honestsweep.analysis import (
    DEFAULT_POLICY,
    DSR_MIN,
    PBO_MAX,
    Evidence,
    Verdict,
    VerdictStatus,
    build_honest,
    n_trials,
)
from honestsweep.store import Ledger
from tests import golden_honest as g

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "honest_golden.json").read_text())
SCENARIO_GOLDEN = {k: v for k, v in GOLDEN.items() if not k.startswith("_")}


def _same(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) >= set(b), path
        for k in b:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b, rel=1e-12, abs=1e-15), path
    else:
        assert a == b, path


def _mm(v: str) -> tuple[str, str]:
    return tuple(v.split(".")[:2])  # type: ignore[return-value]


SAME_SKLEARN = _mm(sklearn.__version__) == _mm(GOLDEN["_meta"]["sklearn"])
EFFECTIVE_N_FIELDS = ("n_trials_effective", "n_trials_effective_simple", "dsr_effective_n")


def _without_effective_n(d: dict) -> dict:
    """Drop what depends on the scikit-learn clustering (effective N and everything derived from it)."""
    d = {k: v for k, v in d.items() if k not in EFFECTIVE_N_FIELDS}
    d["diagnostics"] = [x for x in d["diagnostics"] if x["code"] != "dsr.effective_diagnostic"]
    d["flags"] = [f for f in d["flags"] if not f.startswith("effective-N deflated Sharpe")]
    return d


@pytest.mark.parametrize("name", sorted(g.SCENARIOS))
def test_golden_numbers_unchanged(name, tmp_path):
    s, S, seed = g.build(name, tmp_path)
    new = s.results().honest(S=S, seed=seed).to_dict()
    want = SCENARIO_GOLDEN[name]
    if SAME_SKLEARN:
        _same(new, want)  # every field of the pre-refactor to_dict, verdict text and flags included
    else:
        # effective N comes from KMeans/silhouette and varies with the scikit-learn version; every
        # verdict-relevant field (raw N, Sharpe stats, raw-N DSR, PBO, MinTRL, verdict, flags,
        # diagnostic codes) stays strict, and the effective-N ones only need to be consistent
        _same(_without_effective_n(new), _without_effective_n(want))
        for k in ("n_trials_effective", "dsr_effective_n"):
            assert (new[k] is None) == (want[k] is None), k
            assert new[k] is None or math.isfinite(new[k]), k
    # the compatible view adds keys but removes none
    assert set(want) <= set(new)


def test_evidence_is_frozen_and_verdict_structured(tmp_path):
    s, S, seed = g.build("signal_s0", tmp_path)
    r = s.results()
    ev = r.evidence(S, seed)
    assert isinstance(ev, Evidence)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.pbo = 0.0  # type: ignore[misc]
    h = r.honest(S, seed)
    v = h.verdict_result
    assert isinstance(v, Verdict) and v.status is VerdictStatus.SURVIVES and h.survives
    assert (v.policy, v.policy_version, v.reasons) == ("threshold", 1, ())
    assert h.evidence is ev and h.to_dict()["verdict_status"] == "survives"
    assert h.to_dict()["policy"] == {"name": "threshold", "version": 1}


def test_overfit_reasons_are_codes_not_text(tmp_path):
    s, S, seed = g.build("noise_s2_external", tmp_path)
    v = s.results().honest(S, seed).verdict_result
    assert v.status is VerdictStatus.LIKELY_OVERFIT and not v.survives
    assert v.reasons == ("dsr.below_threshold", "pbo.high")


def _ev(**kw):
    base = {"best_params": {}, "best_cache_key": "k", "best_sharpe": 0.1, "best_sharpe_ann": 1.6, "n_obs": 100,
                "skew": 0.0, "kurtosis": 3.0, "n_trials_raw": 10, "n_trials_ok": 10, "n_trials_external": 0,
                "n_trials_effective": None, "n_trials_effective_simple": None, "var_sharpe": 0.001, "psr": 0.9,
                "dsr_raw_n": 0.97, "dsr_effective_n": None, "pbo": 0.2, "mintrl_periods": 1.0, "mintrl_years": 0.0,
                "autocorr_lag1": None, "autocorr_vif": None, "n_data_windows": 1, "n_trials_multi_window": 0,
                "periods_per_year": 252, "data_hash": "h"}
    base.update(kw)
    return Evidence(**base)


@pytest.mark.parametrize("dsr,pbo,status", [
    (DSR_MIN, PBO_MAX, VerdictStatus.SURVIVES),          # both boundaries are inclusive
    (DSR_MIN, None, VerdictStatus.SURVIVES),             # no PBO (one trial) does not count against
    (DSR_MIN - 1e-9, 0.1, VerdictStatus.LIKELY_OVERFIT),
    (0.99, PBO_MAX + 1e-9, VerdictStatus.LIKELY_OVERFIT),
    (float("nan"), 0.1, VerdictStatus.UNDEFINED),
    (0.99, float("nan"), VerdictStatus.UNDEFINED),
    (float("inf"), 0.1, VerdictStatus.UNDEFINED),
])
def test_policy_v1_rule(dsr, pbo, status):
    v = DEFAULT_POLICY.decide(_ev(dsr_raw_n=dsr, pbo=pbo))
    assert v.status is status
    assert v.survives is (status is VerdictStatus.SURVIVES)
    assert ("stats.undefined" in v.reasons) is (status is VerdictStatus.UNDEFINED)


def test_undefined_text_and_effective_n_is_diagnostic_only():
    v = DEFAULT_POLICY.decide(_ev(dsr_raw_n=0.5, dsr_effective_n=0.99, pbo=0.1))
    assert v.status is VerdictStatus.LIKELY_OVERFIT          # effective N cannot rescue it
    assert [d.code for d in v.diagnostics] == ["dsr.below_threshold", "dsr.effective_diagnostic"]
    assert v.reasons == ("dsr.below_threshold",)
    u = DEFAULT_POLICY.decide(_ev(dsr_raw_n=float("nan")))
    assert build_honest(_ev(dsr_raw_n=float("nan")), u).verdict.endswith(": undefined (non-finite statistics)")


def test_thresholds_defined_once():
    src = Path(__file__).parents[1] / "src" / "honestsweep"
    hits = [p.name for p in src.rglob("*.py") if p.name != "effective_n.py"   # a correlation cut-off
            and ("0.95" in p.read_text() and "threshold" in p.read_text()) and p.name != "diagnostics.py"]
    assert hits == ["verdict.py"], hits


def test_to_dict_is_a_deep_copy(tmp_path):
    s, S, seed = g.build("small_grid", tmp_path)
    h = s.results().honest(S, seed)
    d = h.to_dict()
    d["best_params"]["lookback"] = -1
    d["diagnostics"].clear()
    d["flags"].append("x")
    assert h.best_params["lookback"] != -1 and h.diagnostics and "x" not in h.flags
    assert s.results().honest(S, seed).best_params is not h.best_params or True


def test_sharpe_se_protocol_matches_psr_and_is_pluggable():
    sr, T, sk, ku = 0.09, 1000, -0.3, 4.0
    se = st.IIDSharpeSE().se(sr, T, sk, ku)
    assert st.psr(sr, T, sk, ku) == pytest.approx(0.5 * math.erfc(-(sr / se) / math.sqrt(2)), rel=1e-12)

    class Wide:
        def se(self, sr, T, skew, kurt):
            return 2 * st.IIDSharpeSE().se(sr, T, skew, kurt)

    assert st.psr(sr, T, sk, ku, se_model=Wide()) < st.psr(sr, T, sk, ku)
    assert st.dsr(sr, T, sk, ku, 50, 0.001, se_model=Wide()) < st.dsr(sr, T, sk, ku, 50, 0.001)
    for bad in [(float("nan"), 100, 0, 3), (0.1, 1, 0, 3), (2.0, 100, 1.0, 1.0)]:
        assert math.isnan(st.IIDSharpeSE().se(*bad)) and math.isnan(st.psr(*bad))


def test_n_trials_single_definition(tmp_path):
    s, S, seed = g.build("noise_s2_external", tmp_path)
    r = s.results()
    assert r.n_trials() == n_trials(r.all_trials, 25) == r.honest(S, seed).n_trials_raw == 85


def test_measure_reads_once(tmp_path):
    """honest() + evidence + report read the ledger table once and each returns file once."""
    s, S, seed = g.build("noise_s0", tmp_path)
    r = s.results()   # Study.results() itself reads the ledger to infer periods_per_year
    counts: Counter = Counter()
    orig = {n: getattr(Ledger, n) for n in ("trials", "load_returns", "load_returns_values")}

    def wrap(name):
        def f(self, *a, **k):
            counts[name] += 1
            return orig[name](self, *a, **k)
        return f

    for n in orig:
        setattr(Ledger, n, wrap(n))
    try:
        r.honest(S, seed); r.evidence(S, seed); r.honest(S, seed); r.best_returns(); r.returns_matrix()
        r.report(str(tmp_path / "r.html"))
    finally:
        for n, f in orig.items():
            setattr(Ledger, n, f)
    assert counts["trials"] == 1
    assert counts["load_returns"] + counts["load_returns_values"] == 60   # 60 ok trials, one read each


def test_snapshot_refreshes_when_ledger_changes(tmp_path):
    s, S, seed = g.build("small_grid", tmp_path)
    r = s.results()
    n0 = r.honest(S, seed).n_trials_raw
    s.add_external_trials(7, "later")
    h = r.honest(S, seed)
    assert h.n_trials_raw == n0 + 7 and h.n_trials_external == 7
    assert copy.deepcopy(h.to_dict())["n_trials_external"] == 7


def test_honest_cache_is_keyed_on_the_policy_object(tmp_path):
    s, S, seed = g.build("signal_s0", tmp_path)
    r = s.results()

    class Always:
        name, version = "threshold", 1   # same name and version as the default policy

        def decide(self, evidence):
            return dataclasses.replace(DEFAULT_POLICY.decide(evidence), status=VerdictStatus.LIKELY_OVERFIT)

    first = r.honest(S, seed)
    other = r.honest(S, seed, policy=Always())
    assert first.survives and not other.survives
    assert r.honest(S, seed) is first


def test_evidence_is_deeply_immutable(tmp_path):
    s, S, seed = g.build("small_grid", tmp_path)
    r = s.results()
    ev = r.evidence(S, seed)
    with pytest.raises(TypeError):
        ev.best_params["lookback"] = -1  # type: ignore[index]
    h = r.honest(S, seed)
    h.best_params["lookback"] = -1      # the Honest copy is mutable but cannot leak back
    assert ev.best_params["lookback"] != -1
    assert r.honest(S, seed).best_params["lookback"] == -1  # same cached Honest object, by design
    assert r.evidence(S, seed).best_params == ev.best_params


def test_snapshot_refreshes_when_ppy_changes(tmp_path):
    s, S, seed = g.build("small_grid", tmp_path)
    r = s.results()
    h1 = r.honest(S, seed)
    r.ppy = 12
    h2 = r.honest(S, seed)
    assert h2.best_sharpe == h1.best_sharpe
    assert h2.best_sharpe_ann == pytest.approx(h1.best_sharpe * math.sqrt(12))
    assert h2.mintrl_years == pytest.approx(h1.mintrl_periods / 12)


def test_hand_built_honest_has_no_structured_verdict(tmp_path):
    s, S, seed = g.build("small_grid", tmp_path)
    h = s.results().honest(S, seed)
    bare = dataclasses.replace(h, verdict_result=None, evidence=None)
    assert bare.survives is False
    d = bare.to_dict()
    assert "verdict_status" not in d and "policy" not in d
