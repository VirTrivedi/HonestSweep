"""Results.suggest() (0.5.0 B1): the selection rule, its edge cases, the number freeze (R1-R5, R7) and wording.
Unit tests build a Snapshot from constructed trial rows (helpers from test_robustness); the rest go through Results."""
from __future__ import annotations

import json
import math
import os
import random
import sys
import threading

import pytest

import honestsweep as hs
from honestsweep import diagnostics as dg
from honestsweep.analysis import Suggestion, compute_robustness, compute_suggestion
from honestsweep.analysis import suggest as sg
from honestsweep.analysis.verdict import Verdict, VerdictStatus
from honestsweep.errors import NoSuccessfulTrialsError, UsageError
from honestsweep.results import Results
from tests import golden_honest as g
from tests.helpers.subprocess import run_py
from tests.test_robustness import SEVEN, bowl, grid, make

LIKELY = Verdict(VerdictStatus.LIKELY_OVERFIT, ("dsr.below_threshold",), "threshold", 1)
SURVIVES = Verdict(VerdictStatus.SURVIVES, (), "threshold", 1)
UNDEFINED = Verdict(VerdictStatus.UNDEFINED, ("stats.undefined",), "threshold", 1)


class Ev:
    """The three numbers suggest() reads from Evidence."""

    def __init__(self, n=49, eff=None, ext=0):
        self.n_trials_raw, self.n_trials_effective, self.n_trials_external = n, eff, ext


def suggest(snap, verdict=LIKELY, ev=None, **kw) -> Suggestion:
    return compute_suggestion(snap, ev or Ev(), verdict, **kw)


def codes(s: Suggestion) -> list[str]:
    return [d.code for d in s.diagnostics]


def broad_bowl_with_spike(x, y):
    """A broad bowl peaking at (3, 3) with one narrow spike at (5, 1) that is higher than the centre."""
    if (x, y) == (5, 1):
        return 0.090
    return 0.080 - 0.001 * ((x - 3) ** 2 + (y - 3) ** 2)


# ---------------------------------------------------------------- the rule: plateau vs spike
def test_bowl_pick_is_the_centre_and_the_argmax():
    s = suggest(make(grid(SEVEN, bowl)))
    assert dict(s.params) == {"x": 3, "y": 3} and s.is_argmax and s.mode == "lattice"
    assert s.rank_by_sharpe == 1 and s.retention_of_best == pytest.approx(1.0)
    assert dict(s.steps_from_best) == {"x": 0, "y": 0} and s.n_neighbours == 4
    assert s.smoothed_sharpe_ann == pytest.approx(math.fsum([0.1, 0.099, 0.099, 0.099, 0.099]) / 5 * math.sqrt(252))


def test_a_spike_higher_than_the_plateau_centre_is_not_picked():
    s = suggest(make(grid(SEVEN, broad_bowl_with_spike)))
    assert dict(s.params) == {"x": 3, "y": 3} and not s.is_argmax
    assert s.rank_by_sharpe == 2
    assert dict(s.steps_from_best) == {"x": -2, "y": 2}                  # the argmax is (5, 1)
    assert s.retention_of_best == pytest.approx(0.08 / 0.09)
    assert s.sharpe_ann < max(0.09 * math.sqrt(252), 0) and s.smoothed_sharpe_ann < s.sharpe_ann
    assert any("not the highest-Sharpe configuration" in r and "passed over" in r for r in s.reasons)


def test_worked_example_of_the_rule_in_one_dimension():
    """The example in the PR body: plateau 0.08 around x = 2..4 and a lone spike 0.09 at x = 6 (neighbour 0.01)."""
    v = [0.02, 0.07, 0.08, 0.08, 0.08, 0.01, 0.09]
    snap = make([{"params": {"x": i}, "sharpe": val} for i, val in enumerate(v)])
    s = suggest(snap)
    assert s.mode == "lattice" and dict(s.params) == {"x": 3} and not s.is_argmax
    r = math.sqrt(252)
    assert s.smoothed_sharpe_ann == pytest.approx((0.08 * 3) / 3 * r)        # x = 2, 3, 4
    assert s.n_neighbours == 2 and dict(s.steps_from_best) == {"x": -3}
    assert suggest(snap, min_coverage=1.0).n_neighbours == 2                  # the interior cell has all its slots


def test_max_sharpe_loss_bounds_what_is_given_up_and_none_removes_the_bound():
    v = [0.02, 0.05, 0.08, 0.08, 0.08, 0.01, 0.12]      # plateau 0.08 is 67 percent of the lone edge spike 0.12
    snap = make([{"params": {"x": i}, "sharpe": val} for i, val in enumerate(v)])
    bounded = suggest(snap)                              # default 0.25: the plateau is out, only the edge spike qualifies
    assert dict(bounded.params) == {"x": 6} and bounded.is_argmax and "suggest.is_edge" in codes(bounded)
    free = suggest(snap, max_sharpe_loss=None)
    assert dict(free.params) == {"x": 3} and free.retention_of_best == pytest.approx(0.08 / 0.12)
    assert suggest(snap, max_sharpe_loss=0.5).params == free.params
    assert suggest(snap, max_sharpe_loss=0.5).options["max_sharpe_loss"] == 0.5


def test_reasons_and_low_coverage_tell_the_truth_when_the_loss_bound_sets_the_best_region_aside():
    v = [0.02, 0.05, 0.08, 0.08, 0.08, 0.01, 0.12]
    snap = make([{"params": {"x": i}, "sharpe": val} for i, val in enumerate(v)])
    s = suggest(snap)                                                         # the plateau's mean 0.08 is set aside
    assert dict(s.params) == {"x": 6}
    assert "highest mean annualised Sharpe among those whose own Sharpe is within 25 percent" in s.reasons[0]
    assert "Centre of the region where the mean annualised Sharpe is highest" not in s.reasons[0]
    aside = next(r for r in s.reasons if "was set aside" in r)
    assert "{'x': 3}" in aside and "75 percent" in aside and "max_sharpe_loss=None" in aside and "0.08" in aside or "1.27" in aside
    assert "suggest.low_coverage" not in codes(s)                             # 7 configurations had enough neighbours
    free = suggest(snap, max_sharpe_loss=None)
    assert "Centre of the region where the mean annualised Sharpe is highest" in free.reasons[0]
    assert not any("was set aside" in r for r in free.reasons)


def test_low_coverage_counts_covered_configurations_before_the_bound():
    spike = suggest(make(grid(SEVEN, lambda x, y: 0.2 if (x, y) == (3, 3) else 0.02)))
    assert "suggest.low_coverage" not in codes(spike)                           # all 49 have full coverage
    board = [r for r in grid(SEVEN, bowl) if (r["params"]["x"] + r["params"]["y"]) % 2 == 0]   # no axial neighbours at all
    none_covered = suggest(make(board))
    d = next(d for d in none_covered.diagnostics if d.code == "suggest.low_coverage")
    assert d.details["n_covered"] == 0 and none_covered.is_argmax and none_covered.n_neighbours == 0
    assert "no configuration has at least 0.5" in d.details["reason"]
    one = suggest(make([*board, {"params": {"x": 3, "y": 2}, "sharpe": 0.095}]))   # one cell with all four neighbours
    d1 = next(d for d in one.diagnostics if d.code == "suggest.low_coverage")
    assert d1.details["n_covered"] == 1 and dict(one.params) == {"x": 3, "y": 2} and one.n_neighbours == 4
    bounded = suggest(make([*board, {"params": {"x": 3, "y": 2}, "sharpe": 0.05}]))   # covered, but 50 percent of the best
    d2 = next(d for d in bounded.diagnostics if d.code == "suggest.low_coverage")
    assert d2.details["n_covered"] == 1 and bounded.is_argmax and "own Sharpe within 0.25" in d2.details["reason"]


def test_fallback_wording_names_the_scope_not_everything_that_was_run():
    s = suggest(make([{"params": {"m": m}, "sharpe": 0.01 * (i + 1)} for i, m in enumerate("ab")]))
    assert "in this scope" in s.reasons[0] and "among those that were run" not in " ".join(s.reasons)


def test_a_tall_enough_spike_still_wins_the_neighbourhood_mean():
    """Known limit (documented): a mean over a small window can be dominated by one tall cell."""
    s = suggest(make(grid(SEVEN, lambda x, y: 0.2 if (x, y) == (3, 3) else 0.02)))
    assert dict(s.params) == {"x": 3, "y": 3} and s.is_argmax


def test_min_coverage_removes_candidates_with_missing_neighbours():
    rows = grid(SEVEN, bowl)
    rows = [r for r in rows if r["params"] not in ({"x": 2, "y": 3}, {"x": 3, "y": 2}, {"x": 4, "y": 3})]   # best keeps 1 of 4
    lenient = suggest(make(rows), min_coverage=0.25)
    assert dict(lenient.params) == {"x": 3, "y": 3} and lenient.n_neighbours == 1
    strict = suggest(make(rows))                          # 0.5: the best has 1 of 4 slots, so it cannot be smoothed
    assert dict(strict.params) != {"x": 3, "y": 3} and strict.n_neighbours >= 2 and not strict.is_argmax


# ---------------------------------------------------------------- ties, determinism, idempotence
def test_flat_surface_tie_goes_to_the_smallest_cache_key_and_is_order_independent():
    rows = grid(SEVEN, lambda x, y: 0.05)
    snap = make(rows)
    s = suggest(snap)
    cands = snap.ok["cache_key"].tolist()
    assert s.cache_key == min(cands)
    for seed in range(5):
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        t = suggest(make(shuffled))
        assert t.cache_key == s.cache_key and dict(t.params) == dict(s.params)


@pytest.mark.parametrize("seed", range(4))
def test_flat_ties_are_not_decided_by_float_noise(seed):
    """Corner, edge and interior cells average 3, 4 and 5 equal values; fsum(n * a) / n is not always a, so the
    tie must be judged on 12 digits. Many flat levels, the winner is always the smallest cache key."""
    rng = random.Random(seed)
    for _ in range(50):
        level = rng.uniform(-0.05, 0.12)
        snap = make(grid(SEVEN, lambda x, y, v=level: v))
        assert suggest(snap, max_sharpe_loss=None).cache_key == min(snap.ok["cache_key"]), level


def test_tie_on_smoothed_mean_goes_to_the_higher_own_sharpe():
    # x = 1 and x = 2 have the same 3-cell mean; x = 2 has the higher own Sharpe
    v = [0.03, 0.02, 0.04, 0.03, 0.0, 0.0, 0.0]
    snap = make([{"params": {"x": i}, "sharpe": val} for i, val in enumerate(v)])
    s = suggest(snap, max_sharpe_loss=None)
    means = {i: (v[i - 1] + v[i] + v[i + 1]) / 3 for i in range(1, 6)}
    top = max(means.values())
    tied = [i for i, m in means.items() if abs(m - top) < 1e-12]
    assert len(tied) >= 2 and dict(s.params)["x"] == max(tied, key=lambda i: (v[i], -i))


def test_trial_id_breaks_the_last_tie_when_the_table_has_it():
    snap = make(grid(SEVEN, lambda x, y: 0.05))
    ids = {k: i for i, k in enumerate(sorted(snap.ok["cache_key"], reverse=True))}     # the largest key gets id 0
    for df in (snap.trials, snap.all_trials):
        df["trial_id"] = df["cache_key"].map(ids)
    s = suggest(snap)
    assert s.cache_key == max(snap.ok["cache_key"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pick_and_reasons_are_invariant_to_row_order(seed):
    rows = grid(SEVEN, broad_bowl_with_spike)
    base = suggest(make(rows))
    shuffled = rows[:]
    random.Random(seed).shuffle(shuffled)
    assert suggest(make(shuffled)).to_dict() == base.to_dict()         # a unique argmax: the whole result is the same


def test_idempotent_and_memoised_on_the_snapshot_by_options():
    snap = make(grid(SEVEN, bowl))
    a = suggest(snap)
    assert suggest(snap) is a and suggest(snap).to_dict() == a.to_dict()
    assert suggest(snap, min_coverage=0.25) is not a
    assert suggest(snap, neighbourhood="full") is not a
    assert suggest(snap, include_adaptive=True) is not a
    assert suggest(snap, S=8) is not a and suggest(snap, seed=1) is not a


def test_computed_once_across_threads(monkeypatch):
    calls = []
    real = sg._build

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(sg, "_build", counting)
    snap = make(grid(SEVEN, bowl))
    out, barrier = [], threading.Barrier(8)

    def work():
        barrier.wait()
        out.append(suggest(snap))

    ts = [threading.Thread(target=work) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(calls) == 1 and all(o is out[0] for o in out)


# ---------------------------------------------------------------- modes and kinds
def test_categorical_only_and_too_few_trials_return_the_argmax_with_low_coverage():
    cat = suggest(make([{"params": {"m": m}, "sharpe": 0.01 * (i + 1)} for i, m in enumerate("ab")]))
    assert cat.mode == "none" and cat.is_argmax and dict(cat.params) == {"m": "b"}
    assert "suggest.low_coverage" in codes(cat) and "robust.not_applicable" in codes(cat)
    assert cat.n_neighbours == 0 and cat.smoothed_sharpe_ann == cat.sharpe_ann
    assert any("no smoothing was possible" in r or "no parameter neighbourhood" in r for r in cat.reasons)
    few = suggest(make([{"params": {"x": i}, "sharpe": 0.01 * i} for i in range(5)]))
    assert few.mode == "none" and few.is_argmax and dict(few.params) == {"x": 4}


def test_single_ok_trial():
    s = suggest(make([{"params": {"x": 1}, "sharpe": 0.05}]))
    assert s.is_argmax and s.rank_by_sharpe == 1 and s.mode == "none" and s.n_neighbours == 0


def test_categorical_level_is_held_at_the_candidates_own_value():
    rows = [{"params": {"x": x, "m": m}, "sharpe": (0.05 if m == "a" else 0.02) - 0.001 * (x - 3) ** 2}
            for m in ("a", "b") for x in range(7)]
    s = suggest(make(rows))
    assert dict(s.params) == {"x": 3, "m": "a"} and s.is_argmax and s.n_neighbours == 2
    assert dict(s.steps_from_best) == {"x": 0}               # a categorical axis has no step count


def test_no_lattice_scatter_mode_picks_a_run_config_and_is_deterministic():
    rng = random.Random(3)
    rows = []
    for _ in range(60):
        x, y = rng.uniform(0, 1), rng.uniform(0, 1)
        rows.append({"params": {"x": round(x, 6), "y": round(y, 6)}, "sharpe": 0.1 - 0.05 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)})
    snap = make(rows)
    s = suggest(snap)
    assert s.mode == "scatter" and s.cache_key in set(snap.ok["cache_key"])
    assert s.n_neighbours == 4                                  # k = max(4, 2d) = 4
    assert abs(s.params["x"] - 0.5) < 0.4 and abs(s.params["y"] - 0.5) < 0.4
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    assert suggest(make(shuffled)).to_dict() == s.to_dict()
    assert suggest(snap).mode == "scatter"


def test_scatter_sparse_gives_low_coverage_fallback_not_an_error():
    rng = random.Random(5)
    rows = [{"params": {"x": rng.uniform(0, 1), "y": rng.uniform(0, 1)}, "sharpe": rng.uniform(0, 0.1)} for _ in range(7)]
    s = suggest(make(rows), min_coverage=1.0)
    assert s.mode == "scatter" and s.n_neighbours in (0, 4) and s.cache_key
    assert s.is_argmax or s.n_neighbours == 4


def test_nan_and_failed_neighbours_are_missing_not_imputed():
    rows = grid(SEVEN, bowl)
    for r in rows:
        if r["params"] == {"x": 3, "y": 2}:
            r["sharpe"] = float("nan")
        if r["params"] == {"x": 2, "y": 3}:
            r["status"] = "failed"
    s = suggest(make(rows))
    assert dict(s.params) == {"x": 3, "y": 3} and s.n_neighbours == 2
    assert s.smoothed_sharpe_ann == pytest.approx(math.fsum([0.1, 0.099, 0.099]) / 3 * math.sqrt(252))


def test_edge_pick_is_flagged_and_the_argmax_on_the_edge_is_allowed():
    s = suggest(make(grid(SEVEN, lambda x, y: 0.1 - 0.001 * ((x - 0) ** 2 + (y - 3) ** 2))))
    assert "suggest.is_edge" in codes(s)
    assert next(d for d in s.diagnostics if d.code == "suggest.is_edge").details["axes"] == ["x"]


def test_best_sharpe_not_positive_still_picks_and_has_no_retention():
    s = suggest(make(grid(SEVEN, lambda x, y: -0.05 - 0.001 * ((x - 3) ** 2 + (y - 3) ** 2))))
    assert s.retention_of_best is None and dict(s.params) == {"x": 3, "y": 3} and "suggest.sweep_not_surviving" in codes(s)
    assert any("not positive" in r for r in s.reasons)


# ---------------------------------------------------------------- verdicts and failures
@pytest.mark.parametrize("verdict, present", [(SURVIVES, False), (LIKELY, True), (UNDEFINED, True)])
def test_sweep_not_surviving_is_a_caution_and_never_an_error(verdict, present):
    s = suggest(make(grid(SEVEN, bowl)), verdict=verdict, ev=Ev(n=300))
    assert ("suggest.sweep_not_surviving" in codes(s)) is present
    assert s.sweep_verdict is verdict and s.selected_from_n == 300
    if present:
        d = next(d for d in s.diagnostics if d.code == "suggest.sweep_not_surviving")
        assert d.severity == "caution" and d.details["selected_from_n"] == 300
    assert any("does not survive deflation" in r for r in s.reasons) is present


def test_no_ok_trial_and_all_nan_raise_no_successful_trials():
    bad = make([{"params": {"x": i}, "sharpe": 0.01, "status": "failed"} for i in range(8)])
    with pytest.raises(NoSuccessfulTrialsError):
        suggest(bad)
    nan = make([{"params": {"x": i}, "sharpe": float("nan")} for i in range(8)])
    with pytest.raises(NoSuccessfulTrialsError):
        suggest(nan)


@pytest.mark.parametrize("kw", [{"min_coverage": -0.1}, {"min_coverage": 1.5}, {"min_coverage": True},
                                {"min_coverage": "a"}, {"max_sharpe_loss": 2}, {"max_sharpe_loss": -1},
                                {"max_sharpe_loss": True}, {"neighbourhood": "diag"}])
def test_bad_options_are_a_usage_error(kw):
    with pytest.raises(UsageError):
        suggest(make(grid(SEVEN, bowl)), **kw)


# ---------------------------------------------------------------- adaptive rows
def test_adaptive_rows_follow_include_adaptive_semantics_of_robustness():
    rows = grid(SEVEN, bowl)
    for r in rows:
        if r["params"] == {"x": 3, "y": 3}:
            r["optuna"] = 7                               # the overall best was chosen adaptively
    snap = make(rows)
    out = suggest(snap)
    assert dict(out.params) != {"x": 3, "y": 3} and "robust.adaptive" not in codes(out)
    assert any("was chosen adaptively (include_adaptive=False) and is outside this scope" in r for r in out.reasons)
    assert not any("among those that were run" in r for r in out.reasons)
    inc = suggest(snap, include_adaptive=True)
    assert dict(inc.params) == {"x": 3, "y": 3} and "robust.adaptive" in codes(inc)
    assert inc.options["include_adaptive"] is True


def test_an_off_lattice_overall_best_is_named_as_such_not_as_adaptive():
    rows = grid(SEVEN, bowl)
    rows.append({"params": {"x": {"$f": "inf"}, "y": 3}, "sharpe": 0.2})        # the overall best, off the lattice
    s = suggest(make(rows))
    text = " ".join(s.reasons)
    assert "off the parameter lattice" in text and "chosen adaptively" not in text
    assert dict(s.params) == {"x": 3, "y": 3}


def test_other_code_versions_are_out_of_scope_and_reported():
    rows = grid(SEVEN, bowl) + [{**r, "code": "c2", "sharpe": r["sharpe"] * 0.5} for r in grid(SEVEN, bowl)]
    s = suggest(make(rows))
    assert "robust.scope" in codes(s)


# ---------------------------------------------------------------- the object
def test_suggestion_is_frozen_has_no_statistics_of_its_own_and_is_json_ready():
    s = suggest(make(grid(SEVEN, bowl)), ev=Ev(n=49, eff=12.5))
    assert Suggestion.independent is False and s.independent is False
    for name in ("psr", "dsr", "dsr_raw_n", "survives", "pbo", "verdict"):
        assert not hasattr(s, name)
    with pytest.raises(AttributeError):
        s.cache_key = "x"                                 # type: ignore[misc]
    with pytest.raises(TypeError):
        s.params["x"] = 1                                 # type: ignore[index]
    d = s.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["independent"] is False and d["in_sample"] is True and d["selected_from_n_effective"] == 12.5
    assert d["sweep_verdict"] == LIKELY.to_dict() and d["options"]["min_coverage"] == 0.5
    assert set(d["steps_from_best"]) == {"x", "y"}


def test_wording_is_a_selection_not_a_validation():
    s = suggest(make(grid(SEVEN, broad_bowl_with_spike)), ev=Ev(n=240))
    text = "\n".join([str(s), repr(s), *s.reasons, Suggestion.__doc__ or "", sg.__doc__ or ""]).lower()
    for word in ("recommend", "validated", "verified", "proven", "safe to trade"):
        assert word not in text, word
    assert "in-sample" in str(s) and "selected from N = 240" in str(s) and "not an independent result" in str(s)
    assert "in-sample" in repr(s) and "selected_from_n=240" in repr(s) and "independent=False" in repr(s)
    assert "selected from N = 240 trials; not an independent result" in s.reasons[0]
    assert "counts every trial" in " ".join(s.reasons)


def test_suggest_does_not_change_the_robustness_result():
    snap = make(grid(SEVEN, bowl))
    before = compute_robustness(snap).to_dict()
    suggest(snap)
    assert compute_robustness(snap).to_dict() == before


def test_diagnostic_builders_and_codes():
    assert dg.CODES["suggest.sweep_not_surviving"][0] == "caution"
    assert dg.CODES["suggest.is_edge"][0] == "info" and dg.CODES["suggest.low_coverage"][0] == "info"
    assert dg.suggest_low_coverage(0, "why").details == {"n_covered": 0, "reason": "why"}


# ---------------------------------------------------------------- through Results on real studies
@pytest.fixture(scope="module")
def studies(tmp_path_factory):
    root = tmp_path_factory.mktemp("sug")
    built = {name: g.build(name, root) for name in ("noise_s0", "noise_s2_external", "signal_s0", "small_grid", "tiny_grid")}
    yield built
    for study, *_ in built.values():
        study.ledger.close()


def test_results_suggest_on_real_sweeps_is_a_run_config_with_the_sweeps_verdict(studies):
    for name in ("noise_s0", "signal_s0", "small_grid"):
        study, S, hseed = studies[name]
        res = study.results()
        s = res.suggest(S=S, seed=hseed)
        h = res.honest(S=S, seed=hseed)
        assert s.sweep_verdict is h.verdict_result and s.sweep_verdict.status.value == h.to_dict()["verdict_status"]
        assert s.selected_from_n == res.n_trials() == h.n_trials_raw
        assert s.selected_from_n_effective == h.n_trials_effective
        assert s.cache_key in set(res.ok()["cache_key"])                        # R7: observed, in the ledger
        row = res.ok().set_index("cache_key").loc[s.cache_key]
        assert s.sharpe_ann == pytest.approx(row["sharpe"] * math.sqrt(res.ppy))
        assert dict(s.params) == json.loads(row["params"])
        assert res.suggest(S=S, seed=hseed) is s
        assert ("suggest.sweep_not_surviving" in codes(s)) is (not h.survives)
        assert s.independent is False


def test_selected_from_n_includes_external_trials(studies):
    study, S, hseed = studies["noise_s2_external"]
    res = study.results()
    s = res.suggest(S=S, seed=hseed)
    assert s.selected_from_n == res.n_trials() == res.honest(S=S, seed=hseed).n_trials_raw
    assert s.selected_from_n >= 25 + 60


def test_overfit_sweep_returns_the_pick_with_the_caution_and_does_not_raise(studies):
    study, *_ = studies["noise_s0"]
    res = study.results()
    assert not res.honest().survives
    s = res.suggest()
    assert "suggest.sweep_not_surviving" in codes(s) and s.cache_key


def test_results_suggest_on_an_empty_study_raises_no_successful_trials(tmp_path):
    s = hs.Study("empty", data=g.noise(0), root=tmp_path / "e")
    s.strategy(g.lag_momentum)
    with pytest.raises(NoSuccessfulTrialsError):
        Results(s, 252).suggest()
    s.ledger.close()


def test_suggest_is_dropped_when_the_ledger_changes(tmp_path):
    s = hs.Study("chg", data=g.noise(0), root=tmp_path / "chg")
    s.strategy(g.lag_momentum)
    s.run({"lookback": [3, 5, 8, 10], "lag": [1, 2, 3]}, n_jobs=1, progress=False)
    a = s.results().suggest()
    s.run({"lookback": [15, 20], "lag": [1, 2, 3]}, n_jobs=1, progress=False)
    b = s.results().suggest()
    assert b is not a and b.selected_from_n == a.selected_from_n + 6
    s.ledger.close()


@pytest.mark.parametrize("name", ["noise_s0", "signal_s0", "small_grid", "short_series", "noise_s2_external"])
def test_number_freeze_suggest_changes_no_number_no_row(name, tmp_path):
    """R1-R5: honest().to_dict(), evidence, verdict, N and the ledger are identical before, after and in either order."""
    s0, S, hseed = g.build(name, tmp_path / "a")
    baseline = s0.results().honest(S=S, seed=hseed).to_dict()
    ev0 = s0.results().evidence(S=S, seed=hseed)
    s0.ledger.close()

    s1, *_ = g.build(name, tmp_path / "b")
    sig = (s1.ledger.signature(), s1.ledger.count_rows(), s1.ledger.count_trials(), s1.ledger.external_total())
    res = s1.results()
    res.suggest(S=S, seed=hseed)                                       # suggest() before honest()
    res.suggest(S=S, seed=hseed, neighbourhood="full", include_adaptive=True, min_coverage=0.0, max_sharpe_loss=None)
    h = res.honest(S=S, seed=hseed)
    assert h.to_dict() == baseline and json.dumps(h.to_dict(), sort_keys=True, default=float) == \
        json.dumps(baseline, sort_keys=True, default=float)
    assert res.evidence(S=S, seed=hseed).n_trials_raw == ev0.n_trials_raw == res.n_trials()
    assert not [d for d in h.diagnostics if d.code.startswith(("suggest.", "robust."))]
    assert (s1.ledger.signature(), s1.ledger.count_rows(), s1.ledger.count_trials(), s1.ledger.external_total()) == sig
    assert s1.results().honest(S=S, seed=hseed).to_dict() == baseline
    s1.ledger.close()


def test_number_freeze_evidence_fields_are_equal(tmp_path):
    a, S, hseed = g.build("signal_s0", tmp_path / "a")
    ev_a = a.results().evidence(S=S, seed=hseed)
    b, *_ = g.build("signal_s0", tmp_path / "b")
    res = b.results()
    res.suggest(S=S, seed=hseed)
    ev_b = res.evidence(S=S, seed=hseed)
    for f in ("best_params", "best_cache_key", "best_sharpe", "n_trials_raw", "n_trials_ok", "n_trials_effective",
              "var_sharpe", "psr", "dsr_raw_n", "dsr_effective_n", "pbo", "mintrl_periods", "diagnostics"):
        assert getattr(ev_a, f) == getattr(ev_b, f), f
    a.ledger.close()
    b.ledger.close()


def test_suggest_does_not_read_returns_files_into_the_snapshot(tmp_path):
    s, S, hseed = g.build("signal_s0", tmp_path)
    res = s.results()
    snap = res.snapshot()
    res.suggest(S=S, seed=hseed)
    mat = snap.matrix()
    assert mat.shape[1] == len(snap.ok)
    s.ledger.close()


@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="POSIX chmod, not root")
def test_suggest_works_on_a_read_only_ledger_and_writes_nothing(tmp_path):
    s, S, hseed = g.build("small_grid", tmp_path)
    root = s.ledger.root
    expected = s.results().suggest(S=S, seed=hseed).to_dict()
    s.ledger.close()
    paths = [root, root / "returns"]
    for p in paths:
        p.chmod(0o500)
    (root / "ledger.sqlite").chmod(0o400)
    try:
        ro = hs.Study.open("small_grid", data=g.noise(4), root=root)
        ro.strategy(g.lag_momentum)
        assert ro.ledger.readonly
        before = (ro.ledger.signature(), ro.ledger.count_rows())
        got = ro.results().suggest(S=S, seed=hseed)
        assert got.to_dict() == expected
        assert (ro.ledger.signature(), ro.ledger.count_rows()) == before
        ro.ledger.close()
    finally:
        for p in paths:
            p.chmod(0o700)
        (root / "ledger.sqlite").chmod(0o600)


def test_suggest_on_a_real_optuna_style_and_proposed_ledger_keeps_origin_semantics(tmp_path):
    s = hs.Study("prop", data=g.noise(0), root=tmp_path / "prop")
    s.strategy(g.lag_momentum)
    s.run({"lookback": [3, 5, 8, 10, 15], "lag": [1, 2, 3]}, n_jobs=1, progress=False)
    res = s.results()
    base = res.suggest()
    keys = [k for k in s.ledger.trials()["cache_key"] if k != base.cache_key][:3]
    s.ledger.add_proposal("refine", {"last_trial_id": 0}, [{"cache_key": k, "params": {}, "reason": "t"} for k in keys])
    s2 = s.results().suggest()
    assert s2.selected_from_n == base.selected_from_n               # labelling a row adaptive never changes N
    assert s2.cache_key not in keys
    assert s.results().suggest(include_adaptive=True).options["include_adaptive"] is True
    s.ledger.close()


# ---------------------------------------------------------------- imports stay light
def test_suggest_does_not_load_sklearn_or_scipy_stats():
    code = (
        "import sys, json, pandas as pd, honestsweep as hs\n"
        "from honestsweep.analysis import Snapshot, compute_suggestion\n"
        "from honestsweep.analysis.verdict import Verdict, VerdictStatus\n"
        "rows = [{'cache_key': f'k{x}{y}', 'params': json.dumps({'x': x, 'y': y}), 'code_hash': 'c', 'data_hash': 'd',"
        " 'status': 'ok', 'sharpe': 0.1 - 0.001 * ((x - 3) ** 2 + (y - 3) ** 2), 'n_obs': 100} for x in range(7) for y in range(7)]\n"
        "df = pd.DataFrame(rows)\n"
        "snap = Snapshot(all_trials=df, trials=df, n_external=0, ppy=252, data_hash='d')\n"
        "class E: n_trials_raw = 49; n_trials_effective = None; n_trials_external = 0\n"
        "s = compute_suggestion(snap, E, Verdict(VerdictStatus.SURVIVES, (), 'threshold', 1))\n"
        "print('PICK', s.params['x'], s.params['y'], [m for m in ('sklearn', 'scipy.stats', 'plotly') if m in sys.modules])\n")
    r = run_py("-c", code)
    assert r.returncode == 0, r.stderr
    assert "PICK 3 3 []" in r.stdout


# ---------------------------------------------------------------- docs
DOCS = __import__("pathlib").Path(__file__).resolve().parents[1] / "docs"


def _section(text: str, heading: str) -> str:
    i = text.index(heading)
    j = text.find("\n## ", i + 5)
    return text[i:j if j > 0 else len(text)]


def test_docs_state_the_rule_the_worked_example_and_the_limits():
    stats = _section((DOCS / "statistics.md").read_text(encoding="utf-8"), "## Suggest: a selection among trials already run")
    for needle in ("min_coverage", "max_sharpe_loss", "lower\n   `trial_id`", "Worked example", "in-sample",
                   "no PSR, DSR or verdict of its own", "choice the library cannot count",
                   "suggest.sweep_not_surviving", "suggest.is_edge", "suggest.low_coverage"):
        assert needle in stats, needle
    interp = _section((DOCS / "interpreting.md").read_text(encoding="utf-8"), "## Reading a suggestion")
    assert "not as a result" in interp and "new data" in interp and "sweep's verdict" in interp
    for text in (stats, interp):
        for word in ("recommended", "validated", "verified"):
            assert word not in text.lower(), word


def test_docs_example_in_statistics_is_what_the_code_computes():
    v = [0.02, 0.07, 0.08, 0.08, 0.08, 0.01, 0.09]
    s = suggest(make([{"params": {"x": i}, "sharpe": val} for i, val in enumerate(v)]))
    assert dict(s.params) == {"x": 3} and s.rank_by_sharpe == 2 and not s.is_argmax
    assert round(s.retention_of_best, 2) == 0.89 and dict(s.steps_from_best) == {"x": -3}


# ---------------------------------------------------------------- a 0.4.0 ledger, and a ledger that moves under the call
def test_suggest_on_the_040_fixture_changes_neither_counts_nor_signature_nor_tables(tmp_path, monkeypatch):
    import shutil
    import sqlite3
    from pathlib import Path

    from honestsweep import cli

    shutil.copytree(Path(__file__).parent / "fixtures" / "ledger_040" / "study", tmp_path / "study")
    s = hs.Study.open("study", root=tmp_path / "study")
    t = s.trials()
    latest = t[t.status == "ok"].iloc[-1]["data_hash"]
    res = Results(s, cli._ledger_ppy(s), data_hash=latest)
    before = (s.ledger.signature(), s.ledger.count_rows(), s.ledger.count_trials(), s.ledger.external_total())
    tables = lambda: {r[0] for r in sqlite3.connect(tmp_path / "study" / "ledger.sqlite").execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    names = tables()
    h = res.honest().to_dict()
    sug = res.suggest()
    assert sug.selected_from_n == res.n_trials() == h["n_trials_raw"] and sug.cache_key
    assert res.honest().to_dict() == h
    assert (s.ledger.signature(), s.ledger.count_rows(), s.ledger.count_trials(), s.ledger.external_total()) == before
    assert tables() == names
    s.ledger.close()


def test_suggest_never_pairs_a_stale_evidence_with_a_newer_snapshot(tmp_path):
    s = hs.Study("mv", data=g.noise(0), root=tmp_path / "mv")
    s.strategy(g.lag_momentum)
    s.run({"lookback": [3, 5, 8, 10], "lag": [1, 2, 3]}, n_jobs=1, progress=False)
    res = s.results()
    res.honest()                                     # a cached evidence for the old ledger
    s.run({"lookback": [15, 20], "lag": [1, 2, 3]}, n_jobs=1, progress=False)   # the ledger moves
    sug = res.suggest()
    assert sug.selected_from_n == 18 == res.n_trials() == res.honest().n_trials_raw
    s.ledger.close()
