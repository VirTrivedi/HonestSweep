"""Parameter robustness (0.5.0 part A): lattice and scatter modes, kinds, thresholds, diagnostics,
memoisation and the number freeze. Unit tests build a Snapshot straight from constructed trial rows."""
from __future__ import annotations

import hashlib
import json
import math
import threading
from itertools import product

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep import diagnostics as dg
from honestsweep.analysis import ROBUSTNESS_V1, Robustness, Snapshot, compute_robustness
from honestsweep.analysis import robustness as rb
from honestsweep.errors import NoSuccessfulTrialsError, UsageError
from tests import golden_honest as g
from tests.helpers.subprocess import run_py

PPY = 252
ROOT = math.sqrt(PPY)


def canon(p) -> str:
    return json.dumps(p, sort_keys=True, separators=(",", ":"))


def make(rows, *, ppy=PPY, loader=None) -> Snapshot:
    """rows: dicts with ``params``, ``sharpe`` (per period) and optional ``code``, ``optuna``, ``status``."""
    recs = []
    for r in rows:
        recs.append({"cache_key": "k" + hashlib.sha1((canon(r["params"]) + str(r.get("code", "c1"))).encode()).hexdigest()[:24],
                     "params": canon(r["params"]), "code_hash": r.get("code", "c1"), "data_hash": "d",
                     "status": r.get("status", "ok"), "sharpe": r["sharpe"], "n_obs": 300,
                     "optuna_trial": r.get("optuna")})
    df = pd.DataFrame(recs)
    if loader is None:
        def loader(key):
            raise KeyError(key)
    return Snapshot(all_trials=df, trials=df, n_external=0, ppy=ppy, data_hash="d", _loader=loader)


def grid(axes: dict, f, **extra):
    names = list(axes)
    return [{"params": dict(zip(names, vals, strict=True)), "sharpe": f(**dict(zip(names, vals, strict=True))), **extra}
            for vals in product(*axes.values())]


def bowl(x, y):
    return 0.10 - 0.001 * ((x - 3) ** 2 + (y - 3) ** 2)


def spike(x, y):
    return 0.10 if (x, y) == (3, 3) else 0.02


SEVEN = {"x": list(range(7)), "y": list(range(7))}


def codes(r: Robustness) -> list[str]:
    return [d.code for d in r.diagnostics]


# ---------------------------------------------------------------- surfaces: plateau vs spike
def test_bowl_is_a_plateau():
    r = compute_robustness(make(grid(SEVEN, bowl)))
    assert r.mode == "lattice" and r.thresholds_version == 1
    assert (r.n_slots, r.n_found) == (4, 4)
    assert r.median_retention == pytest.approx(0.99) and r.worst_retention == pytest.approx(0.99)
    assert r.plateau_score == pytest.approx(0.99)
    assert codes(r) == []
    by = {a.name: a for a in r.axes}
    assert by["x"].best_index == 3 and not by["x"].at_edge
    assert by["x"].lo.drop == pytest.approx(0.001 * ROOT) and by["x"].hi.value == 4
    assert r.best_sharpe_ann == pytest.approx(0.10 * ROOT)


def test_single_cell_spike_is_flagged():
    r = compute_robustness(make(grid(SEVEN, spike)))
    assert r.mode == "lattice"
    assert r.plateau_score == pytest.approx(0.2) and r.worst_retention == pytest.approx(0.2)
    assert codes(r) == ["robust.spike"]
    assert r.diagnostics[0].severity == "caution"


@pytest.mark.parametrize("worst_f, median_f, expect", [
    (0.49, 0.95, True),     # worst below 0.5 alone
    (0.60, 0.79, True),     # median below 0.8 alone
    (0.50, 0.80, False),    # exactly on the thresholds: not below
    (0.90, 0.95, False),
])
def test_spike_thresholds_are_strict_and_either_fires(worst_f, median_f, expect):
    # 2-D lattice; the best's four neighbours keep worst_f, median_f, median_f, median_f of its Sharpe
    # (median of [worst, m, m, m] is m)
    def f(x, y):
        return {(3, 3): 0.10, (2, 3): 0.10 * worst_f, (4, 3): 0.10 * median_f, (3, 2): 0.10 * median_f,
                (3, 4): 0.10 * median_f}.get((x, y), 0.01)
    r = compute_robustness(make(grid(SEVEN, f)))
    assert r.worst_retention == pytest.approx(worst_f) and r.median_retention == pytest.approx(median_f)
    assert ("robust.spike" in codes(r)) is expect


def test_spike_needs_two_neighbours_found():
    rows = [x for x in grid(SEVEN, spike) if x["params"] not in ({"x": 2, "y": 3}, {"x": 4, "y": 3}, {"x": 3, "y": 2})]
    r = compute_robustness(make(rows))
    assert r.n_found == 1 and "robust.spike" not in codes(r) and "robust.thin" in codes(r)


def test_edge_optimum():
    r = compute_robustness(make(grid({"x": list(range(6)), "y": list(range(6))},
                                     lambda x, y: 0.05 + 0.01 * x - 0.001 * (y - 2) ** 2)))
    assert r.mode == "lattice"
    assert {a.name: a.at_edge for a in r.axes} == {"x": True, "y": False}
    assert (r.n_slots, r.n_found) == (3, 3)              # one side of x missing by construction
    assert "robust.edge" in codes(r)
    x = next(a for a in r.axes if a.name == "x")
    assert x.hi is None and x.lo is not None and (x.n_slots, x.n_found) == (1, 1)
    assert "robust.thin" not in codes(r)                  # a missing slot beyond the grid is not a missing run


def test_missing_neighbours_are_not_imputed():
    rows = [x for x in grid(SEVEN, bowl) if x["params"] not in ({"x": 2, "y": 3}, {"x": 4, "y": 3}, {"x": 3, "y": 2})]
    r = compute_robustness(make(rows))
    assert (r.n_slots, r.n_found) == (4, 1)
    assert "robust.thin" in codes(r)
    assert r.median_retention == pytest.approx(0.99)      # only the one that ran
    thin = next(d for d in r.diagnostics if d.code == "robust.thin")
    assert thin.details["n_found"] == 1 and thin.details["n_slots"] == 4


def test_failed_neighbour_counts_as_missing_and_is_reported():
    rows = grid(SEVEN, bowl)
    rows = [x if x["params"] != {"x": 4, "y": 3} else {**x, "status": "failed"} for x in rows]
    rows = [x for x in rows if x["params"] not in ({"x": 2, "y": 3}, {"x": 3, "y": 2})]
    r = compute_robustness(make(rows))
    assert (r.n_slots, r.n_found) == (4, 1)
    thin = next(d for d in r.diagnostics if d.code == "robust.thin")
    assert thin.details["n_failed"] == 1


def test_retention_is_scale_free_in_the_unit_of_sharpe():
    a = compute_robustness(make(grid(SEVEN, bowl), ppy=252))
    b = compute_robustness(make(grid(SEVEN, bowl), ppy=12))
    assert a.plateau_score == b.plateau_score
    assert a.best_sharpe_ann == pytest.approx(0.10 * math.sqrt(252)) and b.best_sharpe_ann == pytest.approx(0.10 * math.sqrt(12))


# ---------------------------------------------------------------- parameter kinds
def test_categorical_only_is_none():
    r = compute_robustness(make(grid({"kind": ["a", "b", "c"], "flag": [True, False]}, lambda kind, flag: 0.05)))
    assert r.mode == "none" and codes(r) == ["robust.not_applicable"]
    assert r.plateau_score is None and r.n_found == 0


def test_two_numeric_values_are_categorical_and_constant_is_ignored():
    rows = grid({"x": list(range(5)), "y": list(range(5)), "two": [1, 2], "fixed": [7]},
                lambda x, y, two, fixed: bowl(x + 1, y + 1) + 0.001 * two)
    r = compute_robustness(make(rows))
    assert {a.name: a.kind for a in r.axes} == {"x": "ordered", "y": "ordered", "two": "categorical"}
    assert r.mode == "lattice"


def test_categorical_level_table_and_neighbours_held_at_best_level():
    def f(x, kind):
        base = {"a": 0.06, "b": 0.10, "c": 0.03}[kind]
        return base - 0.001 * (x - 2) ** 2
    r = compute_robustness(make(grid({"x": list(range(5)), "kind": ["a", "b", "c"]}, f)))
    assert r.mode == "lattice"
    kind = next(a for a in r.axes if a.name == "kind")
    assert kind.kind == "categorical" and kind.values == ("a", "b", "c") and kind.best_index == 1
    assert dict(kind.level_best) == {"a": pytest.approx(0.06 * ROOT), "b": pytest.approx(0.10 * ROOT),
                                     "c": pytest.approx(0.03 * ROOT)}
    assert kind.lo is None and kind.hi is None and kind.n_slots == 0
    # the neighbours of the best are at kind "b" only, so 0.099 of 0.100, not a level change
    assert r.plateau_score == pytest.approx(0.099 / 0.10)
    fr = r.to_frame()
    assert set(fr.loc[fr["axis"] == "kind", "side"]) == {"level"}
    assert fr.loc[(fr["axis"] == "kind") & (fr["value"] == "c"), "drop"].iloc[0] == pytest.approx((0.10 - 0.03) * ROOT)


def test_bool_str_none_and_list_values_are_levels_with_distinct_identities():
    rows = []
    for x in range(5):
        for lvl in (True, 1, "true", None, [1, 2], {"a": 1}):
            rows.append({"params": {"x": x, "lvl": lvl}, "sharpe": 0.05 + 0.001 * (x == 2)})
    r = compute_robustness(make(rows))
    lvl = next(a for a in r.axes if a.name == "lvl")
    assert lvl.kind == "categorical" and len(lvl.values) == 6 and len(set(lvl.values)) == 6   # True, 1, "true" stay apart
    assert "true" in lvl.values and "[1,2]" in lvl.values and '{"a":1}' in lvl.values


def test_absent_key_is_its_own_level_and_not_a_string():
    rows = []
    for x in range(5):
        rows.append({"params": {"x": x}, "sharpe": 0.05 + 0.001 * (x == 2)})
        rows.append({"params": {"x": x, "opt": "<absent>"}, "sharpe": 0.04})
        rows.append({"params": {"x": x, "opt": 3}, "sharpe": 0.04})
    r = compute_robustness(make(rows))
    opt = next(a for a in r.axes if a.name == "opt")
    assert opt.kind == "categorical" and len(opt.values) == 3 and len(set(opt.values)) == 3
    assert r.mode in ("lattice", "scatter") and r.best_cache_key
    # the best has no "opt": its neighbours do not either
    assert r.n_found == 2


def test_non_finite_rows_are_off_lattice_and_bools_never_form_an_ordered_axis():
    rows = [{"params": {"x": x, "f": {"$f": "nan"} if x == 1 else 0.5 * x}, "sharpe": 0.05} for x in range(8)]
    r = compute_robustness(make(rows))
    assert r.n_off_lattice == 1 and {a.name: a.kind for a in r.axes}["f"] == "ordered"   # the NaN row is off-lattice
    r2 = compute_robustness(make([{"params": {"b": bool(i % 2), "c": i % 3 == 0}, "sharpe": 0.05} for i in range(8)]))
    assert r2.mode == "none"


def test_int_and_float_values_of_one_key_share_an_axis():
    rows = [{"params": {"x": v, "y": y}, "sharpe": 0.1 - 0.01 * abs(v - 2) - 0.001 * y}
            for v in (0, 1, 2.0, 3, 4.5) for y in (0, 1, 2)]
    r = compute_robustness(make(rows))
    x = next(a for a in r.axes if a.name == "x")
    assert x.kind == "ordered" and x.values == (0, 1, 2.0, 3, 4.5)


def test_three_and_four_parameter_grids():
    r3 = compute_robustness(make(grid({"a": list(range(5)), "b": list(range(5)), "c": list(range(5))},
                                      lambda a, b, c: 0.1 - 0.001 * ((a - 2) ** 2 + (b - 2) ** 2 + (c - 2) ** 2))))
    assert r3.mode == "lattice" and (r3.n_slots, r3.n_found) == (6, 6)
    full = compute_robustness(make(grid({"a": list(range(5)), "b": list(range(5)), "c": list(range(5))},
                                        lambda a, b, c: 0.1 - 0.001 * ((a - 2) ** 2 + (b - 2) ** 2 + (c - 2) ** 2))),
                              neighbourhood="full")
    assert (full.n_slots, full.n_found) == (26, 26) and full.worst_retention < r3.worst_retention + 1e-12
    axes4 = {k: list(range(4)) for k in "abcd"}
    s4 = make(grid(axes4, lambda a, b, c, d: 0.1 - 0.001 * (a + b + c + d)))
    r4 = compute_robustness(s4)
    assert r4.mode == "lattice" and len(r4.axes) == 4 and r4.n_slots == 4       # best (0,0,0,0) sits on every edge
    with pytest.raises(UsageError, match="at most 3 ordered"):
        compute_robustness(s4, neighbourhood="full")


def test_full_neighbourhood_sees_a_diagonal_ridge_that_axial_misses():
    # a ridge along x == y with its top at (3, 3): two diagonal neighbours are on the ridge, the other two are far off it
    def f(x, y):
        return 0.10 - 0.02 * abs(x - y) - 0.001 * (x - 3) ** 2
    snap = make(grid(SEVEN, f))
    axial = compute_robustness(snap)
    full = compute_robustness(snap, neighbourhood="full")
    assert (axial.n_slots, axial.n_found) == (4, 4) and (full.n_slots, full.n_found) == (8, 8)
    assert axial.median_retention == pytest.approx(0.79, abs=0.005)
    assert full.worst_retention == pytest.approx(0.59, abs=0.005) and axial.worst_retention == pytest.approx(0.79, abs=0.005)
    assert full.options["neighbourhood"] == "full" and axial.options["neighbourhood"] == "axial"
    assert [(a.lo.value, a.hi.value) for a in full.axes] == [(2, 4), (2, 4)]     # lo/hi stay axial in full mode


# ---------------------------------------------------------------- tiny and degenerate studies
def test_single_trial_and_few_trials_are_none_not_errors():
    r = compute_robustness(make([{"params": {"x": 1}, "sharpe": 0.1}]))
    assert r.mode == "none" and codes(r) == ["robust.not_applicable"] and r.n_scoped == 1
    five = compute_robustness(make([{"params": {"x": i}, "sharpe": 0.1 - i * 0.01} for i in range(5)]))
    assert five.mode == "none" and "fewer than 6" in five.diagnostics[0].message


def test_no_ok_trial_raises():
    snap = make([{"params": {"x": 1}, "sharpe": 0.1, "status": "failed"}])
    with pytest.raises(NoSuccessfulTrialsError):
        compute_robustness(snap)


def test_best_sharpe_not_positive_keeps_drops_but_no_retention_and_no_spike():
    r = compute_robustness(make(grid(SEVEN, lambda x, y: -0.02 - 0.001 * ((x - 3) ** 2 + (y - 3) ** 2))))
    assert r.mode == "lattice" and r.plateau_score is None and r.median_retention is None and r.worst_retention is None
    assert "robust.not_applicable" in codes(r) and "robust.spike" not in codes(r)
    assert r.axes[0].lo.drop == pytest.approx(0.001 * ROOT)
    zero = compute_robustness(make(grid(SEVEN, lambda x, y: 0.0)))
    assert zero.plateau_score is None and "robust.not_applicable" in codes(zero)


def test_nan_sharpe_neighbour_is_missing_and_all_nan_does_not_crash():
    rows = grid(SEVEN, bowl)
    rows = [{**x, "sharpe": float("nan")} if x["params"] == {"x": 4, "y": 3} else x for x in rows]
    r = compute_robustness(make(rows))
    assert (r.n_slots, r.n_found) == (4, 3) and r.mode == "lattice"
    allnan = compute_robustness(make([{"params": {"x": i}, "sharpe": float("nan")} for i in range(8)]))
    assert allnan.mode == "none" and allnan.best_sharpe_ann is None and allnan.plateau_score is None
    json.dumps(allnan.to_dict())


def test_ties_for_best_take_the_first_row_and_tied_neighbour_has_retention_one():
    rows = grid(SEVEN, bowl)
    rows = [{**x, "sharpe": 0.10} if x["params"] == {"x": 4, "y": 3} else x for x in rows]
    r = compute_robustness(make(rows))
    assert r.best_cache_key == make(rows).ok.loc[make(rows).ok["sharpe"].idxmax(), "cache_key"]   # best_trial's rule
    assert r.worst_retention in (pytest.approx(0.99), pytest.approx(1.0)) and r.median_retention <= 1.0
    assert r.n_found == 4 and max(p.drop for a in r.axes for p in (a.lo, a.hi) if p) >= 0


def test_duplicate_cell_from_int_and_float_spellings_is_deterministic():
    rows = grid(SEVEN, bowl) + [{"params": {"x": 4.0, "y": 3}, "sharpe": 0.05}]   # same cell as x=4 (int)
    a = compute_robustness(make(rows))
    b = compute_robustness(make(list(reversed(rows))))
    assert a.median_retention == b.median_retention and a.n_found == 4


# ---------------------------------------------------------------- scope: code versions
def test_other_code_versions_are_not_neighbours():
    rows = grid(SEVEN, bowl) + grid(SEVEN, lambda x, y: 0.02, code="c2")
    r = compute_robustness(make(rows))
    assert r.code_hash == "c1" and r.n_scoped == 49
    d = next(d for d in r.diagnostics if d.code == "robust.scope")
    assert d.details == {"n_other_versions": 1, "n_other_trials": 49} and d.severity == "info"
    assert r.plateau_score == pytest.approx(0.99)


def test_best_in_a_later_code_version_scopes_to_that_version():
    rows = grid(SEVEN, lambda x, y: 0.05) + grid(SEVEN, bowl, code="c2")
    r = compute_robustness(make(rows))
    assert r.code_hash == "c2" and r.plateau_score == pytest.approx(0.99)


# ---------------------------------------------------------------- lattice vs scatter
def test_one_parameter_grid_is_a_lattice_and_can_raise_spike():
    """One parameter: always lattice mode (neighbours are one step in rank order), so the most common
    plateau question can raise robust.spike. 10 values x 1 bool is the same."""
    bowl1 = compute_robustness(make([{"params": {"x": i}, "sharpe": 0.1 - 0.001 * (i - 5) ** 2} for i in range(10)]))
    assert bowl1.mode == "lattice" and (bowl1.n_slots, bowl1.n_found) == (2, 2) and codes(bowl1) == []
    for n in (10, 20, 200):
        one = compute_robustness(make([{"params": {"x": i}, "sharpe": 0.10 if i == n // 2 else 0.01} for i in range(n)]))
        assert one.mode == "lattice" and one.plateau_score == pytest.approx(0.1) and codes(one) == ["robust.spike"]
    for n in (10, 20):
        rows = [{"params": {"x": i, "flag": f}, "sharpe": 0.10 if (i == n // 2 and f) else 0.01}
                for i in range(n) for f in (True,)]
        assert compute_robustness(make(rows)).mode == "lattice"
        two = [{"params": {"x": i, "flag": f}, "sharpe": 0.10 if (i == n // 2 and f) else 0.01}
               for i in range(n) for f in (True, False)]
        assert "robust.spike" in codes(compute_robustness(make(two)))


def test_one_parameter_random_sample_is_an_irregular_lattice_by_rank():
    rng = np.random.default_rng(5)
    xs = np.sort(rng.uniform(0, 100, 30))
    rows = [{"params": {"x": float(x)}, "sharpe": 0.1 - 0.001 * abs(x - 50) / 10} for x in xs]
    r = compute_robustness(make(rows))
    assert r.mode == "lattice" and (r.n_slots, r.n_found) == (2, 2)
    i = int(np.argmax([row["sharpe"] for row in rows]))
    ax = r.axes[0]
    assert ax.lo.value == float(xs[i - 1]) and ax.hi.value == float(xs[i + 1])    # rank neighbours, uneven steps
    # a one-parameter study made only of adaptive trials is still scatter
    ad = [{**row, "optuna": k} for k, row in enumerate(rows)]
    assert compute_robustness(make(ad)).mode == "scatter"


def test_two_parameter_random_sample_is_scatter_not_a_lattice():
    rng = np.random.default_rng(6)
    for n in (6, 12, 40):
        pts = rng.uniform(0, 1, (n, 2))
        rows = [{"params": {"x": float(x), "y": float(y)}, "sharpe": 0.05} for x, y in pts]
        assert compute_robustness(make(rows)).mode == "scatter"


def test_float_values_within_1e9_are_one_axis_value():
    xs = [0.1, 0.2, 0.1 + 0.2, 0.3, 0.4, 0.5, 0.6]       # 0.30000000000000004 and 0.3
    rows = [{"params": {"x": x, "y": y}, "sharpe": 0.1 - 0.001 * ((round(x, 3) - 0.3) ** 2 * 100 + (y - 1) ** 2)}
            for x in xs for y in (0, 1, 2)]
    rows = [r if r["params"]["x"] != 0.3 else {**r, "sharpe": r["sharpe"] - 0.0005} for r in rows]
    r = compute_robustness(make(rows))
    x = next(a for a in r.axes if a.name == "x")
    assert len(x.values) == 6 and r.mode == "lattice"
    assert x.values[x.best_index] == pytest.approx(0.3) and (x.lo.value, x.hi.value) == (0.2, 0.4)   # not its twin
    # and a twin is never a neighbour of itself: the cell keeps the higher of the two
    assert r.n_found == 4


def test_non_finite_value_in_a_numeric_key_is_off_lattice_not_a_demotion():
    rows = grid(SEVEN, bowl)
    rows = [{"params": {"x": {"$f": "nan"} if r["params"] == {"x": 0, "y": 6} else r["params"]["x"],
                        "y": r["params"]["y"]}, "sharpe": r["sharpe"]} for r in rows]
    rows.append({"params": {"x": {"$f": "inf"}, "y": 3}, "sharpe": 0.2})        # the overall best, off-lattice
    r = compute_robustness(make(rows))
    assert {a.name: a.kind for a in r.axes} == {"x": "ordered", "y": "ordered"} and r.mode == "lattice"
    assert r.n_off_lattice == 2 and r.n_scoped == 48
    assert r.best_is_overall_best is False and r.plateau_score == pytest.approx(0.99)
    assert r.to_dict()["n_off_lattice"] == 2
    # fewer than 3 finite values left: nothing to place them on, the key is categorical as before
    few = [{"params": {"x": v, "y": y}, "sharpe": 0.05} for v in (1, 2, {"$f": "nan"}) for y in range(5)]
    assert {a.name: a.kind for a in compute_robustness(make(few)).axes}["x"] == "categorical"


def test_tiny_positive_best_sharpe_has_no_retention():
    r = compute_robustness(make(grid(SEVEN, lambda x, y: 1e-12 if (x, y) == (3, 3) else -0.01)))
    assert r.plateau_score is None and r.median_retention is None and r.worst_retention is None
    assert "robust.not_applicable" in codes(r) and "robust.spike" not in codes(r)
    assert "not above 1e-09" in next(d for d in r.diagnostics if d.code == "robust.not_applicable").message


def test_scatter_ties_at_the_kth_place_go_to_the_smaller_cache_key():
    """Five trials at distances .125 (x3) and .25 (x2, equidistant): only one of the two farther ones fits in k=4."""
    pts = {"b": (0.5, 0.5, 0.10), "A": (0.375, 0.5, 0.09), "B": (0.625, 0.5, 0.08), "C": (0.5, 0.375, 0.07),
           "D": (0.25, 0.5, 0.06), "E": (0.75, 0.5, 0.02), "F": (0.0, 0.0, 0.01), "G": (1.0, 1.0, 0.01)}
    rows = [{"params": {"x": x, "y": y}, "sharpe": s} for x, y, s in pts.values()]
    snap = make(rows)
    r = compute_robustness(snap)
    assert r.mode == "scatter" and r.n_found == 4
    key = {canon(row["params"]): k for row, k in zip(rows, snap.ok["cache_key"], strict=True)}
    dk, ek = key[canon(rows[4]["params"])], key[canon(rows[5]["params"])]
    expect = 0.06 if dk < ek else 0.02
    assert r.worst_retention == pytest.approx(expect / 0.10)
    assert compute_robustness(make(rows[::-1])).worst_retention == r.worst_retention


def test_lattice_needs_half_the_product_cells():
    full = grid({"x": list(range(8)), "y": list(range(8))}, bowl)
    half = [r for r in full if (r["params"]["x"] + r["params"]["y"]) % 2 == 0]        # 32 of 64: exactly 50 percent
    assert len(half) == 32 and compute_robustness(make(half)).mode == "lattice"
    fewer = [r for r in half if r["params"] != {"x": 0, "y": 0}]                        # 31 of 64: below
    assert compute_robustness(make(fewer)).mode == "scatter"


def test_random_search_is_scatter_and_reports_a_radius():
    rng = np.random.default_rng(0)
    rows = [{"params": {"x": float(x), "y": float(y)}, "sharpe": 0.1 - 0.05 * ((x - .5) ** 2 + (y - .5) ** 2)}
            for x, y in rng.uniform(0, 1, (40, 2))]
    r = compute_robustness(make(rows))
    assert r.mode == "scatter" and r.n_slots == 4 and r.radius is not None and 0 < r.radius <= 1
    assert "robust.spike" not in codes(r)
    assert all(a.lo is None and a.hi is None for a in r.axes)
    assert r.median_retention is not None and r.worst_retention <= r.median_retention


def test_scatter_thin_when_the_neighbourhood_is_not_local():
    rows = [{"params": {"x": float(i), "y": float(i)}, "sharpe": 0.1 - 0.001 * i} for i in range(10)]
    rows += [{"params": {"x": 100.0, "y": 0.0}, "sharpe": 0.01}]
    r = compute_robustness(make(rows))
    assert r.mode == "scatter" and r.radius > 0.25 and "robust.thin" in codes(r)


def test_scatter_neighbours_are_the_k_nearest_in_scaled_space_with_cache_key_tiebreak():
    # best at the centre of a cross; four equidistant neighbours then a far one: ties broken by cache_key
    pts = [(0.5, 0.5, 0.1), (0.4, 0.5, 0.09), (0.6, 0.5, 0.08), (0.5, 0.4, 0.07), (0.5, 0.6, 0.06), (0.0, 0.0, 0.05),
           (1.0, 1.0, 0.04)]
    rows = [{"params": {"x": x, "y": y}, "sharpe": s} for x, y, s in pts]
    r = compute_robustness(make(rows))
    assert r.mode == "scatter" and r.n_found == 4
    assert r.median_retention == pytest.approx(np.median([0.9, 0.8, 0.7, 0.6]))
    assert r.radius == pytest.approx(0.1)
    assert compute_robustness(make(list(reversed(rows)))).to_dict() == r.to_dict()


def test_scatter_log_scaling_auto_and_override():
    xs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    rows = [{"params": {"lr": lr, "m": float(m)}, "sharpe": 0.1 - 0.001 * abs(math.log10(lr) + 2.5)}
            for lr, m in zip(xs, [0.1, 0.3, 0.5, 0.7, 0.9, 0.2, 0.4], strict=True)]
    auto = compute_robustness(make(rows))
    lin = compute_robustness(make(rows), scale={"lr": "linear"})
    log = compute_robustness(make(rows), scale={"lr": "log"})
    assert auto.mode == "scatter" and auto.to_dict()["options"] == {"neighbourhood": "axial", "include_adaptive": False,
                                                                    "scale": {}}
    assert auto.radius == log.radius != lin.radius          # span of three decades: log is the automatic choice
    assert lin.options["scale"] == {"lr": "linear"}
    with pytest.raises(UsageError, match="positive"):
        compute_robustness(make([{"params": {"lr": v, "m": float(i)}, "sharpe": 0.1} for i, v in enumerate([0, 1, 2, 3, 4, 5, 6])]),
                           scale={"lr": "log"})


def test_scale_option_is_validated():
    snap = make(grid(SEVEN, bowl))
    with pytest.raises(UsageError, match="'linear' or 'log'"):
        compute_robustness(snap, scale={"x": "sqrt"})
    with pytest.raises(UsageError, match="not a parameter"):
        compute_robustness(snap, scale={"nope": "log"})
    with pytest.raises(UsageError, match="mapping"):
        compute_robustness(snap, scale=["x"])          # type: ignore[arg-type]
    with pytest.raises(UsageError, match="neighbourhood"):
        compute_robustness(snap, neighbourhood="diagonal")


# ---------------------------------------------------------------- adaptive rows
def _refined():
    base = grid({"x": [0, 2, 4, 6, 8], "y": [0, 2, 4, 6, 8]}, lambda x, y: 0.10 - 0.001 * ((x - 4) ** 2 + (y - 4) ** 2) / 4)
    extra = [{"params": {"x": x, "y": y}, "sharpe": 0.10 - 0.001 * ((x - 4) ** 2 + (y - 4) ** 2) / 4, "optuna": i}
             for i, (x, y) in enumerate([(3, 4), (5, 4), (4, 3), (4, 5)])]
    return base, extra


def test_adaptive_rows_are_excluded_by_default_and_reported_when_included():
    base, extra = _refined()
    snap = make(base + extra)
    r = compute_robustness(snap)
    assert r.mode == "lattice" and r.n_scoped == 25 and r.n_adaptive_excluded == 4 and r.n_adaptive_included == 0
    assert "robust.adaptive" not in codes(r)
    ranks = {a.name: a.lo.value for a in r.axes}
    assert ranks == {"x": 2, "y": 2}                           # the user's own step, not the refinement's
    inc = compute_robustness(snap, include_adaptive=True)
    assert "robust.adaptive" in codes(inc) and inc.n_adaptive_included == 4
    assert inc.diagnostics[codes(inc).index("robust.adaptive")].severity == "caution"
    assert inc.options["include_adaptive"] is True and inc is not r


def test_an_adaptive_best_is_dropped_and_the_best_is_recomputed_from_the_rest():
    base, extra = _refined()
    extra[0]["sharpe"] = 0.5                                   # the overall best is an Optuna row
    r = compute_robustness(make(base + extra))
    assert r.best_is_overall_best is False and r.n_adaptive_excluded == 4
    assert r.worst_retention <= 1.0 and r.mode == "lattice"
    assert compute_robustness(make(base + extra), include_adaptive=True).best_is_overall_best is True


def test_adaptive_only_study_is_scatter_with_the_adaptive_caution():
    rng = np.random.default_rng(1)
    rows = [{"params": {"x": float(x), "y": float(y)}, "sharpe": 0.1 - 0.05 * ((x - .5) ** 2 + (y - .5) ** 2),
             "optuna": i} for i, (x, y) in enumerate(rng.uniform(0, 1, (30, 2)))]
    r = compute_robustness(make(rows))
    assert r.mode == "scatter" and "robust.adaptive" in codes(r) and r.n_adaptive_included == 30
    d = next(d for d in r.diagnostics if d.code == "robust.adaptive")
    assert d.details["reason"] == "only_adaptive"


def test_extra_adaptive_keys_hook_and_missing_optuna_column():
    base, _ = _refined()
    snap = make(base)
    keys = frozenset(snap.ok["cache_key"][:3])
    a = compute_robustness(snap, adaptive_keys=keys)
    assert a.n_adaptive_excluded == 3 and a is not compute_robustness(snap)        # keyed on the hook's answer
    snap2 = make(base)
    snap2.trials = snap2.trials.drop(columns=["optuna_trial"])                     # a table without the column
    assert compute_robustness(snap2).n_adaptive_excluded == 0


# ---------------------------------------------------------------- z
def _series(seed, n=300):
    return pd.Series(np.random.default_rng(seed).normal(0.0005, 0.01, n), index=pd.bdate_range("2020-01-01", periods=n))


def test_z_matches_the_stated_formula_and_is_none_when_undefined():
    base = _series(0)
    rows = [{**r, "sharpe": 0.10} if r["params"] == {"x": 4, "y": 3} else r for r in grid(SEVEN, bowl)]
    series = {}
    snap0 = make(rows)
    keys = dict(zip([canon(r["params"]) for r in rows], snap0.ok["cache_key"], strict=True))
    bk = keys[canon({"x": 3, "y": 3})]
    series[bk] = base
    series[keys[canon({"x": 2, "y": 3})]] = base * 0.9 + _series(1) * 0.3               # correlated neighbour
    series[keys[canon({"x": 4, "y": 3})]] = base.copy()                                  # identical series, a tie
    series[keys[canon({"x": 3, "y": 2})]] = base.iloc[:10]                               # overlap under 20
    # (3, 4): no file at all
    snap = make(rows, loader=lambda k: series[k])
    r = compute_robustness(snap)
    by = {(a.name, s): getattr(a, s) for a in r.axes for s in ("lo", "hi")}
    sb, sn = 0.10, 0.099
    rho = float(np.corrcoef(series[bk].to_numpy(), series[keys[canon({"x": 2, "y": 3})]].to_numpy())[0, 1])
    T = 300
    vb, vn = (1 + sb ** 2 / 2) / T, (1 + sn ** 2 / 2) / T
    expect = (sb - sn) / math.sqrt(vb + vn - 2 * rho * math.sqrt(vb * vn))
    assert by[("x", "lo")].z == pytest.approx(expect)
    assert by[("x", "hi")].z is None                       # identical series: zero variance of the difference
    assert by[("y", "lo")].z is None                       # short overlap
    assert by[("y", "hi")].z is None                       # unreadable
    assert json.dumps(r.to_dict())
    assert snap._returns == {}                              # nothing recorded in the per-key cache (see peek_returns)


def test_z_never_enters_any_diagnostic():
    rows = grid(SEVEN, spike)
    base = _series(0)
    snap_a = make(rows)
    snap_b = make(rows, loader=lambda k: base + _series(abs(hash(k)) % 1000) * 0.5)
    a, b = compute_robustness(snap_a), compute_robustness(snap_b)
    assert codes(a) == codes(b) and a.plateau_score == b.plateau_score


# ---------------------------------------------------------------- views, to_dict, determinism
def test_profile_and_surface_are_slices_through_the_best_not_max_projections():
    rows = grid(SEVEN, bowl)
    r = compute_robustness(make(rows))
    prof = r.profile("x")
    assert list(prof["value"]) == list(range(7)) and prof["is_best"].sum() == 1
    assert prof.loc[prof["is_best"], "value"].iloc[0] == 3
    assert prof["sharpe_ann"].max() == pytest.approx(0.10 * ROOT)
    sf = r.surface("x", "y")
    assert sf.shape == (7, 7) and sf.index.name == "y" and sf.columns.name == "x"
    assert sf.loc[3, 3] == pytest.approx(0.10 * ROOT) and sf.loc[0, 6] == pytest.approx(bowl(6, 0) * ROOT)
    # a hidden third key: the profile is the line through the best, not the max over the hidden key
    rows3 = grid({"x": list(range(5)), "y": list(range(5)), "z": list(range(5))},
                 lambda x, y, z: 0.1 - 0.001 * ((x - 2) ** 2 + (y - 2) ** 2) - (0.0 if z == 2 else 0.02))
    r3 = compute_robustness(make(rows3))
    p3 = r3.profile("x")
    assert len(p3) == 5 and p3["sharpe_ann"].max() == pytest.approx(0.10 * ROOT)
    assert r3.surface("x", "y").to_numpy().max() == pytest.approx(0.10 * ROOT)
    # frames are copies: mutating one does not change the memoised result
    prof["sharpe_ann"] = 0.0
    assert r.profile("x")["sharpe_ann"].max() > 0
    with pytest.raises(UsageError):
        r.profile("nope")
    with pytest.raises(UsageError):
        r.surface("x", "x")


def test_to_frame_and_to_dict_are_json_ready_with_list_params_and_numpy_types():
    rows = [{"params": {"x": int(x), "y": int(y), "tag": [1, 2], "m": {"k": "v"}},
             "sharpe": np.float64(bowl(x, y))} for x in range(5) for y in range(5)]
    r = compute_robustness(make(rows))
    d = r.to_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["thresholds"]["spike_worst"] == 0.5 and d["thresholds_version"] == 1
    fr = r.to_frame()
    assert list(fr.columns) == ["axis", "kind", "side", "value", "cache_key", "sharpe_ann", "drop", "z", "at_edge"]
    assert len(fr) == 4


def test_frozen_result_cannot_be_mutated():
    r = compute_robustness(make(grid(SEVEN, bowl)))
    with pytest.raises(AttributeError):
        r.plateau_score = 1.0          # type: ignore[misc]
    with pytest.raises(TypeError):
        r.options["neighbourhood"] = "full"   # type: ignore[index]
    assert isinstance(next(a for a in r.axes if a.kind == "ordered").values, tuple)


@pytest.mark.parametrize("seed", range(4))
def test_deterministic_and_order_invariant(seed):
    rng = np.random.default_rng(seed)
    rows = grid(SEVEN, lambda x, y: bowl(x, y) + rng.normal(0, 0.003))
    a = compute_robustness(make(rows)).to_dict()
    assert compute_robustness(make(rows)).to_dict() == a
    perm = [rows[i] for i in rng.permutation(len(rows))]
    assert compute_robustness(make(perm)).to_dict() == a
    srows = [{"params": {"x": float(x), "y": float(y)}, "sharpe": 0.1 - 0.05 * ((x - .5) ** 2 + (y - .5) ** 2)}
             for x, y in rng.uniform(0, 1, (40, 2))]
    s = compute_robustness(make(srows)).to_dict()
    assert compute_robustness(make([srows[i] for i in rng.permutation(40)])).to_dict() == s


def test_score_is_invariant_to_monotone_respacing_of_a_lattice():
    rng = np.random.default_rng(3)
    vals = {(x, y): bowl(x, y) + rng.normal(0, 0.004) for x in range(7) for y in range(7)}
    lin = compute_robustness(make([{"params": {"x": x, "y": y}, "sharpe": s} for (x, y), s in vals.items()]))
    warp = compute_robustness(make([{"params": {"x": math.exp(x), "y": 10.0 ** y}, "sharpe": s}
                                    for (x, y), s in vals.items()]))
    for f in ("mode", "plateau_score", "median_retention", "worst_retention", "n_slots", "n_found"):
        assert getattr(lin, f) == getattr(warp, f), f
    assert codes(lin) == codes(warp)


def test_a_worse_far_away_trial_does_not_change_the_score():
    rows = grid(SEVEN, bowl)
    a = compute_robustness(make(rows))
    b = compute_robustness(make(rows + [{"params": {"x": 100, "y": 100}, "sharpe": 0.001}]))
    assert b.mode == "lattice"
    for f in ("plateau_score", "median_retention", "worst_retention", "n_slots", "n_found"):
        assert getattr(a, f) == getattr(b, f)


# ---------------------------------------------------------------- thresholds and diagnostics
def test_thresholds_are_one_versioned_named_set():
    assert ROBUSTNESS_V1.version == 1 and ROBUSTNESS_V1.spike_worst == 0.5 and ROBUSTNESS_V1.spike_median == 0.8
    assert ROBUSTNESS_V1.lattice_fill == 0.5 and ROBUSTNESS_V1.min_trials == 6
    assert ROBUSTNESS_V1.merge_rel_tol == 1e-9 and ROBUSTNESS_V1.min_best_sharpe == 1e-9
    with pytest.raises(AttributeError):
        ROBUSTNESS_V1.spike_worst = 0.1        # type: ignore[misc]
    strict = rb.RobustnessThresholds(version=2, spike_worst=0.995, spike_median=0.995)
    snap = make(grid(SEVEN, bowl))
    assert "robust.spike" not in codes(compute_robustness(snap))
    r2 = compute_robustness(snap, thresholds=strict)
    assert r2.thresholds_version == 2 and "robust.spike" in codes(r2)


def test_the_six_codes_are_registered_with_their_severities():
    sev = {"robust.spike": "caution", "robust.edge": "info", "robust.thin": "info", "robust.adaptive": "caution",
           "robust.scope": "info", "robust.not_applicable": "info"}
    for code, s in sev.items():
        assert dg.CODES[code][0] == s
    built = [dg.robust_spike(0.3, 0.6, 4, 0.5, 0.8), dg.robust_edge(["x"]), dg.robust_thin(1, 4),
             dg.robust_thin(3, 4, 0.4, 0.25), dg.robust_adaptive(3, 20, "requested"), dg.robust_scope(1, 5),
             dg.robust_not_applicable("why")]
    assert {d.code for d in built} == set(sev)
    assert dg.robust_scope(0, 0) is None
    for d in built:
        assert json.dumps(d.to_dict()) and d.message


# ---------------------------------------------------------------- memoisation and threads
def test_memoised_on_the_snapshot_by_options_and_computed_once_across_threads(monkeypatch):
    calls = []
    real = rb._compute

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(rb, "_compute", counting)
    snap = make(grid(SEVEN, bowl))
    out = []
    barrier = threading.Barrier(8)

    def work():
        barrier.wait()
        out.append(compute_robustness(snap))

    ts = [threading.Thread(target=work) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(calls) == 1 and all(o is out[0] for o in out)
    n = len(calls)
    compute_robustness(snap, neighbourhood="full")
    compute_robustness(snap, include_adaptive=True)
    compute_robustness(snap, scale={"x": "log"})
    compute_robustness(snap, scale={"x": "log"})
    assert len(calls) == n + 3        # each distinct option set once; a repeat is a hit


# ---------------------------------------------------------------- through Results on real studies
@pytest.fixture(scope="module")
def studies(tmp_path_factory):
    root = tmp_path_factory.mktemp("rob")
    built = {name: g.build(name, root) for name in ("noise_s0", "signal_s0", "small_grid", "short_series", "tiny_grid")}
    yield built
    for study, *_ in built.values():
        study.ledger.close()       # Windows cannot remove a folder with an open handle


def test_results_robustness_on_a_real_sweep_reads_returns_for_z_only(studies):
    s, _S, _seed = studies["signal_s0"]
    res = s.results()
    r = res.robustness()
    assert isinstance(r, Robustness) and r.mode == "lattice" and r.n_found > 0
    assert res.robustness() is r                              # memoised
    assert res.snapshot()._returns == {}                      # does not change how honest() will read the matrix
    zs = [p.z for a in r.axes for p in (a.lo, a.hi) if p is not None]
    assert zs and all(z is not None and math.isfinite(z) for z in zs)
    assert res.robustness(neighbourhood="full") is not r
    assert "robust" not in json.dumps(res.honest().to_dict())


def test_results_robustness_is_dropped_when_the_ledger_changes(studies, tmp_path):
    s = hs.Study("chg", data=g.noise(0), root=tmp_path / "chg")
    s.strategy(g.lag_momentum)
    s.run({"lookback": [3, 5, 8, 10], "lag": [1, 2, 3]}, n_jobs=1, progress=False)
    res = s.results()
    a = res.robustness()
    assert res.robustness() is a
    s.run({"lookback": [15, 20], "lag": [1, 2, 3]}, n_jobs=1, progress=False)
    b = s.results().robustness()
    assert b is not a and b.n_scoped == 18 and a.n_scoped == 12
    s.ledger.close()


@pytest.mark.parametrize("name", ["noise_s0", "signal_s0", "small_grid", "short_series"])
def test_number_freeze_honest_is_identical_with_and_without_robustness(name, tmp_path):
    """R5: robustness() changes nothing honest() reports, whichever runs first, and adds no diagnostic to it."""
    s0, S, hseed = g.build(name, tmp_path / "a")
    baseline = s0.results().honest(S=S, seed=hseed).to_dict()
    s0.ledger.close()

    s1, *_ = g.build(name, tmp_path / "b")                    # robustness() before honest() on a fresh Results
    res = s1.results()
    res.robustness()
    res.robustness(neighbourhood="full", include_adaptive=True)
    assert res.honest(S=S, seed=hseed).to_dict() == baseline
    assert s1.results().honest(S=S, seed=hseed).to_dict() == baseline
    assert not [d for d in res.honest(S=S, seed=hseed).diagnostics if d.code.startswith("robust.")]
    assert not [f for f in res.honest(S=S, seed=hseed).flags if "neighbour" in f]
    r = res.robustness()
    assert res.honest(S=S, seed=hseed).to_dict() == baseline   # and after
    assert r.to_dict() == res.robustness().to_dict()
    s1.ledger.close()


def test_number_freeze_ledger_is_not_written(studies):
    s, *_ = studies["small_grid"]
    before = (s.ledger.signature(), s.ledger.count_rows(), s.ledger.count_trials())
    s.results().robustness()
    assert (s.ledger.signature(), s.ledger.count_rows(), s.ledger.count_trials()) == before


def test_honest_keeps_its_fast_matrix_path_after_robustness(tmp_path):
    s, *_ = g.build("signal_s0", tmp_path)
    res = s.results()
    snap = res.snapshot()
    res.robustness()
    assert snap._returns == {} and snap._raw is None            # z read files without recording them
    mat = snap.matrix()
    assert snap._raw is not None and mat.shape[1] == len(snap.ok)   # the block read still ran
    s.ledger.close()


def test_peek_returns_serves_loaded_series_and_does_not_record_new_ones(studies):
    s, *_ = studies["small_grid"]
    snap = s.results().snapshot()
    key = snap.ok["cache_key"].iloc[0]
    a = snap.peek_returns(key)
    assert snap._returns == {} and a.equals(s.ledger.load_returns(key))
    snap.matrix()
    b = snap.peek_returns(key)
    assert b.equals(a) and b is not snap._raw.rows
    snap.returns(key)
    assert snap.peek_returns(key) is snap._returns[key]


# ---------------------------------------------------------------- imports stay light
def test_robustness_does_not_load_sklearn_or_scipy_stats(tmp_path):
    code = (
        "import sys, json, pandas as pd, honestsweep as hs\n"
        "from honestsweep.analysis import Snapshot, compute_robustness\n"
        "rows = [{'cache_key': f'k{x}{y}', 'params': json.dumps({'x': x, 'y': y}), 'code_hash': 'c', 'data_hash': 'd',"
        " 'status': 'ok', 'sharpe': 0.1 - 0.001 * ((x - 3) ** 2 + (y - 3) ** 2), 'n_obs': 100} for x in range(7) for y in range(7)]\n"
        "df = pd.DataFrame(rows)\n"
        "snap = Snapshot(all_trials=df, trials=df, n_external=0, ppy=252, data_hash='d')\n"
        "r = compute_robustness(snap)\n"
        "print('MODE', r.mode, [m for m in ('sklearn', 'scipy.stats', 'plotly') if m in sys.modules])\n")
    r = run_py("-c", code)
    assert r.returncode == 0, r.stderr
    assert "MODE lattice []" in r.stdout


def test_proposed_rows_are_excluded_through_the_ledgers_origin(tmp_path):
    """include_adaptive=False leaves out rows whose derived origin is 'proposed' (a proposals row whose basis
    predates them), not only Optuna rows; a proposal listing a config that already ran does not relabel it."""
    s = hs.Study("prop", data=g.noise(0), root=tmp_path / "prop")
    s.strategy(g.lag_momentum)
    s.run({"lookback": [3, 5, 8, 10, 15], "lag": [1, 2, 3]}, n_jobs=1, progress=False)
    res = s.results()
    base = res.robustness()
    assert base.n_adaptive_excluded == 0 and base.n_scoped == 15
    tr = s.ledger.trials()
    keys = [k for k in tr["cache_key"] if k != base.best_cache_key][:3]
    s.ledger.add_proposal("refine", {"last_trial_id": 0}, [{"cache_key": k, "params": {}, "reason": "t"} for k in keys])
    r = s.results().robustness()
    assert r.n_adaptive_excluded == 3 and r.n_scoped == 12 and r is not base
    inc = s.results().robustness(include_adaptive=True)
    assert inc.n_adaptive_included == 3 and "robust.adaptive" in codes(inc)
    assert s.results().honest().to_dict() == res.honest().to_dict()
    s.ledger.close()
