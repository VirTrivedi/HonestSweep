"""``Results.suggest()``: a pick among configurations that already ran, with reasons. Never a result.

The question it answers: "I would not use the argmax of a noisy surface; which observed configuration
is the centre of the good region?" It is a selection step on the same trials that produced the Sharpe
it reports, so that Sharpe is in-sample and selected. The pick has no PSR, DSR or verdict of its own:
the verdict stays the sweep's (rules R3 and R4 of docs/design/0.5.0.md), it changes no number, writes
nothing and adds no trial (so N is unchanged).

The rule (deterministic, no randomness; the same text is in docs/statistics.md). Scope, parameter
kinds, lattice or scatter mode and the neighbours are the ones ``compute_robustness`` uses, with the
same options (``neighbourhood``, ``include_adaptive``). Let ``b`` be the scoped configuration with the
highest own Sharpe (ties: lowest ``trial_id``, then smallest ``cache_key``).

1. The candidates are the scoped trials with a finite Sharpe that have at least ``min_coverage`` of
   their neighbour slots filled by a finite-Sharpe trial. Lattice mode: the axial (or full) lattice
   neighbours of the candidate's cell, categorical keys held at the candidate's own values, a slot
   being an in-bounds neighbour position. Scatter mode: the ``k = max(4, 2d)`` nearest trials with the
   candidate's categorical values, in the rescaled space, a slot being one of the ``k``.
2. When ``max_sharpe_loss`` is not None and the best Sharpe is above its threshold, a candidate must
   also have own Sharpe >= ``(1 - max_sharpe_loss)`` times the best's.
3. ``m(c)`` is the mean of the annualised Sharpe of ``c`` and its found neighbours (``math.fsum`` over
   the values sorted by cache key, so the order of the ledger rows cannot move the last digit).
4. The pick is the candidate with the largest ``m``; ties go to the higher own Sharpe, then to the
   lower ``trial_id``, then to the smaller ``cache_key``.
5. No candidate, or no parameter neighbourhood at all (mode ``none``): the pick is ``b`` itself,
   ``is_argmax`` is True, no smoothing was possible and ``suggest.low_coverage`` says so.

It is always a configuration that is in the ledger (R7): the Sharpe shown is observed, never
interpolated. Choosing different options is itself a choice the library cannot count (R8); they are
recorded on ``Suggestion.options``.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from .. import diagnostics as dg
from ..diagnostics import Diagnostic
from ..errors import NoSuccessfulTrialsError, UsageError
from .evidence import Evidence, freeze, thaw
from .robustness import RobustnessThresholds, _f, _json, compute_robustness, scatter_space
from .snapshot import Snapshot
from .verdict import Verdict

__all__ = ["LOW_COVERAGE_CANDIDATES", "Suggestion", "compute_suggestion"]

LOW_COVERAGE_CANDIDATES = 3   # suggest.low_coverage also fires when fewer candidates than this were smoothed
_ROBUST_CODES = ("robust.scope", "robust.adaptive", "robust.not_applicable")   # the robustness codes that apply


@dataclass(frozen=True, repr=False)
class Suggestion:
    """A selection among configurations that already ran, with the reasons for it.

    It is in-sample and was chosen from ``selected_from_n`` trials that are all counted in N: it is not
    an independent result, not a test and not an endorsement. It has no PSR, DSR or survival flag of
    its own; ``sweep_verdict`` is the sweep's verdict under the default policy, unchanged. The honest
    test of the pick is new data (a fresh study on a holdout).
    """

    params: Mapping                 # read-only, like Evidence.best_params
    cache_key: str
    is_argmax: bool
    sharpe_ann: float               # the pick's own in-sample Sharpe (observed, annualised)
    smoothed_sharpe_ann: float      # mean over its neighbourhood (its own Sharpe when no smoothing was possible)
    retention_of_best: float | None  # own Sharpe / the scope's best Sharpe; None when that is not positive
    rank_by_sharpe: int             # 1 = the best own Sharpe of the scope (ties share a rank)
    steps_from_best: Mapping        # ordered parameter name -> index steps from the argmax
    n_neighbours: int               # neighbours behind the smoothed figure (0: no smoothing)
    selected_from_n: int            # N the pick was selected out of (raw, as honest() counts it)
    selected_from_n_effective: float | None
    sweep_verdict: Verdict          # the sweep's verdict under the default policy, unchanged
    mode: str                       # "lattice", "scatter" or "none", as in Robustness
    reasons: tuple[str, ...]        # plain sentences, built from the numbers above
    options: Mapping                # the forking-path record
    diagnostics: tuple[Diagnostic, ...]
    independent: ClassVar[bool] = False

    def to_dict(self) -> dict:
        """JSON-ready: plain types, NaN as null."""
        return {"params": thaw(self.params), "cache_key": self.cache_key, "is_argmax": self.is_argmax,
                "sharpe_ann": _f(self.sharpe_ann), "smoothed_sharpe_ann": _f(self.smoothed_sharpe_ann),
                "retention_of_best": _f(self.retention_of_best), "rank_by_sharpe": self.rank_by_sharpe,
                "steps_from_best": _json(dict(self.steps_from_best)), "n_neighbours": self.n_neighbours,
                "selected_from_n": self.selected_from_n,
                "selected_from_n_effective": _f(self.selected_from_n_effective),
                "sweep_verdict": self.sweep_verdict.to_dict(), "mode": self.mode,
                "reasons": list(self.reasons), "options": _json(dict(self.options)),
                "diagnostics": [d.to_dict() for d in self.diagnostics], "independent": self.independent,
                "in_sample": True}

    def __repr__(self) -> str:
        return (f"Suggestion(params={thaw(self.params)!r}, sharpe_ann={self.sharpe_ann:.3f} (in-sample), "
                f"selected_from_n={self.selected_from_n}, sweep_verdict={self.sweep_verdict.status.value!r}, "
                "independent=False)")

    def __str__(self) -> str:
        head = (f"Selected among trials already run (in-sample, selected from N = {self.selected_from_n}; "
                f"not an independent result): {thaw(self.params)!r}, annualised Sharpe {self.sharpe_ann:.2f}. "
                f"The sweep's verdict is unchanged: {self.sweep_verdict.text}.")
        return "\n".join([head, *self.reasons])


class _P:
    """One scoped configuration: its cache key, annualised Sharpe (None: not finite), axis identities."""

    __slots__ = ("idents", "key", "labels", "oidx", "pos", "s")

    def __init__(self, pos: int, key: str, s: float | None, idents: tuple, labels: tuple):
        self.pos, self.key, self.s, self.idents, self.labels = pos, key, s, idents, labels
        self.oidx: tuple = ()


def _check(min_coverage, max_sharpe_loss, neighbourhood) -> None:
    if neighbourhood not in ("axial", "full"):
        raise UsageError(f"neighbourhood must be 'axial' or 'full', got {neighbourhood!r}")
    if isinstance(min_coverage, bool) or not isinstance(min_coverage, (int, float)) \
            or not 0.0 <= float(min_coverage) <= 1.0:
        raise UsageError(f"min_coverage must be a number between 0 and 1, got {min_coverage!r}")
    if max_sharpe_loss is not None and (isinstance(max_sharpe_loss, bool)
                                        or not isinstance(max_sharpe_loss, (int, float))
                                        or not 0.0 <= float(max_sharpe_loss) <= 1.0):
        raise UsageError(f"max_sharpe_loss must be None or a fraction between 0 and 1, got {max_sharpe_loss!r}")


def compute_suggestion(snap: Snapshot, evidence: Evidence, verdict: Verdict, *, min_coverage: float = 0.5,
                       max_sharpe_loss: float | None = 0.25, neighbourhood: str = "axial",
                       include_adaptive: bool = False, S: int = 16, seed: int = 0,
                       adaptive_keys: frozenset = frozenset()) -> Suggestion:
    """The suggestion for the snapshot, memoised on it by its options. ``evidence`` and ``verdict`` are the
    sweep's own (``Results.suggest`` passes its cached ones); they only supply ``selected_from_n``,
    ``selected_from_n_effective`` and ``sweep_verdict``. Raises ``NoSuccessfulTrialsError`` when no trial
    has a finite Sharpe and ``UsageError`` for a bad option."""
    _check(min_coverage, max_sharpe_loss, neighbourhood)
    extra = frozenset(adaptive_keys)
    mc = float(min_coverage)
    ml = None if max_sharpe_loss is None else float(max_sharpe_loss)
    key = ("suggest", mc, ml, neighbourhood, bool(include_adaptive), int(S), int(seed), extra)
    return snap.memo(key, lambda: _build(snap, evidence, verdict, mc, ml, neighbourhood, bool(include_adaptive),
                                         int(S), int(seed), extra))


def _build(snap: Snapshot, ev: Evidence, verdict: Verdict, min_coverage: float, max_loss: float | None,
           neighbourhood: str, include_adaptive: bool, S: int, seed: int, extra: frozenset) -> Suggestion:
    r = compute_robustness(snap, neighbourhood=neighbourhood, include_adaptive=include_adaptive,
                           adaptive_keys=extra)
    th = r.thresholds
    ok = snap.ok
    tid: dict = {}
    if "trial_id" in ok.columns:
        tid = {k: int(v) for k, v in zip(ok["cache_key"], ok["trial_id"], strict=True)}

    def order(k: str) -> tuple:
        return (tid.get(k, math.inf), k)        # lower trial_id first, then the smaller cache_key

    pts = [_P(i, p[0], p[1], p[2], p[3]) for i, p in enumerate(r._points)]
    fin = [p for p in pts if p.s is not None]
    if not fin:
        raise NoSuccessfulTrialsError("no trial has a finite Sharpe")
    best = next((p for p in fin if p.key == r.best_cache_key), None)   # the robustness best: honest()'s tie rule
    if best is None:
        raise NoSuccessfulTrialsError("no trial has a finite Sharpe")
    sb = float(best.s)                                      # type: ignore[arg-type]
    root = math.sqrt(snap.ppy)
    sb_positive = sb > float(th.get("min_best_sharpe", 1e-9)) * root

    ordered = [a for a in r.axes if a.kind == "ordered"]
    d = len(ordered)
    idx_maps = [{float(v): i for i, v in enumerate(a.values)} for a in ordered]
    for p in pts:
        p.oidx = tuple(m[float(p.idents[k])] for k, m in enumerate(idx_maps))

    # --- neighbour finding, per candidate ---------------------------------------------------------
    finder: Any = None
    if r.mode == "lattice":
        cells: dict = {}
        for p in sorted(fin, key=lambda p: p.key):
            ck = (p.oidx, p.idents[d:])
            if ck not in cells or p.s > cells[ck].s:
                cells[ck] = p
        sizes = [len(a.values) for a in ordered]
        offsets = ([tuple(s if j == k else 0 for j in range(d)) for k in range(d) for s in (-1, 1)]
                   if neighbourhood == "axial" else [o for o in product((-1, 0, 1), repeat=d) if any(o)])

        def find_lattice(p: _P) -> tuple[int, list]:
            slots, got = 0, []
            for off in offsets:
                idx = tuple(p.oidx[k] + off[k] for k in range(d))
                if not all(0 <= idx[k] < sizes[k] for k in range(d)):
                    continue
                slots += 1
                nb = cells.get((idx, p.idents[d:]))
                if nb is not None:
                    got.append(nb)
            return slots, got

        finder = find_lattice
        cand_pool = sorted(cells.values(), key=lambda p: p.key)   # one representative per cell
    elif r.mode == "scatter":
        scale_map = dict(r.options.get("scale", {}))
        xs = scatter_space([[float(p.labels[k]) for p in pts] for k in range(d)],
                           [a.name for a in ordered], scale_map,
                           RobustnessThresholds(**dict(th)))
        k_near = max(int(th["k_min"]), int(th["k_per_axis"]) * d)
        rank = np.empty(len(pts), dtype=np.int64)
        rank[np.argsort(np.array([p.key for p in pts]), kind="stable")] = np.arange(len(pts))
        groups: dict = {}
        ctok = np.array([groups.setdefault(p.idents[d:], len(groups)) for p in pts], dtype=np.int64)
        svals = np.array([np.nan if p.s is None else p.s for p in pts])

        def find_scatter(p: _P) -> tuple[int, list]:
            diff = xs - xs[p.pos]
            dist = np.sqrt((diff * diff).sum(axis=1))
            same = ctok == ctok[p.pos]
            dist[~same] = np.inf
            dist[p.pos] = np.inf
            valid = int(np.isfinite(dist).sum())
            kk = min(k_near, valid)
            if kk == 0:
                return k_near, []
            t = np.partition(dist, kk - 1)[kk - 1]
            strict = np.flatnonzero(dist < t)
            ties = np.flatnonzero(dist == t)
            ties = ties[np.argsort(rank[ties], kind="stable")]
            take = np.concatenate([strict, ties[: kk - len(strict)]])
            return k_near, [pts[int(i)] for i in take if np.isfinite(svals[int(i)])]

        finder = find_scatter
        cand_pool = sorted(fin, key=lambda p: p.key)
    else:
        cand_pool = []

    def smooth(p: _P, got: list) -> float:
        return math.fsum(sorted([p.s, *(q.s for q in got)])) / (1 + len(got))   # type: ignore[arg-type,type-var]

    def tie_key(m: float) -> float:
        return float(f"{m:.12g}")      # a mean of 3 to 5 equal values can differ by one ulp; ties are decided on 12 digits

    covered: list[tuple[_P, float, list]] = []       # enough neighbours, before the Sharpe-loss bound
    best_mean: float | None = None
    for p in cand_pool:
        slots, got = finder(p)
        if slots <= 0 or len(got) / slots < min_coverage:
            continue
        m = smooth(p, got)
        if p.key == best.key:
            best_mean = m
        covered.append((p, m, got))

    def rank_key(c: tuple) -> tuple:
        return (-tie_key(c[1]), -c[0].s, order(c[0].key))

    cands = [c for c in covered
             if not (max_loss is not None and sb_positive and c[0].s < (1.0 - max_loss) * sb)]   # type: ignore[operator]
    top_covered = min(covered, key=rank_key) if covered else None
    bound_dropped = top_covered is not None and bool(cands) and top_covered[0].key != min(cands, key=rank_key)[0].key

    fallback_reason = None
    if not cands:
        pick, pick_m, got = best, float(sb), []
        if r.mode == "none":
            fallback_reason = "there is no parameter neighbourhood to smooth over"
        elif covered:
            fallback_reason = (f"no configuration with at least {min_coverage:g} of its neighbour slots filled has an "
                               f"own Sharpe within {max_loss:g} of the best's, so no smoothing was possible")
        else:
            fallback_reason = (f"no configuration has at least {min_coverage:g} of its neighbour slots filled, "
                               "so no smoothing was possible")
    else:
        pick, pick_m, got = min(cands, key=rank_key)

    s_pick = float(pick.s)                                  # type: ignore[arg-type]
    retention = s_pick / sb if sb_positive else None
    rank_by = 1 + len([p for p in fin if float(p.s) > s_pick])    # type: ignore[arg-type]
    steps = MappingProxyType({a.name: int(pick.oidx[k] - best.oidx[k]) for k, a in enumerate(ordered)})
    edge_axes = [a.name for k, a in enumerate(ordered) if pick.oidx[k] in (0, len(a.values) - 1)]

    # --- the diagnostics and the reasons ----------------------------------------------------------
    diags: list[Diagnostic] = []
    if not verdict.survives:
        diags.append(dg.suggest_sweep_not_surviving(verdict.status.value, ev.n_trials_raw))
    if edge_axes:
        diags.append(dg.suggest_is_edge(edge_axes))
    if fallback_reason is not None or len(covered) < LOW_COVERAGE_CANDIDATES:
        diags.append(dg.suggest_low_coverage(len(covered), fallback_reason or
                                             f"fewer than {LOW_COVERAGE_CANDIDATES} configurations had enough neighbours"))
    diags.extend(x for x in r.diagnostics if x.code in _ROBUST_CODES)

    n_raw = ev.n_trials_raw

    def params_of(key: str):
        return json.loads(ok.loc[ok["cache_key"] == key, "params"].iloc[0])

    tail = f"In-sample and selected from N = {n_raw} trials; not an independent result."
    reasons: list[str] = []
    if fallback_reason is None:
        share = (f"{100 * retention:.0f} percent of the best's" if retention is not None else
                 "not comparable to the best's (the best Sharpe is not positive)")
        region = ("the region where the mean annualised Sharpe is highest" if not bound_dropped else
                  "the region with the highest mean annualised Sharpe among those whose own Sharpe is within "
                  f"{100 * max_loss:g} percent of the best's")          # type: ignore[operator]
        reasons.append(f"Centre of {region} ({pick_m:.2f} over {1 + len(got)} configs); its own Sharpe "
                       f"{s_pick:.2f} is {share}. {tail}")
    else:
        reasons.append(f"The configuration with the highest own Sharpe in this scope ({s_pick:.2f} annualised): "
                       f"{fallback_reason}. {tail}")
    if bound_dropped and top_covered is not None:
        tp, tm, _ = top_covered
        reasons.append(f"The region with the highest mean ({tm:.2f}, centred on {params_of(tp.key)!r}) was set aside "
                       f"because its own Sharpe {tp.s:.2f} is below {100 * (1 - max_loss):g} percent of the best's "  # type: ignore[operator]
                       f"({sb:.2f}); max_sharpe_loss=None removes that bound.")
    if pick.key == best.key:
        if fallback_reason is None:
            reasons.append("It is also the configuration with the highest own Sharpe in this scope.")
    else:
        moved = ", ".join(f"{n} by {v:+d} step(s)" for n, v in steps.items() if v) or "a categorical level"
        cost = (f"it gives up {100 * (1 - retention):.0f} percent of the best's own Sharpe ({sb:.2f})"
                if retention is not None else f"the best's own Sharpe is {sb:.2f}")
        why = (f"whose own neighbourhood mean is {best_mean:.2f}" if best_mean is not None else
               "which has too few neighbours to be smoothed")
        reasons.append(f"It is not the highest-Sharpe configuration (rank {rank_by} by own Sharpe; moved {moved} "
                       f"from it); {cost}. The highest-Sharpe configuration was passed over, {why}.")
    reasons.append(f"Chosen among the {r.n_scoped} run configurations of the best's code version "
                   f"(mode {r.mode}); N = {n_raw} counts every trial that ran"
                   + (f", {ev.n_trials_external} external" if ev.n_trials_external else "") + ".")
    if not r.best_is_overall_best:
        sh = pd.to_numeric(ok["sharpe"], errors="coerce").to_numpy(dtype=float)
        ov = int(np.argmax(np.where(np.isfinite(sh), sh, -np.inf)))
        adaptive_ov = ("optuna_trial" in ok.columns and bool(ok["optuna_trial"].notna().iat[ov])) \
            or ok["cache_key"].iat[ov] in extra
        why_out = ("was chosen adaptively (include_adaptive=False)" if adaptive_ov and not include_adaptive else
                   "has a non-finite value in a numeric parameter, so it is off the parameter lattice")
        reasons.append(f"The highest-Sharpe trial of the whole ledger {why_out} and is outside this scope; "
                       "retention, rank and steps refer to the best of the scope.")
    if not verdict.survives:
        reasons.append(f"The sweep does not survive deflation (verdict: {verdict.text}), so this says where "
                       "the in-sample surface is highest, not where a real edge is.")

    options = MappingProxyType({"min_coverage": min_coverage, "max_sharpe_loss": max_loss,
                                "neighbourhood": neighbourhood, "include_adaptive": include_adaptive,
                                "S": S, "seed": seed, "thresholds_version": r.thresholds_version})
    brow = ok.loc[ok["cache_key"] == pick.key, "params"].iloc[0]
    return Suggestion(
        params=freeze(json.loads(brow)), cache_key=pick.key, is_argmax=pick.key == best.key, sharpe_ann=s_pick,
        smoothed_sharpe_ann=float(pick_m), retention_of_best=retention, rank_by_sharpe=rank_by,
        steps_from_best=steps, n_neighbours=len(got), selected_from_n=n_raw,
        selected_from_n_effective=ev.n_trials_effective, sweep_verdict=verdict, mode=r.mode,
        reasons=tuple(reasons), options=options, diagnostics=tuple(diags))
