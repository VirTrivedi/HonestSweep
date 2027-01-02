"""Parameter robustness: how fast the best configuration's Sharpe falls away when its parameters move.

A diagnostic over one Snapshot, never a correction: it does not enter ``Evidence``, ``Honest`` or the
verdict, never changes N, and has no p-value (the best is an argmax, so its Sharpe and its drop are
both biased upward; see docs/statistics.md, "Parameter robustness"). Everything is computed from the
snapshot's trial table, plus at most ``2d + 1`` returns files for the optional ``z`` column.

Definitions (the same text is in docs/statistics.md):

* Scope. The ok trials of the snapshot (current data hash) whose ``code_hash`` is the overall best's.
  Adaptively chosen rows (an Optuna trial, or one in ``adaptive_keys``) are left out unless
  ``include_adaptive``; the best ``b`` of the analysis is then the argmax of the rows that remain
  (so ``r_n <= 1``), which can differ from ``Results.best()`` when that was an adaptive row.
* Kinds. Per parameter name: constant (one value), ordered (finite int/float, not bool, at least 3
  distinct values), categorical (everything else, including a key absent from some trials).
* Lattice mode: with one ordered key always (its cells are its own values, neighbours are one step in rank
  order); with two or more, when at least 50 percent of the cells of the product of the ordered keys' distinct
  values hold a trial. Numeric values within a relative 1e-9 are one axis value. Neighbours are the configs one
  index step away on one axis (axial) or in any subset of axes (full, at most 3 axes), with every other key,
  categorical ones included, equal to the best's. Otherwise (or when every included row is adaptive) scatter
  mode: the ``k = max(4, 2d)`` nearest trials in the rescaled ordered space among those with the best's
  categorical values.
* Retention ``r_n = S_n / S_b`` (per-period Sharpes; only defined when ``S_b > 0``); ``median_retention``,
  ``worst_retention`` (the minimum), ``plateau_score = clip(median_retention, 0, 1)``.
* ``robust.spike`` (lattice mode, at least 2 neighbours found): worst < 0.5 or median < 0.8
  (``ROBUSTNESS_V1``).
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import product
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import pandas as pd

from .. import diagnostics as dg
from ..diagnostics import Diagnostic
from ..errors import NoSuccessfulTrialsError, UsageError
from .snapshot import Snapshot

__all__ = [
    "ROBUSTNESS_V1",
    "AxisResult",
    "NeighbourPoint",
    "Robustness",
    "RobustnessThresholds",
    "compute_robustness",
    "scatter_space",
]

_ABSENT = "\x00absent"        # identity token of "this key is not in the trial's params"; not valid JSON
_ABSENT_LABEL = "<absent>"


@dataclass(frozen=True)
class RobustnessThresholds:
    """The conventions behind the robustness diagnostics, as one named, versioned set (rule R9).

    Like ``DSR_MIN`` and ``PBO_MAX`` these are conventions, not derived quantities. Changing one is a
    new version, not an edit: every ``Robustness`` records ``thresholds_version``.
    """

    version: int
    spike_worst: float          # robust.spike when worst retention is below this ...
    spike_median: float         # ... or median retention is below this
    lattice_fill: float = 0.5   # lattice mode needs this share of the product's cells to hold a trial (d >= 2)
    merge_rel_tol: float = 1e-9  # numeric axis values this close (relative) are one value: 0.1 + 0.2 and 0.3
    min_best_sharpe: float = 1e-9   # per-period; retention is undefined when the best Sharpe is not above this
    min_trials: int = 6         # fewer scoped ok trials: mode "none"
    thin_fraction: float = 0.5  # robust.thin when fewer than this share of the neighbour slots were found
    scatter_radius: float = 0.25   # robust.thin when the neighbourhood reaches this far on an axis (scatter)
    k_per_axis: int = 2         # scatter neighbours: max(k_min, k_per_axis * d)
    k_min: int = 4
    min_overlap: int = 20       # z needs at least this many common periods
    log_decades: float = 2.0    # auto log scale in scatter mode when all values > 0 and span more than this
    full_max_axes: int = 3      # neighbourhood="full" needs at most this many ordered keys

    def to_dict(self) -> dict:
        return dict(self.__dict__)


ROBUSTNESS_V1 = RobustnessThresholds(version=1, spike_worst=0.5, spike_median=0.8)


@dataclass(frozen=True)
class NeighbourPoint:
    cache_key: str
    value: Any                   # the neighbour's value of this key
    sharpe_ann: float
    drop: float                  # annualised S_b - S_n
    z: float | None              # drop over the standard error of the difference of two Sharpes on common dates

    def to_dict(self) -> dict:
        return {"cache_key": self.cache_key, "value": _json(self.value), "sharpe_ann": _f(self.sharpe_ann),
                "drop": _f(self.drop), "z": _f(self.z)}


@dataclass(frozen=True)
class AxisResult:
    name: str
    kind: Literal["ordered", "categorical"]
    values: tuple                # sorted distinct values seen (ordered) or level labels (categorical)
    best_index: int
    lo: NeighbourPoint | None
    hi: NeighbourPoint | None
    at_edge: bool
    level_best: Mapping | None   # categorical only: level label -> best annualised Sharpe at that level
    n_slots: int = 0             # neighbour positions on this axis (0 to 2; always 0 for a categorical key)
    n_found: int = 0

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "values": [_json(v) for v in self.values],
                "best_index": self.best_index, "lo": None if self.lo is None else self.lo.to_dict(),
                "hi": None if self.hi is None else self.hi.to_dict(), "at_edge": self.at_edge,
                "level_best": None if self.level_best is None else
                {str(k): _f(v) for k, v in self.level_best.items()},
                "n_slots": self.n_slots, "n_found": self.n_found}


@dataclass(frozen=True)
class Robustness:
    mode: Literal["lattice", "scatter", "none"]
    code_hash: str
    best_cache_key: str
    best_sharpe_ann: float | None
    axes: tuple[AxisResult, ...]
    plateau_score: float | None
    median_retention: float | None
    worst_retention: float | None
    n_slots: int
    n_found: int
    radius: float | None           # scatter mode: largest per-axis offset of the k neighbours, in axis ranges
    include_adaptive: bool
    thresholds_version: int
    options: Mapping               # neighbourhood, scale, include_adaptive: the forking-path record
    diagnostics: tuple[Diagnostic, ...]
    n_scoped: int = 0              # trials the analysis used (the best's code version, adaptive rows per options)
    n_adaptive_included: int = 0
    n_adaptive_excluded: int = 0
    n_off_lattice: int = 0         # configs with a non-finite value in a numeric key, left out of the neighbour logic
    best_is_overall_best: bool = True   # False when the overall best was an excluded adaptive row
    thresholds: Mapping = field(default_factory=dict)
    # the scoped table behind profile() and surface(): (cache_key, sharpe_ann or None, identities, labels),
    # identities and labels aligned with ``axes``; private, and every frame built from it is a fresh copy
    _points: tuple = field(default=(), repr=False, compare=False)

    # -- derived views ------------------------------------------------------------------------
    def to_frame(self) -> pd.DataFrame:
        """One row per axis and side: ``lo``/``hi`` for an ordered axis, one row per level (``level``) for a
        categorical one. ``drop`` and ``z`` are against the best; the levels' ``sharpe_ann`` is the best Sharpe
        at that level (the other parameters were chosen per level by argmax, so it is not a like-for-like
        comparison)."""
        rows = []
        for a in self.axes:
            if a.kind == "ordered":
                for side, p in (("lo", a.lo), ("hi", a.hi)):
                    if p is not None:
                        rows.append({"axis": a.name, "kind": a.kind, "side": side, "value": p.value,
                                     "cache_key": p.cache_key, "sharpe_ann": p.sharpe_ann, "drop": p.drop,
                                     "z": p.z, "at_edge": a.at_edge})
            elif a.level_best is not None:
                for level, s in a.level_best.items():
                    drop = None if self.best_sharpe_ann is None or s is None else self.best_sharpe_ann - s
                    rows.append({"axis": a.name, "kind": a.kind, "side": "level", "value": level,
                                 "cache_key": None, "sharpe_ann": s, "drop": drop, "z": None,
                                 "at_edge": False})
        cols = ["axis", "kind", "side", "value", "cache_key", "sharpe_ann", "drop", "z", "at_edge"]
        return pd.DataFrame(rows, columns=cols)

    def _axis_index(self, name: str) -> int:
        for i, a in enumerate(self.axes):
            if a.name == name:
                return i
        known = [a.name for a in self.axes]
        raise UsageError(f"{name!r} is not a varying parameter of this analysis (known: {known})")

    def _best_point(self) -> tuple | None:
        return next((p for p in self._points if p[0] == self.best_cache_key), None)

    def _slice(self, free: tuple[int, ...]) -> list[tuple]:
        best = self._best_point()
        if best is None:
            return []
        return [p for p in self._points
                if all(p[2][j] == best[2][j] for j in range(len(self.axes)) if j not in free)]

    def _order(self, i: int, ident_values: list) -> list:
        return sorted(ident_values, key=(lambda v: v) if self.axes[i].kind == "ordered" else str)

    def profile(self, name: str) -> pd.DataFrame:
        """Sharpe along one axis with every other parameter held at the best's value: the run trials
        on that line (``value``, ``cache_key``, ``sharpe_ann``, ``is_best``), sorted by value."""
        i = self._axis_index(name)
        rows = [{"value": p[3][i], "cache_key": p[0], "sharpe_ann": p[1], "is_best": p[0] == self.best_cache_key,
                 "_s": p[2][i]} for p in self._slice((i,))]
        df = pd.DataFrame(rows, columns=["value", "cache_key", "sharpe_ann", "is_best", "_s"])
        if not df.empty:
            key = df["_s"] if self.axes[i].kind == "ordered" else df["_s"].astype(str)
            df = df.assign(_k=key).sort_values(["_k", "cache_key"]).drop(columns=["_k"])
        return df.drop(columns=["_s"]).reset_index(drop=True)

    def surface(self, x: str, y: str) -> pd.DataFrame:
        """The slice through the best over two axes (every other parameter held at the best's value), as a
        pivot: rows are ``y`` values, columns are ``x`` values, cells the annualised Sharpe (NaN where no
        trial ran). Not a max-projection: the report's parameter heatmap takes the maximum over the hidden
        parameters, which is a more optimistic picture."""
        i, j = self._axis_index(x), self._axis_index(y)
        if i == j:
            raise UsageError("surface() needs two different parameters")
        pts = self._slice((i, j))
        xlab = {p[2][i]: p[3][i] for p in pts}
        ylab = {p[2][j]: p[3][j] for p in pts}
        xs, ys = self._order(i, list(xlab)), self._order(j, list(ylab))
        grid = np.full((len(ys), len(xs)), np.nan)
        for p in pts:
            if p[1] is not None:
                grid[ys.index(p[2][j]), xs.index(p[2][i])] = p[1]
        return pd.DataFrame(grid, index=pd.Index([ylab[v] for v in ys], name=y),
                            columns=pd.Index([xlab[v] for v in xs], name=x))

    def to_dict(self) -> dict:
        """JSON-ready: plain types, NaN as null."""
        return {"mode": self.mode, "code_hash": self.code_hash, "best_cache_key": self.best_cache_key,
                "best_sharpe_ann": _f(self.best_sharpe_ann), "axes": [a.to_dict() for a in self.axes],
                "plateau_score": _f(self.plateau_score), "median_retention": _f(self.median_retention),
                "worst_retention": _f(self.worst_retention), "n_slots": self.n_slots, "n_found": self.n_found,
                "radius": _f(self.radius), "include_adaptive": self.include_adaptive,
                "thresholds_version": self.thresholds_version, "thresholds": _json(dict(self.thresholds)),
                "options": _json(dict(self.options)), "n_scoped": self.n_scoped,
                "n_adaptive_included": self.n_adaptive_included,
                "n_adaptive_excluded": self.n_adaptive_excluded,
                "best_is_overall_best": self.best_is_overall_best, "n_off_lattice": self.n_off_lattice,
                "diagnostics": [d.to_dict() for d in self.diagnostics]}


# -- small helpers ---------------------------------------------------------------------------
def _f(x) -> float | None:
    """A JSON-safe float: None for None and for non-finite values."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _json(v):
    """Plain JSON-able copy: numpy scalars to Python, mappings to dicts, sequences to lists, NaN to None."""
    if isinstance(v, Mapping):
        return {str(k): _json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return _f(v)
    return v


def _token(v) -> str:
    """Identity of a value: its canonical JSON. True, 1 and 1.0 are three different tokens."""
    return json.dumps(v, sort_keys=True, separators=(",", ":"))


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _labels(tokens: list[str], raw: dict) -> dict[str, str]:
    """token -> display label: a string level shows as itself, the absent level as ``<absent>``, anything
    else as its JSON; a clash between two labels falls back to the token for the clashing ones."""
    lab = {}
    for t in tokens:
        v = raw.get(t)
        lab[t] = _ABSENT_LABEL if t == _ABSENT else v if isinstance(v, str) else t
    seen: dict = {}
    for t, s in lab.items():
        seen.setdefault(s, []).append(t)
    for s, ts in seen.items():
        if len(ts) > 1:
            for t in ts:
                lab[t] = _ABSENT_LABEL if t == _ABSENT else t
    return lab


class _Cfg:
    __slots__ = ("adaptive", "cache_key", "params", "sharpe")

    def __init__(self, cache_key: str, sharpe: float, params: dict, adaptive: bool):
        self.cache_key, self.sharpe, self.params, self.adaptive = cache_key, sharpe, params, adaptive


def _z(sb: float, sn: float, rb: pd.Series, rn: pd.Series, min_overlap: int) -> float | None:
    """(S_b - S_n) / se of the difference of two Sharpes on their common dates, per period, iid as PSR:
    Var(S) = (1 + S^2/2)/T and Var(S_b - S_n) = Vb + Vn - 2 rho sqrt(Vb Vn). None when undefined."""
    try:
        both = pd.concat([rb, rn], axis=1, join="inner").dropna()
    except Exception:  # noqa: BLE001 - repeated index labels and the like: the column is then undefined
        return None
    T = len(both)
    if T < min_overlap:
        return None
    a, b = both.iloc[:, 0].to_numpy(dtype=float), both.iloc[:, 1].to_numpy(dtype=float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    rho = float(np.clip(np.corrcoef(a, b)[0, 1], -1.0, 1.0))
    if not math.isfinite(rho):
        return None
    vb, vn = (1 + sb * sb / 2) / T, (1 + sn * sn / 2) / T
    var = vb + vn - 2 * rho * math.sqrt(vb * vn)
    if not math.isfinite(var) or var <= 1e-12 * (vb + vn):
        return None
    z = (sb - sn) / math.sqrt(var)
    return z if math.isfinite(z) else None


# -- the plan: scope, kinds, mode --------------------------------------------------------------
@dataclass
class _Axis:
    name: str
    kind: str
    vals: list                    # ordered: sorted list of (float, native); categorical: sorted tokens
    labels: dict = field(default_factory=dict)   # categorical: token -> label
    rep: dict = field(default_factory=dict)      # ordered: every float seen -> the axis value it merged into


def _scale_names(scale) -> tuple:
    """``scale`` as a sorted tuple of (name, 'linear' | 'log'), shape-checked; it is also the memo key."""
    if scale is None:
        return ()
    if not isinstance(scale, Mapping):
        raise UsageError(f"scale must be a mapping of parameter name to 'linear' or 'log', got {type(scale).__name__}")
    for name, how in scale.items():
        if not isinstance(name, str):
            raise UsageError(f"scale names must be strings, got {name!r}")
        if how not in ("linear", "log"):
            raise UsageError(f"scale[{name!r}] must be 'linear' or 'log', got {how!r}")
    return tuple(sorted(scale.items()))


def compute_robustness(snap: Snapshot, *, neighbourhood: str = "axial", include_adaptive: bool = False,
                       scale: Mapping | None = None, adaptive_keys: frozenset = frozenset(),
                       thresholds: RobustnessThresholds = ROBUSTNESS_V1) -> Robustness:
    """The robustness of the snapshot's best configuration, memoised on the snapshot by its options.

    ``adaptive_keys`` are cache keys to treat as adaptive besides the ledger's ``optuna_trial`` marker
    (the proposals table, once the ledger has one); none by default. Raises ``NoSuccessfulTrialsError``
    when no trial is ok and ``UsageError`` for a bad option.
    """
    if neighbourhood not in ("axial", "full"):
        raise UsageError(f"neighbourhood must be 'axial' or 'full', got {neighbourhood!r}")
    scale_key = _scale_names(scale)
    extra = frozenset(adaptive_keys)
    key = ("robustness", neighbourhood, bool(include_adaptive), scale_key, extra, thresholds)
    return snap.memo(key, lambda: _compute(snap, neighbourhood, bool(include_adaptive), scale_key, extra, thresholds))


def _groups(values, rel_tol: float) -> dict[float, float]:
    """float -> representative: sorted values closer than ``rel_tol`` (relative) to the previous one merge."""
    rep: dict[float, float] = {}
    last = None
    for v in sorted(set(values)):
        if last is not None and math.isclose(v, last, rel_tol=rel_tol, abs_tol=0.0):
            rep[v] = rep[last]
        else:
            rep[v] = v
        last = v
    return rep


def _nonfinite_marker(v) -> bool:
    """A non-finite number as the ledger stores it (``{"$f": "nan"|"inf"|"-inf"}``) or as a raw float."""
    if isinstance(v, float):
        return not math.isfinite(v)
    return isinstance(v, dict) and len(v) == 1 and v.get("$f") in ("nan", "inf", "-inf")


def _drop_off_lattice(cfgs: list[_Cfg], th: RobustnessThresholds) -> tuple[list[_Cfg], int]:
    """Configs with a non-finite value in an otherwise numeric key (at least 3 distinct finite values, every
    trial has the key) cannot be placed on that axis: they are dropped from the neighbour logic and counted,
    instead of demoting the whole key to categorical."""
    drop: set[str] = set()
    for name in sorted({k for c in cfgs for k in c.params}):
        if any(name not in c.params for c in cfgs):
            continue
        vals = [c.params[name] for c in cfgs]
        bad = [_nonfinite_marker(v) for v in vals]
        good = [v for v, b in zip(vals, bad, strict=True) if not b]
        if not any(bad) or not all(_is_num(v) for v in good):
            continue
        if len(set(_groups([float(v) for v in good], th.merge_rel_tol).values())) >= 3:
            drop.update(c.cache_key for c, b in zip(cfgs, bad, strict=True) if b)
    return [c for c in cfgs if c.cache_key not in drop], len(drop)


def _classify(cfgs: list[_Cfg], th: RobustnessThresholds = ROBUSTNESS_V1) -> list[_Axis]:
    """The non-constant parameters as ordered or categorical axes (each key classified once)."""
    out: list[_Axis] = []
    for name in sorted({k for c in cfgs for k in c.params}):
        toks = [_ABSENT if name not in c.params else _token(c.params[name]) for c in cfgs]
        present = [c.params[name] for c in cfgs if name in c.params]
        if len(present) == len(cfgs) and all(_is_num(v) for v in present):
            rep = _groups([float(v) for v in present], th.merge_rel_tol)
            uniq: dict[float, Any] = {}      # axis value -> its native spelling (every representative is a seen value)
            for v in present:
                if float(v) == rep[float(v)]:
                    uniq.setdefault(float(v), v)
            if len(uniq) == 1:
                continue
            if len(uniq) >= 3:
                out.append(_Axis(name, "ordered", sorted(uniq.items()), rep=rep))
                continue
        elif len(set(toks)) == 1:
            continue
        raw = {_token(c.params[name]): c.params[name] for c in cfgs if name in c.params}
        levels = sorted(set(toks))
        out.append(_Axis(name, "categorical", levels, _labels(levels, raw)))
    return out


def scatter_space(columns: list, names: list, scale_map: Mapping, th: RobustnessThresholds) -> np.ndarray:
    """The ordered keys rescaled to [0, 1] (one column per key, one row per config): min-max of the raw value, or of
    its base-10 log when ``scale`` says so or all values are positive and span more than ``log_decades`` decades.
    Shared by the robustness scatter mode and ``suggest``, so both see the same space."""
    xs = np.empty((len(columns[0]) if columns else 0, len(columns)))
    for k, (col, name) in enumerate(zip(columns, names, strict=True)):
        raw = np.array(col, dtype=float)
        how = scale_map.get(name)
        lo_v, hi_v = float(np.min(raw)), float(np.max(raw))
        if how == "log" or (how is None and lo_v > 0 and hi_v / lo_v > 10 ** th.log_decades):
            if lo_v <= 0:
                raise UsageError(f"scale[{name!r}]='log' needs every value to be positive, "
                                 f"but {name!r} has {lo_v:g}")
            raw = np.log10(raw)
        xs[:, k] = (raw - np.min(raw)) / (np.max(raw) - np.min(raw))
    return xs


def _compute(snap: Snapshot, neighbourhood: str, include_adaptive: bool, scale_opt: tuple,
             adaptive_keys: frozenset, th: RobustnessThresholds) -> Robustness:
    ok = snap.ok
    if ok.empty:
        raise NoSuccessfulTrialsError("no successful trials")
    root = math.sqrt(snap.ppy)
    cache_keys = ok["cache_key"].tolist()
    sharpes = pd.to_numeric(ok["sharpe"], errors="coerce").to_numpy(dtype=float)
    codes = ok["code_hash"].tolist()
    optuna = (ok["optuna_trial"].notna().to_numpy() if "optuna_trial" in ok.columns
              else np.zeros(len(ok), dtype=bool))
    adaptive = [bool(optuna[i]) or cache_keys[i] in adaptive_keys for i in range(len(ok))]
    finite = np.isfinite(sharpes)
    overall = int(np.argmax(np.where(finite, sharpes, -np.inf))) if finite.any() else 0  # first maximum
    code_hash = codes[overall]
    scoped = [i for i in range(len(ok)) if codes[i] == code_hash]
    n_other_versions = len({c for c in codes if c != code_hash})
    n_other_trials = len(ok) - len(scoped)

    # scope: adaptive rows are out unless asked for, or unless nothing else is left
    fixed = [i for i in scoped if not adaptive[i]]
    only_adaptive = not fixed
    included = scoped if (include_adaptive or only_adaptive) else fixed
    n_adaptive_included = sum(1 for i in included if adaptive[i])
    n_adaptive_excluded = sum(1 for i in scoped if adaptive[i]) - n_adaptive_included

    cfgs: list[_Cfg] = []
    for i in included:
        try:
            p = json.loads(ok["params"].iat[i])
        except (TypeError, ValueError):
            continue
        if isinstance(p, dict):
            cfgs.append(_Cfg(cache_keys[i], float(sharpes[i]), p, adaptive[i]))
    cfgs, n_off_lattice = _drop_off_lattice(cfgs, th)
    unknown = [n for n, _ in scale_opt if n not in {k for c in cfgs for k in c.params}]
    if unknown:
        raise UsageError(f"scale names {unknown[0]!r}, which is not a parameter of the best's code version")
    scale_map = dict(scale_opt)
    options = MappingProxyType({"neighbourhood": neighbourhood, "include_adaptive": include_adaptive,
                                "scale": MappingProxyType(scale_map)})
    head: list[Diagnostic] = []
    scope_d = dg.robust_scope(n_other_versions, n_other_trials)
    if scope_d is not None:
        head.append(scope_d)
    if n_adaptive_included:
        head.append(dg.robust_adaptive(n_adaptive_included, len(cfgs),
                                       "only_adaptive" if only_adaptive and not include_adaptive else "requested"))

    def result(mode: str, best: _Cfg | None, axes=(), points=(), reason: str | None = None,
               tail: tuple = (), plateau=None, median=None, worst=None, n_slots=0, n_found=0,
               radius=None) -> Robustness:
        diags = [*head, *([dg.robust_not_applicable(reason)] if reason else []), *tail]
        b_key = best.cache_key if best is not None else cache_keys[overall]
        b_s = None if best is None else _f(best.sharpe * root)
        return Robustness(
            mode=mode, code_hash=code_hash, best_cache_key=b_key, best_sharpe_ann=b_s,  # type: ignore[arg-type]
            axes=tuple(axes), plateau_score=plateau, median_retention=median, worst_retention=worst,
            n_slots=n_slots, n_found=n_found, radius=radius, include_adaptive=include_adaptive,
            thresholds_version=th.version, options=options, diagnostics=tuple(diags), n_scoped=len(cfgs),
            n_adaptive_included=n_adaptive_included, n_adaptive_excluded=n_adaptive_excluded,
            best_is_overall_best=b_key == cache_keys[overall], n_off_lattice=n_off_lattice,
            thresholds=MappingProxyType(th.to_dict()), _points=tuple(points))

    fin = [c for c in cfgs if math.isfinite(c.sharpe)]
    if not fin:
        return result("none", None, reason="no trial of the best's code version has a finite Sharpe")
    best = fin[int(np.argmax([c.sharpe for c in fin]))]   # first maximum: best_trial's tie rule
    sb = best.sharpe

    axes_def = _classify(cfgs, th)
    ordered = sorted((a for a in axes_def if a.kind == "ordered"), key=lambda a: a.name)
    cats = [a for a in axes_def if a.kind == "categorical"]
    axes_order = [*ordered, *cats]
    d, n = len(ordered), len(cfgs)

    def ident(c: _Cfg, a: _Axis):
        if a.kind == "ordered":
            return a.rep[float(c.params[a.name])]
        return _ABSENT if a.name not in c.params else _token(c.params[a.name])

    idents = {c.cache_key: tuple(ident(c, a) for a in axes_order) for c in cfgs}
    points = [(c.cache_key, _f(c.sharpe * root),
               idents[c.cache_key],
               tuple(c.params[a.name] if a.kind == "ordered" else a.labels[idents[c.cache_key][j]]
                     for j, a in enumerate(axes_order))) for c in cfgs]
    bid = idents[best.cache_key]

    def axis_result(a: _Axis, lo=None, hi=None, n_slots=0, n_found=0) -> AxisResult:
        j = axes_order.index(a)
        if a.kind == "ordered":
            bi = [v for v, _ in a.vals].index(bid[j])
            return AxisResult(a.name, "ordered", tuple(v for _, v in a.vals), bi, lo, hi,
                              bi in (0, len(a.vals) - 1), None, n_slots, n_found)
        best_at: dict = {}
        for c in cfgs:
            if math.isfinite(c.sharpe):
                t = idents[c.cache_key][j]
                best_at[t] = max(best_at.get(t, -math.inf), c.sharpe)
        level = MappingProxyType({a.labels[t]: _f(best_at[t] * root) for t in a.vals if t in best_at})
        return AxisResult(a.name, "categorical", tuple(a.labels[t] for t in a.vals), a.vals.index(bid[j]),
                          None, None, False, level, 0, 0)

    if d == 0 or n < th.min_trials:
        why = (f"fewer than {th.min_trials} successful trials of the best's code version ({n})"
               if n < th.min_trials else
               "no ordered parameter (a numeric parameter needs at least 3 distinct values)")
        return result("none", best, [axis_result(a) for a in axes_order], points, reason=why)
    if neighbourhood == "full" and d > th.full_max_axes:
        raise UsageError(f"neighbourhood='full' needs at most {th.full_max_axes} ordered parameters; this "
                         f"study has {d} ({', '.join(a.name for a in ordered)}). Use 'axial'")

    # lattice detection, decided once
    idx_maps = [{v: i for i, (v, _) in enumerate(a.vals)} for a in ordered]
    oidx = {c.cache_key: tuple(m[a.rep[float(c.params[a.name])]] for m, a in zip(idx_maps, ordered))
            for c in cfgs}
    occupied, cells_total = len(set(oidx.values())), math.prod(len(a.vals) for a in ordered)
    # at least half the product's cells must hold a trial: that separates a grid from a random sample when there are
    # two or more ordered keys. With one key every cell is occupied by construction, so a one-parameter study is
    # always a lattice (its neighbours are one step in rank order); only an all-adaptive study is scatter.
    lattice = not all(c.adaptive for c in cfgs) and occupied >= th.lattice_fill * cells_total

    ctoks = tuple(bid[d:])
    found: list[_Cfg] = []
    n_slots = 0
    radius = None
    axis_out: list[AxisResult] = []
    rcache: dict = {}

    def rets(key: str):
        if key not in rcache:
            try:
                rcache[key] = snap.peek_returns(key)
            except Exception:  # noqa: BLE001 - an unreadable file only loses the z column
                rcache[key] = None
        return rcache[key]

    def point(c: _Cfg, value) -> NeighbourPoint:
        rb, rn = rets(best.cache_key), rets(c.cache_key)
        z = None if rb is None or rn is None else _z(sb, c.sharpe, rb, rn, th.min_overlap)
        return NeighbourPoint(c.cache_key, value, c.sharpe * root, (sb - c.sharpe) * root, z)

    if lattice:
        mode = "lattice"
        cells: dict = {}
        for c in sorted(cfgs, key=lambda c: c.cache_key):
            if math.isfinite(c.sharpe):
                ck = (oidx[c.cache_key], idents[c.cache_key][d:])
                if ck not in cells or c.sharpe > cells[ck].sharpe:
                    cells[ck] = c
        boi = oidx[best.cache_key]
        for k, a in enumerate(ordered):
            lo_p = hi_p = None
            slots = hits = 0
            for step in (-1, 1):
                jj = boi[k] + step
                if not 0 <= jj < len(a.vals):
                    continue
                slots += 1
                nb = cells.get((boi[:k] + (jj,) + boi[k + 1:], ctoks))
                if nb is None:
                    continue
                hits += 1
                if step < 0:
                    lo_p = point(nb, a.vals[jj][1])
                else:
                    hi_p = point(nb, a.vals[jj][1])
                if neighbourhood == "axial":
                    found.append(nb)
            if neighbourhood == "axial":
                n_slots += slots
            axis_out.append(axis_result(a, lo_p, hi_p, slots, hits))
        if neighbourhood == "full":
            for off in product((-1, 0, 1), repeat=d):
                idx = tuple(boi[k] + off[k] for k in range(d))
                if not any(off) or not all(0 <= idx[k] < len(ordered[k].vals) for k in range(d)):
                    continue
                n_slots += 1
                nb = cells.get((idx, ctoks))
                if nb is not None:
                    found.append(nb)
    else:
        mode = "scatter"
        pos = {c.cache_key: i for i, c in enumerate(cfgs)}
        xs = scatter_space([[float(c.params[a.name]) for c in cfgs] for a in ordered],
                           [a.name for a in ordered], scale_map, th)
        k_near = max(th.k_min, th.k_per_axis * d)
        cand = [c for c in cfgs if c.cache_key != best.cache_key and idents[c.cache_key][d:] == ctoks]
        n_slots = k_near
        if cand:
            ci = np.array([pos[c.cache_key] for c in cand])
            diff = xs[ci] - xs[pos[best.cache_key]]
            dist = np.sqrt((diff * diff).sum(axis=1))
            rank = np.empty(len(cand), dtype=np.int64)
            rank[np.argsort(np.array([c.cache_key for c in cand]), kind="stable")] = np.arange(len(cand))
            take = np.lexsort((rank, dist))[:k_near]      # nearest first, ties broken by cache_key
            radius = float(np.max(np.abs(diff[take])))
            found = [cand[int(t)] for t in take if math.isfinite(cand[int(t)].sharpe)]
        axis_out.extend(axis_result(a) for a in ordered)
    axis_out.extend(axis_result(a) for a in cats)

    n_found = len(found)
    median = worst = plateau = None
    reason = None
    tail: list[Diagnostic] = []
    if sb > th.min_best_sharpe:
        if found:
            r = [c.sharpe / sb for c in found]
            median, worst = float(np.median(r)), float(np.min(r))
            plateau = min(max(median, 0.0), 1.0)
            if lattice and n_found >= 2 and (worst < th.spike_worst or median < th.spike_median):
                tail.append(dg.robust_spike(worst, median, n_found, th.spike_worst, th.spike_median))
    else:
        reason = (f"the best Sharpe ({sb * root:.2f} annualised) is not above {th.min_best_sharpe:g} per period, "
                  "so retention is undefined")
    edge_axes = [a.name for a in axis_out if a.kind == "ordered" and a.at_edge]
    if edge_axes:
        tail.append(dg.robust_edge(edge_axes))
    if (n_slots > 0 and n_found < th.thin_fraction * n_slots) or (radius is not None and radius > th.scatter_radius):
        tr = snap.trials
        n_failed = int(((tr["status"] != "ok") & (tr["code_hash"] == code_hash)).sum())
        tail.append(dg.robust_thin(n_found, n_slots, radius, th.scatter_radius, n_failed))
    return result(mode, best, axis_out, points, reason=reason, tail=tuple(tail), plateau=plateau,
                  median=median, worst=worst, n_slots=n_slots, n_found=n_found, radius=radius)
