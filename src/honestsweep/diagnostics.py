"""One record and one channel for everything honestsweep tells the user about the results.

A ``Diagnostic`` has a stable ``code``, a severity, one message and a ``details`` mapping. Each
condition has exactly one code and one message (the builders below). Everything else is a
renderer of that record: ``Honest.diagnostics`` and the derived ``Honest.flags``, the report,
``honestsweep show`` and Python warnings.

Severity decides the surfaces: ``warning`` is also a Python ``UserWarning`` (deduplicated by the
caller's ``once`` set), ``caution`` and ``info`` only appear in the flags, report and CLI.

The codes (see docs/api.md):

======================== ======= =========================================================
code                     severity meaning
======================== ======= =========================================================
env.mismatch             warning ledger written under a different Python minor / pandas major
keys.invalid_skipped     warning ledger rows with an unsafe cache_key were left out
windows.multi            warning same trials seen on several data hashes; N does not grow
autocorr.high            caution best trial's returns are autocorrelated; DSR overconfident
stats.undefined          caution DSR or PBO is NaN
dsr.below_threshold      caution raw-N deflated Sharpe probability below 0.95
dsr.effective_diagnostic info    effective-N DSR passes while raw-N does not (diagnostic only)
pbo.high                 caution probability of backtest overfitting above 0.5
n.few_trials             caution fewer than 20 ok trials
n.external               info    external trials count toward raw N only
identity.uncaptured_global caution the strategy reads globals that are not part of its code_hash
identity.capture_drift   warning the strategy changed something it captures while it ran
store.network_fs         warning the study folder is on a network filesystem: one host only, no WAL
robust.spike             caution the best configuration's neighbours keep little of its Sharpe
robust.edge              info    the best sits at the first or last value of a parameter's axis
robust.thin              info    few neighbours were run, or they are not close to the best
robust.adaptive          caution adaptively chosen trials were included in the neighbourhood
robust.scope             info    other code versions exist; only the best's version was used
robust.not_applicable    info    no parameter neighbourhood to measure, or the best Sharpe is not positive
suggest.sweep_not_surviving caution the sweep the pick was selected from does not survive deflation
suggest.is_edge          info    the pick sits at the first or last value of a parameter's axis
suggest.low_coverage     info    few configurations had enough neighbours; the pick may be the best one itself
run.pool_overhead        info    a pooled run was probably slower than n_jobs=1 for trials this cheap
======================== ======= =========================================================

The ``robust.*`` codes belong to ``Results.robustness()`` only: they are never part of
``Evidence.diagnostics``, ``Honest.diagnostics`` or ``Honest.flags``. The same holds for the
``suggest.*`` codes, which belong to ``Results.suggest()`` only.
"""
from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator, MutableSet
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "CODES",
    "Channel",
    "Diagnostic",
    "autocorr_high",
    "capture_drift",
    "data_windows",
    "dsr_below_threshold",
    "dsr_effective_diagnostic",
    "env_mismatch",
    "external_trials",
    "few_trials",
    "invalid_keys",
    "network_fs",
    "pbo_high",
    "pool_overhead",
    "render_cli",
    "render_warning",
    "reset_seen",
    "robust_adaptive",
    "robust_edge",
    "robust_not_applicable",
    "robust_scope",
    "robust_spike",
    "robust_thin",
    "stats_undefined",
    "suggest_is_edge",
    "suggest_low_coverage",
    "suggest_sweep_not_surviving",
    "uncaptured_globals",
]

# code -> (severity, hint appended to the Python-warning text only)
CODES: dict[str, tuple[str, str | None]] = {
    "env.mismatch": ("warning", "see docs/troubleshooting.md, 'Python or pandas version changed'"),
    "keys.invalid_skipped": ("warning", None),
    "windows.multi": ("warning", None),
    "autocorr.high": ("caution", None),
    "stats.undefined": ("caution", None),
    "dsr.below_threshold": ("caution", None),
    "dsr.effective_diagnostic": ("info", None),
    "pbo.high": ("caution", None),
    "n.few_trials": ("caution", None),
    "n.external": ("info", None),
    "identity.uncaptured_global": ("caution", None),
    "identity.capture_drift": ("warning", None),
    "store.network_fs": ("warning", "see docs/ledger-format.md, 'Network filesystems'"),
    "robust.spike": ("caution", None),
    "robust.edge": ("info", None),
    "robust.thin": ("info", None),
    "robust.adaptive": ("caution", None),
    "robust.scope": ("info", None),
    "robust.not_applicable": ("info", None),
    "suggest.sweep_not_surviving": ("caution", None),
    "suggest.is_edge": ("info", None),
    "suggest.low_coverage": ("info", None),
    "run.pool_overhead": ("info", None),
}

_SEEN: set = set()  # process-wide dedupe for warnings about things that do not change within a run


def reset_seen() -> None:
    """Forget which warnings this process already showed (for tests and long-lived sessions)."""
    _SEEN.clear()


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: str
    message: str
    details: Any = field(default_factory=dict)

    def __str__(self) -> str:
        return self.message

    def to_dict(self) -> dict:
        return {"code": self.code, "severity": self.severity, "message": self.message,
                "details": dict(self.details)}


def _make(code: str, message: str, **details) -> Diagnostic:
    return Diagnostic(code, CODES[code][0], message, details)


def render_warning(d: Diagnostic, context: str = "") -> str:
    """The Python-warning text: the message with an optional prefix and the code's docs hint."""
    hint = CODES.get(d.code, ("", None))[1]
    return f"{context}{d.message}" + (f" ({hint})" if hint else "")


def render_cli(d: Diagnostic) -> str:
    """The line ``honestsweep show`` prints: warnings get a ``warning:`` prefix."""
    return f"warning: {d.message}" if d.severity == "warning" else d.message


class Channel:
    """Collects diagnostics and raises the ``warning``-severity ones as Python warnings."""

    def __init__(self, diagnostics: Iterable[Diagnostic] = ()):
        self.items: list[Diagnostic] = list(diagnostics)

    def __iter__(self) -> Iterator[Diagnostic]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def codes(self) -> list[str]:
        return [d.code for d in self.items]

    def collect(self, d: Diagnostic | None) -> None:
        """Record a diagnostic without warning (it was, or will be, warned about elsewhere)."""
        if d is not None:
            self.items.append(d)

    def emit(self, d: Diagnostic | None, *, once: MutableSet | None = None, scope: str = "",
             context: str = "", stacklevel: int = 2) -> None:
        """Record a diagnostic and, if its severity is ``warning``, warn (``UserWarning``).

        ``once`` is a set remembering (scope, code, message) so the same text is shown once per
        set; pass ``diagnostics._SEEN`` for once per process, a per-study set for once per study,
        None to warn every time. ``stacklevel`` is as for ``warnings.warn`` called by the caller.
        """
        if d is None:
            return
        self.items.append(d)
        if d.severity != "warning":
            return
        if once is not None:
            key = (scope, d.code, d.message)
            if key in once:
                return
            once.add(key)
        warnings.warn(render_warning(d, context), UserWarning, stacklevel=stacklevel + 1)


# -- the catalog: one builder, one message per code ------------------------------------------
def env_mismatch(diffs: list[str]) -> Diagnostic | None:
    if not diffs:
        return None
    return _make("env.mismatch",
                 "this ledger was written under a different environment (" + ", ".join(diffs) + "): "
                 "trial identities do not depend on these versions, so cached trials are reused, but "
                 "their stored returns were computed under the old environment and a rerun may give "
                 "slightly different numbers", differences=list(diffs))


def invalid_keys(n_rows: int, keys: Iterable[str]) -> Diagnostic:
    keys = sorted(keys)
    return _make("keys.invalid_skipped",
                 f"ignoring {n_rows} ledger row(s) with an invalid cache_key ({', '.join(keys[:3])}): "
                 "they have no returns file and are left out of results, but still count toward raw N",
                 rows=n_rows, keys=keys)


def network_fs(fs_type: str, path: str, wal_kept: bool = False) -> Diagnostic:
    if wal_kept:
        what = ("SQLite's WAL mode is not safe there and the ledger could not be switched to a rollback "
                "journal (another process has it open); close every process using the study once so the "
                "next open can switch it")
    else:
        what = "SQLite's WAL mode is not safe there, so the ledger uses a rollback journal instead"
    return _make("store.network_fs",
                 f"the study folder {path} is on a network filesystem ({fs_type}). {what}. That is fine "
                 "for one machine using the study at a time; do not run sweeps from several machines on "
                 "the same study folder, because locking over the network is not guaranteed",
                 fs_type=fs_type, path=path, wal_kept=wal_kept)


def pool_overhead(n_jobs: int, median_s: float, wall_s: float, serial_s: float, n_trials: int) -> Diagnostic:
    """Info: a pooled run took longer than the serial estimate built from its own measured trial times."""
    return _make("run.pool_overhead",
                 f"n_jobs={n_jobs} was probably slower than n_jobs=1 for trials of about {median_s * 1000:.2g} ms: "
                 f"the run took {wall_s:.2f} s and the same {n_trials} trials in-process would have taken "
                 f"about {serial_s:.2f} s (estimated from their measured times); "
                 "pass n_jobs=1, or n_jobs='auto' to let honestsweep decide",
                 n_jobs=n_jobs, median_trial_s=median_s, wall_s=wall_s, serial_estimate_s=serial_s,
                 n_trials=n_trials)


def data_windows(n_windows: int, n_pairs: int) -> Diagnostic | None:
    if not n_pairs:
        return None
    return _make("windows.multi",
                 f"{n_pairs} trial(s) were run on up to {n_windows} different data hashes (windows or universes). "
                 "The multiple-testing count N does not grow with data windows, so it may understate the search; "
                 "make the window a parameter to count it.",
                 n_windows=n_windows, n_pairs=n_pairs)


def autocorr_high(ac1, vif, threshold: float) -> Diagnostic:
    lag = "n/a" if ac1 is None else f"{ac1:.2f}"
    return _make("autocorr.high",
                 f"caution: the best trial's returns are autocorrelated (lag-1 {lag}, variance inflation "
                 f"factor {vif:.1f} > {threshold:g}); PSR and DSR as implemented here assume "
                 "independent returns, so the deflated Sharpe probability is probably overconfident "
                 "(verdict unchanged)", lag1=ac1, vif=vif, threshold=threshold)


def stats_undefined() -> Diagnostic:
    return _make("stats.undefined", "deflated Sharpe probability or PBO is undefined (NaN): "
                 "returns contain non-finite values or degenerate statistics")


def dsr_below_threshold(dsr: float, n: int, threshold: float) -> Diagnostic:
    return _make("dsr.below_threshold", f"deflated Sharpe probability {dsr:.2f} < {threshold:g} at N={n}",
                 dsr=dsr, n=n, threshold=threshold)


def dsr_effective_diagnostic(dsr_eff: float) -> Diagnostic:
    return _make("dsr.effective_diagnostic",
                 f"effective-N deflated Sharpe probability {dsr_eff:.2f} is a diagnostic only "
                 "(it can pass pure noise); the verdict uses the raw-N figure", dsr_effective_n=dsr_eff)


def pbo_high(pbo: float, threshold: float) -> Diagnostic:
    return _make("pbo.high", f"probability of backtest overfitting {pbo:.2f} > {threshold:g}",
                 pbo=pbo, threshold=threshold)


def few_trials(n_ok: int) -> Diagnostic:
    return _make("n.few_trials", "few trials: statistics are rough", n_ok=n_ok)


def external_trials(n: int) -> Diagnostic:
    return _make("n.external", f"{n} external trials count toward raw N only; effective N is "
                 "estimated from locally recorded trials", n=n)


def uncaptured_globals(names: Iterable[str]) -> Diagnostic | None:
    names = sorted(names)
    if not names:
        return None
    return _make("identity.uncaptured_global",
                 f"the strategy reads module-level {', '.join(repr(n) for n in names)} that "
                 f"{'is' if len(names) == 1 else 'are'} not part of its code_hash (only numbers, strings, "
                 "tuples, arrays and DataFrames are): changing them does not make a new trial. Pass them "
                 "as params, capture them in a closure, or list the function that uses them in depends_on; "
                 "silence this with ignore_captures if they cannot change the result",
                 names=names)


def capture_drift(names: Iterable[str], specs: Iterable[str]) -> Diagnostic:
    names, specs = sorted(names), sorted(set(specs))
    what = ", ".join(repr(n) for n in names) or "a captured value"
    return _make("identity.capture_drift",
                 f"the strategy changed something it captures while it ran: {what}. The trials of this run "
                 "were recorded and are in the results, but under the identity the strategy had before the "
                 "run; the next run() would see a different one and rerun every config as a new trial "
                 f"(raw N would grow). Exclude it: @study.strategy(ignore_captures={specs!r})",
                 names=names, ignore_captures=specs)


# -- parameter robustness (Results.robustness(); never part of Honest) -------------------------
def robust_spike(worst: float | None, median: float | None, n_found: int,
                 spike_worst: float, spike_median: float) -> Diagnostic:
    w = "n/a" if worst is None else f"{worst:.2f}"
    m = "n/a" if median is None else f"{median:.2f}"
    return _make("robust.spike",
                 f"the best configuration's neighbours keep little of its Sharpe (worst {w}, median {m} of "
                 f"its Sharpe over {n_found} neighbours; the convention flags worst < {spike_worst:g} or "
                 f"median < {spike_median:g}). The best of many tries is biased upward, so some drop is "
                 "expected even on a flat surface; this describes the sample surface and is not a test",
                 worst_retention=worst, median_retention=median, n_found=n_found,
                 spike_worst=spike_worst, spike_median=spike_median)


def robust_edge(axes: Iterable[str]) -> Diagnostic:
    axes = sorted(axes)
    return _make("robust.edge",
                 f"the best configuration sits at the first or last value of {', '.join(repr(a) for a in axes)}: "
                 "the optimum may lie outside the values that were tried, and that axis has a neighbour on "
                 "one side only", axes=axes)


def robust_thin(n_found: int, n_slots: int, radius: float | None = None, radius_max: float | None = None,
                n_failed: int = 0) -> Diagnostic:
    if radius is not None and radius_max is not None and radius > radius_max:
        why = (f"the nearest trials are not local (the largest offset on any axis is {radius:.2f} of that "
               f"axis's range, above {radius_max:g})")
        if n_found < n_slots / 2:
            why += f", and only {n_found} of {n_slots} neighbours have a usable trial"
    else:
        why = f"only {n_found} of {n_slots} neighbour positions have a usable trial"
    extra = f" ({n_failed} failed trial(s) of this code version)" if n_failed else ""
    return _make("robust.thin", f"the neighbourhood is thin: {why}{extra}; missing neighbours are not "
                 "imputed, so the numbers rest on what was run", n_found=n_found, n_slots=n_slots,
                 radius=radius, radius_max=radius_max, n_failed=n_failed)


def robust_adaptive(n_adaptive: int, n_scoped: int, reason: str) -> Diagnostic:
    why = {"requested": "include_adaptive=True",
           "only_adaptive": "every trial of this code version was chosen adaptively"}.get(reason, reason)
    return _make("robust.adaptive",
                 f"{n_adaptive} of {n_scoped} trials in the neighbourhood were chosen after seeing earlier "
                 f"results ({why}); refinements and samplers place values at uneven steps, so one step is "
                 "not the same size everywhere and a plateau can look flatter than it is",
                 n_adaptive=n_adaptive, n_scoped=n_scoped, reason=reason)


def robust_scope(n_other_versions: int, n_other_trials: int) -> Diagnostic | None:
    if not n_other_versions:
        return None
    return _make("robust.scope",
                 f"{n_other_trials} successful trial(s) of {n_other_versions} other code version(s) exist; "
                 "only the best configuration's code version was used, because another version is a "
                 "different strategy whose Sharpe is not a neighbour",
                 n_other_versions=n_other_versions, n_other_trials=n_other_trials)


def robust_not_applicable(reason: str) -> Diagnostic:
    return _make("robust.not_applicable", f"no parameter robustness to report: {reason}", reason=reason)


# -- Results.suggest() (never part of Honest) ---------------------------------------------------
def suggest_sweep_not_surviving(status: str, n: int) -> Diagnostic:
    return _make("suggest.sweep_not_surviving",
                 f"the sweep this pick was selected from does not survive deflation (verdict status "
                 f"'{status}', N = {n}): the search has told us nothing reliable, so the pick is a description "
                 "of where the in-sample surface is highest and not a recommendation",
                 verdict_status=status, selected_from_n=n)


def suggest_is_edge(axes: Iterable[str]) -> Diagnostic:
    axes = sorted(axes)
    return _make("suggest.is_edge",
                 f"the pick sits at the first or last value of {', '.join(repr(a) for a in axes)}: the "
                 "better region may lie outside the values that were tried, so extend the grid before "
                 "reading anything into it", axes=axes)


def suggest_low_coverage(n_covered: int, reason: str) -> Diagnostic:
    return _make("suggest.low_coverage",
                 f"few configurations could be smoothed ({n_covered} had enough neighbours): {reason}",
                 n_covered=n_covered, reason=reason)
