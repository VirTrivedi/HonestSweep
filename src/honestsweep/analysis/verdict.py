"""The verdict: a named, versioned Policy turns Evidence into a structured Verdict.

The verdict never uses a corrected statistic in 0.3.0: policy ``v1`` is the rule the library has
always applied, with its two thresholds defined here and nowhere else.
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Protocol

from .. import diagnostics as dg
from ..diagnostics import Diagnostic
from .evidence import Evidence

# The two numbers of policy v1. 0.95 is the 5 percent level of the deflated Sharpe ratio (see
# docs/statistics.md); 0.5 is the point where the in-sample winner is as likely as not to fall
# below the out-of-sample median. They are conventions, not estimates.
DSR_MIN = 0.95   # a sweep survives deflation only if the raw-N DSR is at least this
PBO_MAX = 0.5    # ... and the probability of backtest overfitting is at most this


class VerdictStatus(str, enum.Enum):
    SURVIVES = "survives"
    LIKELY_OVERFIT = "likely_overfit"
    UNDEFINED = "undefined"   # a statistic the rule needs is NaN or infinite; never survives


@dataclass(frozen=True)
class Verdict:
    """What a policy decided: a status, the diagnostic codes that led to it (empty for a survivor),
    the policy that decided, and the diagnostics it raised (thresholds crossed, undefined values)."""

    status: VerdictStatus
    reasons: tuple[str, ...]
    policy: str
    policy_version: int
    diagnostics: tuple[Diagnostic, ...] = ()

    @property
    def survives(self) -> bool:
        return self.status is VerdictStatus.SURVIVES

    @property
    def text(self) -> str:
        """The phrase after the final colon of the verdict sentence (see ``render_verdict``)."""
        return _PHRASE[self.status]

    def to_dict(self) -> dict:
        return {"status": self.status.value, "reasons": list(self.reasons),
                "policy": self.policy, "policy_version": self.policy_version}


_PHRASE = {VerdictStatus.SURVIVES: "survives deflation",
           VerdictStatus.LIKELY_OVERFIT: "likely overfit",
           VerdictStatus.UNDEFINED: "undefined (non-finite statistics)"}


class Policy(Protocol):
    name: str
    version: int

    def decide(self, evidence: Evidence) -> Verdict: ...


class ThresholdPolicyV1:
    """Survives deflation only if the raw-N DSR >= ``DSR_MIN`` and the PBO <= ``PBO_MAX``.

    A missing PBO (fewer than two trials) does not count against a sweep; a NaN or infinite DSR or
    PBO is ``undefined`` and never survives. The effective-N DSR is reported as an info diagnostic
    when it would pass while the raw-N figure does not, and is otherwise ignored.
    """

    name = "threshold"
    version = 1

    def decide(self, evidence: Evidence) -> Verdict:
        dsr, pbo = evidence.dsr_raw_n, evidence.pbo
        undefined = not math.isfinite(dsr) or (pbo is not None and not math.isfinite(pbo))
        diags: list[Diagnostic] = []
        if undefined:
            diags.append(dg.stats_undefined())
        dsr_low = dsr < DSR_MIN
        if dsr_low:
            diags.append(dg.dsr_below_threshold(dsr, evidence.n_trials_raw, DSR_MIN))
        eff = evidence.dsr_effective_n
        if eff is not None and eff >= DSR_MIN > dsr:
            diags.append(dg.dsr_effective_diagnostic(eff))
        pbo_high = pbo is not None and pbo > PBO_MAX
        if pbo is not None and pbo_high:
            diags.append(dg.pbo_high(pbo, PBO_MAX))
        if undefined:
            status = VerdictStatus.UNDEFINED
        elif dsr_low or pbo_high:
            status = VerdictStatus.LIKELY_OVERFIT
        else:
            status = VerdictStatus.SURVIVES
        reasons = tuple(d.code for d in diags if d.code != "dsr.effective_diagnostic")
        return Verdict(status, reasons, self.name, self.version, tuple(diags))


DEFAULT_POLICY: Policy = ThresholdPolicyV1()


def render_verdict(evidence: Evidence, verdict: Verdict) -> str:
    """The one-sentence verdict text. The only place verdict wording is built; nothing parses it."""
    e = evidence
    return (f"best Sharpe {e.best_sharpe_ann:.2f} (annualized) after {e.n_trials_raw} trials"
            + (f" ({e.n_trials_external} run externally)" if e.n_trials_external else "") + "; "
            f"deflated Sharpe probability {e.dsr_raw_n:.2f}"
            + (f"; probability of backtest overfitting {e.pbo:.2f}" if e.pbo is not None else "")
            + ": " + verdict.text)
