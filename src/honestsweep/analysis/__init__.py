"""The analysis layer: a Snapshot of the ledger -> Evidence (measurements) -> Verdict (a Policy's decision).

Nothing here touches a Study, a connection or a file; ``Results`` builds the Snapshot.
"""
from .evidence import (
    FEW_TRIALS,
    Evidence,
    autocorr_diagnostic,
    autocorr_measure,
    autocorr_message,
    compute_evidence,
    freeze,
    thaw,
)
from .honest import Honest, build_honest
from .snapshot import Snapshot, best_trial, data_window_stats, n_trials
from .verdict import (
    DEFAULT_POLICY,
    DSR_MIN,
    PBO_MAX,
    Policy,
    ThresholdPolicyV1,
    Verdict,
    VerdictStatus,
    render_verdict,
)

__all__ = [
    "DEFAULT_POLICY",
    "DSR_MIN",
    "FEW_TRIALS",
    "PBO_MAX",
    "Evidence",
    "Honest",
    "Policy",
    "Snapshot",
    "ThresholdPolicyV1",
    "Verdict",
    "VerdictStatus",
    "autocorr_diagnostic",
    "autocorr_measure",
    "autocorr_message",
    "best_trial",
    "build_honest",
    "compute_evidence",
    "data_window_stats",
    "freeze",
    "n_trials",
    "render_verdict",
    "thaw",
]
