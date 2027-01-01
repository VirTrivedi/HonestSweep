"""Pure-function statistics for sweep honesty (SPEC section 4.5).

All Sharpe ratios here are per-period (not annualized). No Study dependency.
"""
from .core import (
    IIDSharpeSE,
    SharpeSE,
    autocorr_vif,
    dsr,
    expected_max_sharpe,
    lag1_autocorr,
    mintrl,
    moments,
    psr,
    running_curve,
    sharpe,
)
from .cscv import CSCVResult, cscv
from .effective_n import (
    cluster_representatives,
    effective_n_clustering,
    effective_n_fallback,
)

__all__ = [
    "CSCVResult",
    "IIDSharpeSE",
    "SharpeSE",
    "autocorr_vif",
    "cluster_representatives",
    "cscv",
    "dsr",
    "effective_n_clustering",
    "effective_n_fallback",
    "expected_max_sharpe",
    "lag1_autocorr",
    "mintrl",
    "moments",
    "psr",
    "running_curve",
    "sharpe",
]
