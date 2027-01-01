"""honestsweep: parameter sweeps that count their trials and deflate the winner."""
__version__ = "0.2.1"

from . import diagnostics, errors, stats
from .study import Study

__all__ = ["Study", "__version__", "diagnostics", "errors", "stats"]
