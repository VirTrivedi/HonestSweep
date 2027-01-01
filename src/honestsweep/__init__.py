"""honestsweep: parameter sweeps that count their trials and deflate the winner."""
from . import diagnostics, errors, stats
from ._version import __version__
from .study import Study

__all__ = ["Study", "__version__", "diagnostics", "errors", "stats"]
