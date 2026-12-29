"""honestsweep: parameter sweeps that count their trials and deflate the winner."""
__version__ = "0.1.0.dev0"

from . import stats
from .study import Study

__all__ = ["Study", "__version__", "stats"]
