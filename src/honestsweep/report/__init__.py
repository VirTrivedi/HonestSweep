"""Single-file HTML report.

``write_report(results, path)`` is the entry point (``Results.report`` calls it). The package is
split by concern: ``adapter`` (the one place that reads the analysis result), ``analysis``
(one-time computation), ``charts``, ``panels``, ``tables``, ``render`` (string.Template over
``templates/``), ``build`` (sections and page writers), ``constants`` (thresholds and caps).
"""
from __future__ import annotations

from .._version import __version__
from . import build
from .constants import DEFAULT_PAGE_SIZE
from .panels import effective_n_summary, mintrl_summary

__all__ = ["effective_n_summary", "mintrl_summary", "write_report"]


def write_report(res, path: str, *, page_size: int = DEFAULT_PAGE_SIZE) -> str:
    """Write the self-contained HTML report for ``res`` to ``path``; return its absolute path.

    ``page_size`` is the number of rows per page of the trial table.
    """
    return build.write_report(res, path, version=__version__, page_size=page_size)
