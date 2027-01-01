"""Thresholds and size caps used by the report.

The verdict styling derives from numbers compared against these thresholds, never from the
verdict text.
"""
from __future__ import annotations

# TODO(arch/05-evidence-policy): import these from the policy module once it lands. They mirror
# the thresholds Results.honest() uses ("likely overfit" when DSR < 0.95 or PBO > 0.5).
DSR_THRESHOLD = 0.95
PBO_THRESHOLD = 0.5

# Report scale caps (design: report scale, Q10). See docs/guide.md "HTML report".
MAX_HEATMAP_CLUSTERS = 60      # k x k cluster heatmap shows at most this many clusters
MAX_TRIAL_COLUMNS = 300        # trial-level correlation view shows at most this many trials
MAX_PARAM_HEATMAP_CELLS = 40_000  # skip the 2-parameter heatmap above this many cells
DEFAULT_PAGE_SIZE = 200        # rows per page of the trial table
MAX_CELL_CHARS = 300           # characters of one trial-table cell (errors, params)
MAX_FAIL_ROWS = 500            # rows of the all-failed page
