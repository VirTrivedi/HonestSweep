"""Size caps used by the report (verdict styling comes from the structured verdict status)."""

from __future__ import annotations

# Report scale caps (design: report scale, Q10). See docs/guide.md "HTML report".
MAX_HEATMAP_CLUSTERS = 60  # k x k cluster heatmap shows at most this many clusters
MAX_TRIAL_COLUMNS = 300  # trial-level correlation view shows at most this many trials
MAX_PARAM_HEATMAP_CELLS = 40_000  # skip the 2-parameter heatmap above this many cells
DEFAULT_PAGE_SIZE = 200  # rows per page of the trial table
MAX_CELL_CHARS = 300  # characters of one trial-table cell (errors, params)
MAX_FAIL_ROWS = 500  # rows of the all-failed page
MAX_ROBUST_PROFILES = 6  # profile line charts in the robustness section (most sensitive first)
MAX_TICK_LABELS = 50  # label every grid value on a profile axis up to this many values
