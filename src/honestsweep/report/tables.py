"""Paginated trial table.

The page stays one self-contained file: the first page is rendered as plain ``<tr>`` rows (so the
table is readable without JavaScript) and every page, the first included, is also embedded as a
``<script type="application/json">`` block. The script parses a page only when it is shown, and
parses all pages only when the reader sorts (sorting is over every row, then re-paged).
"""
from __future__ import annotations

import html
import json
import math
from collections.abc import Sequence

import pandas as pd

from .constants import DEFAULT_PAGE_SIZE, MAX_CELL_CHARS

Row = tuple[bool, list[str]]   # (failed, cell texts)


def clip(text: object, n: int = MAX_CELL_CHARS) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)) or text is pd.NA:
        return ""
    s = str(text)
    return s if len(s) <= n else s[:n] + f"... [{len(s) - n} more characters]"


def cell(v: object) -> str:
    if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
        return ""
    return clip(f"{v:.4g}" if isinstance(v, float) else v)


def trial_rows(trials: pd.DataFrame, columns: Sequence[str]) -> list[Row]:
    cols = [trials[c].tolist() for c in columns]
    status = trials["status"].tolist()
    return [(status[i] != "ok", [cell(c[i]) for c in cols]) for i in range(len(trials))]


def _json(obj: object) -> str:
    # safe inside <script>: no "</script>", "<!--" or entity can appear in the text
    return (json.dumps(obj, separators=(",", ":"))
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def paged_table(rows: list[Row], columns: Sequence[str], page_size: int = DEFAULT_PAGE_SIZE) -> str:
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise ValueError(f"page_size must be a positive integer, got {page_size!r}")
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    first = "".join(
        "<tr class='{}'>{}</tr>".format("fail" if failed else "",
                                        "".join(f"<td>{html.escape(t)}</td>" for t in cells))
        for failed, cells in rows[:page_size])
    pages = "".join(
        f'<script type="application/json" data-page="{i // page_size}">'
        f"{_json([[int(f), *c] for f, c in rows[i:i + page_size]])}</script>"
        for i in range(0, len(rows), page_size))
    pager = ('<div class="pager" hidden><button class="prev" type="button">prev</button>'
             '<button class="next" type="button">next</button><span class="pinfo"></span></div>')
    noscript = (f"<noscript><p class='muted'>Showing the first {min(page_size, len(rows))} of "
                f"{len(rows)} rows; enable JavaScript to page and sort.</p></noscript>"
                if len(rows) > page_size else "")
    return (f'<div class="paged" data-page-size="{page_size}" data-total="{len(rows)}">{pager}'
            f"<table class='t'><thead><tr>{head}</tr></thead><tbody>{first}</tbody></table>"
            f"{noscript}{pages}</div>")
