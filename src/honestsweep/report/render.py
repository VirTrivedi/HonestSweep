"""Template loading and filling: stdlib ``string.Template`` over package data (no jinja2)."""
from __future__ import annotations

import html
from importlib import resources
from string import Template


def load_text(name: str) -> str:
    return (resources.files("honestsweep.report") / "templates" / name).read_text(encoding="utf-8")


def render(template: str, **values: str) -> str:
    """Fill ``templates/<template>`` with ``values``. Every placeholder must be supplied (a
    missing one raises KeyError, so a template edit cannot silently leave a hole). Values are
    inserted verbatim: callers escape text before passing it."""
    return Template(load_text(template)).substitute(values)


def esc(v: object) -> str:
    return html.escape(str(v))


def kv_table(rows) -> str:
    body = "".join(f"<tr><td>{esc(a)}</td><td><b>{esc(b)}</b></td></tr>" for a, b in rows)
    return f'<table class="kv">{body}</table>'
