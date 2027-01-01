"""Text quoted in fenced blocks of docs/interpreting.md must exist in results.py, analysis/ or diagnostics.py."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "interpreting.md"
SOURCES = [ROOT / "src" / "honestsweep" / "results.py", ROOT / "src" / "honestsweep" / "diagnostics.py",
           *sorted((ROOT / "src" / "honestsweep" / "analysis").glob("*.py"))]
SOURCE_TEXT = "\n".join(p.read_text() for p in SOURCES)


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def _fenced_text_lines() -> list[str]:
    blocks = re.findall(r"```text\n(.*?)```", PAGE.read_text(), flags=re.DOTALL)
    return [ln for b in blocks for ln in b.splitlines() if ln.strip()]


def test_page_has_quoted_blocks():
    assert len(_fenced_text_lines()) >= 10


def test_quoted_verdict_and_flag_text_exists_in_source():
    src = _squash(SOURCE_TEXT)
    missing = []
    for line in _fenced_text_lines():
        # numbers and sentence punctuation are filled in by f-strings; check the static words
        for frag in re.split(r"[0-9.]+|[;:()<>=]", line):
            frag = _squash(frag).strip()
            if frag and frag not in src:
                missing.append((line, frag))
    assert not missing, missing


def test_quoted_verdict_words_exist_in_source():
    src = SOURCE_TEXT
    for phrase in ("likely overfit", "survives deflation", "few trials: statistics are rough"):
        assert phrase in src
        assert phrase in PAGE.read_text()
