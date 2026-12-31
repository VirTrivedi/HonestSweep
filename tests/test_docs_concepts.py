"""Run the code in docs/concepts.md so the page cannot rot.

Convention (invisible in the rendered page):

* An HTML comment ``<!-- runnable -->`` on the line directly before a ```python fence marks that
  block as runnable. Python blocks without the marker are illustrative and are never executed.
* An HTML comment ``<!-- output -->`` directly before a ```text fence says "this is the exact
  stdout of the runnable block just above". The test compares it line by line (trailing spaces
  ignored).
* All runnable blocks of the page run in order, in ONE script, so later blocks may use names
  defined by earlier ones. The script is wrapped in ``if __name__ == "__main__":`` (so it is safe
  if a block ever uses n_jobs > 1, where workers re-import the main module) and runs in a fresh
  temporary directory with HONESTSWEEP_HOME pointing into it. Blocks must therefore avoid
  triple-quoted strings that start a line at column 0 (the wrapper indents every line), and
  must print only values that are stable across machines (booleans, counts, short strings),
  never hashes or Sharpe ratios.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "docs" / "concepts.md"
SENTINEL = "\x1f--block-end--"

_FENCE = re.compile(
    r"(?P<marker><!--\s*(?P<kind>runnable|output)\s*-->)[ \t]*\n"
    r"```(?P<lang>python|text)[^\n]*\n(?P<body>.*?)\n```",
    re.DOTALL,
)


def extract(md: str) -> list[dict]:
    """Return runnable blocks in order, each with its expected output (or None)."""
    blocks: list[dict] = []
    for m in _FENCE.finditer(md):
        if m["kind"] == "runnable":
            assert m["lang"] == "python", "runnable blocks must be ```python"
            blocks.append({"code": m["body"], "expected": None,
                           "line": md[: m.start()].count("\n") + 1})
        else:
            assert m["lang"] == "text", "output blocks must be ```text"
            assert blocks and blocks[-1]["expected"] is None, "output block without a runnable block"
            assert md[: m.start()].rstrip().endswith("```"), \
                "an output block must directly follow its runnable block"
            blocks[-1]["expected"] = m["body"]
    return blocks


def build_script(blocks: list[dict]) -> str:
    parts = []
    for b in blocks:
        parts.append(b["code"])
        parts.append(f"print({SENTINEL!r})")
    return "if __name__ == \"__main__\":\n" + textwrap.indent("\n".join(parts), "    ") + "\n"


def norm(text: str) -> list[str]:
    return [ln.rstrip() for ln in text.strip("\n").splitlines()]


def test_extract_convention():
    md = ("<!-- runnable -->\n```python\nprint(1)\n```\n<!-- output -->\n```text\n1\n```\n"
          "```python\nprint('not run')\n```\n<!-- runnable -->\n```python\nprint(2)\n```\n")
    got = extract(md)
    assert [b["code"] for b in got] == ["print(1)", "print(2)"]
    assert [b["expected"] for b in got] == ["1", None]


def test_concepts_page_code_runs_and_outputs_match(tmp_path):
    blocks = extract(PAGE.read_text())
    assert len(blocks) >= 10, "docs/concepts.md lost its runnable examples"
    script = tmp_path / "concepts_blocks.py"
    script.write_text(build_script(blocks))
    work = tmp_path / "work"
    work.mkdir()
    env = {**os.environ, "HONESTSWEEP_HOME": str(tmp_path / "home"), "PYTHONHASHSEED": "0"}
    proc = subprocess.run([sys.executable, str(script)], cwd=work, env=env,
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, f"concepts page code failed:\n{proc.stdout}\n{proc.stderr}"
    outputs = proc.stdout.split(SENTINEL + "\n")
    assert len(outputs) == len(blocks) + 1 and outputs[-1] == ""
    for b, out in zip(blocks, outputs):
        if b["expected"] is not None:
            assert norm(out) == norm(b["expected"]), (
                f"docs/concepts.md line {b['line']}: printed output differs from the documented "
                f"output block.\n--- documented\n{b['expected']}\n--- actual\n{out}")


@pytest.mark.parametrize("bad", ["<!-- output -->\n```text\nx\n```\n"])
def test_orphan_output_block_is_rejected(bad):
    with pytest.raises(AssertionError):
        extract(bad)
