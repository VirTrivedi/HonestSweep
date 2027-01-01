"""Run the code in docs/tutorial.md so the page cannot rot.

Same convention as the other docs-page tests (invisible in the rendered page):

* An HTML comment ``<!-- runnable -->`` on the line directly before a ```python fence marks that
  block as runnable. Python blocks without the marker are illustrative and are never executed.
* An HTML comment ``<!-- output -->`` directly before a ```text fence says "this is the exact
  stdout of the runnable block just above". The test compares it line by line (trailing spaces
  ignored).
* All runnable blocks run in order, in ONE script, in a fresh temporary directory with
  HONESTSWEEP_HOME pointing into it. Blocks are appended to each other, so later blocks may use
  names defined by earlier ones. Unlike the other pages, the tutorial's blocks carry their own
  ``if __name__ == "__main__":`` guard (teaching the guard is part of the page), so the script is
  not wrapped in a second one.

The tutorial's own file ``tutorial.py`` is the first three runnable blocks plus the fourth; the
tests below also run that file twice to check the cache claim of step 5, and the CLI of step 8.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "docs" / "tutorial.md"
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
        # guarded: worker processes re-import this script and must not print the sentinel
        parts.append(f"if __name__ == '__main__':\n    print({SENTINEL!r})")
    return "\n\n".join(parts) + "\n"


def norm(text: str) -> list[str]:
    return [ln.rstrip() for ln in text.strip("\n").splitlines()]


def _env(tmp_path: Path) -> dict:
    return {**os.environ, "HONESTSWEEP_HOME": str(tmp_path / "home"), "PYTHONHASHSEED": "0",
            "LOKY_MAX_CPU_COUNT": "2",
            "HONESTSWEEP_PROGRESS": "1"}  # a terminal shows the bar; subprocess stderr is a pipe


def _workdir(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    work.mkdir()
    return work


def test_extract_convention():
    md = ("<!-- runnable -->\n```python\nprint(1)\n```\n<!-- output -->\n```text\n1\n```\n"
          "```python\nprint('not run')\n```\n<!-- runnable -->\n```python\nprint(2)\n```\n")
    got = extract(md)
    assert [b["code"] for b in got] == ["print(1)", "print(2)"]
    assert [b["expected"] for b in got] == ["1", None]


@pytest.mark.parametrize("bad", ["<!-- output -->\n```text\nx\n```\n"])
def test_orphan_output_block_is_rejected(bad):
    with pytest.raises(AssertionError):
        extract(bad)


def test_tutorial_code_runs_and_outputs_match(tmp_path):
    blocks = extract(PAGE.read_text())
    assert len(blocks) >= 6, "docs/tutorial.md lost its runnable examples"
    script = tmp_path / "tutorial_blocks.py"
    script.write_text(build_script(blocks))
    work = _workdir(tmp_path)
    proc = subprocess.run([sys.executable, str(script)], cwd=work, env=_env(tmp_path),
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, f"tutorial code failed:\n{proc.stdout}\n{proc.stderr}"
    outputs = proc.stdout.split(SENTINEL + "\n")
    assert len(outputs) == len(blocks) + 1 and outputs[-1] == ""
    for b, out in zip(blocks, outputs):
        if b["expected"] is not None:
            assert norm(out) == norm(b["expected"]), (
                f"docs/tutorial.md line {b['line']}: printed output differs from the documented "
                f"output block.\n--- documented\n{b['expected']}\n--- actual\n{out}")
    assert (work / "report.html").exists()


def test_rerun_hits_cache_and_cli_works(tmp_path):
    """Step 5 (rerun is a cache hit, N unchanged) and step 8 (CLI) on the tutorial's own file."""
    blocks = extract(PAGE.read_text())
    # tutorial.py = the data, strategy and sweep blocks (steps 1-4); step 6's in-session
    # re-registration and step 7 come later in the page and are not part of the file.
    tutorial_py = tmp_path / "tutorial.py"
    tutorial_py.write_text("\n\n".join(b["code"] for b in blocks[:4]) + "\n")
    work = _workdir(tmp_path)
    env = _env(tmp_path)

    def run_script():
        p = subprocess.run([sys.executable, str(tutorial_py)], cwd=work, env=env,
                           capture_output=True, text=True, timeout=900)
        assert p.returncode == 0, p.stderr
        return p

    first, second = run_script(), run_script()
    assert first.stdout == second.stdout
    assert "trials counted (N): 100" in second.stdout
    assert "cached=0" in first.stderr
    assert "100/100" in second.stderr and "cached=0" not in second.stderr.split("\r")[-1]
    assert "sweep took" in second.stderr  # timing itself is machine-dependent

    cli = [sys.executable, "-m", "honestsweep.cli"]
    ls = subprocess.run([*cli, "ls"], cwd=work, env=env, capture_output=True, text=True)
    assert ls.returncode == 0 and ls.stdout.strip() == "tutorial\t100 distinct trials, 100 ledger rows"
    show = subprocess.run([*cli, "show", "tutorial"], cwd=work, env=env, capture_output=True, text=True)
    assert show.stdout.splitlines()[0] == \
        "tutorial: 100 ledger rows, 100 distinct trials, 0 failed, 1 code version(s)"
    out = work / "cli_report.html"
    rep = subprocess.run([*cli, "report", "tutorial", "-o", str(out)], cwd=work, env=env,
                         capture_output=True, text=True)
    assert rep.returncode == 0 and out.exists()
