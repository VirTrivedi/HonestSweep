"""docs/architecture.md must stay in sync with the module tree."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
MODULE_RE = re.compile(r"src/honestsweep/[\w/]+\.py")


def test_every_mentioned_module_path_exists():
    mentioned = set(MODULE_RE.findall(PAGE))
    assert mentioned, "page mentions no module paths"
    missing = sorted(p for p in mentioned if not (ROOT / p).is_file())
    assert not missing, f"architecture.md mentions nonexistent modules: {missing}"


def test_every_module_is_mentioned():
    mentioned = set(MODULE_RE.findall(PAGE))
    modules = {p.relative_to(ROOT).as_posix() for p in (ROOT / "src" / "honestsweep").rglob("*.py")}
    missing = sorted(modules - mentioned)
    assert not missing, f"modules not described in architecture.md: {missing}"
