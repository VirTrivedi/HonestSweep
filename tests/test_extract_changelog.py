"""The release workflow's changelog extractor (.github/scripts/extract_changelog.py)."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "extract_changelog.py"

pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="repo scripts not present (installed-wheel run)")

TEXT = """# Changelog

## [0.2.0] - 2026-12-31

### Added
- thing

### Fixed
- other

## [0.1.0] - 2026-12-29

### Added
- first
"""


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("extract_changelog", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_extracts_only_that_section(mod):
    out = mod.extract("v0.2.0", TEXT)
    assert out.startswith("### Added\n- thing") and out.endswith("- other\n")
    assert "0.1.0" not in out and "first" not in out and "## [" not in out
    assert mod.extract("v0.1.0", TEXT) == "### Added\n- first\n"


@pytest.mark.parametrize("tag", ["v9.9.9", "v0.2", "0.2.0", "v0.2.0x y"])
def test_missing_or_bad_tag_raises(mod, tag):
    with pytest.raises(ValueError):
        mod.extract(tag, TEXT)


def test_empty_section_raises(mod):
    with pytest.raises(ValueError, match="empty"):
        mod.extract("v1.0.0", "## [1.0.0] - x\n\n## [0.9.0]\n- a\n")


def test_cli_exit_codes(mod, tmp_path, capsys):
    p = tmp_path / "CHANGELOG.md"
    p.write_text(TEXT, encoding="utf-8")
    assert mod.main(["x", "v0.2.0", str(p)]) == 0
    assert "- thing" in capsys.readouterr().out
    assert mod.main(["x", "v3.0.0", str(p)]) == 1
    assert mod.main(["x", "v0.2.0", str(tmp_path / "nope.md")]) == 1


def test_repo_changelog_has_current_version(mod):
    import honestsweep
    out = mod.extract(f"v{honestsweep.__version__}", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    assert out.strip()
