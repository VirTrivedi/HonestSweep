"""Release gate: the pushed tag vX.Y.Z must match every place the version is written.

Usage: python check_release_version.py TAG [REPO_ROOT]

Stdlib only; reads files as text (never imports the package). Exits 1 on any mismatch.
"""
import re
import sys
import tomllib
from pathlib import Path

SEMVER = r"\d+\.\d+\.\d+(?:[-+.\w]*)?"


def versions(root: Path) -> dict[str, str]:
    found = {}
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    found["pyproject.toml version"] = data["project"]["version"]
    init = (root / "src" / "honestsweep" / "_version.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', init, re.MULTILINE)
    found["honestsweep.__version__"] = m.group(1) if m else "<not found>"
    index = (root / "docs" / "index.md").read_text(encoding="utf-8")
    m = re.search(rf"alpha software \(`({SEMVER})`\)", index)
    found["docs/index.md"] = m.group(1) if m else "<not found>"
    return found


def main(argv: list[str]) -> int:
    tag = argv[1]
    root = Path(argv[2]) if len(argv) > 2 else Path(".")
    if not re.fullmatch(rf"v{SEMVER}", tag):
        print(f"tag {tag!r} is not of the form vX.Y.Z", file=sys.stderr)
        return 1
    expected = tag[1:]
    bad = {k: v for k, v in versions(root).items() if v != expected}
    for k, v in versions(root).items():
        print(f"{k}: {v}")
    if bad:
        for k, v in bad.items():
            print(f"MISMATCH: {k} is {v!r}, tag says {expected!r}", file=sys.stderr)
        return 1
    print(f"tag {tag} matches all version strings")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
