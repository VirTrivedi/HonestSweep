"""Print the CHANGELOG.md section for a release tag (used as the GitHub Release notes).

Usage: python extract_changelog.py TAG [CHANGELOG_PATH]

TAG is vX.Y.Z; the section is the text under `## [X.Y.Z]` up to the next `## [` heading, without
the heading itself. Stdlib only. Exits 1 if the tag is malformed or the section is missing or empty.
"""
import re
import sys
from pathlib import Path


def extract(tag: str, text: str) -> str:
    m = re.fullmatch(r"v(\d+\.\d+\.\d+(?:[-+.\w]*)?)", tag)
    if not m:
        raise ValueError(f"tag {tag!r} is not of the form vX.Y.Z")
    version = m.group(1)
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines)
                  if re.match(rf"##\s+\[{re.escape(version)}\](\s|$)", ln)), None)
    if start is None:
        raise ValueError(f"CHANGELOG.md has no '## [{version}]' section")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## [")), len(lines))
    body = "\n".join(lines[start + 1:end]).strip()
    if not body:
        raise ValueError(f"the '## [{version}]' section of CHANGELOG.md is empty")
    return body + "\n"


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(argv[2]) if len(argv) > 2 else Path("CHANGELOG.md")
    try:
        sys.stdout.write(extract(argv[1], path.read_text(encoding="utf-8")))
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
