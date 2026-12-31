"""Regenerate docs/assets/report.png and check the README caption numbers.

Not part of the package and not run by pytest. Usage::

    python scripts/make_report_screenshot.py            # report + screenshot
    python scripts/make_report_screenshot.py --no-screenshot   # numbers only

It runs the seeded null demo (examples/null_demo.py: momentum on a random walk, seed 1,
200 trials) in a throwaway ledger directory, writes the HTML report, prints the headline
numbers next to the ones quoted in the README / shown in the image, and exits 1 if they differ.

The screenshot is optional and needs a headless Chromium-family browser that is already
installed (no Python dependency is added). It is found via $CHROME, then PATH
(google-chrome, chromium, chrome, microsoft-edge...), then the macOS /Applications bundles.
Without one, the script prints a clear error and exits 2 (after still printing the numbers).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Numbers quoted in the README caption (1.47, 200) and shown in docs/assets/report.png (all).
EXPECTED = {"n_trials": 200, "sharpe_ann": 1.47, "dsr_raw": 0.75, "pbo": 0.69}
TOL = 0.006  # the quoted values are rounded to 2 decimals

BROWSER_NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
                 "chrome", "microsoft-edge")
BROWSER_PATHS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
)


def headline_numbers(res) -> dict:
    h = res.honest()
    return {"n_trials": h.n_trials_raw, "sharpe_ann": h.best_sharpe_ann,
            "dsr_raw": h.dsr_raw_n, "pbo": h.pbo}


def compare(got: dict, expected: dict = EXPECTED, tol: float = TOL) -> list[str]:
    """Return a list of mismatch descriptions (empty when everything matches)."""
    bad = []
    for key, want in expected.items():
        if key == "n_trials":
            ok = got[key] == want
        else:
            ok = abs(got[key] - want) <= tol
        if not ok:
            bad.append(f"{key}: got {got[key]!r}, README/image says {want!r}")
    return bad


def load_null_demo():
    spec = importlib.util.spec_from_file_location("null_demo", ROOT / "examples" / "null_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_browser() -> str | None:
    env = os.environ.get("CHROME")
    if env:
        return env if shutil.which(env) or Path(env).exists() else None
    for name in BROWSER_NAMES:
        if path := shutil.which(name):
            return path
    return next((p for p in BROWSER_PATHS if Path(p).exists()), None)


def screenshot(browser: str, html: Path, out: Path, size: str = "1100,1000") -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as profile:
        cmd = [browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
               f"--user-data-dir={profile}", f"--window-size={size}",
               "--virtual-time-budget=10000", f"--screenshot={out}", html.resolve().as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    if not out.exists():
        raise RuntimeError(f"browser exited without writing {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "assets" / "report.png")
    ap.add_argument("--html", type=Path, help="keep the HTML report here (default: temp dir)")
    ap.add_argument("--no-screenshot", action="store_true", help="only print and check numbers")
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HONESTSWEEP_HOME"] = str(Path(tmp) / "ledger")  # never touch a real ledger
        demo = load_null_demo()
        res = demo.run_null_demo(progress=False)
        got = headline_numbers(res)
        html = args.html or Path(tmp) / "report.html"
        res.report(str(html))
        print(res.honest())
        print("n_trials={n_trials} sharpe_ann={sharpe_ann:.3f} dsr_raw={dsr_raw:.3f} "
              "pbo={pbo:.3f}".format(**got))
        mismatches = compare(got)
        print("caption numbers: " + ("MATCH" if not mismatches else "MISMATCH"))
        for m in mismatches:
            print("  " + m)

        if not args.no_screenshot:
            browser = find_browser()
            if browser is None:
                print("error: no headless browser found. Install Chrome/Chromium/Edge or set "
                      "$CHROME to its executable, or pass --no-screenshot.", file=sys.stderr)
                return 2
            screenshot(browser, html, args.out)
            print(f"wrote {args.out}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
