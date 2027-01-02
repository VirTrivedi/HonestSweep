"""Heavy optional-cost modules are imported on first use, not at `import honestsweep` (0.4.0 startup work)."""
from __future__ import annotations

import textwrap

import pytest

from tests.helpers.subprocess import run_cli, run_py

HEAVY = ("sklearn", "plotly", "scipy.stats")

_CHECK = f"import sys; bad = [m for m in {HEAVY!r} if m in sys.modules]; print('LOADED', bad)"


def _loaded(out: str) -> str:
    return next(line for line in out.splitlines() if line.startswith("LOADED"))


def test_import_does_not_load_heavy_modules():
    r = run_py("-c", "import honestsweep as hs; hs.Study, hs.stats, hs.errors, hs.diagnostics; " + _CHECK)
    assert r.returncode == 0, r.stderr
    assert _loaded(r.stdout) == "LOADED []"


def test_cli_version_and_ls_do_not_load_heavy_modules(tmp_path):
    code = textwrap.dedent(f"""
        import sys
        from honestsweep import cli
        try:
            cli.main(sys.argv[1:])
        except SystemExit:
            pass
        {_CHECK}
    """)
    for argv in (["--version"], ["ls"]):
        r = run_py("-c", code, *argv, HONESTSWEEP_HOME=tmp_path)
        assert "LOADED []" in r.stdout, (argv, r.stdout, r.stderr)
    assert run_cli("--version", HONESTSWEEP_HOME=tmp_path).returncode == 0


def test_stats_without_distribution_functions_stay_light():
    code = ("import numpy as np, honestsweep as hs; hs.stats.sharpe(np.random.default_rng(0).normal(size=50)); "
            + _CHECK)
    r = run_py("-c", code)
    assert r.returncode == 0, r.stderr
    assert "LOADED []" in r.stdout


@pytest.mark.parametrize("snippet", [
    "sk, ku = hs.stats.moments(np.random.default_rng(0).normal(size=100)); assert ku > 0",
    "hs.stats.psr(1.0, 100, 0.0, 3.0); hs.stats.dsr(1.0, 100, 0.0, 3.0, 10, 0.01)",
    ("n, lab, order = hs.stats.effective_n_clustering(np.random.default_rng(0).normal(size=(120, 12)))\n"
     "assert len(lab) == 12 and 'sklearn' in sys.modules"),
    "r = hs.stats.cscv(np.random.default_rng(0).normal(size=(160, 8)), S=8)",
])
def test_first_use_in_fresh_process(snippet):
    r = run_py("-c", f"import sys, numpy as np, honestsweep as hs\n{snippet}\nprint('OK')")
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr


def test_honest_and_report_first_use_in_fresh_process(tmp_path):
    from tests.test_qa_report_cli import populate

    home = tmp_path / "h"
    populate(home)
    out = tmp_path / "r.html"
    code = textwrap.dedent("""
        import sys
        from honestsweep import cli
        rc = cli.main(sys.argv[1:])
        print("RC", rc, "plotly" in sys.modules, "sklearn" in sys.modules)
    """)
    r = run_py("-c", code, "report", "demo", "-o", out, HONESTSWEEP_HOME=home)
    assert r.returncode == 0 and "RC 0 True" in r.stdout, r.stderr[-800:]
    assert out.exists() and "<html" in out.read_text(encoding="utf-8").lower()
    r = run_py("-m", "honestsweep.cli", "show", "demo", "--json", HONESTSWEEP_HOME=home)
    assert r.returncode == 0 and r.stdout.strip().startswith("{"), r.stderr[-800:]
