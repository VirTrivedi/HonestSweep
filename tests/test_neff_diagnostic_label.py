"""The effective-N DSR is labelled a diagnostic; the verdict stays on raw N."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import honestsweep as hs


def noise(data, i):
    rng = np.random.default_rng(1000 + i)
    return pd.Series(rng.normal(0, 0.01, len(data)), index=data.index)


def _noise_study(tmp_path):
    data = pd.DataFrame({"ret": np.zeros(250)}, index=pd.bdate_range("2015-01-01", periods=250))
    s = hs.Study("noise", data=data, root=tmp_path)
    s.strategy(noise)
    return s.run({"i": list(range(250))}, n_jobs=1, progress=False)


def test_neff_dsr_can_pass_noise_but_is_flagged_and_labelled(tmp_path):
    res = _noise_study(tmp_path)
    h = res.honest()
    # clustering collapses 250 independent trials, the diagnostic passes, the verdict does not
    assert h.n_trials_effective < 10 and h.dsr_effective_n >= 0.95 > h.dsr_raw_n
    assert h.verdict.endswith("likely overfit")
    assert any("diagnostic only" in f and "can pass pure noise" in f for f in h.flags)
    page = Path(res.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    assert "DSR, effective N (diagnostic only; can pass pure noise)" in page
    assert "DSR, raw N (used by the verdict)" in page
    assert "diagnostic, not part of the verdict" in page
