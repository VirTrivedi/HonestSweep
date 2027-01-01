"""The ppy and progress modules on their own (the behaviour through Study is covered elsewhere)."""
import pandas as pd
import pytest

from honestsweep.errors import LedgerCorruptError, UsageError
from honestsweep.ppy import (
    check_periods_per_year,
    periods_per_year_from_meta,
    resolve_ppy,
    sweep_ppy,
)
from honestsweep.progress import SweepProgress


class _Meta:
    def __init__(self, value):
        self.value = value

    def get_meta(self, key, default=None):
        assert key == "periods_per_year"
        return self.value if self.value is not None else default


DAILY = pd.DataFrame({"x": range(30)}, index=pd.bdate_range("2020-01-01", periods=30))


def test_resolve_ppy_prefers_the_ledger_then_infers():
    assert resolve_ppy(_Meta("12"), DAILY) == 12
    assert resolve_ppy(_Meta("52.5"), DAILY) == 52.5
    assert resolve_ppy(_Meta(None), DAILY) == 252
    assert resolve_ppy(_Meta(None), None) == 252
    assert resolve_ppy(_Meta(None), pd.DataFrame({"x": range(5)}, index=pd.date_range("2020", periods=5, freq="W"))) == 52


def test_sweep_ppy_explicit_wins_and_is_validated():
    assert sweep_ppy(12.0, DAILY) == 12 and sweep_ppy(None, DAILY) == 252
    for bad in (0, -1, True, "12", float("nan")):
        with pytest.raises(UsageError, match="periods_per_year"):
            sweep_ppy(bad, DAILY)


def test_corrupt_meta_is_a_ledger_error():
    assert periods_per_year_from_meta(None) == 252 and periods_per_year_from_meta(None, None) is None
    with pytest.raises(LedgerCorruptError, match="corrupt"):
        periods_per_year_from_meta("banana")
    assert check_periods_per_year(252.0) == 252 and isinstance(check_periods_per_year(252.0), int)


def test_progress_counts_done_cached_failed(capfd):
    bar = SweepProgress("sweep", 5, cached=2, enabled=True)
    bar.advance(failed=False)
    bar.advance(failed=True)
    assert (bar.done, bar.cached, bar.failed) == (1, 2, 1)
    bar.close()
    err = capfd.readouterr().err
    assert "sweep" in err and "done=1" in err and "failed=1" in err and "cached=2" in err


def test_progress_disabled_is_silent(capfd):
    bar = SweepProgress("sweep", 3, enabled=False)
    bar.advance(failed=False)
    bar.close()
    assert capfd.readouterr() == ("", "")
