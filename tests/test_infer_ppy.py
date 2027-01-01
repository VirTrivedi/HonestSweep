"""periods-per-year inference must be warning-free and unchanged across pandas versions."""
import warnings

import numpy as np
import pandas as pd
import pytest

from honestsweep import study as study_mod
from honestsweep.ppy import infer_freq_str as _infer_freq_str
from honestsweep.ppy import infer_ppy as _infer_ppy

CASES = [
    ("D", 365), ("B", 252), ("W", 52), ("W-FRI", 52), ("MS", 12), ("QS", 4), ("YS", 1),
    ("h", 252 * 24), ("min", 252 * 24 * 60), ("2D", round(365 / 2)), ("2W", 26), ("3MS", 4),
]
MONTH_END = {"M": "ME", "Q": "QE", "Y": "YE"}


def _range(freq, n=40):
    try:
        return pd.date_range("2020-01-03", periods=n, freq=freq)
    except ValueError:  # alias spelled differently on this pandas
        return pd.date_range("2020-01-03", periods=n, freq=MONTH_END.get(freq, freq))


@pytest.fixture(autouse=True)
def _warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


@pytest.mark.parametrize("freq,expected", CASES)
def test_known_frequencies(freq, expected):
    assert _infer_ppy(_range(freq)) == expected


@pytest.mark.parametrize("freq", ["ME", "QE", "YE"])
def test_period_end_aliases(freq):
    try:
        idx = pd.date_range("2020-01-03", periods=40, freq=freq)
    except ValueError:  # ME/QE/YE need pandas >= 2.2 (the test builds the index, not honestsweep)
        pytest.skip(f"pandas {pd.__version__} has no {freq!r} alias")
    assert _infer_ppy(idx) == {"ME": 12, "QE": 4, "YE": 1}[freq]


def test_irregular_falls_back_to_density():
    rng = np.random.default_rng(0)
    idx = pd.DatetimeIndex(sorted(pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.choice(400, 60, replace=False), "D")))
    assert pd.infer_freq(idx) is None
    days = (idx[-1] - idx[0]).days
    assert _infer_ppy(idx) == max(1, round((len(idx) - 1) / days * 365.25))


def test_short_or_non_datetime_index_defaults_to_252():
    assert _infer_ppy(pd.date_range("2020", periods=2)) == 252
    assert _infer_ppy(pd.RangeIndex(10)) == 252
    assert _infer_ppy(None) == 252


def test_infer_freq_str_returns_str_or_none():
    assert _infer_freq_str(_range("D")) == "D"
    assert _infer_freq_str(pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-05"])) is None


def test_offset_return_is_converted(monkeypatch):
    """A pandas that returns an offset object (the future default) must give the same answer."""
    monkeypatch.setattr(study_mod.pd, "infer_freq", lambda idx: pd.tseries.frequencies.to_offset("B"))
    assert _infer_freq_str(_range("B")) == "B"
    assert _infer_ppy(_range("B")) == 252


def test_missing_option_is_tolerated(monkeypatch):
    def boom(*a, **k):
        raise KeyError("no such option")
    monkeypatch.setattr(study_mod.pd, "get_option", boom)
    monkeypatch.setattr(study_mod.pd, "infer_freq", lambda idx: "W-FRI")  # older pandas: plain str
    assert _infer_ppy(_range("W")) == 52
