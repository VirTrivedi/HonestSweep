"""Shared fixtures for the whole suite.

Leak guard: ``Ledger`` opens a SQLite connection that the tests rarely close. A connection that
is garbage-collected later raises a ResourceWarning inside whichever test happens to be running
then, and pytest turns that into a failure in tests that run under ``simplefilter("error")``.
The autouse fixture below closes every Ledger a test created and collects garbage at teardown,
so a leak is reaped at the test that caused it, quietly.
"""
import contextlib
import gc
import sqlite3
import warnings

import pytest

from honestsweep import ledger as ledger_mod
from tests.helpers.data import make_data as _make_data


@pytest.fixture(autouse=True)
def _close_ledgers(monkeypatch):
    opened = []
    real_init = ledger_mod.Ledger.__init__

    def tracking_init(self, *a, **kw):
        opened.append(self)  # before the real init: a ledger that fails to open still gets closed
        real_init(self, *a, **kw)

    monkeypatch.setattr(ledger_mod.Ledger, "__init__", tracking_init)
    yield
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for led in opened:
            with contextlib.suppress(AttributeError, sqlite3.Error):
                led.con.close()  # AttributeError: the ledger failed before it opened a connection
        opened.clear()
        gc.collect()


@pytest.fixture
def make_data():
    """Factory for the standard return frame: ``make_data(n=500, seed=0)``."""
    return _make_data


@pytest.fixture
def data():
    return _make_data()
