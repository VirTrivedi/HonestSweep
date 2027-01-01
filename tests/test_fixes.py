import pytest

import honestsweep as hs
from honestsweep.identity import code_id as code_hash
from tests.helpers import store


def test_closure_and_default_values_change_hash():
    def make(k):
        def f(d, a):
            return d * k
        return f

    def with_default(d, a, k=1):
        return d * k

    def with_default2(d, a, k=2):
        return d * k

    assert code_hash(make(5)) == code_hash(make(5))
    assert code_hash(make(5)) != code_hash(make(7))
    assert code_hash(with_default) != code_hash(with_default2)


def test_closure_over_unhashable_object_is_an_error_not_a_silent_null():
    import threading

    from honestsweep.errors import UnstableCaptureError

    class Thing:
        def __init__(self):
            self.lock = threading.Lock()

    def make(obj):
        def f(d, a):
            return d * (1 if obj else 2)
        return f

    # a silent null would make two different captured objects the same trial (under-counting N)
    with pytest.raises(UnstableCaptureError, match="captures closure variable 'obj'"):
        code_hash(make(Thing()))
    assert code_hash(make(Thing()), ignore_captures=["obj"]) == code_hash(make(Thing()), ignore_captures=["obj"])


def test_old_ledger_without_run_columns_is_migrated(tmp_path):
    root = tmp_path / "old"
    (root / "returns").mkdir(parents=True)
    store.script(root, "CREATE TABLE trials (trial_id INTEGER PRIMARY KEY AUTOINCREMENT, study TEXT,"
                       " params TEXT, code_hash TEXT, data_hash TEXT, cache_key TEXT, status TEXT);")
    s = hs.Study.open("old", root=root)
    assert {"run_id", "grid_pos"} <= set(s.trials().columns)
