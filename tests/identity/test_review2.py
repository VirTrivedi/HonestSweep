"""Regression tests for the second identity review: generated class members, frozen per-run
snapshot, library decorator layers, class data, redefined classes, stale source, lambdas on one
line, library paths, Optuna call counts and data nits."""
import functools
import importlib.util
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep import identity
from honestsweep.errors import StrategySourceError, UnstableCaptureError
from honestsweep.identity import code_id, data_id, strategy_identity
from honestsweep.identity._library import is_library_path
from tests.helpers.study import run_opt
from tests.identity import corpus


def load(tmp_path, name, source):
    path = Path(tmp_path) / f"{name}.py"
    path.write_text(textwrap.dedent(source))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def data():
    return pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, 90)},
                        index=pd.bdate_range("2020-01-01", periods=90))


# ---- 1. classes whose methods are generated

@pytest.mark.parametrize("fn", [corpus.uses_dataclass, corpus.uses_frozen_dataclass, corpus.uses_namedtuple_class,
                                corpus.uses_namedtuple_factory, corpus.uses_enum_and_typeddict,
                                corpus.uses_annotated_class])
def test_strategies_naming_dataclasses_namedtuples_enums_and_typeddicts_register(fn, tmp_path, data):
    assert code_id(fn).startswith("v1-")
    s = hs.Study("g", data=data, root=tmp_path / "g")
    s.strategy(lambda d, n: d["ret"])  # a plain one first
    s.strategy(fn)  # must not raise StrategySourceError('Cfg.__eq__')
    assert s.code_hash == code_id(fn)


def test_dataclass_fields_defaults_and_methods_are_part_of_the_id(tmp_path):
    tmpl = """
        import dataclasses

        @dataclasses.dataclass(frozen=FROZEN)
        class Cfg:
            n: int = DEFAULT

            def scaled(self, x):
                return x OP self.n

        def strat(d):
            return Cfg().scaled(d)
    """
    def mk(name, **kw):
        src = tmpl
        for k, v in {"FROZEN": "False", "DEFAULT": "3", "OP": "*", **kw}.items():
            src = src.replace(k, str(v))
        return load(tmp_path, name, src).strat

    base = code_id(mk("dc0"))
    assert code_id(mk("dc1", FROZEN="True")) != base  # decorator arguments
    assert code_id(mk("dc2", DEFAULT=4)) != base      # field default
    assert code_id(mk("dc3", OP="+")) != base         # method body
    assert code_id(mk("dc4")) == base                 # same text, other module


# ---- 2. state the strategy mutates

def memoize(f):
    cache = {}

    @functools.wraps(f)
    def wrapper(n):
        if n not in cache:
            cache[n] = f(n)
        return cache[n]
    return wrapper


@memoize
def _slow(n):
    return n * 2


def _memo_strat(d, k):
    return d["ret"] * _slow(k)


def test_state_the_strategy_updates_is_an_error_with_a_fix_and_can_be_ignored(tmp_path, data):
    s = hs.Study("m", data=data, root=tmp_path / "m")
    s.strategy(_memo_strat)
    with pytest.warns(UserWarning, match="changed something it captures.*_slow.cache") as rec:
        res = s.run({"k": [1, 2]}, n_jobs=1, progress=False)
    assert "ignore_captures=['_slow.cache']" in str(rec[0].message)  # the exact fix
    assert len(s.trials()) == 2  # the trials were recorded, under the id before the run
    assert "identity.capture_drift" in [d.code for d in res.honest().diagnostics]  # and the results are returned

    ok = hs.Study("m2", data=data, root=tmp_path / "m2")
    ok.strategy(ignore_captures=["_slow.cache"])(_memo_strat)  # a helper's variable: name the function
    ok.run({"k": [3, 4]}, n_jobs=1, progress=False)
    first = ok.code_hash
    res = ok.run({"k": [3, 4]}, n_jobs=1, progress=False)  # rerun: all cached, no second code version
    assert ok.code_hash == first and len(ok.ledger.code_versions()) == 1
    assert res.honest().n_trials_raw == 2
    assert ok.results().honest().n_trials_raw == 2


def test_the_snapshot_is_frozen_between_runs(tmp_path, data):
    mod = load(tmp_path, "snap1", "SCALE = 1\n\ndef strat(d, k):\n    return d['ret'] * k * SCALE\n")
    s = hs.Study("snap", data=data, root=tmp_path / "snap")
    s.strategy(mod.strat)
    s.run({"k": [1]}, n_jobs=1, progress=False)
    frozen = s.code_hash
    mod.SCALE = 5  # edited while the session lives: not picked up until the next explicit run
    assert s.code_hash == frozen and s.trial_key({"k": 1}).code_id == frozen
    assert s.results().honest().n_trials_raw == 1
    s.run({"k": [1]}, n_jobs=1, progress=False)
    assert s.code_hash != frozen


# ---- 3. library decorator layers

def test_library_decorator_parameters_are_part_of_the_id(tmp_path):
    lib = tmp_path / "venv" / "lib" / "site-packages"
    lib.mkdir(parents=True)
    (lib / "libdec.py").write_text(textwrap.dedent("""
        import functools

        def cost(bps):
            def deco(f):
                @functools.wraps(f)
                def wrapper(*a, **k):
                    return f(*a, **k) - bps / 1e4
                return wrapper
            return deco
    """))
    sys.path.insert(0, str(lib))
    try:
        import libdec
        assert is_library_path(libdec.__file__)

        def base(x):
            return x

        def user(h):
            def f(d):
                return h(d)
            return f

        assert code_id(user(libdec.cost(1)(base))) == code_id(user(libdec.cost(1)(base)))
        assert code_id(user(libdec.cost(1)(base))) != code_id(user(libdec.cost(50)(base)))
    finally:
        sys.path.remove(str(lib))
        sys.modules.pop("libdec", None)


# ---- 4. class data

def test_instance_in_a_closure_carries_its_class_code(tmp_path):
    tmpl = """
        import dataclasses

        @dataclasses.dataclass
        class Cfg:
            n: int = 3

            def scale(self, x):
                return x OP self.n

        def make():
            c = Cfg()

            def f(d):
                return c.scale(d)
            return f
    """
    a = load(tmp_path, "inst1", tmpl.replace("OP", "*")).make()
    b = load(tmp_path, "inst2", tmpl.replace("OP", "+")).make()
    assert code_id(a) != code_id(b)


def test_class_attributes_are_hashed_and_complex_ones_reported(tmp_path):
    m = load(tmp_path, "cattr", """
        K = 1

        class C:
            k = K
            registry = {}

            def go(self, x):
                return x + self.k

        def strat(d):
            return C().go(d)
    """)
    first = strategy_identity(m.strat)
    assert first.uncaptured == ("C.registry",)
    m.K = 2  # only changes what `C.k` was set to at import: the class object holds the old value
    assert code_id(m.strat) == first.code_id
    m.C.k = 5
    assert code_id(m.strat) != first.code_id  # a class attribute set at run time is seen


# ---- 5. a class defined twice

def test_class_defined_twice_uses_the_definition_that_is_live(tmp_path):
    m = load(tmp_path, "twice", """
        class M:
            k = 1

        class M:
            k = 2

            def go(self, x):
                return x * self.k

        def strat(d):
            return M().go(d)
    """)
    ident = strategy_identity(m.strat)
    assert "k = 2" in ident.source and "k = 1" not in ident.source
    # the corpus pin (tests/identity/pins.py) holds this equal across Python 3.11, 3.12 and 3.13

    data_only = load(tmp_path, "twice2", """
        class D:
            k = 1

        class D:
            k = 2

        def strat(d):
            return D.k
    """)
    if sys.version_info >= (3, 13):  # __firstlineno__ tells the definitions apart
        assert strategy_identity(data_only.strat).source.count("k = 2") == 1
    else:
        with pytest.raises(UnstableCaptureError, match="defined 2 times"):
            code_id(data_only.strat)


# ---- 6. stale source

def test_file_edited_before_a_later_helper_is_first_hashed_is_refused(tmp_path, data):
    import builtins
    src = "@_TEST_STUDY.strategy\ndef f(d, k):\n    return d['ret'] * later(k)\n\n\ndef later(n):\n    return n + 1\n"
    s = hs.Study("stale", data=data, root=tmp_path / "stale")
    builtins._TEST_STUDY = s
    try:
        load(tmp_path, "stale1", src)  # `later` does not exist yet when the decorator runs
    finally:
        del builtins._TEST_STUDY
    (tmp_path / "stale1.py").write_text(src.replace("n + 1", "n + 100"))
    import linecache
    linecache.checkcache(str(tmp_path / "stale1.py"))
    with pytest.raises(StrategySourceError, match="edited after import"):
        s.run({"k": [1]}, n_jobs=1, progress=False)
    assert len(s.trials()) == 0


# ---- 7. two lambdas on one line

def test_lambdas_on_the_same_line_have_different_ids():
    c, d = (lambda x: x + 1), (lambda x: x + 2)
    assert code_id(c) != code_id(d)
    e, f = (lambda x: x + 1), (lambda x: x + 1)
    assert code_id(e) == code_id(f)


# ---- 8. library paths

def test_library_check_uses_path_components(tmp_path):
    proj = tmp_path / "my_site-packages_proj"
    proj.mkdir()
    (proj / "helpers_mod.py").write_text("def h(x):\n    return x + 1\n")
    assert not is_library_path(str(proj / "helpers_mod.py"))
    assert is_library_path(str(tmp_path / "x" / "site-packages" / "m.py"))
    sys.path.insert(0, str(proj))
    try:
        import helpers_mod

        def strat(d):
            return helpers_mod.h(d)

        g = {"h": helpers_mod.h}
        src = "def s2(d):\n    return h(d)\n"
        m = load(tmp_path, "uses_h", "from helpers_mod import h\n\n" + src)
        assert "x + 1" in strategy_identity(m.s2).source  # the helper is project code, so it is hashed
        assert g and strat
    finally:
        sys.path.remove(str(proj))
        sys.modules.pop("helpers_mod", None)


# ---- 9. Optuna: one identity per call

def test_optuna_computes_the_identity_once_per_call_not_per_trial(tmp_path, data, monkeypatch):
    optuna = pytest.importorskip("optuna")
    from honestsweep import study as study_mod

    calls = []
    real = study_mod.strategy_identity
    monkeypatch.setattr(study_mod, "strategy_identity", lambda *a, **k: (calls.append(1), real(*a, **k))[1])

    def go(n_trials, name):
        s = hs.Study(name, data=data, root=tmp_path / name)
        s.strategy(lambda d, a: d["ret"] * a)
        calls.clear()
        opt = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
        run_opt(s, lambda tr: {"a": tr.suggest_int("a", 1, 50)}, sampler=opt, n_trials=n_trials, progress=False)
        return len(calls)

    assert go(3, "o3") == go(25, "o25") <= 3


# ---- 10/11. data nits

def test_float_hash_is_chunked_but_identical_to_a_single_pass():
    from honestsweep.identity import data as dm

    a = np.random.default_rng(0).normal(size=dm._CHUNK * 2 + 17)
    a[5] = -0.0
    a[9] = np.nan
    import hashlib
    one = hashlib.sha256(dm._float_bytes(a)).hexdigest()
    h = hashlib.sha256()
    dm._update_floats(h, a)
    assert h.hexdigest() == one


def test_nullable_boolean_with_na_is_hashed_and_distinguished():
    a = pd.DataFrame({"b": pd.array([True, None, False], dtype="boolean")})
    b = pd.DataFrame({"b": pd.array([True, True, False], dtype="boolean")})
    assert data_id(a) == data_id(a.copy()) != data_id(b)


# ---- 12. diagnostics

GLOBAL_LOG = []


def _helper_reading_log(x):
    GLOBAL_LOG.append(x)
    return x


def _strat_reading_log(d):
    GLOBAL_LOG.append(1)
    return _helper_reading_log(d)


def test_ignoring_a_name_does_not_hide_a_helpers_read_of_the_same_name():
    assert strategy_identity(_strat_reading_log).uncaptured == ("GLOBAL_LOG",)
    assert strategy_identity(_strat_reading_log, ignore_captures=["GLOBAL_LOG"]).uncaptured == ("GLOBAL_LOG",)


def test_depends_on_silences_the_module_diagnostic(tmp_path):
    hm = load(tmp_path, "hm_mod", "def compute(x):\n    return x + 1\n")
    m = load(tmp_path, "uses_hm", "import hm_mod as hm\n\ndef strat(d):\n    return hm.compute(d)\n")
    assert strategy_identity(m.strat).uncaptured == ("hm",)
    ident = strategy_identity(m.strat, depends_on=[hm.compute])
    assert ident.uncaptured == () and "x + 1" in ident.source


def test_public_names_are_unchanged():
    assert identity.HASH_SCHEME == 1


def test_methods_using_zero_argument_super_are_hashable_and_verifiable():
    class Base:
        def __init__(self, x):
            self.x = x

    class Child(Base):
        def __init__(self, x):
            super().__init__(x)

    assert code_id(Child.__init__).startswith("v1-")


def test_methods_with_private_names_and_closures_are_verified_without_false_alarms():
    class Holder:
        def __init__(self):
            self.__secret = 3

        def reveal(self, x):
            def inner(y):
                return y + self.__secret
            return inner(x)

        @staticmethod
        def plain(x):
            return x + 1

    assert code_id(Holder.reveal).startswith("v1-")
    assert code_id(Holder.plain).startswith("v1-")
