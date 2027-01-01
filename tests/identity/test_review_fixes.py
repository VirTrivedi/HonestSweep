"""Regression tests for the identity review: wrapper layers, uncaptured globals, project classes,
param tag collisions, frozen source, ignore_captures scope and the extra data properties."""
import functools
import importlib.util
import math
import pathlib
import sys
import textwrap
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.errors import IdentityError, StrategySourceError, UnstableCaptureError
from honestsweep.identity import canonical_params, code_id, data_id, strategy_identity
from tests.helpers.subprocess import run_py

# ---------------------------------------------------------------- 1. wrapper layers


def cost(bps):
    def deco(f):
        @functools.wraps(f)
        def wrapper(d, *a, **k):
            return f(d, *a, **k) - bps / 1e4
        return wrapper
    return deco


def _decorated(bps):
    @cost(bps)
    def strat(d):
        return d * 2
    return strat


def test_functools_wraps_decorator_parameters_are_part_of_the_id():
    assert code_id(_decorated(1)) == code_id(_decorated(1))
    assert code_id(_decorated(1)) != code_id(_decorated(50))  # same text, different closure value


def test_decorator_source_is_part_of_the_id_even_when_wrapped():
    def strat(d):
        return d * 2

    assert code_id(_decorated(1)) != code_id(strat)


def test_lru_cache_is_cosmetic():
    def strat(d):
        return d * 2

    assert code_id(functools.lru_cache(maxsize=None)(strat)) == code_id(strat)


def test_wrapped_helper_layers_are_hashed_too():
    def user(fn):
        def f(d):
            return fn(d)
        return f

    assert code_id(user(_decorated(1))) != code_id(user(_decorated(2)))


# ---------------------------------------------------------------- 2. uncaptured globals

CFG_LIST = [1, 2]
CFG_DICT = {"a": 1}
CFG_PARTIAL = partial(max, 1)
CFG_ARR = np.array([1.0, 2.0])
CFG_SERIES = pd.Series([1.0, 2.0])
CFG_INT = 3


def reads_everything(d):
    return (d, CFG_LIST, CFG_DICT, CFG_PARTIAL, CFG_ARR, CFG_SERIES, CFG_INT, np.mean, pd)


def test_globals_that_are_not_captured_are_listed():
    ident = strategy_identity(reads_everything)
    assert ident.uncaptured == ("CFG_DICT", "CFG_LIST", "CFG_PARTIAL")  # arrays/Series/constants are captured
    assert strategy_identity(reads_everything, ignore_captures=["CFG_LIST"]).uncaptured == ("CFG_DICT", "CFG_PARTIAL")


def test_global_arrays_and_series_are_hashed_by_content(monkeypatch):
    base = code_id(reads_everything)
    monkeypatch.setitem(reads_everything.__globals__, "CFG_ARR", np.array([1.0, 3.0]))
    assert code_id(reads_everything) != base
    monkeypatch.setitem(reads_everything.__globals__, "CFG_ARR", np.array([1.0, 2.0]))
    assert code_id(reads_everything) == base
    monkeypatch.setitem(reads_everything.__globals__, "CFG_SERIES", pd.Series([9.0, 2.0]))
    assert code_id(reads_everything) != base


def test_project_module_attribute_reads_are_listed(tmp_path):
    load_module(tmp_path, "cfgmod", "W = 5\n")
    m = load_module(tmp_path, "uses_cfg", "import cfgmod\n\ndef strat(d):\n    return d * cfgmod.W\n")
    assert strategy_identity(m.strat).uncaptured == ("cfgmod",)  # recorded by name, its values are not hashed


def test_uncaptured_globals_appear_as_a_caution_in_results(tmp_path):
    data = pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, 120)},
                        index=pd.bdate_range("2020-01-01", periods=120))
    s = hs.Study("u", data=data, root=tmp_path / "u")
    s.strategy(_uses_dict)
    res = s.run({"k": [1, 2, 3]}, n_jobs=1, progress=False)
    diags = [d for d in res.honest().diagnostics if d.code == "identity.uncaptured_global"]
    assert len(diags) == 1 and diags[0].severity == "caution" and diags[0].details["names"] == ["CFG_DICT"]
    assert "CFG_DICT" in diags[0].message


def _uses_dict(d, k):
    return d["ret"] * k * CFG_DICT["a"]


# ---------------------------------------------------------------- 3. project classes

CLASS_SRC = """
class Model:
    k = 1

    def predict(self, x):
        return x + self.k

def make():
    def strat(d):
        return Model.predict(Model(), d)
    return strat
"""


def load_module(tmp_path, name, source):
    path = pathlib.Path(tmp_path) / f"{name}.py"
    path.write_text(textwrap.dedent(source))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_class_body_and_methods_are_part_of_the_id(tmp_path):
    a = load_module(tmp_path, "cls_a1", CLASS_SRC).make()
    b = load_module(tmp_path, "cls_a2", CLASS_SRC.replace("k = 1", "k = 2")).make()
    c = load_module(tmp_path, "cls_a3", CLASS_SRC.replace("x + self.k", "x * self.k")).make()
    assert code_id(a) != code_id(b) and code_id(a) != code_id(c)


def test_class_identity_does_not_depend_on_module_name_or_main(tmp_path):
    a = load_module(tmp_path, "cls_m1", CLASS_SRC).make()
    b = load_module(tmp_path, "cls_m2", CLASS_SRC).make()
    assert code_id(a) == code_id(b)  # moved to another file
    tail = "\nfrom honestsweep.identity import code_id\nprint(code_id(make()))\n"
    script = tmp_path / "as_main.py"
    script.write_text(textwrap.dedent(CLASS_SRC) + tail)
    as_main = run_py(script, check=True).stdout.strip()  # python as_main.py: __name__ == "__main__"
    (tmp_path / "imported.py").write_text(textwrap.dedent(CLASS_SRC))
    imported = run_py("-c", "import imported; from honestsweep.identity import code_id; "
                      "print(code_id(imported.make()))", cwd=tmp_path, check=True).stdout.strip()
    assert as_main == imported == code_id(a)


def test_base_classes_count_and_library_classes_are_by_name(tmp_path):
    base = "class Base:\n    w = 1\n\nclass Model(Base):\n    def predict(self, x):\n        return x + self.w\n"
    tmpl = base + "\ndef make():\n    def strat(d):\n        return Model().predict(d)\n    return strat\n"
    a = load_module(tmp_path, "cls_b1", tmpl).make()
    b = load_module(tmp_path, "cls_b2", tmpl.replace("w = 1", "w = 2")).make()
    assert code_id(a) != code_id(b)

    def lib(d):
        return pd.DataFrame(d)  # a library class: by name, so a pandas upgrade keeps the id

    assert code_id(lib) == code_id(lib)


def test_enum_and_dataclass_params_do_not_depend_on_the_module(tmp_path):
    src = "import enum\nfrom dataclasses import dataclass\n\nclass Mode(enum.Enum):\n    A = 1\n\n" \
          "@dataclass\nclass P:\n    x: int = 1\n"
    a, b = load_module(tmp_path, "pm1", src), load_module(tmp_path, "pm2", src)
    assert canonical_params({"m": a.Mode.A, "p": a.P()}) == canonical_params({"m": b.Mode.A, "p": b.P()})


# ---------------------------------------------------------------- 4. params tag collisions

@dataclass
class _Dc:
    x: int = 1


@pytest.mark.parametrize("special, lookalike", [
    (float("nan"), {"$f": "nan"}),
    (b"\x00", {"$bytes": "00"}),
    ({1, 2}, {"$set": [1, 2]}),
    (pathlib.PurePosixPath("a/b"), {"$path": "a/b"}),
    (_Dc(), {"$dataclass": "_Dc", "fields": {"x": 1}}),
    (math.inf, {"$f": "inf"}),
])
def test_user_dicts_cannot_collide_with_tagged_values(special, lookalike):
    assert canonical_params({"x": special}) != canonical_params({"x": lookalike})
    assert canonical_params({"x": lookalike}) == canonical_params({"x": dict(lookalike)})  # still deterministic


def test_wrapping_is_injective_for_nested_dollar_dicts():
    one = canonical_params({"x": {"$dict": 1}})
    two = canonical_params({"x": {"$dict": {"$dict": 1}}})
    assert one != two and canonical_params({"x": {"a": 1}}) == '{"x":{"a":1}}'  # plain dicts unchanged


# ---------------------------------------------------------------- 5. frozen source, refreshed captures

def test_editing_the_file_after_first_hash_does_not_change_the_id(tmp_path):
    src = "SCALE = 1\n\ndef strat(d):\n    return d * SCALE\n"
    mod = load_module(tmp_path, "frozen1", src)
    cache: dict = {}
    first = strategy_identity(mod.strat, source_cache=cache)
    (tmp_path / "frozen1.py").write_text(src.replace("d * SCALE", "d * SCALE * 100"))
    import linecache
    linecache.checkcache(str(tmp_path / "frozen1.py"))
    assert strategy_identity(mod.strat, source_cache=cache).code_id == first.code_id  # old code still runs
    with pytest.raises(StrategySourceError, match="not the code that is running"):
        strategy_identity(mod.strat)  # a fresh read of the edited file is refused, never stored
    mod.SCALE = 2  # captured values are re-read
    assert strategy_identity(mod.strat, source_cache=cache).code_id != first.code_id


def test_study_properties_match_what_run_records(tmp_path):
    data = pd.DataFrame({"ret": np.random.default_rng(1).normal(0, 0.01, 80)},
                        index=pd.bdate_range("2020-01-01", periods=80))
    mod = load_module(tmp_path, "frozen2", "SCALE = 1\n\ndef strat(d, k):\n    return d['ret'] * k * SCALE\n")
    s = hs.Study("f", data=data, root=tmp_path / "f")
    s.strategy(mod.strat)
    mod.SCALE = 3
    key = s.trial_key({"k": 1})
    s.run({"k": [1]}, n_jobs=1, progress=False)
    assert key.code_id == s.code_hash == s.trials()["code_hash"].iloc[-1]
    assert key.cache_key == s.trials()["cache_key"].iloc[-1]


# ---------------------------------------------------------------- 6. ignore_captures

def _helper_with_default(x, k=1):
    return x * k


def test_ignore_captures_typo_is_an_error():
    def make(v):
        def f(d):
            return d + len(v)
        return f

    with pytest.raises(IdentityError, match="vv"):
        code_id(make([1]), ignore_captures=["vv"])


def test_ignore_captures_covers_the_strategy_only_not_helpers():
    def make(h):
        def f(d, k=2):
            return h(d)
        return f

    def h1(x, k=1):
        return x * k

    def h2(x, k=5):
        return x * k

    a = code_id(make(h1), ignore_captures=["k"])
    b = code_id(make(h2), ignore_captures=["k"])
    assert a != b  # the helper's own default k still counts
    c = code_id(make(h1), ignore_captures=["k"])
    assert a == c


def test_ignore_captures_still_drops_the_strategys_own_capture():
    def make(o):
        def f(d):
            return d + (1 if o else 0)
        return f

    assert code_id(make(object()), ignore_captures=["o"]) == code_id(make(object()), ignore_captures=["o"])
    with pytest.raises(UnstableCaptureError):
        code_id(make(object()))


# ---------------------------------------------------------------- 7. data properties

def test_categorical_ordered_index_freq_and_columns_name_are_part_of_the_id():
    c = pd.DataFrame({"c": pd.Categorical(["a", "b"], ordered=False)})
    assert data_id(c) != data_id(pd.DataFrame({"c": pd.Categorical(["a", "b"], ordered=True)}))

    idx = pd.date_range("2020-01-01", periods=3, freq="D")
    with_freq = pd.Series([1.0, 2.0, 3.0], index=idx)
    no_freq = pd.Series([1.0, 2.0, 3.0], index=pd.DatetimeIndex(list(idx)))
    assert idx.freq is not None and no_freq.index.freq is None
    assert data_id(with_freq) != data_id(no_freq)
    assert data_id(with_freq) == data_id(pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2020-01-01", periods=3, freq="D")))

    df = pd.DataFrame({"a": [1.0]})
    named = df.copy()
    named.columns.name = "field"
    assert data_id(df) != data_id(named)
