"""Benchmark honestsweep.identity (data_id, code_id, cache_key/trial_key) and count calls per run.

Not collected by pytest. Run:  python benchmarks/bench_hashing.py [--quick] [--no-10m]
"""
from __future__ import annotations

import argparse
import tempfile
import time
import tracemalloc
from unittest import mock

import numpy as np
import pandas as pd

import honestsweep.study as study_mod
from honestsweep import Study
from honestsweep.identity import cache_key, code_id, data_id


def best_of(fn, repeat: int = 5) -> float:
    """Best wall time in seconds over `repeat` calls."""
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def fmt(s: float) -> str:
    return f"{s * 1e3:10.3f} ms" if s < 1 else f"{s:10.3f} s "


def peak_extra_mb(fn) -> float:
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return (peak - base) / 1e6


def make_datasets(quick: bool, ten_m: bool) -> dict:
    rng = np.random.default_rng(0)
    out = {}
    sizes = [10_000, 1_000_000] + ([10_000_000] if ten_m else [])
    if quick:
        sizes = [10_000, 100_000]
    for n in sizes:
        idx = pd.bdate_range("1990-01-01", periods=n) if n <= 100_000 else pd.date_range("1990-01-01", periods=n, freq="min")
        out[f"Series float64 n={n:,}"] = pd.Series(rng.normal(size=n), index=idx)
        if n <= 1_000_000:
            out[f"DataFrame 5 cols n={n:,}"] = pd.DataFrame(rng.normal(size=(n, 5)), index=idx, columns=list("abcde"))
    n = 5_000 if quick else 10_000
    idx = pd.bdate_range("2000-01-01", periods=n)
    out[f"wide DataFrame {n:,}x1000"] = pd.DataFrame(rng.normal(size=(n, 1000)), index=idx)
    m = 10_000 if quick else 1_000_000
    out[f"object/str column n={m:,}"] = pd.DataFrame(
        {"sym": rng.choice(["AAPL", "MSFT", "GOOG", "XOM"], m).astype(object), "x": rng.normal(size=m)})
    out[f"pandas string dtype n={m:,}"] = pd.DataFrame(
        {"sym": pd.array(rng.choice(["AAPL", "MSFT", "GOOG", "XOM"], m), dtype="string"), "x": rng.normal(size=m)})
    out[f"categorical n={m:,}"] = pd.DataFrame(
        {"sym": pd.Categorical(rng.choice(["AAPL", "MSFT", "GOOG", "XOM"], m)), "x": rng.normal(size=m)})
    out[f"MultiIndex (date,sym) n={m:,}"] = pd.DataFrame(
        {"x": rng.normal(size=m)},
        index=pd.MultiIndex.from_arrays([pd.date_range("2000-01-01", periods=m, freq="min"),
                                         rng.choice(["A", "B", "C"], m)], names=["date", "sym"]))
    out[f"ndarray float64 n={m:,}"] = rng.normal(size=m)
    out[f"ndarray object n={m // 10:,}"] = rng.normal(size=m // 10).astype(object)
    return out


def _load_big_strategy(n_lines: int):
    """A ~n_lines-line strategy, generated into a real .py file so inspect.getsource works."""
    import importlib.util
    import sys
    body = "\n".join(f"    x{i} = x * {i} + w" for i in range(n_lines))
    src = f"def big(data, w):\n    x = data['ret']\n{body}\n    return x\n"
    d = tempfile.mkdtemp()
    path = f"{d}/big_strategy_mod.py"
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("big_strategy_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["big_strategy_mod"] = mod
    spec.loader.exec_module(mod)
    return mod.big


def tiny(data, w):
    return data["ret"] * w


def make_closure(k=5, name="x"):
    cfg = {"k": k, "name": name, "grid": list(range(50))}

    def strat(data, w):
        return data["ret"] * cfg["k"] * w
    return strat


def bench_data_hash(quick, ten_m):
    print("\n## data_id")
    print(f"{'input':44s} {'time':>13s} {'peak extra MB':>14s} {'data MB':>9s}")
    for name, d in make_datasets(quick, ten_m).items():
        rep = 2 if "10,000,000" in name else 5
        t = best_of(lambda d=d: data_id(d), rep)
        mem = peak_extra_mb(lambda d=d: data_id(d))
        size = (np.sum(d.memory_usage(deep=True)) if isinstance(d, (pd.Series, pd.DataFrame)) else d.nbytes) / 1e6
        print(f"{name:44s} {fmt(t)} {mem:14.1f} {size:9.1f}")


def bench_code_hash(quick):
    print("\n## code_id")
    big = _load_big_strategy(200 if quick else 2000)
    cases = {
        "tiny function": (tiny, None),
        "closure (dict + list captured)": (make_closure(), None),
        f"large function ({'200' if quick else '2000'} lines)": (big, None),
        "tiny + 3 depends_on helpers": (tiny, [tiny, make_closure(), make_closure(7)]),
    }
    for name, (fn, dep) in cases.items():
        print(f"{name:44s} {fmt(best_of(lambda fn=fn, dep=dep: code_id(fn, dep), 20))}")


def bench_cache_key():
    print("\n## cache_key (per trial)")
    ch, dh = "v1-" + "a" * 32, "v1-" + "b" * 32
    for name, params in {"3 params": {"a": 1, "b": 2.5, "c": "x"},
                         "20 params": {f"p{i}": i * 0.5 for i in range(20)},
                         "numpy scalars": {"a": np.int64(3), "b": np.float64(0.5)}}.items():
        t = best_of(lambda params=params: [cache_key(ch, dh, params) for _ in range(20_000)], 3) / 20_000
        print(f"{name:44s} {t * 1e6:10.2f} us")


def count_calls(n_trials=10):
    print("\n## calls per Study (instrumented)")
    counts = {"data_id": 0, "strategy_identity": 0, "trial_key": 0}

    def wrap(name, f):
        def w(*a, **k):
            counts[name] += 1
            return f(*a, **k)
        return w

    with mock.patch.object(study_mod, "data_id", wrap("data_id", study_mod.data_id)), \
            mock.patch.object(study_mod, "strategy_identity", wrap("strategy_identity", study_mod.strategy_identity)), \
            mock.patch.object(study_mod, "trial_key", wrap("trial_key", study_mod.trial_key)), \
            tempfile.TemporaryDirectory() as root:
        idx = pd.bdate_range("2020-01-01", periods=500)
        data = pd.DataFrame({"ret": np.random.default_rng(1).normal(0, 0.01, 500)}, index=idx)
        s = Study("bench", data=data, root=root)

        @s.strategy
        def strat(d, w):
            return d["ret"] * w

        grid = {"w": list(np.linspace(0.5, 1.5, n_trials))}
        print(f"after Study(...) + @strategy: {counts}")
        s.run(grid, n_jobs=1, progress=False)
        print(f"after run #1 ({n_trials} trials):   {counts}")
        s.run(grid, n_jobs=1, progress=False)
        print(f"after run #2 (all cached):     {counts}")
    return counts


def trial_time_share(n_trials=200):
    print("\n## per-trial hashing vs trial time (trivial strategy, 500-row DataFrame, n_jobs=1)")
    idx = pd.bdate_range("2020-01-01", periods=500)
    data = pd.DataFrame({"ret": np.random.default_rng(1).normal(0, 0.01, 500)}, index=idx)
    with tempfile.TemporaryDirectory() as root:
        s = Study("bench2", data=data, root=root)

        @s.strategy
        def strat(d, w):
            return d["ret"] * w

        grid = {"w": list(np.linspace(0.5, 1.5, n_trials))}
        t = time.perf_counter()
        s.run(grid, n_jobs=1, progress=False)
        wall = time.perf_counter() - t
        assert (s.trials().status == "ok").all(), "benchmark trials must succeed"
    ch, dh = "v1-" + "a" * 32, "v1-" + "b" * 32
    p = {"w": 0.5}
    ck = best_of(lambda: [cache_key(ch, dh, p) for _ in range(1000)], 5) / 1000
    per_trial = wall / n_trials
    print(f"wall per trial: {per_trial * 1e3:.2f} ms; cache_key = {ck * 1e6:.1f} us "
          f"({100 * ck / per_trial:.2f}% of trial)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes, for a smoke run")
    ap.add_argument("--no-10m", action="store_true", help="skip the 10M-row cases (~1 GB RAM)")
    a = ap.parse_args()
    bench_data_hash(a.quick, not a.no_10m and not a.quick)
    bench_code_hash(a.quick)
    bench_cache_key()
    count_calls()
    trial_time_share(50 if a.quick else 200)


if __name__ == "__main__":
    main()
