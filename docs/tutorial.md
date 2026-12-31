# Tutorial: from install to a deflated verdict

This tutorial runs one parameter sweep end to end on data that contains **no signal at all**
(random noise), so you can watch honestsweep do what it exists to do: take a backtest that looks
tradable and tell you it is probably an accident. By the end you will have run a grid, read the
honest verdict, seen the cache, seen what editing your logic does to the trial count, opened the
HTML report and used the command line.

You need Python 3.11 or newer and about ten minutes. Every code block on this page is run by the
test suite, and the numbers shown come from a seeded run. Your numbers should match, up to the
last digit in a few of the statistics on other platforms or library versions.

## 1. Install and create some data

```bash
pip install honestsweep
```

Make a working folder and open a new file called `tutorial.py` in it. We start with a thousand
business days of returns drawn from a normal distribution with a fixed seed. Any strategy
applied to this is, by construction, worthless: the expected Sharpe ratio of every configuration
is exactly zero.

<!-- runnable -->
```python
import sys
import time

import numpy as np
import pandas as pd

import honestsweep as hs

rng = np.random.default_rng(42)
index = pd.bdate_range("2018-01-01", periods=1000)
data = pd.DataFrame({"ret": rng.normal(0, 0.01, len(index))}, index=index)

if __name__ == "__main__":
    print("rows:", len(data), "| first day:", index[0].date(), "| last day:", index[-1].date())
```

<!-- output -->
```text
rows: 1000 | first day: 2018-01-01 | last day: 2021-10-29
```

In real use `data` would be your prices or features, a DataFrame or Series with a datetime index.

## 2. Write a strategy

A strategy is a function `fn(data, **params)` that returns a pandas Series of per-period returns.
You register it on a `Study`, which is a named folder holding the ledger of every trial.

Add this to `tutorial.py`:

<!-- runnable -->
```python
study = hs.Study("tutorial", data=data)


@study.strategy
def momentum(data, lookback, hold):
    r = data["ret"]
    signal = np.sign(r.rolling(lookback).sum()).shift(1)  # shift(1): trade on yesterday's signal
    signal = signal.iloc[::hold].reindex(r.index).ffill()  # only change position every `hold` days
    return (signal * r).dropna()


GRID = {"lookback": range(5, 105, 5), "hold": [1, 5, 10, 20, 40]}


if __name__ == "__main__":
    print("configurations in the grid:", len(list(GRID["lookback"])) * len(GRID["hold"]))
```

<!-- output -->
```text
configurations in the grid: 100
```

The strategy goes long when the last `lookback` returns summed to a positive number and short
otherwise, and re-decides every `hold` days. The grid is a Cartesian product: 20 lookbacks times
5 holding periods is 100 configurations. The ledger is created on disk under
`./.honestsweep/tutorial/` (or `$HONESTSWEEP_HOME/tutorial/` if you set that variable).

## 3. Run the grid

Add this at the bottom of `tutorial.py`:

<!-- runnable -->
```python
if __name__ == "__main__":
    t0 = time.perf_counter()
    res = study.run(GRID)
    print(f"sweep took {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    best = res.best()
    print("best params:", best["params"])
    print("best annualized Sharpe:", round(best["sharpe_annualized"], 2))
```

<!-- output -->
```text
best params: {'hold': 40, 'lookback': 25}
best annualized Sharpe: 0.84
```

!!! warning "The `if __name__ == "__main__":` guard is required"
    By default honestsweep runs trials in a pool of worker processes. On macOS and Windows
    those workers start by importing your script again. Without the guard, every worker would
    run the sweep itself (and repeat any `print` at the top level of the file). Keep imports, data and the strategy at
    the top level and put the `study.run(...)` call under the guard, as above. (In a notebook
    you do not need the guard.)

Now run it from a terminal:

```bash
python tutorial.py
```

You will see a progress bar on stderr while the 100 trials run, then the two lines above. On the
machine used to write this page the sweep took a few seconds; most of that is starting the worker
processes.

Pause on that result. The best of 100 pure-noise configurations has an annualized Sharpe of
0.84. A single backtest report that said "lookback 25, hold 40, Sharpe 0.84" would not look
absurd, and nobody reading it would know it was the best of a hundred tries.

## 4. Read `best()` against `honest()`

`res.best()` is the in-sample winner and tells you nothing about how many things were tried.
`res.honest()` answers that. Add this to the bottom of `tutorial.py`:

<!-- runnable -->
```python
if __name__ == "__main__":
    h = res.honest()
    print(h)
    print("trials counted (N):", h.n_trials_raw)
    print("effective N (clusters of similar trials):", int(h.n_trials_effective))
    print("deflated Sharpe, raw N:", round(h.dsr_raw_n, 2))
    print("deflated Sharpe, effective N:", round(h.dsr_effective_n, 2))
    print("PBO:", round(h.pbo, 2))
```

<!-- output -->
```text
best Sharpe 0.84 (annualized) after 100 trials; deflated Sharpe probability 0.41; probability of backtest overfitting 0.56: likely overfit
trials counted (N): 100
effective N (clusters of similar trials): 2
deflated Sharpe, raw N: 0.41
deflated Sharpe, effective N: 0.93
PBO: 0.56
```

Read it from the top:

- **N = 100.** The ledger holds 100 distinct (code, parameters) pairs.
- **Deflated Sharpe probability 0.41.** The deflated Sharpe ratio (DSR) is the probability that
  the true Sharpe is above zero once you account for having picked the best of N and for the
  non-normality of the returns. Values near 1 are good; the verdict requires at least 0.95. At
  0.41 the winner is not distinguishable from the best of 100 coin flips, which is what it is.
- **PBO 0.56.** The probability of backtest overfitting is how often the in-sample winner lands
  below the median out of sample across many train/test splits. Above 0.5 means that picking
  the in-sample best is no better than picking at random.
- **Verdict: likely overfit.** DSR under 0.95 or PBO over 0.5 triggers it.

The effective N line deserves a second look. Many of these 100 configurations are close cousins
(a lookback of 25 and of 30 trade almost identically), so honestsweep also clusters the trials
and reports the number of roughly independent groups, here 2. Deflating by 2 instead of 100 gives a
DSR of 0.93: much higher, and still under the 0.95 bar. The gap between the two DSR numbers is
the cost of not knowing how independent your trials really were. The verdict uses the raw-N figure; read
the effective-N one as a diagnostic, the most generous reading (it can pass pure noise, so a high value is not evidence of skill). Here even that stays under the bar. The
[statistics page](statistics.md) explains both and the [FAQ](faq.md) lists where each is shaky.

## 5. Run it again: the cache

Run the same script a second time:

```bash
python tutorial.py
```

On the second run the progress bar finishes immediately and the printed numbers are identical:

```text
tutorial: 100%|██████████| 100/100 [00:00<00:00, 1959955.14it/s]
sweep took 0.0s
best params: {'hold': 40, 'lookback': 25}
best annualized Sharpe: 0.84
...
trials counted (N): 100
```

Nothing was recomputed. Each configuration has a cache key built from the strategy's code, the
data and the parameters; a configuration that already succeeded is loaded from the ledger
instead of rerun, and a repeat is not a new trial, so N stays at 100. This is also what makes a
crashed sweep resumable: run the same script again and only the unfinished configurations
execute.

## 6. Edit the logic and watch N grow

Now do what researchers do every day: tweak the idea and rerun. Say you wonder whether the
signal works better inverted, a one-character edit in `tutorial.py`:

```diff
-    signal = np.sign(r.rolling(lookback).sum()).shift(1)  # shift(1): trade on yesterday's signal
+    signal = -np.sign(r.rolling(lookback).sum()).shift(1)  # shift(1): trade on yesterday's signal
```

Run `python tutorial.py` again. The code hash of the strategy changed, so every one of the 100
configurations is a new trial and all of them run (the progress bar shows `cached=0` again).
The ledger now holds both versions, so you get:

```text
best params: {'hold': 5, 'lookback': 70}
best annualized Sharpe: 1.06
...
trials counted (N): 200
deflated Sharpe, raw N: 0.38
PBO: 0.71
```

The headline Sharpe went up from 0.84 to 1.06 while the honest verdict got worse: N doubled, and
the new winner is still the best of 200 noise draws. This is the point of the ledger. Editing and
rerunning is searching, and honestsweep counts it even if you would not have.

Only changes to the logic count. Comments, docstrings, whitespace and the function's name leave
the hash alone; a changed constant or operator does not. [What counts as a trial](guide.md#what-counts-as-a-trial)
has the rules.

If you would rather stay in one Python session than edit the file, you can register the new
version and rerun in place. This block does exactly the edit above and continues where step 4
left off:

<!-- runnable -->
```python
@study.strategy
def momentum(data, lookback, hold):
    r = data["ret"]
    signal = -np.sign(r.rolling(lookback).sum()).shift(1)  # the one-character edit
    signal = signal.iloc[::hold].reindex(r.index).ffill()
    return (signal * r).dropna()


if __name__ == "__main__":
    res = study.run(GRID, progress=False)
    h = res.honest()
    print("best params:", res.best()["params"])
    print("best annualized Sharpe:", round(res.best()["sharpe_annualized"], 2))
    print("trials counted (N):", h.n_trials_raw)
    print("deflated Sharpe, raw N:", round(h.dsr_raw_n, 2))
    print("PBO:", round(h.pbo, 2))
```

<!-- output -->
```text
best params: {'hold': 5, 'lookback': 70}
best annualized Sharpe: 1.06
trials counted (N): 200
deflated Sharpe, raw N: 0.38
PBO: 0.71
```

## 7. Open the HTML report

<!-- runnable -->
```python
if __name__ == "__main__":
    path = res.report("report.html")
    print("report written:", path.endswith("report.html"))
```

<!-- output -->
```text
report written: True
```

`res.report(...)` returns the absolute path of a single self-contained HTML file (a few
megabytes, because plotly.js is inlined; it needs no server). Open it in a browser, for example
with `open report.html` on macOS or `xdg-open report.html` on Linux. It has the headline numbers and
verdict, the distribution of trial Sharpes with the best one and the expected-maximum-under-noise
level marked, the in-sample versus out-of-sample plot behind PBO, the trial-correlation heatmap
ordered by cluster, an equity curve for the winner, and a sortable table of every trial. The
quickest check is the Sharpe distribution: the winner sits at the right edge of a bell curve
centred on zero, close to the level that pure luck would reach.

## 8. Use the command line

The same information is available without writing any Python, and without your data or code.
The CLI reads the ledger and the stored returns. From the folder where you ran the script:

```bash
honestsweep ls
```

```text
tutorial	200 trials
```

`ls` lists the studies under `$HONESTSWEEP_HOME` (or `./.honestsweep`) with their ledger row
counts.

```bash
honestsweep show tutorial
```

```text
tutorial: 200 ledger rows, 200 distinct trials, 0 failed, 2 code version(s)
 trial_id                        params status    sharpe
      191  {"hold": 40, "lookback": 55}     ok  0.021447
      ...
```

`show` summarizes the ledger: rows, distinct trials, failures and how many versions of your
code it has seen (two here, the original and the inverted one), followed by the last ten rows.
Per-period Sharpe values in this table are not annualized.

```bash
honestsweep report tutorial -o report.html
```

`report` writes the same HTML report from the ledger alone and prints its path. For a study that
has seen several datasets it reports on the most recent one.

## What you have seen

- N is counted by the ledger, not by your memory: repeats are free, edits are not.
- The best of N noise configurations can look decent. The deflated Sharpe and PBO tell you
  when it does not survive that.
- A rerun of an unchanged script costs nothing.

From here, the [user guide](guide.md) covers failures, timeouts, the Ray backend and the Optuna
adapter, and [How the statistics work](statistics.md) derives the numbers.

<!-- the Python blocks above are executed by tests/test_docs_tutorial.py -->
