# Recipes: using honestsweep with other libraries

honestsweep only needs a function `fn(data, **params)` that returns a Series of per-period
simple returns (see [the strategy contract](guide.md#the-strategy-contract)). It does not care how
you compute them, so any backtesting library works as long as you hand back its per-bar returns.
The recipes below wrap three common choices. None of these libraries is a dependency of
honestsweep; install whichever you use yourself.

## What was tested

Each recipe was run end to end in its own fresh virtualenv with `pip install -e .` of honestsweep
(0.1.0) plus the one library, on a 4-point grid and 500 bars of seeded random-walk prices. The
output shown is the real output of that run.

| Recipe | Library | Other versions |
|---|---|---|
| Plain pandas | none | numpy 2.6.0, pandas 3.1.2 |
| vectorbt | vectorbt 1.2.3 (numba 0.68.1) | numpy 2.5.5, pandas 3.1.2 |
| backtesting.py | backtesting 0.6.6 | numpy 2.6.0, pandas 3.1.2 |

Python 3.13.3 on macOS (arm64), cloudpickle 3.1.3. Other versions and platforms were not tried. No
fourth library was tested.

All three scripts use the `if __name__ == "__main__":` guard. That is required on macOS and
Windows, where worker processes start with `spawn` and re-import your script.

!!! note "Sweep size and the Sharpe columns"
    The grids here have four points only so the page runs in seconds. The `sharpe` column in
    `res.trials` is the per-period Sharpe; the line from `res.honest()` is annualized. On random
    data the verdict "likely overfit" is the expected answer.

## 1. Plain pandas / numpy

No picklability concerns: the function closes over nothing but its arguments.

```python
import numpy as np
import pandas as pd
import honestsweep as hs

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=500)
    data = pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500)))}, index=idx)

    study = hs.Study("plain-recipe", data=data, root="runs/plain")

    @study.strategy
    def sma_cross(data, fast, slow):
        px = data["close"]
        signal = (px.rolling(fast).mean() > px.rolling(slow).mean()).astype(float)
        # position decided at the close of t is held over t+1: shift(1) avoids look-ahead
        ret = px.pct_change() * signal.shift(1)
        return ret.iloc[slow:]  # drop the warm-up window (NaNs would fail the trial)

    res = study.run({"fast": [5, 10], "slow": [20, 50]}, n_jobs=2, progress=False)
    print(res.trials[["params", "sharpe"]].round(3))
    print(res.honest())
```

Output:

```text
                     params  sharpe
0   {"fast": 5, "slow": 20}  -0.002
1   {"fast": 5, "slow": 50}  -0.043
2  {"fast": 10, "slow": 20}  -0.034
3  {"fast": 10, "slow": 50}  -0.038
best Sharpe -0.04 (annualized) after 4 trials; deflated Sharpe probability 0.32; probability of backtest overfitting 0.75: likely overfit
```

Look-ahead: a signal computed from the close of bar `t` can only be traded after `t`, so lag it with
`.shift(1)` before multiplying by the return. Drop the warm-up rows (`.iloc[slow:]`), because a
returns Series containing NaN fails the trial.

## 2. vectorbt

```python
import numpy as np
import pandas as pd
import honestsweep as hs

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=500)
    data = pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500)))}, index=idx)

    study = hs.Study("vbt-recipe", data=data, root="runs/vbt")

    @study.strategy
    def sma_cross(data, fast, slow):
        import vectorbt as vbt  # imported inside: workers import it themselves, nothing to pickle

        close = data["close"]
        f = vbt.MA.run(close, fast).ma
        s = vbt.MA.run(close, slow).ma
        long = (f > s).shift(1, fill_value=False)       # act on the bar AFTER the signal
        pf = vbt.Portfolio.from_signals(
            close, entries=long, exits=~long, freq="D", init_cash=100.0, fees=0.0
        )
        return pf.returns().iloc[slow:]                  # per-bar simple returns, warm-up dropped

    res = study.run({"fast": [5, 10], "slow": [20, 50]}, n_jobs=2, progress=False)
    print(res.trials[["params", "sharpe"]].round(3))
    print(res.honest())
```

Output:

```text
                     params  sharpe
0   {"fast": 5, "slow": 20}   0.014
1   {"fast": 5, "slow": 50}  -0.023
2  {"fast": 10, "slow": 20}  -0.025
3  {"fast": 10, "slow": 50}  -0.047
best Sharpe 0.22 (annualized) after 4 trials; deflated Sharpe probability 0.39; probability of backtest overfitting 0.26: likely overfit
```

Details checked:

- **Look-ahead.** `Portfolio.from_signals` fills at the close of the same bar that carries the
  signal (checked: an entry on bar 2 was priced at bar 2's close, and the return shows up on bar 3).
  If your signal uses that bar's close, lag it with `.shift(1, fill_value=False)` as above, or the
  backtest trades on information it could not have had.
- **Returns.** `pf.returns()` is a per-bar simple-return Series (a Series, not a DataFrame, for one
  column), so it can be returned as is. Drop the warm-up with `.iloc[slow:]`.
- **Pickling.** The function itself pickles fine with cloudpickle, and so do `vbt.MA`,
  `vbt.Portfolio` (the classes) and `numba.njit` functions. A built `Portfolio` object does **not**
  pickle (`AttributeError: Can't get local object 'cached_method...'`), so never capture one from
  outside the function. Build it inside, as above, and return a plain Series.
- **Imports.** `import vectorbt as vbt` worked both inside the function (shown) and at the top of
  the script. Inside is the more defensive choice, since each worker then imports it itself.
- **Noise.** None printed in the run above. With `python -W default` vectorbt 1.2.3 emits pandas
  `Pandas4Warning` deprecation messages (`inplace` in `DataFrame.rename`), which Python hides by
  default.

## 3. backtesting.py

backtesting.py wants `Open/High/Low/Close/Volume` columns, so this recipe builds an OHLC frame.
Setting `TQDM_DISABLE=1` is recommended (see below).

```python
import numpy as np
import pandas as pd
import honestsweep as hs

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=500)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500)))
    open_ = np.r_[close[0], close[:-1]]
    data = pd.DataFrame(
        {"Open": open_, "High": np.maximum(open_, close) * 1.002,
         "Low": np.minimum(open_, close) * 0.998, "Close": close, "Volume": 1_000.0},
        index=idx,
    )

    study = hs.Study("bt-recipe", data=data, root="runs/bt")

    @study.strategy
    def sma_cross(data, fast, slow):
        from backtesting import Backtest, Strategy
        from backtesting.lib import crossover
        from backtesting.test import SMA

        class SmaCross(Strategy):
            def init(self):
                self.fast = self.I(SMA, self.data.Close, fast)
                self.slow = self.I(SMA, self.data.Close, slow)

            def next(self):
                if crossover(self.fast, self.slow):
                    self.position.close()
                    self.buy()
                elif crossover(self.slow, self.fast):
                    self.position.close()

        stats = Backtest(data, SmaCross, cash=10_000, commission=0.0).run()
        equity = stats["_equity_curve"]["Equity"]
        return equity.pct_change().iloc[slow:]

    res = study.run({"fast": [5, 10], "slow": [20, 50]}, n_jobs=2, progress=False)
    print(res.trials[["params", "status", "sharpe"]].round(3))
    print(res.honest())
```

Run it as `TQDM_DISABLE=1 python bt.py`. Output:

```text
                     params status  sharpe
0   {"fast": 5, "slow": 20}     ok  -0.002
1   {"fast": 5, "slow": 50}     ok  -0.052
2  {"fast": 10, "slow": 20}     ok  -0.034
3  {"fast": 10, "slow": 50}     ok  -0.045
best Sharpe -0.04 (annualized) after 4 trials; deflated Sharpe probability 0.29; probability of backtest overfitting 0.60: likely overfit
```

Details checked:

- **Look-ahead.** By default (`trade_on_close=False`) orders fill at the next bar's open. Checked: a
  crossover seen on bar 28 produced a trade with `EntryBar` 29. Do not set `trade_on_close=True`
  unless you mean it. The equity curve is marked at each close, so
  `equity.pct_change()` is already aligned and needs no shift.
- **Returns.** backtesting.py has no returns Series. Take `stats["_equity_curve"]["Equity"]` and call
  `pct_change()`. The first rows are NaN, so slice them off.
- **The `Strategy` class.** It is defined inside the function and closes over `fast` and `slow`,
  which are plain ints, so only the function has to be pickled. This also means the parameters are
  passed to the class through the closure and not as class attributes. `Backtest.optimize` is not
  used: honestsweep is the thing doing the sweep, which is what lets it count the trials.
- **Imports.** Inside the function (shown) and at the top of the script both worked.
- **Noise.** `Backtest.run` draws a tqdm progress bar to stderr in every worker, and the bars
  interleave. Without `TQDM_DISABLE=1` the run still succeeds but prints a garbled
  `Backtest.run: 0%|...` line per trial. `progress=False` in `study.run` only silences honestsweep's own bar.
  With `python -W default` you also see `Pandas4Warning` messages from backtesting.py 0.6.6
  (`DatetimeIndex.dayofweek`); they are hidden by default.

## Other things to know

- **Keep what you capture small.** Whatever the function closes over is sent to every worker
  with cloudpickle. Pass large inputs through `data` instead (it is shipped once per worker).
- **Same code, same hash.** honestsweep hashes the function source, not the libraries it calls.
  Upgrading vectorbt or backtesting.py can change results without changing the code hash, so
  cached trials would still be served. `force=True` does not help here (a forced rerun of an
  already-successful configuration is not recorded), so start a new study (new name or `root`)
  after upgrading a library.
