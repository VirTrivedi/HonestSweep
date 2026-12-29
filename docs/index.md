# honestsweep

**Parameter sweeps that count their trials.**

When you sweep 240 configurations of a backtest and report the best one, the Sharpe ratio you
quote is the maximum of 240 draws. Even if every configuration has no edge at all, the maximum
looks good. honestsweep keeps a permanent ledger of every configuration you try, caches finished
runs, and reports the winner with statistics that correct for how many things you tried:
the deflated Sharpe ratio (DSR), the probability of backtest overfitting (PBO) and the minimum
track record length (MinTRL).

## Why

- **Selection bias is the default.** Grid searches, hand tweaks and "just one more feature"
  are all searches. The honest number is "best Sharpe X after N trials", and most people cannot
  say what N was.
- **N must be counted by the tool, not by memory.** honestsweep records every distinct
  (strategy code, parameters) pair, failed runs included. Editing the logic and rerunning is
  searching, so it raises N.
- **The correction is standard.** PSR, DSR, MinTRL and CSCV/PBO are published methods
  (see [How the statistics work](statistics.md)); honestsweep just wires them to a ledger.

## Install

```bash
pip install honestsweep                 # core
pip install "honestsweep[optuna]"       # Optuna adapter
pip install "honestsweep[ray]"          # Ray backend
```

Requires Python 3.11 or newer.

## Quickstart

```python
import honestsweep as hs

study = hs.Study("momentum", data=prices)    # ledger in ./.honestsweep/momentum/

@study.strategy
def momentum(data, lookback, hold):
    ...                                      # return a pd.Series of per-period returns

res = study.run({"lookback": range(5, 100, 5), "hold": [1, 5, 10]})
res.best()                                   # best config by in-sample Sharpe
print(res.honest())                          # DSR, PSR, PBO, MinTRL and a verdict
res.report("report.html")                    # self-contained HTML report
```

A typical verdict on a strategy with no real edge:

```text
best Sharpe 1.47 (annualized) after 240 trials; deflated Sharpe probability 0.76;
probability of backtest overfitting 0.56: likely overfit
```

![honestsweep report](assets/report.png)

Next steps:

- Read the [user guide](guide.md) for the strategy contract, what counts as a trial, caching
  and the CLI.
- Run the [flagship notebook][nb], which sweeps 240 momentum configurations on a random walk and
  shows the winner failing deflation.
- See [How the statistics work](statistics.md) for the formulas and references.

[nb]: https://github.com/VirTrivedi/honestsweep/blob/main/examples/flagship_null_momentum.ipynb

!!! warning "Status"
    honestsweep is alpha software (`0.1.0.dev0`). The statistics are diagnostics, not proofs; see
    [FAQ and limitations](faq.md) for what is and is not verified.
