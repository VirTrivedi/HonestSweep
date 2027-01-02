# FAQ and limitations

honestsweep is alpha software. This page lists what is verified, what is not, and where the
statistics can mislead.

## Effective-N fallback formula

`n_trials_effective_simple` is the simple fallback estimate and the clustering estimate is a
simplified ONC-style approximation, not the published algorithm. Both are estimates, and
no DSR, flag or verdict uses the fallback. The formula, the clipping and the list of differences
from the paper are in [Effective number of trials](statistics.md#effective-number-of-trials).

## Ray backend

See the [Ray status note](guide.md#backends) in the user guide.

## Deflation caveats

- **A low DSR is not proof of no skill, and a high DSR is not proof of skill.** DSR is a
  probability computed under assumptions: trial Sharpes behave roughly like draws from one
  distribution, the returns are roughly stationary, and the best trial's skewness and kurtosis
  describe its sampling error. With few trials or short samples the numbers are rough, and
  `honest()` says so when fewer than 20 trials succeeded.
- **The variance \(V\) is estimated from the trials you ran.** If your grid is narrow, \(V\) is
  small and \(SR_0\) is optimistic; if it contains many obviously bad configurations, \(V\) is
  large and \(SR_0\) is harsh. The result depends on the shape of the search space, which is
  partly a choice.
- **Effective N is an estimate, and it changes the answer.** Clustering can undercount distinct
  ideas (merging different strategies that happen to correlate in this sample) or overcount them
  (splitting one idea across clusters). Both DSR values are shown; neither should be read to
  two decimals. The verdict uses raw N; the effective-N DSR is a diagnostic that can pass pure
  noise (85-99% of independent-noise grids of 250 trials in the repository's null calibration).
- **Adaptive search is not an i.i.d. search.** The DSR derivation assumes trials are not chosen
  using each other's results. With the Optuna adapter that assumption is violated, and neither
  raw nor effective N is exact. Use them as a warning level, not a p-value.
- **honestsweep only counts what it sees.** Trials you ran in another notebook, other strategies
  you discarded before using honestsweep, and data you looked at while forming the idea are not in
  N. The ledger is only as honest as the workflow around it.
- **Data snooping across data sets.** N counts distinct (code, parameters) pairs across the whole
  ledger, but the variance, effective N and PBO use only the current data. If you tune on
  several datasets in one study, read the numbers per dataset.
- **PBO needs return series on a common index.** It is computed from trials with identical,
  aligned indices; configurations with different warm-up periods are cut to the overlap
  (the `dropna` of an inner join), which can shorten the sample.
- **MinTRL is not deflated.** It takes the best Sharpe at face value.
- **Sharpe is per-period, annualization is by \(\sqrt{\text{ppy}}\).** This assumes uncorrelated
  returns. Autocorrelated strategies (for example a smoothed or illiquid series) have their
  annualized Sharpe overstated.

## FAQ

**`WorkerPoolError: A worker process died before returning a result`, what do I do?** Almost always
a script that calls `study.run(...)` at top level without the
[`__main__` guard](troubleshooting.md#missing-if-__name__-__main__-guard). If the guard is already
there, the strategy is killing its process (segfault, `os._exit`, out of memory); run with
`n_jobs=1` to see why.

**Does editing a comment add trials?** No. Comments, docstrings, whitespace, the text of decorators on the strategy and the
function name are normalized away. Changing a constant or any logic does.

**I changed a helper function, why did N not grow?** Helpers the strategy calls by name are part
of its hash, so this adds trials. If it did not, the helper is reached dynamically (a registry,
`getattr`) or is a non-constant global: list it with `@study.strategy(depends_on=[helper])`.

**Why does `honest()` count failed trials?** A configuration that crashed was still something
you tried and could have fixed and rerun. Dropping failures would let you hide search effort.

**Can I reset the count?** `study.reset(confirm=True)` moves the history aside and N restarts from the external trials you declared (the old trials no longer count), so it un-deflates the study; the event is logged and `honest().diagnostics` says how many trials were moved. If you are continuing the same search, declare them first with `add_external_trials`.
Starting a new study with a different name does the same silently, so keep one study per idea.

Trials you ran elsewhere can be added to N with `study.add_external_trials(n, reason=...)`; that only ever raises N, and `reset` keeps it. External trials count toward the raw N (and `DSR, raw N`) only: they have no return series, so the effective-N estimate cannot include them, and `honest()` adds a flag saying so.

**Why is my strategy rerun when nothing changed?** The data hash changed (a new row, a different
dtype or index), or the strategy has a closure or default argument whose value changed. Both
are part of the cache key.

**Can I use it without the Study?** Yes. `honestsweep.stats` has pure functions for Sharpe, PSR,
DSR, MinTRL, CSCV and effective N that take plain arrays.

**Can a strategy return something other than a Series?** An array-like is converted to a Series
with a default integer index, but a timestamp-indexed Series is the contract and is required for
sensible annualization and for aligning trials in PBO.

**Where is the real-data example?** Section 9 of the [flagship notebook][nb] runs the same
240-configuration sweep on daily USD per EUR rates (FRED `DEXUSEU`, public domain, citation requested), bundled as a
small CSV in `examples/data/` with its source and terms in `examples/data/README.md`.

[nb]: https://github.com/VirTrivedi/HonestSweep/blob/main/examples/flagship_null_momentum.ipynb
