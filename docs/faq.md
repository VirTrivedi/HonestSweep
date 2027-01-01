# FAQ and limitations

honestsweep is alpha software. This page lists what is verified, what is not, and where the
statistics can mislead.

## Effective-N fallback formula

`n_trials_effective_simple` uses \(N_{\text{eff}} \approx \bar\rho + (1-\bar\rho)N\), from
Bailey and López de Prado (2014), Appendix A.3, equations (8) and (9), where \(\bar\rho\) is the
mean off-diagonal correlation. The implementation matches the paper; the only difference is that
honestsweep clips the result to \([1, N]\). It is reported alongside the clustering estimate and no
DSR, flag or verdict uses it. Both are estimates; say so when you quote them.

The clustering estimate itself is an ONC-style approximation (k-means with mean-silhouette
selection), not the published algorithm of López de Prado and Lewis (2019): it uses the mean
silhouette rather than the silhouette t-value, fewer restarts, a capped range of k, and no
recursive refinement. See [Effective number of trials](statistics.md#effective-number-of-trials)
for the full list. It has not been validated against their Monte Carlo results.

## Ray backend

The Ray backend is tested against an in-process fake of Ray's API and, where Ray is installed,
a real single-machine Ray (verified with Ray 2.61.0 on Python 3.13, macOS). It has **not been run
against a multi-node cluster**, so behaviour there (serialization of large data, worker loss,
autoscaling) is unverified. Timeouts
are not supported with Ray.

## Deflation caveats

- **A low DSR is not proof of no skill, and a high DSR is not proof of skill.** DSR is a
  probability computed under assumptions: trial Sharpes behave roughly like draws from one
  distribution, the returns are roughly stationary, and the best trial's skewness and kurtosis
  describe its sampling error. With few trials or short samples the numbers are rough, and
  `honest()` says so when fewer than 20 trials were run.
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
a script that calls `study.run(...)` at top level. On macOS and Windows the worker processes
re-import the script, so wrap the call in `if __name__ == "__main__":`. Notebooks and `n_jobs=1`
do not need this. If the guard is already there, the strategy is killing its process (segfault,
`os._exit`, out of memory); run with `n_jobs=1` to see why. The original `BrokenProcessPool` is
attached as the exception's cause.

**Does editing a comment add trials?** No. Comments, docstrings, whitespace, decorators and the
function name are normalized away. Changing a constant or any logic does.

**I changed a helper function, why did N not grow?** Helpers are only hashed if you list them:
`@study.strategy(depends_on=[helper])`.

**Why does `honest()` count failed trials?** A configuration that crashed was still something
you tried and could have fixed and rerun. Dropping failures would let you hide search effort.

**Can I reset the count?** `study.reset(confirm=True)` wipes the history and logs the event.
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
