# How the statistics work

All Sharpe ratios in these formulas are **per period** (not annualized). honestsweep annualizes
only for display, by multiplying by \(\sqrt{\text{periods per year}}\). Everything here lives in
`honestsweep.stats` as pure functions that you can use without a `Study`.

Notation: \(T\) is the number of return observations, \(\widehat{SR}\) the estimated Sharpe,
\(\gamma_3\) the skewness and \(\gamma_4\) the kurtosis (not excess kurtosis, so a normal has
\(\gamma_4 = 3\)) of the returns, \(\Phi\) the standard normal CDF and \(N\) the number of
trials.

## Invalid input policy

The functions in `honestsweep.stats` follow one rule:

- **Invalid parameters raise `ValueError`.** Wrong shapes (a 2-D input where a series is
  expected, `labels` of the wrong length), `n_trials < 1` or not finite, a negative
  `var_sharpe`, `alpha` outside \((0, 1)\), an odd or non-integer `S`, `max_combinations < 1`.
- **Bad data gives `NaN`.** `inf` in a returns series (`sharpe` is `nan`, `moments` is
  `(nan, nan)`, `cscv` has `pbo = nan`, `effective_n_fallback` is `nan`), fewer observations
  than the statistic needs, a non-finite Sharpe, skewness or kurtosis passed to `psr` or
  `mintrl`, or a `NaN` `var_sharpe`. `NaN` entries in a returns series are missing
  observations and are dropped (`cscv` zero-fills them).
- **A constant series is a defined case, not an error:** `sharpe` is `0.0` and `moments` is
  `(0.0, 3.0)`. "Constant" means a standard deviation below \(10^{-7}\) of the RMS level; the
  same test (`honestsweep.stats.core.is_constant`) is used by `sharpe`, `moments` and `cscv`.

`periods_per_year` is checked where it enters: `Study.run` (and so the Optuna adapter),
`Results(...)` and the value read back from the ledger. It must be a finite number greater than
zero; `0`, negatives, `nan`, `inf`, `True` and strings such as `"252"` raise `ValueError`.

## Sharpe ratio

\[
\widehat{SR} = \frac{\bar r}{s_r}
\]

the mean of the per-period returns divided by their sample standard deviation (ddof = 1).
`honestsweep.stats.sharpe`.

## Probabilistic Sharpe ratio (PSR)

The probability that the true Sharpe exceeds a benchmark \(SR^*\), accounting for sample length,
skewness and fat tails (Bailey and López de Prado, 2012):

\[
\mathrm{PSR}(SR^*) = \Phi\!\left(
\frac{(\widehat{SR} - SR^*)\sqrt{T-1}}
{\sqrt{1 - \gamma_3 \widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2}}
\right)
\]

`honest()` reports PSR against \(SR^* = 0\). It ignores selection: it answers the question for a
single backtest you ran once. `honestsweep.stats.psr`.

## Deflated Sharpe ratio (DSR) and SR0

The deflated Sharpe ratio (Bailey and López de Prado, 2014) is the PSR against a benchmark that
rises with the number of trials, namely the Sharpe you would expect the *best* of \(N\) trials to
reach if none had any skill:

\[
\mathrm{DSR} = \mathrm{PSR}(SR_0), \qquad
SR_0 = \sqrt{V}\left[(1-\gamma)\,\Phi^{-1}\!\left(1 - \frac{1}{N}\right)
+ \gamma\,\Phi^{-1}\!\left(1 - \frac{1}{N e}\right)\right]
\]

where \(V\) is the variance of the trial Sharpe ratios, \(\gamma \approx 0.5772\) is the
Euler-Mascheroni constant and \(e\) is Euler's number. This is the standard approximation to the
expected maximum of \(N\) draws from a normal distribution with variance \(V\). `SR0` is
`honestsweep.stats.expected_max_sharpe` (zero for \(N \le 1\) or \(V \le 0\)); DSR is
`honestsweep.stats.dsr`.

In `honest()`, \(\widehat{SR}\), \(T\), \(\gamma_3\) and \(\gamma_4\) are those of the best
configuration. The statistic is computed twice:

- **Raw N:** \(N\) is the trial count ([definition](concepts.md#the-rule)), and \(V\) is
  the variance of the Sharpes of all successful trials on the current data.
- **Effective N (diagnostic only):** \(N\) is the effective number of trials below, and \(V\) is the
  variance of the Sharpes of one representative series per cluster. The verdict does not use it,
  and it **can pass pure noise**: in `benchmarks/research/results/null_calibration_reps300.md`, on grids of
  250 independent noise trials the clustering gave \(N_{\text{eff}} \approx 2\) and this DSR
  exceeded 0.95 in 85 to 99 percent of sweeps (raw-N DSR: 0 percent). On smooth grids of 20
  trials it did so 18 to 20 percent of the time. Read it as the most generous reading, never as
  evidence of skill.

A DSR below 0.95 means that, at the 5 percent level, you cannot reject that the best Sharpe is
what luck alone would produce given this much searching.

## Serial correlation: the independent-returns assumption

PSR, DSR and MinTRL as implemented here use the standard error \(\sqrt{(1 - \gamma_3 \widehat{SR} +
\frac{\gamma_4 - 1}{4}\widehat{SR}^2)/(T-1)}\) for the Sharpe estimate. It corrects for skewness
and kurtosis but treats the \(T\) returns as **independent**: it contains no autocorrelation term.
(This page does not claim what the original papers assume beyond the formulas quoted above; the
statement is about the code in `honestsweep.stats`.) When the returns of the best trial are
positively autocorrelated, the true standard error of its Sharpe is larger than the formula says,
so PSR and DSR are overconfident and the verdict can say `survives deflation` too often.

The standard error is the `SharpeSE` extension point (`honestsweep.stats.SharpeSE`; `psr` and `dsr`
take an `se_model=` argument). 0.3.0 ships only the iid model, `IIDSharpeSE`, the formula above, and
the verdict always uses it. An autocorrelation-aware model is future work and will not be offered
until it is validated against a published example. `Evidence` reports the autocorrelation measure
(lag-1 and the 20-lag VIF) as a diagnostic.

honestsweep does **not** adjust any statistic for this. It measures the problem on the best
trial's returns and warns:

\[
\mathrm{VIF} = \max\!\Big(1,\; 1 + 2\sum_{k=1}^{q}\Big(1 - \frac{k}{q+1}\Big)\hat\rho_k\Big),
\qquad q = 20
\]

with \(\hat\rho_k\) the lag-\(k\) sample autocorrelation (mean-centred). This is the
Bartlett-weighted variance-inflation factor of a sample mean (the same definition as
`benchmarks/research/correlated_grid_fp.py`). It is 1 for independent returns and about \(h\) for a
\(h\)-period moving average of independent returns. `honest()` reports `best_autocorr_lag1`,
`best_autocorr_vif` and `autocorr_warning`, which is true when VIF is above 2
(`AUTOCORR_VIF_FLAG` in `honestsweep.stats.core`); a flag line is added to `flags`, and the report and
`honestsweep show` print the same caution. The verdict, DSR, PBO and every other number are
unchanged. `honestsweep.stats.autocorr_vif`, `lag1_autocorr`.

The threshold comes from the null simulations in
[`benchmarks/research/results/correlated_grid_fp_reps200.md`](https://github.com/VirTrivedi/honestsweep/blob/main/benchmarks/research/results/correlated_grid_fp_reps200.md)
and the same generators rerun for 40 seeds per grid: the winner's VIF stayed at or below 1.9 on
every grid whose returns are not smoothed (up to 1.5 on null data, up to 1.9 with an injected
AR(1) signal of coefficient 0.3, where the true VIF is about 1.9), and was between 3.8 and 11.2 (median about 7) on the grid whose trials are independently
rolling-mean smoothed. On the lookback x hold grid with smoothed P&L, 93 percent of null sweeps
were above 2 (median 8.1); the other 7 percent had an unsmoothed winner (hold 1), where a VIF of 1
is correct. Those smoothed grids gave 20 percent false positive verdicts. A cut-off of 2 sits in that gap. It is a heuristic, not a test: a VIF below 2 does not
certify independence, and the 20-lag window cannot see longer memory. The benchmark's candidate
corrections (dividing \(T\) by the VIF, scaling every trial's Sharpe) are not implemented.

## Effective number of trials

Trials are not independent: neighbouring parameter values trade almost the same positions, and
adaptive searches concentrate near earlier winners. Counting 240 correlated configurations as 240
independent bets over-penalizes the winner. honestsweep estimates the effective \(N\) two ways, both reported as diagnostics (the verdict
uses the raw \(N\)).

**Clustering (main method, an ONC-style approximation).** Inspired by the optimal number of
clusters (ONC) algorithm of López de Prado and Lewis (2019), the
correlation matrix \(\rho\) of the trial return series is turned into a distance
\(d_{ij} = \sqrt{(1-\rho_{ij})/2}\). K-means is run on the rows of the distance matrix for each
\(k\) from 2 up to \(\min(N-1, \max(2, N/2), 50)\), and \(k\) is chosen by the silhouette score.
Effective \(N\) is the chosen \(k\). If every pairwise correlation exceeds 0.95 the trials are
treated as a single cluster. Each cluster is represented by the equal-weight mean of its
members' return series, and \(V\) is the variance of the representatives' Sharpes. For more than
2000 trials the clustering is fit on a seeded random sample and the remaining trials are
assigned to the cluster whose mean series they correlate with most.

!!! note "How close is this to the paper?"
    This is an **ONC-style approximation, not the published ONC algorithm.** It was compared
    against the working-paper version of López de Prado and Lewis (SSRN 3167017, Nov 2018,
    Section 8.1 and Appendix A.1-A.2); the journal version was not available for comparison.

    What matches: the distance \(d_{ij}=\sqrt{(1-\rho_{ij})/2}\); k-means run on the rows of
    that matrix (the paper's "distance of distances"); a search over \(k\) with a silhouette-based
    score; the number of clusters is the count of effectively independent trials.

    What differs:

    - **Quality score.** The paper picks \(k\) by the silhouette *t-value* (mean divided by
      standard deviation of the per-item silhouettes). honestsweep uses the mean silhouette.
    - **Restarts.** The paper repeats k-means 10 times per \(k\) with a single initialization
      each; honestsweep uses `n_init=3` and one seed.
    - **Range of k.** The paper searches \(k = 2 \ldots N-1\). honestsweep stops at
      \(\min(N-1, \max(2, N/2), 50)\), so it can never report more than 50 clusters.
    - **No recursive refinement.** The paper re-clusters below-average-quality clusters and keeps
      the result only if quality improves. honestsweep does not.
    - **Single-cluster rule.** honestsweep treats all-pairwise-correlation above 0.95 as one
      cluster and the paper has no such rule (the silhouette search starts at \(k=2\)).
    - **Large N.** Above 2000 trials honestsweep clusters a sample and assigns the rest; the
      paper does not.
    - **Cluster series and variance.** The paper aggregates each cluster with minimum-variance
      weights and annualizes each cluster's Sharpe using its trading frequency before taking
      the variance (Section 8.2). honestsweep uses equal weights and per-period Sharpes.

    The paper reports Monte Carlo recovery of the true block count on random block-correlation
    matrices (Section 9). honestsweep has **not** reproduced those experiments or their numbers.
    A reference port of the paper's Appendix algorithm (`benchmarks/onc_reference.py` in the
    repository, not part of the installed package) is used for comparison in the tests only; `honest()` does not use it. On clean synthetic blocks both
    recover the true count in the tests; on very noisy blocks they can disagree and neither is
    reliable. Treat the effective N as an estimate.

**Simple fallback (also reported).**

\[
N_{\text{eff}} \approx \bar\rho + (1 - \bar\rho)\,N
\]

with \(\bar\rho\) the mean off-diagonal correlation, clipped to \([1, N]\). This formula
(Bailey and López de Prado, 2014, Appendix A.3) is reported as `n_trials_effective_simple`; see
the [FAQ](faq.md#effective-n-fallback-formula). It is not used for any DSR number.

`honestsweep.stats.effective_n_clustering`, `cluster_representatives`, `effective_n_fallback`.

## Probability of backtest overfitting (CSCV)

Combinatorially symmetric cross-validation (Bailey, Borwein, López de Prado and Zhu, 2017):

1. Build the \(T \times N\) matrix of returns of the successful trials on the current data,
   aligned on a common index.
2. Split the rows into \(S\) equal contiguous blocks (default \(S = 16\), must be even; lowered
   automatically if blocks would have fewer than 2 rows, with leftover rows dropped).
3. For each of the \(\binom{S}{S/2}\) ways of choosing half the blocks as *in-sample*, treat the
   other half as *out-of-sample*. Pick the configuration with the best in-sample Sharpe, and find
   its relative rank \(\omega = \text{rank}/(N+1)\) among all configurations out of sample.
4. Compute the logit \(\lambda = \ln\!\big(\omega/(1-\omega)\big)\).

\[
\mathrm{PBO} = \frac{\#\{\lambda \le 0\}}{\#\text{combinations}}
\]

\(\lambda \le 0\) means the in-sample winner ranked at or below the median out of sample. The
result also contains the \(\lambda\) values and the in-sample/out-of-sample Sharpe pairs, which the
report plots as the performance-degradation scatter. When \(\binom{S}{S/2}\) exceeds 5000 (for
\(S = 16\), it is 12,870), 5000 distinct combinations are sampled with a fixed seed. Out-of-sample
ties use average ranks. `honestsweep.stats.cscv`.

A PBO near or above 0.5 means choosing the in-sample best did no better out of sample than
choosing at random.

## Minimum track record length (MinTRL)

How many observations the estimated Sharpe needs before it is significantly above \(SR^*\) at
level \(\alpha\) (Bailey and López de Prado, 2012):

\[
\mathrm{MinTRL} = 1 + \left(1 - \gamma_3 \widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2\right)
\left(\frac{Z_{\alpha}}{\widehat{SR} - SR^*}\right)^2
\]

with \(Z_\alpha = \Phi^{-1}(1-\alpha)\), default \(\alpha = 0.05\) and \(SR^* = 0\). It is
reported in periods and in years (periods divided by periods per year). It is infinite when
\(\widehat{SR} \le SR^*\). MinTRL takes the Sharpe at face value and does not deflate it; compare
it with your sample length and read it next to the DSR. `honestsweep.stats.mintrl`.

## The search-aware curve

Order the successful trials as they were run (by sweep, then by position in the grid, so the
curve does not depend on how many workers finished first). For each \(n = 1, \dots, N_{\text{total}}\)
the report plots:

- the **running best** Sharpe \(\max_{i \le n} \widehat{SR}_i\), and
- the **running deflation threshold** \(SR_0(n)\), computed with \(V\) equal to the variance of the
  first \(n\) trial Sharpes (and 0 for \(n = 1\)).

Luck alone produces a rising threshold. A real edge shows as a running best that separates from
the threshold and stays there. `honestsweep.stats.running_curve`. The 2026 arXiv paper
listed below is cited as the motivation for logging every trial so that search effort is visible.

## Parameter robustness

`Results.robustness()` asks a different question from the verdict. The verdict asks whether the best of N
configurations survives deflation. Robustness asks what the surface looks like around the winner: if each
parameter moves one step, how much of the best Sharpe is left? It is a **diagnostic, not a correction**: it is
not in `Evidence` or `Honest`, does not change N, effective N, PSR, DSR, PBO, MinTRL or the verdict, and cannot turn
a `likely_overfit` sweep into a survivor. `honest()` and `honestsweep show --json` are byte-identical with and
without it. The docs of the API are in [`Results.robustness`](api.md#honestsweepresultsresults); how to read it is
in [Interpreting the verdict](interpreting.md#reading-parameter-robustness).

### Definitions

Everything is computed from the snapshot's trial table (plus at most \(2d + 1\) returns files for the optional `z`
column, where \(d\) is the number of ordered parameters). \(S\) is the per-period Sharpe; every ratio below is scale
free, so annualising changes nothing in them.

**Scope.** The successful trials of the current data hash whose `code_hash` equals the overall best trial's. Another
code version is a different strategy, so its Sharpes are not neighbours; when any exist the result carries
`robust.scope`. Rows chosen adaptively (an Optuna trial, or a proposed one once the ledger records them) are left out
by default, because a sampler or a refinement places values at uneven steps and makes "one step" smaller than the
user's own grid, which flatters the plateau. `include_adaptive=True` keeps them and adds `robust.adaptive`. If every
row of the code version is adaptive (a pure Optuna study) they are used, with the same caution. The best configuration
\(b\) of the analysis is the argmax of the rows that remain (first row on a tie, as `best()`), so that \(S_n \le S_b\)
for every neighbour; when the overall best was an excluded adaptive row, `best_cache_key` differs from `best()`'s and
`best_is_overall_best` is `False`.

**Parameter kinds.** Each key is classified once, over the scoped trials:

| Kind | Rule | Treatment |
|---|---|---|
| constant | one distinct value | ignored |
| ordered | every trial has it, and it is a finite `int` or `float` (not `bool`) with at least 3 distinct values | an axis with steps |
| categorical | anything else that varies: bools, strings, `None`, lists and dicts (their canonical JSON is the level), a numeric key with 2 distinct values, a key present in only some trials (`<absent>` is a level) | held at the best's value; reported per level |

Levels are compared by canonical JSON, so `True`, `1`, `1.0` and `"true"` are four different levels.

**Lattice mode** (what `Study.run(grid)` produces). Decided once. Let the *cells* be the product of the ordered keys'
distinct values. With two or more ordered keys, lattice mode applies when at least 50 percent of the cells hold a trial;
a random sample in \(d \ge 2\) dimensions fills about \(1/n\) of the cells, so this separates grids from samples. With
one ordered key every cell is occupied by construction, so a one-parameter study is always a lattice, including a
one-parameter random sample: it is then an *irregular lattice*, whose neighbours are the next smaller and larger
value by rank, however far away that is. Read the step (`value` of each neighbour) next to the score there. The only
exception is a study whose included trials are all adaptive (a pure Optuna study), which is scatter mode. Numeric
values within a relative \(10^{-9}\) of each other (`0.1 + 0.2` and `0.3`) are one axis value (merging is single-linkage: a chain of values each within that tolerance of the next is one value); the cell keeps the higher
Sharpe. A config with a non-finite value (`nan`, `inf`) in a numeric key that has at least 3 other distinct values is
*off-lattice*: it cannot be placed on that axis, so it is left out of the analysis and counted in `n_off_lattice`. For each ordered key \(i\), with sorted distinct values
\(v_1 < \dots < v_m\) and the best at index \(j\), the axial neighbours are the configurations equal to \(b\) in every
other key (categorical ones included) with key \(i\) at \(v_{j-1}\) and \(v_{j+1}\). A neighbour that was not run, failed,
or has a non-finite Sharpe is **missing**, not imputed. The step is one index on the sorted distinct values, so a
log-spaced grid and a linear one give the same numbers. At the first or last value of an axis there is one neighbour,
and the axis is flagged `at_edge`. `neighbourhood="full"` (at most 3 ordered keys) instead pools all \(3^d - 1\) cells
around the best; the per-axis `lo`, `hi` and `z` stay axial.

**Scatter mode** (everything else). Each ordered key is rescaled to \([0, 1]\): min-max of the raw value, or of its
base-10 logarithm when every value is positive and they span more than two decades (override with
`scale={"lr": "log"}` or `"linear"`). Among the scoped trials with the best's categorical values, the neighbours are
the \(k = \max(4, 2d)\) nearest to \(b\) by Euclidean distance in that space (ties broken by `cache_key`, so the result
does not depend on row order). There are \(k\) slots. The `radius` is the largest per-axis offset between \(b\) and any
of those neighbours, in units of the axis's range. Scatter mode has no per-axis drop, only the pooled numbers.

**The numbers.** For each available neighbour \(n\), the retention is \(r_n = S_n / S_b\), defined only when
\(S_b\) is above \(10^{-9}\) per period (otherwise every ratio is `None`, a tiny denominator giving meaningless ratios,
and `robust.not_applicable` says so).

| Field | Definition |
|---|---|
| `median_retention` | median of \(r_n\) over the available neighbours |
| `worst_retention` | minimum of \(r_n\) |
| `plateau_score` | \(\operatorname{clip}(\text{median\_retention}, 0, 1)\): 1 means the neighbours do as well as the best |
| per axis `drop` | \(S_b - S_n\) for the neighbour below (`lo`) and above (`hi`), annualised |
| per axis `z` | \((S_b - S_n) / \mathrm{se}\), below |
| `n_slots`, `n_found` | neighbour positions that exist, and how many have a usable trial |

**The standard error behind `z`.** With the iid approximation PSR already uses, \(\operatorname{Var}(\widehat{S}) =
(1 + S^2/2)/T\) per period, and for two strategies on the same dates with return correlation \(\rho\),
\(\operatorname{Var}(\widehat{S}_b - \widehat{S}_n) \approx V_b + V_n - 2\rho\sqrt{V_b V_n}\). \(T\) is the number of
common periods of the two returns files and \(\rho\) their sample correlation on them (clipped to \([-1, 1]\)). `z` is
`None` when a file is unreadable, the overlap is under 20 periods, a series is constant, or the variance is not
positive. `z` is shown for scale only and feeds no diagnostic.

### Thresholds and diagnostics

The conventions live in one named, versioned set, `ROBUSTNESS_V1`
(`honestsweep.analysis.ROBUSTNESS_V1`), separate from the verdict policy, and every result records
`thresholds_version`. Like `DSR_MIN` and `PBO_MAX` they are conventions, not derived quantities; changing one is a new
version, not an edit.

| Code | Severity | Raised when |
|---|---|---|
| `robust.spike` | caution | lattice mode, at least 2 neighbours found, and `worst_retention < 0.5` or `median_retention < 0.8` (both strict) |
| `robust.edge` | info | the best sits at the first or last value of an ordered axis |
| `robust.thin` | info | fewer than half of the neighbour slots have a usable trial, or (scatter) the radius is above 0.25 |
| `robust.adaptive` | caution | adaptive rows are in the neighbourhood |
| `robust.scope` | info | other code versions exist |
| `robust.not_applicable` | info | mode `none` (no ordered key, or fewer than 6 scoped trials), or \(S_b\) not above \(10^{-9}\) per period |

These codes appear on `Robustness.diagnostics` only. They are never added to `Evidence.diagnostics`,
`Honest.diagnostics` or `Honest.flags`.

### What it does and does not say

1. **The best is an argmax, so its Sharpe is biased upward, and so is its drop.** Even when every configuration is
   equal, the best of N looks better than its neighbours by selection alone. A drop of 10 percent is therefore not
   evidence of a spike. The score describes how the sample surface looks around the winner, not the true drop, which is
   why it has no p-value and no confidence interval.
2. **Neighbours are not independent.** Adjacent configurations share most of their returns, so \(2d\) neighbours are not
   \(2d\) pieces of evidence. The median is the headline because the minimum of correlated, selected quantities is the
   most selected of all; the minimum is still reported as the worst case.
3. **No multiple-comparison correction is applied.** Nothing is tested; the spike rule uses two summaries, not \(2d\)
   separate ones, for that reason.
4. **Step size is a user choice.** A very fine grid makes everything look like a plateau and a very coarse one makes
   everything look like a spike. Read the score next to the step sizes (the `value` of each neighbour).
5. **One dimension at a time.** Axial neighbours miss diagonal structure; `neighbourhood="full"` covers up to three
   parameters.
6. **It is a property of the sample path.** A plateau in sample can be a plateau of noise, and a narrow true optimum
   can look like a spike. Robustness addresses "is the winner a fluke of one cell"; it does not address regime change,
   costs or look-ahead.
7. **Calling it with different options is a choice the library cannot count.** `neighbourhood`, `include_adaptive`
   and `scale` are recorded on the result (`options`), the method is deterministic, and a different option is a
   different forking path.

Relation to the other statistics: raw N and DSR ask how good a best Sharpe luck alone would give among N tries;
effective N asks how many independent bets the trials amount to (return correlation between trials); PBO asks whether
the in-sample winner ranks below the median out of sample across time splits; robustness asks whether the winner's
neighbourhood in parameter space looks like the winner. A wide plateau is expected to coincide with a low effective N,
because neighbouring configurations are highly correlated; that explains why N overstates the independent bets and is
not extra evidence. Robustness is not an input to DSR, effective N or PBO, and a plateau does not allow a smaller N.


## Suggest: a selection among trials already run

`Results.suggest()` answers "I would not use the argmax of a noisy surface; which observed configuration is the centre
of the good region?" It is a **selection**, made from the same trials that produced the Sharpe it reports. That Sharpe
is therefore in-sample and selected. The pick has no PSR, DSR or verdict of its own (`Suggestion.independent` is
`False`), the verdict stays the sweep's (`Suggestion.sweep_verdict`, the default policy's, unchanged), and calling it
changes no number, adds no trial and writes nothing: N is the same before and after. Every trial in the neighbourhood
was already counted in N; the pick is one of them. The only test of the pick is new data (a fresh study on a holdout).

**The rule.** Scope, parameter kinds, lattice or scatter mode and neighbours are the ones `robustness()` uses, with the
same `neighbourhood` and `include_adaptive` options. Let \(b\) be the scoped configuration with the highest own Sharpe
(ties: lower `trial_id`, then smaller `cache_key`).

1. A **candidate** is a scoped trial with a finite Sharpe whose neighbour slots are filled, by trials with a finite Sharpe,
   to at least `min_coverage` (default 0.5). Lattice mode: the axial (or full) lattice neighbours of its cell, with
   categorical parameters held at its own values; a slot is an in-bounds neighbour position, so a cell on an edge has
   fewer slots. Scatter mode: the \(k = \max(4, 2d)\) nearest trials with the same categorical values in the rescaled
   space; a slot is one of the \(k\).
2. If `max_sharpe_loss` is not `None` (default 0.25) and the best Sharpe is positive, a candidate must also have
   own Sharpe \(\ge (1 - \text{max\_sharpe\_loss}) \cdot S_b\).
3. Its **smoothed Sharpe** \(m(c)\) is the mean of the annualised Sharpe of \(c\) and its found neighbours.
4. The **pick** is the candidate with the largest \(m(c)\); ties go to the higher own Sharpe, then to the lower
   `trial_id`, then to the smaller `cache_key`.
5. If there is no candidate (or no parameter neighbourhood at all, mode `none`), the pick is \(b\) itself,
   `is_argmax` is `True`, `smoothed_sharpe_ann` is its own Sharpe and `suggest.low_coverage` says no smoothing
   was possible. It does not raise.

The pick is always a configuration that is in the ledger, so its Sharpe is observed, never interpolated.

**Worked example.** One parameter `x` on the grid 0 to 6 with per-period Sharpes
`[0.02, 0.07, 0.08, 0.08, 0.08, 0.01, 0.09]` (annualised: multiply by \(\sqrt{252}\)). The best is `x = 6` (0.09),
a lone spike: its one neighbour, `x = 5`, is 0.01. Its slot count is 1 and it is found, so it is a candidate with
\(m = (0.09 + 0.01)/2 = 0.05\). The cell `x = 3` has two slots, both found, and \(m = (0.08 + 0.08 + 0.08)/3 = 0.08\);
its own Sharpe is 89 percent of the best's, within the default 25 percent bound. `x = 4` gives
\((0.08 + 0.08 + 0.01)/3 \approx 0.057\), `x = 2` gives \((0.07 + 0.08 + 0.08)/3 \approx 0.077\). The pick is
`x = 3`, `is_argmax` is `False`, `rank_by_sharpe` is 2 (only `x = 6` has a higher own Sharpe), `retention_of_best` is
0.89 and `steps_from_best` is `{"x": -3}`.

**What it does not say.**

1. The pick is selected from the same trials as its Sharpe; its number is optimistic and in-sample. The verdict on the
   sweep is the verdict on the pick's search, not a verdict on the pick.
2. A mean over a small window does not protect against every spike. Own Sharpe is one cell of the window, so a cell
   whose window mean is still the highest is picked: on an otherwise flat surface the spike is the centre of the best
   window, because no plateau exists to prefer. And the default `max_sharpe_loss=0.25` works against the plateau:
   a plateau whose own Sharpe is below 75 percent of the best's (the best is more than about 1.33 times as high) is
   not a candidate, so a spike that high wins even when a plateau exists. `reasons` then names the region that was set
   aside, and `max_sharpe_loss=None` removes the bound. `robust.spike` and the surface plots are the check.
3. A pick on the edge of the grid (`suggest.is_edge`) says the better region may lie outside what was tried.
4. Rows chosen adaptively (Optuna, proposed) are left out of the neighbourhood unless `include_adaptive=True`; the
   verdict and N still count them.
5. **Calling it with different options is a choice the library cannot count.** `min_coverage`, `max_sharpe_loss`,
   `neighbourhood` and `include_adaptive` are recorded on `Suggestion.options`, the method is deterministic, and trying
   several and keeping the one you like is selection that N does not include.

| Code | Severity | Raised when |
|---|---|---|
| `suggest.sweep_not_surviving` | caution | the sweep's verdict is not `survives` (`likely_overfit` or `undefined`) |
| `suggest.is_edge` | info | the pick sits at the first or last value of an ordered axis |
| `suggest.low_coverage` | info | no candidate (the pick is the best configuration itself), or fewer than 3 configurations had enough neighbours (counted before the `max_sharpe_loss` bound) |

These codes appear on `Suggestion.diagnostics` only, never on `Evidence`, `Honest.diagnostics` or `Honest.flags`.

## References

- Bailey, D. and López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of
  Risk*. (PSR, MinTRL)
- Bailey, D. and López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection
  Bias, Backtest Overfitting and Non-Normality. *Journal of Portfolio Management*. (DSR)
- Bailey, D., Borwein, J., López de Prado, M. and Zhu, Q. (2017). The Probability of Backtest
  Overfitting. *Journal of Computational Finance*. (CSCV, PBO)
- López de Prado, M. and Lewis, M. (2019). Detection of false investment strategies using
  unsupervised learning methods. *Quantitative Finance* 19(9). (effective number of trials; the clustering here is an approximation of their ONC algorithm)
- arXiv 2608.27734 (2026). Search-aware evaluation of strategy discovery. (motivation for logging
  every trial)
