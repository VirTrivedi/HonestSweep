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
