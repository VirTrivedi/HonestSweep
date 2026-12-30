# How the statistics work

All Sharpe ratios in these formulas are **per period** (not annualized). honestsweep annualizes
only for display, by multiplying by \(\sqrt{\text{periods per year}}\). Everything here lives in
`honestsweep.stats` as pure functions that you can use without a `Study`.

Notation: \(T\) is the number of return observations, \(\widehat{SR}\) the estimated Sharpe,
\(\gamma_3\) the skewness and \(\gamma_4\) the kurtosis (not excess kurtosis, so a normal has
\(\gamma_4 = 3\)) of the returns, \(\Phi\) the standard normal CDF and \(N\) the number of
trials.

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

- **Raw N:** \(N\) is the count of distinct (code hash, parameters) pairs ever run, and \(V\) is
  the variance of the Sharpes of all successful trials on the current data.
- **Effective N:** \(N\) is the effective number of trials below, and \(V\) is the variance of
  the Sharpes of one representative series per cluster.

A DSR below 0.95 means that, at the 5 percent level, you cannot reject that the best Sharpe is
what luck alone would produce given this much searching.

## Effective number of trials

Trials are not independent: neighbouring parameter values trade almost the same positions, and
adaptive searches concentrate near earlier winners. Counting 240 correlated configurations as 240
independent bets over-penalizes the winner. honestsweep estimates the effective \(N\) two ways.

**Clustering (main method).** Following the approach of López de Prado and Lewis (2019), the
correlation matrix \(\rho\) of the trial return series is turned into a distance
\(d_{ij} = \sqrt{(1-\rho_{ij})/2}\). K-means is run on the rows of the distance matrix for each
\(k\) from 2 up to \(\min(N-1, \max(2, N/2), 50)\), and \(k\) is chosen by the silhouette score.
Effective \(N\) is the chosen \(k\). If every pairwise correlation exceeds 0.95 the trials are
treated as a single cluster. Each cluster is represented by the equal-weight mean of its
members' return series, and \(V\) is the variance of the representatives' Sharpes. For more than
2000 trials the clustering is fit on a seeded random sample and the remaining trials are
assigned to the cluster whose mean series they correlate with most.

!!! note "How close is this to the paper?"
    This is a simplified, ONC-style procedure (k-means with silhouette selection), not a
    line-by-line implementation of the full optimal number of clusters algorithm in the paper
    (which includes a recursive refinement step). Treat it as an estimate.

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
  unsupervised learning methods. *Quantitative Finance* 19(9). (effective number of trials)
- arXiv 2608.27734 (2026). Search-aware evaluation of strategy discovery. (motivation for logging
  every trial)
