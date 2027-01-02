# Interpreting the verdict

This page is a plain-language guide to reading what `res.honest()` and the report tell you. The
formulas are on [How the statistics work](statistics.md); the limitations of the tool as a whole
are on the [FAQ](faq.md). Every number below the headings "Reading the null demo" and "Reading
the real-data notebook" is copied from real output of the bundled examples.

!!! warning "Read this first"
    None of these statistics proves that a strategy works or that it does not. They measure how
    surprising the best result is, given how much searching produced it. A low score is a reason
    for caution. A high score is the absence of that particular warning, nothing more.

## What honest() returns

```text
best Sharpe 1.47 (annualized) after 200 trials; deflated Sharpe probability 0.75; probability of backtest overfitting 0.69: likely overfit
```

The verdict is one sentence in that form, rendered from a structured `Verdict` (`h.verdict_result`:
a `status`, the diagnostic codes that caused it, and the policy name and version). The part after
the final colon is `likely overfit`, `survives deflation` or `undefined (non-finite statistics)`.
The rule is policy `threshold` version 1, defined once in `honestsweep.analysis.verdict`: a sweep
survives deflation only if the raw-N deflated Sharpe probability is at least 0.95 (`DSR_MIN`) and
the probability of backtest overfitting is at most 0.5 (`PBO_MAX`). A NaN or infinite value for
either is `undefined` and never survives. Programs should read `h.verdict_result.status` or
`h.survives`, not the text. The effective-N DSR is a diagnostic only: it is
not used for the verdict, and its single flag (below) does not change it. If there are too few trials to compute the PBO (fewer than two
successful trials with enough aligned rows), the PBO clause is left out of the sentence.

`flags` is a list of the reasons, each one produced when its condition holds:

```text
deflated Sharpe probability 0.75 < 0.95 at N=200
probability of backtest overfitting 0.69 > 0.5
few trials: statistics are rough
3 trial(s) were run on up to 2 different data hashes (windows or universes). The multiple-testing count N does not grow with data windows, so it may understate the search; make the window a parameter to count it.
```

A fourth flag, `effective-N deflated Sharpe probability 0.98 is a diagnostic only (it can pass pure
noise); the verdict uses the raw-N figure`, appears when the effective-N DSR is at least 0.95 but the
raw-N DSR is below it, so the two disagree in the flattering direction.

The third flag appears when fewer than 20 trials succeeded (successful ones only; failed trials do not count towards the 20), and the last one when the same trials ran on more than one data hash. The 0.95 and 0.5 cut-offs are
conventions built into the code: 0.95 corresponds to the 5 percent level described in
[How the statistics work](statistics.md#deflated-sharpe-ratio-dsr-and-sr0), and 0.5 is the point
where the in-sample winner is as likely to land below the out-of-sample median as above it. They
are not calibrated to your problem.

The full object also carries these fields (`res.honest().to_dict()`; meanings and types are in
the [API reference](api.md#honestsweepresultshonest)):

```text
best_sharpe_ann
n_trials_raw
n_trials_ok
n_trials_effective
n_trials_effective_simple
var_sharpe
psr
dsr_raw_n
dsr_effective_n
pbo
mintrl_periods
mintrl_years
best_autocorr_lag1
best_autocorr_vif
autocorr_warning
```

## The statistics in practice

**Best Sharpe (`best_sharpe_ann`).** The highest Sharpe among the successful trials, annualized by
the square root of periods per year. It is the maximum of many noisy estimates, so it is biased
upward by construction. Treat it as the headline the other numbers are trying to discount.

**PSR (`psr`).** The probability that the true Sharpe is above zero, for one backtest, allowing for
sample length, skewness and fat tails (Bailey and López de Prado, 2012). It ignores that you
chose this backtest out of many. It is nearly always the most flattering number on the page.

**DSR (`dsr_raw_n`, `dsr_effective_n`).** `dsr_raw_n` is the number the verdict uses.
`dsr_effective_n` is a **diagnostic that can pass pure noise**: in the repository's null
calibration (`benchmarks/research/results/null_calibration_reps300.md`), on grids of 250 independent noise
trials the clustering collapsed the effective N to about 2 and the effective-N DSR exceeded 0.95
in 85 to 99 percent of sweeps, while the raw-N DSR never did. Do not treat a high effective-N DSR
as evidence of skill. The PSR against a bar that rises with the number of
trials: the Sharpe the best of N unskilled trials would be expected to reach (Bailey and López de
Prado, 2014). Read it as "how plausible is it that this is not just the lucky maximum". Low means
luck alone could plausibly produce this result given this much searching. High means luck alone
would be unlikely to produce it, under the assumptions listed below.

**N and N_eff (`n_trials_raw`, `n_trials_effective`).** `n_trials_raw` counts every distinct
(code hash, parameters) pair in the ledger, including failed ones. `n_trials_effective` is the
number of clusters of similar return series (a simplified clustering in the spirit of López de
Prado and Lewis, 2019); `n_trials_effective_simple` is an alternative formula from Bailey and
López de Prado (2014), reported but not used for any DSR. The truth about how many independent
bets you made lies somewhere between "all of them" and "the number of genuinely different ideas",
and neither estimate is exact. The raw count is the conservative one and drives the verdict;
the effective count is reported as a diagnostic, because it is not calibrated: clustering can
merge unrelated trials, and it did so on independent noise (see above). The silhouette score that
selects the cluster count is not currently exposed, so honestsweep cannot yet say how stable the
chosen N_eff is.

**PBO (`pbo`).** The fraction of in-sample/out-of-sample splits in which the configuration that
was best in-sample ranked at or below the median out of sample (Bailey, Borwein, López de Prado
and Zhu, 2017). It is a statement about how well *selecting the in-sample winner* works across
your grid, not about any single strategy.

**MinTRL (`mintrl_periods`, `mintrl_years`).** The number of observations the best Sharpe would
need to be significantly above zero at the 5 percent level, if that Sharpe were the true value
(Bailey and López de Prado, 2012). It does not deflate the Sharpe for the search. Compare it with
your sample length.

## Reading the null demo

`examples/null_demo.py` runs a momentum rule over 200 configurations of pure random-walk data,
where by construction there is no edge. Printed output, with `n_jobs=1` (seed 1, 1000 daily
rows):

| Quantity | Value |
| --- | --- |
| Best Sharpe (annualized) | 1.47 (lookback 5, hold 20) |
| N (`n_trials_raw`) | 200 |
| N_eff (`n_trials_effective`) / simple fallback | 41 / about 105 |
| PSR | 0.998 |
| DSR, raw N | 0.75 |
| DSR, effective N (diagnostic only) | 0.85 |
| PBO | 0.69 |
| MinTRL | 314 periods (1.25 years) |

How to read it:

- A Sharpe of 1.47 looks attractive, and the PSR of 0.998 agrees, because the PSR does not know
  there were 200 attempts. That is the selection bias the tool exists to expose.
- The DSR of 0.75 is below 0.95, so the first flag fires. With effective N the DSR is 0.85, which
  is higher but still below 0.95. In this run the diagnostic agrees with the verdict.
- The PBO of 0.69 is above 0.5: in most splits the in-sample winner did worse than the median out
  of sample. This is the pattern you expect when the ranking is mostly noise.
- MinTRL is 1.25 years, shorter than the roughly four years of data. Read alone, that sounds
  reassuring. It is not, because MinTRL takes the winning Sharpe at face value. This is why it
  must be read next to the DSR and the PBO and never alone.

## Reading the real-data notebook

Section 9 of `examples/flagship_null_momentum.ipynb` runs the same momentum strategy over a
240-configuration grid on daily USD per EUR (FRED series `DEXUSEU`, 1999 to 2026). The numbers
below are those the notebook reports.

| Quantity | Value |
| --- | --- |
| Best Sharpe (annualized) | 0.44 (lookback 25, hold 1) |
| N / N_eff | 240 / about 3 |
| PSR | 0.99 |
| DSR, raw N / effective N (diagnostic only) | 0.62 / 0.98 |
| PBO | 0.82 |
| MinTRL | about 13.8 years, against 28 years of data |

How to read it:

- The verdict is `likely overfit`, driven by the raw-N DSR (0.62) and the PBO (0.82).
- The two DSRs disagree. With N_eff of about 3 the DSR is 0.98, above 0.95, but that diagnostic
  can pass pure noise (clustering can collapse an independent-noise grid to about 2), so it is not
  evidence the winner survives. The verdict uses the raw count.
- A PBO of 0.82 says the in-sample winner of this grid is a poor guide to out-of-sample
  performance (in the notebook, the mean in-sample winner Sharpe was 0.70 and the mean
  out-of-sample 0.04, annualized). It does not say the family of strategies has no return.
- MinTRL of 13.8 years is shorter than the 28 years available, so a true Sharpe of 0.44 would be
  detectable with this much history. That does not show the true Sharpe is 0.44, because the
  winner's Sharpe is an upward-biased estimate.
- None of these numbers includes trading costs or carry, and the choice of this one currency pair
  is itself a selection that is not counted in N.

## Reading parameter robustness

`res.robustness()` looks at the surface around the best configuration: when each parameter moves one step, how much of
the best Sharpe is left? `plateau_score` is the median share kept by the neighbours (1 means they do as well as the
best, 0 a lone spike), `worst_retention` is the worst neighbour, and `n_found` of `n_slots` says how many neighbours
were actually run. Each axis reports the Sharpe one step down and one step up, with the drop in annualised Sharpe.

What it is, and what it is not:

- **It is a diagnostic, not a grade.** It is not part of `honest()`, changes no number there and cannot rescue a
  `likely_overfit` verdict. A wide plateau says the winner is not a single fluke cell; it does not say the edge is real.
- **Some drop is expected.** The best of many tries is an argmax, so its neighbours look worse by selection alone, even
  on a surface that is flat in truth. `robust.spike` (worst neighbour below half, or median below 80 percent, of the
  best) marks a surface that is markedly peaked in the sample; its absence is not a certificate.
- **One parameter is an irregular lattice.** With a single ordered parameter the neighbours are the next smaller and
  larger value by rank, so `robust.spike` works for a one-parameter grid (and for `N` values times a bool). For a
  one-parameter random sample the neighbours can be far apart; the result does not flag that, so compare the
  neighbours' `value`s with the best's.
- **Read it with the step size.** A very fine grid makes everything look like a plateau, a very coarse one makes
  everything look like a spike. The neighbours' `value`s show the step that was measured.
- **A plateau and a low effective N go together.** Adjacent configurations share returns, so they cluster. That is a
  reason N overstates the independent bets, not extra evidence, and it does not justify a smaller N.
- **Adaptive trials are left out by default.** Optuna trials (and, later, proposed ones) are chosen after seeing earlier
  results and sit at uneven steps; `include_adaptive=True` brings them back with a caution.
- **The two charts differ.** The report's parameter heatmap takes the maximum over the hidden parameters, which is an
  optimistic picture. `Robustness.surface(x, y)` is the slice through the best with the other parameters held at its
  values.
- **Choosing options is a forking path.** `neighbourhood`, `include_adaptive` and `scale` are recorded on the result;
  trying several and keeping the flattering one is selection the library cannot count.

| Plateau or spike | PBO | Reading |
|---|---|---|
| plateau | low | the usual case in which the verdict decides; the plateau adds no evidence of an edge |
| plateau | high | the winner is not a fluke cell, but the whole region may be fitted to the same period |
| spike | low | rare: a narrow optimum that also ranks well across splits; look at the grid step |
| spike | high | consistent with overfitting; the verdict already says so |

The exact definitions are in [How the statistics work](statistics.md#parameter-robustness).

## Reading a suggestion

`res.suggest()` returns the configuration, among those that already ran, whose neighbourhood has the highest mean
Sharpe (the centre of the good region), instead of the single best cell, with plain-sentence `reasons`. Read it as a
selection, not as a result.

- **It is in-sample and selected.** Its Sharpe comes from the same trials that chose it, out of the `selected_from_n` that
  `honest()` counts. It has no PSR, DSR or survival flag of its own, and `sweep_verdict` is the sweep's verdict,
  unchanged. Picking a different cell does not make the search any smaller.
- **A sweep that does not survive still gets a pick**, with the `suggest.sweep_not_surviving` caution. After a
  `likely_overfit` verdict the honest reading of "which parameters?" is that the search told us nothing reliable.
- **It can differ from the best cell.** `is_argmax`, `retention_of_best`, `rank_by_sharpe` and `steps_from_best` say
  how far and at what cost in own Sharpe.
- **The test is new data.** Run the pick on a holdout in a fresh study; the same configuration rerun on the same ledger
  is the same trial and does not raise N. To get a number for the pick on the data you have, take
  `res.snapshot().returns(pick.cache_key)`, knowing what it is.
- **Options are forking paths.** Trying several `min_coverage` or `max_sharpe_loss` values and keeping the flattering
  pick is selection the library cannot count.

The rule and a worked example are in [How the statistics work](statistics.md#suggest-a-selection-among-trials-already-run).

## Common misreadings

**"DSR 0.95 means the strategy works."** No. A DSR at or above 0.95 means that, under the
assumptions below, luck alone is an unlikely explanation for the best Sharpe given the N you
counted. It does not rule out other problems: a bug, lookahead bias, costs ignored, a regime that
has ended, or a search you did not log. `survives deflation` is the absence of two specific
warnings.

**"DSR 0.75 means a 75 percent chance the strategy is real."** No. The DSR is a probability
computed under a statistical model (the probability that the true Sharpe exceeds the expected
maximum of N unskilled trials), not the probability that the strategy is profitable. It is not a
posterior over strategies.

**"PBO is the probability the strategy will lose money."** No. PBO is the fraction of
train/test splits in which the in-sample winner ranked at or below the median out of sample. A
strategy can have a high PBO and still make money out of sample (every configuration may be
profitable and the ranking simply uninformative), and a low PBO says nothing about whether
returns are positive.

**"N is the number of things I tried."** N is the number of distinct (code hash, parameters)
pairs *in the ledger*. Trials run outside the ledger (other notebooks, earlier projects, ideas
discarded by eye, other assets or data windows you looked at) are not counted, so N is a lower
bound on your real search. Running the same grid over many data windows also leaves N at the grid
size (see the [FAQ](faq.md)); honestsweep warns about this but does not count it. When the ledger
holds the same trials on more than one data hash, `honest()` emits a `UserWarning`, adds a flag,
and sets `n_data_windows` and `n_trials_multi_window`; the report and `honestsweep show` say so
too. Read N as understated in that case, or make the window a parameter so each window is counted.

**"Effective N is the true N, so use the higher DSR."** No. The effective-N DSR is a diagnostic,
not a corrected verdict. A smaller effective N lowers the bar, and the estimate behind it can
be far too small: on independent noise it passed 85 to 99 percent of the time at 250 trials. When
the two DSRs disagree, as in the real-data example, report both and rely on the raw-N one.

**"MinTRL is shorter than my sample, so the Sharpe is significant."** MinTRL treats the Sharpe as
true. The best of N trials is biased upward, so MinTRL understates the history needed. See the
null demo above.

**"The plateau score is high, so the strategy is robust."** No. It measures one thing: whether the winner's neighbours
in parameter space do about as well in the same sample. It says nothing about regime change, costs, look-ahead or the
search you did not log, and a plateau of noise scores high.

**"`suggest()` picked it, so it is the parameter set to use."** No. It is chosen from the same trials as its Sharpe,
so that Sharpe is in-sample and selected, and the sweep's verdict is the only verdict there is. It is a better
candidate to test on new data than the argmax of a noisy surface, not a tested one.

**"No flags, so the research is clean."** The flags only test what the ledger knows. They do not
detect lookahead, survivorship, costs, or selection done outside the study.

## Assumptions behind each statistic

- **PSR, DSR and MinTRL.** The formulas correct for skewness and kurtosis of the returns, so
  returns need not be normal. They are derived for a Sharpe estimated from independent,
  identically distributed observations with fixed moments, and honestsweep applies them without
  checking that. Serial correlation, volatility clustering or changing regimes make the true
  sampling error of the Sharpe different from what the formula says, in a direction that depends
  on the data. Estimated skewness and kurtosis are themselves noisy in short samples.
- **Autocorrelation caution.** As implemented here, PSR, DSR and MinTRL assume independent
  returns (see [serial correlation](statistics.md#serial-correlation-the-independent-returns-assumption)).
  When the best trial's returns are autocorrelated, the Sharpe standard error is too small and
  the deflated Sharpe probability is too high. honestsweep measures the lag-1 autocorrelation
  and a 20-lag variance-inflation factor (VIF) of the best trial, and when VIF is above 2 it
  adds a `caution: ... autocorrelated ...` entry to `flags`, a caution line under the verdict in
  the report, and the same line in `honestsweep show`. This warning does not change the
  verdict. Typical causes are a rolling mean of the P&L, overlapping holding periods, stale or
  illiquid prices and smoothed marks. On a simulated null grid whose P&L was smoothed with a
  rolling mean, 20 percent of sweeps said `survives deflation`
  (`benchmarks/research/results/correlated_grid_fp_reps200.md`); treat a flagged `survives deflation` as
  unreliable.
- **DSR's SR0.** It uses the variance of the trial Sharpes and an approximation to the expected
  maximum of N normal draws. It assumes that the trials' Sharpes behave like draws from one
  distribution, which correlated grids violate (hence the effective N).
- **N_eff.** The clustering result depends on the choice of method and on the return series
  available. It is an estimate and a simplified procedure, not the full algorithm of the paper.
- **PBO.** Splits are contiguous blocks of one history, and the result depends on the block count
  `S`. It needs at least two successful trials on a common index, and is computed only on the
  current data. Like the other statistics it assumes the past blocks are informative about the
  future ones.
- **Short samples.** With few observations, every input (Sharpe, skewness, kurtosis) is imprecise
  and the statistics inherit that. Fewer than 20 trials triggers the `few trials` flag; that
  number is the threshold coded in honestsweep, not one taken from the literature. As a rule of
  thumb with no source, treat any result from a short history or a small grid as a prompt to
  collect more data and not as a conclusion.

## Honest limits

- The statistics are probabilistic diagnostics, not proofs. A low DSR is evidence of caution and
  not evidence of a zero true Sharpe.
- The tool can only count what it sees. Anything outside the ledger is invisible to N.
- The verdict is a two-condition rule with fixed cut-offs. It is a summary, not a test with a
  controlled error rate across the combination of both conditions.
- Costs, financing, capacity, execution, regime change and data-snooping outside the study are
  not modelled.
- The best protection remains an untouched holdout, a frozen configuration and fresh data, which
  none of these statistics replaces.

## Glossary

**Annualized Sharpe**
:   The per-period Sharpe times the square root of periods per year.

**Backtest overfitting**
:   Choosing a configuration because it did well in sample when its out-of-sample rank is no better
    than chance.

**CSCV**
:   Combinatorially symmetric cross-validation, the procedure behind PBO.

**DSR**
:   Deflated Sharpe ratio: the PSR against the expected maximum Sharpe of N unskilled trials.

**Effective N (N_eff)**
:   An estimate of how many independent trials a set of correlated trials is worth. Used only for
    a diagnostic DSR, not the verdict; it can be too small.

**Ledger**
:   The record of every trial run, which is where N comes from.

**MinTRL**
:   Minimum track record length: observations needed for the Sharpe to be significantly above a
    benchmark, taking the Sharpe as given.

**N**
:   The number of distinct (code hash, parameters) pairs in the ledger.

**PBO**
:   Probability of backtest overfitting, as defined above.

**PSR**
:   Probabilistic Sharpe ratio: the probability that the true Sharpe exceeds a benchmark, for one
    backtest.

**SR0**
:   The Sharpe expected from the best of N unskilled trials; the bar the DSR uses.

**Verdict**
:   The one-sentence summary, ending in `likely overfit` or `survives deflation`.

## Sources

The same references as [How the statistics work](statistics.md#references): Bailey and López de
Prado (2012), Bailey and López de Prado (2014), Bailey, Borwein, López de Prado and Zhu (2017),
and López de Prado and Lewis (2019).
