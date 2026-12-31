## 1. False-positive rates on null data (Study-equivalent baseline)

200 seeded null sweeps per grid; entries are percent (Monte Carlo s.e. in brackets).

| grid | cfg | T | median V | mean rho | DSR>=.95 baseline | verdict positive (DSR & PBO<=.5) | PBO>.5 | PSR(0)>.95 |
|---|---|---|---|---|---|---|---|---|
| lookback x hold, P&L smoothed (tests/strategies.momentum, 60 cfg) | 60 | 750 | 0.00367 | 0.29 | 23.5 (3.0) | 20.0 (2.8) | 45.5 (3.5) | 85.5 (2.5) |
| lookback x hold, position smoothed (control, 60 cfg) | 60 | 750 | 0.00062 | 0.48 | 0.0 (0.0) | 0.0 (0.0) | 49.0 (3.5) | 35.0 (3.4) |
| lookback x lag (60 cfg) | 60 | 750 | 0.00086 | 0.33 | 0.0 (0.0) | 0.0 (0.0) | 53.5 (3.5) | 57.5 (3.5) |
| examples/null_demo.py grid (200 cfg, T=1000) | 200 | 1000 | 0.00068 | 0.32 | 0.0 (0.0) | 0.0 (0.0) | 55.0 (3.5) | 63.5 (3.4) |
| independent iid trials (60) | 60 | 750 | 0.00132 | 0.00 | 0.0 (0.0) | 0.0 (0.0) | 52.0 (3.5) | 93.0 (1.8) |
| independent trials, each MA(hold) smoothed (60) | 60 | 750 | 0.00629 | -0.00 | 18.0 (2.7) | 17.0 (2.7) | 45.0 (3.5) | 100.0 (0.0) |

Reference: 1/T for T=750 is 0.00133; for T=1000 0.00100 (the cross-trial Sharpe variance of independent null trials).

## 2. What do the false-positive seeds have in common?

| group | n | mean winner hold | share winner hold>=8 | mean lag-1 autocorr of winner | mean VIF(best) | median V | mean rho | mean N_eff (rho-bar) |
|---|---|---|---|---|---|---|---|---|
| false-positive seeds (DSR>=.95) | 47 | 10.00 | 1.00 | 0.89 | 7.87 | 0.00375 | 0.31 | 41.6 |
| other seeds | 153 | 9.40 | 0.93 | 0.83 | 7.47 | 0.00353 | 0.28 | 43.4 |
| all seeds | 200 | 9.54 | 0.95 | 0.85 | 7.56 | 0.00367 | 0.29 | 43.0 |

Winner's `hold` (hold_pnl grid, baseline):

| winner hold | seeds | share with DSR>=.95 |
|---|---|---|
| 1 | 9 | 0% |
| 3 | 1 | 0% |
| 8 | 2 | 0% |
| 10 | 188 | 25% |

## 3. Candidate fixes on the same null sweeps

**lookback x hold, P&L smoothed (tests/strategies.momentum, 60 cfg)**, 200 null sweeps

| method | pass rate % (s.e.) | verdict positive with PBO<=.5 % (s.e.) |
|---|---|---|
| baseline (library): DSR at raw N | 23.5 (3.0) | 20.0 (2.8) |
| A: PSR with T/VIF(best) | 0.5 (0.5) | 0.5 (0.5) |
| B: Sharpe / sqrt(VIF), 20 lags | 0.5 (0.5) | 0.5 (0.5) |
| B: Sharpe / sqrt(VIF), 6 lags | 2.0 (1.0) | 1.5 (0.9) |
| B: Sharpe / sqrt(hold) (oracle) | 0.5 (0.5) | 0.5 (0.5) |
| C: block bootstrap of max Sharpe (p<0.05) | 8.5 (2.0) | 8.5 (2.0) |
| D1: floor V at 1/T | 23.5 (3.0) | 20.0 (2.8) |
| D2: rho-bar N_eff in SR0 | 28.0 (3.2) | 23.5 (3.0) |
| D3: clustering N_eff DSR | 41.0 (3.5) | 32.0 (3.3) |
| E: baseline AND VIF(best) <= 2 | 0.0 (0.0) | 0.0 (0.0) |

**lookback x hold, position smoothed (control, 60 cfg)**, 200 null sweeps

| method | pass rate % (s.e.) | verdict positive with PBO<=.5 % (s.e.) |
|---|---|---|
| baseline (library): DSR at raw N | 0.0 (0.0) | 0.0 (0.0) |
| A: PSR with T/VIF(best) | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(VIF), 20 lags | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(VIF), 6 lags | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(hold) (oracle) | 0.0 (0.0) | 0.0 (0.0) |
| C: block bootstrap of max Sharpe (p<0.05) | 3.5 (1.3) | 3.5 (1.3) |
| D1: floor V at 1/T | 0.0 (0.0) | 0.0 (0.0) |
| D2: rho-bar N_eff in SR0 | 0.5 (0.5) | 0.5 (0.5) |
| D3: clustering N_eff DSR | 9.5 (2.1) | 6.5 (1.7) |
| E: baseline AND VIF(best) <= 2 | 0.0 (0.0) | 0.0 (0.0) |

**lookback x lag (60 cfg)**, 200 null sweeps

| method | pass rate % (s.e.) | verdict positive with PBO<=.5 % (s.e.) |
|---|---|---|
| baseline (library): DSR at raw N | 0.0 (0.0) | 0.0 (0.0) |
| A: PSR with T/VIF(best) | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(VIF), 20 lags | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(VIF), 6 lags | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(hold) (oracle) | 0.0 (0.0) | 0.0 (0.0) |
| C: block bootstrap of max Sharpe (p<0.05) | 6.0 (1.7) | 6.0 (1.7) |
| D1: floor V at 1/T | 0.0 (0.0) | 0.0 (0.0) |
| D2: rho-bar N_eff in SR0 | 0.5 (0.5) | 0.5 (0.5) |
| D3: clustering N_eff DSR | 31.0 (3.3) | 18.5 (2.7) |
| E: baseline AND VIF(best) <= 2 | 0.0 (0.0) | 0.0 (0.0) |

**examples/null_demo.py grid (200 cfg, T=1000)**, 200 null sweeps

| method | pass rate % (s.e.) | verdict positive with PBO<=.5 % (s.e.) |
|---|---|---|
| baseline (library): DSR at raw N | 0.0 (0.0) | 0.0 (0.0) |
| A: PSR with T/VIF(best) | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(VIF), 20 lags | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(VIF), 6 lags | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(hold) (oracle) | 0.0 (0.0) | 0.0 (0.0) |
| C: block bootstrap of max Sharpe (p<0.05) | 4.0 (1.4) | 3.5 (1.3) |
| D1: floor V at 1/T | 0.0 (0.0) | 0.0 (0.0) |
| D2: rho-bar N_eff in SR0 | 0.0 (0.0) | 0.0 (0.0) |
| D3: clustering N_eff DSR | 2.5 (1.1) | 2.0 (1.0) |
| E: baseline AND VIF(best) <= 2 | 0.0 (0.0) | 0.0 (0.0) |

**independent iid trials (60)**, 200 null sweeps

| method | pass rate % (s.e.) | verdict positive with PBO<=.5 % (s.e.) |
|---|---|---|
| baseline (library): DSR at raw N | 0.0 (0.0) | 0.0 (0.0) |
| A: PSR with T/VIF(best) | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(VIF), 20 lags | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(VIF), 6 lags | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(hold) (oracle) | 0.0 (0.0) | 0.0 (0.0) |
| C: block bootstrap of max Sharpe (p<0.05) | 1.5 (0.9) | 1.5 (0.9) |
| D1: floor V at 1/T | 0.0 (0.0) | 0.0 (0.0) |
| D2: rho-bar N_eff in SR0 | 0.0 (0.0) | 0.0 (0.0) |
| D3: clustering N_eff DSR | 0.0 (0.0) | 0.0 (0.0) |
| E: baseline AND VIF(best) <= 2 | 0.0 (0.0) | 0.0 (0.0) |

**independent trials, each MA(hold) smoothed (60)**, 200 null sweeps

| method | pass rate % (s.e.) | verdict positive with PBO<=.5 % (s.e.) |
|---|---|---|
| baseline (library): DSR at raw N | 18.0 (2.7) | 17.0 (2.7) |
| A: PSR with T/VIF(best) | 0.5 (0.5) | 0.5 (0.5) |
| B: Sharpe / sqrt(VIF), 20 lags | 0.0 (0.0) | 0.0 (0.0) |
| B: Sharpe / sqrt(VIF), 6 lags | 0.5 (0.5) | 0.5 (0.5) |
| B: Sharpe / sqrt(hold) (oracle) | 0.0 (0.0) | 0.0 (0.0) |
| C: block bootstrap of max Sharpe (p<0.05) | 7.5 (1.9) | 7.5 (1.9) |
| D1: floor V at 1/T | 18.0 (2.7) | 17.0 (2.7) |
| D2: rho-bar N_eff in SR0 | 18.0 (2.7) | 17.0 (2.7) |
| D3: clustering N_eff DSR | 60.5 (3.5) | 46.0 (3.5) |
| E: baseline AND VIF(best) <= 2 | 0.0 (0.0) | 0.0 (0.0) |

## 4. Fixed-hold slices (hold_pnl grid, 10 lookbacks each, T=750)

| hold | sd of Sharpe across seeds and lookbacks | sqrt(hold/T) | 1/sqrt(T) | DSR>=.95 within the 10-config slice % (s.e.) |
|---|---|---|---|---|
| 1 | 0.0360 | 0.0365 | 0.0365 | 1.0 (0.7) |
| 2 | 0.0510 | 0.0516 | 0.0365 | 7.0 (1.8) |
| 3 | 0.0625 | 0.0632 | 0.0365 | 9.5 (2.1) |
| 5 | 0.0811 | 0.0816 | 0.0365 | 15.5 (2.6) |
| 8 | 0.1032 | 0.1033 | 0.0365 | 21.0 (2.9) |
| 10 | 0.1160 | 0.1155 | 0.0365 | 24.5 (3.0) |

## 5. Correlated Gaussian trials, iid in time (N=60, T=750)

| rho (equicorrelated, iid in time) | mean max Sharpe (exact MC) | sd of max Sharpe | mean SR0 formula (V = cross-section var) | mean V (x1/T) | DSR>=.95 % (s.e.) |
|---|---|---|---|---|---|
| 0.0 | 0.0842 | 0.0164 | 0.0851 | 1.00 | 0.0 (0.0) |
| 0.3 | 0.0714 | 0.0249 | 0.0714 | 0.70 | 0.4 (0.2) |
| 0.6 | 0.0557 | 0.0295 | 0.0538 | 0.40 | 2.6 (0.5) |
| 0.9 | 0.0266 | 0.0354 | 0.0271 | 0.10 | 4.1 (0.6) |
| 0.99 | 0.0100 | 0.0366 | 0.0085 | 0.01 | 5.8 (0.7) |

Same, with the realised correlation matrix of each grid:

| grid (corr matrix of one seeded null sweep, N and T as in the sweep) | realised max Sharpe, mean over simulated draws | SR0 formula (mean) | DSR>=.95 % (s.e.) |
|---|---|---|---|
| lookback x hold, P&L smoothed (tests/strategies.momentum, 60 cfg) (N=60, T=680) | 0.0705 | 0.0750 | 0.2 (0.2) |
| lookback x hold, position smoothed (control, 60 cfg) (N=60, T=689) | 0.0564 | 0.0649 | 0.5 (0.4) |
| lookback x lag (60 cfg) (N=60, T=684) | 0.0714 | 0.0747 | 0.0 (0.0) |
| examples/null_demo.py grid (200 cfg, T=1000) (N=200, T=840) | 0.0758 | 0.0794 | 0.0 (0.0) |

## 6. Power: AR(1) phi=0.3 injected signal, T=500, 200 sweeps per cell

**lookback x lag (60 cfg)** at T=500: 200 null and 200 signal (AR(1) phi=0.3) sweeps

| method | null pass % (s.e.) | power at nominal 0.95 % (s.e.) | matched-size power % (threshold = null 95th pct) |
|---|---|---|---|
| baseline (library): DSR at raw N | 0.5 (0.5) | 41.5 (3.5) | 72.5 (3.2) |
| A: PSR with T/VIF(best) | 0.5 (0.5) | 36.5 (3.4) | 70.5 (3.2) |
| B: Sharpe / sqrt(VIF), 20 lags | 0.5 (0.5) | 45.5 (3.5) | 75.5 (3.0) |
| B: Sharpe / sqrt(VIF), 6 lags | 0.5 (0.5) | 47.5 (3.5) | 76.0 (3.0) |
| B: Sharpe / sqrt(hold) (oracle) | 0.5 (0.5) | 41.5 (3.5) | 72.5 (3.2) |
| C: block bootstrap of max Sharpe (p<0.05) | 4.0 (1.4) | 75.0 (3.1) | 79.0 (2.9) |
| D1: floor V at 1/T | 0.5 (0.5) | 40.0 (3.5) | 84.0 (2.6) |
| D2: rho-bar N_eff in SR0 | 0.5 (0.5) | 52.0 (3.5) | 73.0 (3.1) |
| D3: clustering N_eff DSR | 35.0 (3.4) | 94.5 (1.6) | 81.5 (2.7) |
| E: baseline AND VIF(best) <= 2 | 0.5 (0.5) | 41.5 (3.5) | - |

**lookback x hold, position smoothed (control, 60 cfg)** at T=500: 200 null and 200 signal (AR(1) phi=0.3) sweeps

| method | null pass % (s.e.) | power at nominal 0.95 % (s.e.) | matched-size power % (threshold = null 95th pct) |
|---|---|---|---|
| baseline (library): DSR at raw N | 0.0 (0.0) | 47.0 (3.5) | 75.0 (3.1) |
| A: PSR with T/VIF(best) | 0.0 (0.0) | 41.0 (3.5) | 74.5 (3.1) |
| B: Sharpe / sqrt(VIF), 20 lags | 0.0 (0.0) | 49.5 (3.5) | 79.5 (2.9) |
| B: Sharpe / sqrt(VIF), 6 lags | 0.0 (0.0) | 50.0 (3.5) | 79.0 (2.9) |
| B: Sharpe / sqrt(hold) (oracle) | 0.0 (0.0) | 47.0 (3.5) | 75.0 (3.1) |
| C: block bootstrap of max Sharpe (p<0.05) | 4.5 (1.5) | 80.0 (2.8) | 86.0 (2.5) |
| D1: floor V at 1/T | 0.0 (0.0) | 43.0 (3.5) | 90.5 (2.1) |
| D2: rho-bar N_eff in SR0 | 1.0 (0.7) | 59.0 (3.5) | 78.5 (2.9) |
| D3: clustering N_eff DSR | 12.5 (2.3) | 91.0 (2.0) | 84.0 (2.6) |
| E: baseline AND VIF(best) <= 2 | 0.0 (0.0) | 47.0 (3.5) | - |

**lookback x hold, P&L smoothed (tests/strategies.momentum, 60 cfg)** at T=500: 200 null and 200 signal (AR(1) phi=0.3) sweeps

| method | null pass % (s.e.) | power at nominal 0.95 % (s.e.) | matched-size power % (threshold = null 95th pct) |
|---|---|---|---|
| baseline (library): DSR at raw N | 23.0 (3.0) | 98.5 (0.9) | 87.0 (2.4) |
| A: PSR with T/VIF(best) | 0.5 (0.5) | 68.5 (3.3) | 87.5 (2.3) |
| B: Sharpe / sqrt(VIF), 20 lags | 0.0 (0.0) | 40.5 (3.5) | 77.0 (3.0) |
| B: Sharpe / sqrt(VIF), 6 lags | 1.0 (0.7) | 70.5 (3.2) | 80.5 (2.8) |
| B: Sharpe / sqrt(hold) (oracle) | 0.0 (0.0) | 38.5 (3.4) | 77.0 (3.0) |
| C: block bootstrap of max Sharpe (p<0.05) | 7.5 (1.9) | 97.0 (1.2) | 96.0 (1.4) |
| D1: floor V at 1/T | 23.0 (3.0) | 98.5 (0.9) | 87.0 (2.4) |
| D2: rho-bar N_eff in SR0 | 26.5 (3.1) | 99.0 (0.7) | 88.0 (2.3) |
| D3: clustering N_eff DSR | 42.5 (3.5) | 99.5 (0.5) | 87.5 (2.3) |
| E: baseline AND VIF(best) <= 2 | 0.0 (0.0) | 0.0 (0.0) | - |

**examples/null_demo.py grid (200 cfg)** at T=500: 200 null and 200 signal (AR(1) phi=0.3) sweeps

| method | null pass % (s.e.) | power at nominal 0.95 % (s.e.) | matched-size power % (threshold = null 95th pct) |
|---|---|---|---|
| baseline (library): DSR at raw N | 0.0 (0.0) | 1.5 (0.9) | 24.5 (3.0) |
| A: PSR with T/VIF(best) | 0.0 (0.0) | 1.0 (0.7) | 22.5 (3.0) |
| B: Sharpe / sqrt(VIF), 20 lags | 0.0 (0.0) | 5.0 (1.5) | 38.5 (3.4) |
| B: Sharpe / sqrt(VIF), 6 lags | 0.0 (0.0) | 4.5 (1.5) | 34.5 (3.4) |
| B: Sharpe / sqrt(hold) (oracle) | 0.0 (0.0) | 1.5 (0.9) | 24.5 (3.0) |
| C: block bootstrap of max Sharpe (p<0.05) | 1.0 (0.7) | 6.5 (1.7) | 22.0 (2.9) |
| D1: floor V at 1/T | 0.0 (0.0) | 1.0 (0.7) | 40.5 (3.5) |
| D2: rho-bar N_eff in SR0 | 0.0 (0.0) | 4.0 (1.4) | 23.0 (3.0) |
| D3: clustering N_eff DSR | 0.0 (0.0) | 5.0 (1.5) | 20.5 (2.9) |
| E: baseline AND VIF(best) <= 2 | 0.0 (0.0) | 1.5 (0.9) | - |

Total wall time 35.6 min on 3 worker processes (null 4.1 min, slices 0.1 min, mvn 0.1 min, power 31.3 min); base seed 20260101; --reps 200.

Timing note: the 31.3 min power phase includes a stall of about 8 minutes (progress counter jumped 500 s between two consecutive 100-sweep chunks while the host was suspended/busy); pure compute was about 15-20 min. The null experiments (1200 sweeps incl. PBO and clustering) took 4.1 min. `--check` (mirror vs the real Study API, 8 sweeps) passed before this run.
