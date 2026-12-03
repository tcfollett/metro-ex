# 05 — Run length and number of batches

## Goal
Vary N and n_batches. Check that the error goes as $1/\sqrt N$, and how reliable the error bar itself is with few batches.

## What changed vs. the previous version
No change to the algorithm: baseline parameters with the verified C++ sampler (`impl/cpp`, log-space).
New is the *meta*-experiment. The baseline procedure ("n_batches independent chains of N steps → mean ± std(ddof=1)/√n")
is repeated R times (`--per-chain` output, chains grouped into replicas). The **true** error is the spread of the R
replica means, which can then be compared with the R **estimated** error bars.

## Parameters
d=3, a=(4,4,0), δ=0.5, n_flip=10, start a, no burn-in.
- A: 10 batches, N = 10³ … 10⁶, R = 100 replicas (1000 chains per N), seeds 50..56.
- B: fixed budget of 10⁵ steps split into n_b = 2…100 batches of 10⁵/n_b steps, R = 2000 replicas, seeds 70..76.

## Results (`output.txt`, `plots/run_length_batches.png`, `plots/deviation_distributions.png`)
**A: error vs N (10 batches)**
| N | true error | mean estimated error | est/true | mean dev over 100 replicas | P(\|dev\|<1) |
|---|---|---|---|---|---|
| 10³ | 0.1487 ± 0.0106 | 0.1487 | 1.00 | −0.04 | 0.69 |
| 10⁴ | 0.0477 ± 0.0034 | 0.0469 | 0.98 | +0.04 | 0.70 |
| 10⁵ | 0.0150 ± 0.0011 | 0.0156 | 1.04 | +0.13 | 0.73 |
| 10⁶ | 0.00445 ± 0.00032 | 0.00507 | 1.14 | −0.02 | 0.71 |

- Fit: **true error ∝ N^−0.500**, with error·√N = 4.79. The prediction $\sqrt{2\tau\,\mathrm{Var}(x^2)/10}$ with τ = 15.7
  and Var(x²) = 7.278 gives 4.78. Even N = 1000 ≈ 60τ is long enough for the asymptotic $1/\sqrt N$ law, and starting at
  the peak centre (no burn-in) adds no visible bias (mean deviation −0.04σ).
- With 10 batches the error bar is unbiased on average (est/true = 0.93–1.14, each ±7%), and ~70% of replicas fall
  within ±1σ. That's slightly *more* than the 65.7% a Student t with 9 dof predicts.

**B: n_batches at a fixed budget of 10⁵ steps**
| n_b | N/batch | true error | mean est. error | spread of est. (rel.) | 1/√(2(n−1)) | P(\|dev\|<1) | t-theory | P(\|dev\|>3) | t-theory |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 50000 | 0.0493 | 0.0386 | 0.79 | 0.71 | 0.487 | 0.500 | 0.226 | 0.205 |
| 3 | 33333 | 0.0503 | 0.0438 | 0.52 | 0.50 | 0.566 | 0.577 | 0.101 | 0.095 |
| 5 | 20000 | 0.0503 | 0.0470 | 0.36 | 0.35 | 0.617 | 0.626 | 0.036 | 0.040 |
| 10 | 10000 | 0.0498 | 0.0480 | 0.24 | 0.24 | 0.666 | 0.657 | 0.013 | 0.015 |
| 20 | 5000 | 0.0496 | 0.0486 | 0.16 | 0.16 | 0.660 | 0.670 | 0.005 | 0.007 |
| 50 | 2000 | 0.0494 | 0.0490 | 0.10 | 0.10 | 0.673 | 0.678 | 0.004 | 0.004 |
| 100 | 1000 | 0.0493 | 0.0488 | 0.07 | 0.07 | 0.675 | 0.680 | 0.004 | 0.003 |

- **The true error doesn't depend on how the budget is split** (0.049–0.050 for every n_b): independent chains, all N ≫ τ.
- **The error bar's reliability depends only on n_b**: its relative scatter is $1/\sqrt{2(n_b-1)}$ (24% for 10 batches,
  71–79% for 2). With 2 batches the estimate is also biased low on average (0.0386 vs 0.0493 = 0.78; theory: $c_4(2) = 0.798$,
  because $E[s] < \sigma$).
- **Deviations follow Student t with n_b − 1 dof, not a normal.** With 3 batches, 10% of honest runs are off by more than 3σ;
  with 2 batches, 23%. The baseline's "+2.7σ with 10 batches" (exp 01) has a two-sided p ≈ 2.4% under t₉, which is unremarkable.

## What didn't work / issues
- Nothing broke. One thing to keep in mind: for n_b = 2 the "1/√(2(n−1))" rule underestimates the scatter (0.79 vs 0.71).
  For n=2, s/σ ~ χ₁ exactly, with relative std $\sqrt{1-c_4^2}/c_4 = 0.76$.

## Conclusion
Error ∝ $N^{-1/2}$ exactly (fitted exponent −0.500), and the error bar is accurate on average. But with few batches it's a
noisy number. **Use ≥ 20 batches (or chains)** if the error bar itself matters, since its scatter drops to ≤ 16%, and judge
deviations against Student t with n_b − 1 dof. Splitting a fixed budget into more, shorter chains costs nothing here, as long as N ≫ τ.
