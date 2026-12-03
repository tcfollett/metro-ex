# 12 — Exact (iid) sampling reference

## Goal
Draw iid samples from the mixture directly (pick a peak with probability w_k, then sample its Gaussian). This gives the
best possible error for a given number of samples, a yardstick for MCMC.

## What changed vs. the previous version
No Markov chain at all: `iid(m, w, n)` = `m[k] + N(0, 1/2)` with k ~ w. The K-peak configurations are those of exp 11
(`../11_k-peaks/configs.py`). The exact iid variance of $q = |x|^2/d$ comes from `common/exact.py`:
$\mathrm{Var}(q) = \bigl(\sum_k w_k E_k|x|^4 - (\sum_k w_k E_k|x|^2)^2\bigr)/d^2$, with, for each peak,
$E|x|^2 = |m|^2 + d\sigma^2$ and $\mathrm{Var}|x|^2 = 4|m|^2\sigma^2 + 2d\sigma^4$. For the baseline:
$\mathrm{Var}(q) = (4\cdot32\cdot\tfrac12 + 2\cdot3\cdot\tfrac14)/9 = 7.2778$, sd 2.698.

## Parameters
Baseline d=3, a=(4,4,0). (1) 10 batches × 1000 samples, seeds 10..19 (the original budget); (2) 10 batches × N for N = 10³, 10⁴, 10⁵,
200 replicas, seed 12; (3) K-peak configurations, 10 × 10⁵ samples, seed 13.

## Results (`output.txt`, `plots/iid_vs_mcmc.png`)
**Same budget as the original code (10 × 1000):**
| | ⟨x²⟩ | dev | error |
|---|---|---|---|
| iid | 11.15977 ± 0.02253 | −0.31σ | 0.0225 (expected 0.0270) |
| MCMC, δ = 0.5 (exp 01) | 11.4684 ± 0.1118 | +2.70σ | true error 0.149 (exp 05) |
| MCMC, δ = 1.25 | — | — | ≈ 0.086 (from τ = 5.1) |

- **The MCMC baseline needs 2τ = (0.149/0.0270)² = 30 times more steps than iid sampling for the same error**, i.e. τ = 15.2,
  matching the direct τ measurements (14.5–16.9, exp 04/06). At the optimal step size (exp 04) the factor is ≈ 10.
- Error vs N (200 replicas): the iid true error matches $\sqrt{\mathrm{Var}(q)/(10N)}$ (0.02666 vs 0.02698; 0.00852 vs 0.00853;
  0.00298 vs 0.00270, the last a +2σ fluctuation of the 200-replica estimate).
- K-peak configurations, 10⁶ iid samples: K3 ring 5.83390 ± 0.00145 (+0.39σ), K4 tetrahedron 8.83316 ± 0.00224 (−0.08σ),
  K5 random 13.69798 ± 0.00974 (−1.08σ). These are the reference errors for exp 11/13.
- ⟨x₀⟩ and the mode fraction are also correct (+0.04σ, −0.05σ). iid samples have no mode-mixing problem by construction.

## What didn't work / issues
Nothing. iid sampling is only possible because the normalised mixture is known exactly, which is also why the exact answers exist.
That's the point of this reference: MCMC is for when it isn't.

## Conclusion
Each MCMC step of the baseline is worth 1/30 of an independent sample (1/10 at the optimal δ). The flip already makes mode mixing
essentially free here, so the whole gap comes from the slow diffusion inside a peak.
