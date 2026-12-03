# 06 — Error analysis: τ, ESS, naive / batch / blocking errors, R-hat

## Goal
Integrated autocorrelation time τ and ESS = N/(2τ). Compare naive, batch and blocking (Flyvbjerg–Petersen) errors, and
compute Gelman–Rubin R-hat across chains with and without the flip.

## What changed vs. the previous version
Same algorithm (log-space, uniform δ=0.5, n_flip=10). It runs with the vectorised `common/sampler.py`, which
*stores* the chains (needed for ACF and blocking). New shared helpers in `common/stats.py`: `acf`, `tau_int` (Sokal automatic
window, c=5), `tau_err` (Madras–Sokal), `batch_err`, `blocking` (Flyvbjerg–Petersen with Jonsson's automatic choice of
level, Phys. Rev. E 98, 043304), `gelman_rubin`, `split_rhat`.
The "true" error comes from 1024 independent C++ chains of the same length: std(chain means)/√10.

## Parameters
d=3, a=(4,4,0), δ=0.5, n_flip=10 (or off), start a. 10 chains × 2¹⁷ = 131072 steps, seed 6.
R-hat: 8 chains × 20000 steps (first 1000 discarded), seed 7, three kinds of starts.

## Results (`output.txt`)
**Flip on, ⟨x²⟩ = 11.16692** (exact 11.16667), τ = 16.6 ± 0.3, ESS = 39 500 of 1.31 M steps (3%).
| error method | ⟨x²⟩ error | / true (0.01327) | ⟨x₀⟩ error | / true (0.00235) |
|---|---|---|---|---|
| naive σ/√N_tot | 0.00236 | **0.18** | 0.00355 | **1.51** |
| batch, 10 chains (baseline method) | 0.01993 | 1.50 | 0.00210 | 0.89 |
| batch means, 32 per chain | 0.01245 | 0.94 | 0.00236 | 1.00 |
| τ-corrected σ√(2τ/N) | 0.01358 | 1.02 | 0.00679 | **2.89** |
| blocking (automatic) | 0.01275 | 0.96 | 0.00256 | 1.09 |

- For ⟨x²⟩ the naive error is too small by $\sqrt{2\tau} = 5.8$. The τ-corrected, blocking and batch-means errors are within 6%.
  The 10-chain batch error is 1.5× high, which is within its own ±24% scatter (a 2σ fluctuation, see exp 05).
- Blocking picks level 7–8 (blocks of 128–256 steps ≈ 8–16 τ), as it should (`plots/blocking.png`).

**Flip off:** ⟨x²⟩ = 11.14791. Naive dev −8.0σ; batch/τ/blocking −1.3 to −1.5σ (correct).
⟨x₀⟩ = **+3.996**, with *every* error method giving 0.0006–0.0038, i.e. 1000–6500σ off.
No error estimate computed from inside the chains can detect a mode that's never visited.

**R-hat** (`plots/rhat.png`):
| start | flip | R-hat ⟨x²⟩ | R-hat x₀ | ⟨x₀⟩ |
|---|---|---|---|---|
| all at +a | on | 1.0004 | 1.000 | −0.006 |
| all at +a | **off** | 1.0005 | **1.000** | **+3.988** |
| half +a / half −a | on | 1.0004 | 1.000 | −0.009 |
| half +a / half −a | off | 1.0007 | **6.09** | −0.012 |
| ±a and ±(20,20,20) | off | 1.0007 | 6.08 | −0.008 |

- With the flip every diagnostic is perfect.
- Without the flip, R-hat of x₀ = 6.1 **only if the chains start in different modes**. With all chains started at +a,
  R-hat = 1.000 while ⟨x₀⟩ = 3.99: a *false* "converged" signal. R-hat of x² is ≈ 1 in all cases (x² can't tell the modes apart).
- With half/half starts and no flip, ⟨x₀⟩ ≈ 0 by construction (4 chains at +4, 4 at −4), which looks "right" but only by accident of the start.

## What didn't work / issues
- **The ACF-based τ fails for x₀ with the flip** (τ = 1.83 → an error 2.9× too large). `check_tau_x0.py`,
  `plots/tau_x0_window.png`: the flip makes the ACF of x₀ oscillate (ρ goes +1 → −0.73 at lag 13 → +0.61 at lag 27 → …,
  a period of ~28 steps = 2 × 10 accepted steps / 0.735). Sokal's window rule (stop at W ≥ 5τ) assumes a positive,
  monotonically decaying ACF and stops at W = 11, at the top of the first positive lobe. The partial sums τ(W) swing between −2.6 and +3.3 and only
  settle at τ ≈ 0.22–0.24 for W ≳ 500, which agrees with the true error (τ_eff = 0.22) and exp 04 (0.22).
  **Fix:** for observables with oscillating correlations, use blocking or batch means (both correct here, 1.09 and 1.00),
  or a much larger window. Kept `tau_int` as is and documented the limitation.
- The naive error for x₀ with the flip is *too large* (1.51×): with τ < 1/2, the anti-correlated samples average out faster than independent ones.

## Conclusion
For ⟨x²⟩: τ ≈ 16.6 at δ = 0.5, so only 3% of the steps are effective samples, and the naive error is 5.8× too small.
Blocking, batch means and the τ-corrected error all agree with the true error. Blocking is the most robust, since it was also
right for x₀, where the ACF-window method failed. R-hat detects the missing flip only with dispersed starting points.
If every chain starts in the same mode, all within-run diagnostics (error bars, R-hat) say "converged" while ⟨x₀⟩ is wrong.
