# 07 — Dimension

## Goal
Sweep d = 1, 2, 3, 5, 10, 20, 50 in two variants, (A) fixed |a| and (B) a_i = 4 in every component, with a fixed δ vs δ ∝ 1/√d.

## What changed vs. the previous version
Same algorithm (log-space, uniform proposal, deterministic flip every 10 accepted steps), run with the verified C++
sampler (`impl/cpp`). One generalisation was necessary: **the flip negates every component with a_i ≠ 0.**
For variant A with d ≥ 3 that's exactly the original flip of x₀, x₁. For variant B it's the full inversion x → −x.
Flipping only x₀, x₁ in variant B would map +a = (4,4,4,…) to (−4,−4,4,…), which is not a symmetry of p (cf. exp 09).
In d = 1 it flips x₀ only.
`metro.py` runs the sweep and appends each run to `results_{A,B}.jsonl` as it finishes (restartable in chunks).
`plot.py` makes the plot and `summary.md`.

## Parameters
- A: |a| = √32 fixed. d=1: a = (√32); d=2: a = (4,4); d ≥ 3: a = (4,4,0,…). Exact ⟨x²⟩ = 32/d + 1/2.
- B: a_i = 4 for all i, |a| = 4√d (peak separation 8√d, up to 56.6 at d=50). Exact ⟨x²⟩ = 16.5 for every d.
- δ: fixed 0.5 (baseline); 0.5·√(3/d) (equal to the baseline at d=3); 1.25·√(3/d) (exp 04 optimum, scaled).
- 128 chains × 2·10⁶ steps, seed 7, n_flip 10, start a, 4 threads.

## Results (`summary.md`, `output_A.txt`, `output_B.txt`, `plots/dimension.png`)
**Correctness:** all 42 runs agree with the exact ⟨x²⟩. Deviations have mean +0.19σ and std 1.11, max |dev| = 2.95σ (B, d=1),
χ²/ndf = 1.26 (p ≈ 0.12). ⟨x₀⟩ and the mode fraction are fine everywhere. The one 3.1σ mode-fraction value (A, d=10,
δ = 1.25√(3/d), seed 7) was rechecked with seeds 70–72: −0.37σ, +0.50σ, +0.12σ (`output_recheck.txt`), so it was a fluctuation.

**Acceptance:** with fixed δ = 0.5 it falls from 0.86 (d=1) to 0.15 (d=50), because the proposal length grows like δ√d.
With δ ∝ 1/√d it stays constant (0.72–0.76 for 0.5√(3/d), 0.38–0.49 for 1.25√(3/d)).

**τ of x² (variant A):**
| d | 1 | 2 | 3 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| δ = 0.5 | 15.0 | 17.1 | 15.0 | 19.2 | 23.1 | 31.8 | 83 |
| δ = 0.5√(3/d) | 5.5 | 13.4 | 15.0 | 27.3 | 46.0 | 92.8 | 216 |
| δ = 1.25√(3/d) | 1.6 | 3.3 | 5.8 | 8.5 | 19.8 | 33.5 | 93 |

- With **δ ∝ 1/√d, τ ∝ d** (≈ 1.8 d for the 1.25 rule, dashed line in the plot), the textbook optimal-scaling result for
  random-walk Metropolis. 1.25√(3/d) is ≈ 2.4× better than 0.5√(3/d) at every d.
- **Fixed δ = 0.5** looks fine up to d = 50 here, because at small d it's far *below* the optimum (τ = 15 at d=1, where 2.2 is
  optimal). By d = 50 it has *crossed* the optimum (acc 0.15 < 0.38) and τ = 83 ≈ the 1.25√(3/d) value. At larger d its
  acceptance would collapse exponentially.
- ESS/s at the optimal scaling drops from 3.3·10⁷ (d=1) to 1.6·10⁵ (d=50), ∝ d⁻¹·³⁶: τ ∝ d plus the cost per step ∝ d (somewhat less at small d, where overhead dominates).

**Variant B is different:** the relative error × √N is nearly *independent of d* (≈ 0.6 for the 1.25 rule).
τ still grows ∝ d, but the observable q = |x|²/d is an average over d components with $\mathrm{Var}(q) = (32d + d/2)/d^2 = 32.5/d$,
and the two cancel. In variant A the variance of q is (64 + d/2)/d², while the exact value 32/d + 1/2 also changes, so the relative error grows with d.

**The flip is the only thing that mixes the modes**, and it does so perfectly even for d = 50 in variant B, where the peaks are
56.6 apart (|a|² = 800, barrier e⁻⁸⁰⁰). It needs no help from the random walk, because the full inversion is an exact symmetry.

## What didn't work / issues
- Restricting the flip to (x₀, x₁) would have been wrong in variant B. Caught in the design, so not run here; the failure mode is shown in exp 09.
- One 3.1σ mode-fraction value, rechecked and found to be a fluctuation (above).
- 3 of the runs overlapped in time with a ~10 s single-threaded Python script (exp 12), which distorts their ESS/s by up to ~10%. Correctness is unaffected.

## Conclusion
Scale the step as δ ∝ 1/√d with acceptance ≈ 0.4 (1.25√(3/d)): acceptance stays constant and τ grows only ∝ d, as theory says.
A fixed δ is badly mistuned at small d and eventually collapses at large d. The flip keeps working in any dimension because it
uses an exact symmetry, but it must flip *all* components in which the peaks differ.
