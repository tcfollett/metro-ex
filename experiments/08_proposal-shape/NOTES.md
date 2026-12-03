# 08 — Proposal shape: uniform cube vs Gaussian

## Goal
Compare the uniform-cube proposal of the original code with a Gaussian proposal at matched acceptance.

## What changed vs. the previous version
Only the proposal: `--proposal gauss` in `impl/cpp` (and Rust/NumPy) draws x' = x + s·N(0,1)^d (Box–Muller, independent per
component) instead of x + δ·U[−1,1]^d. Everything else is as in exp 04 (log-space, n_flip = 10, start a).
Gaussian proposals were already covered by the bit-identity check C++ = Rust in `impl/verify_output.txt`.

## Parameters
d=3, a=(4,4,0). (1) Scale sweep: 11 scales per proposal, 256 chains × 10⁶ steps, seed 8.
(2) Matched acceptance: the scale is found by bisection on the acceptance (18 steps of 32 chains × 2·10⁵), then a long
run of 512 chains × 10⁶ steps, seed 80, at target acceptances 0.25, 0.35, 0.45, 0.60, 0.74.

## Results (`output.txt`, `plots/proposal_shape.png`)
**Matched acceptance (512 chains):**
| acceptance | uniform δ (per-comp. std) | τ uniform | Gaussian s | τ Gaussian | τ_g / τ_u |
|---|---|---|---|---|---|
| 0.25 | 1.797 (1.038) | 4.74 ± 0.30 | 1.162 | 5.16 ± 0.32 | 1.09 ± 0.10 |
| 0.35 | 1.430 (0.825) | 5.00 ± 0.31 | 0.902 | 5.74 ± 0.36 | 1.15 ± 0.10 |
| 0.45 | 1.139 (0.657) | 5.17 ± 0.32 | 0.708 | 5.65 ± 0.35 | 1.09 ± 0.10 |
| 0.60 | 0.781 (0.451) | 9.23 ± 0.58 | 0.477 | 9.44 ± 0.59 | 1.02 ± 0.09 |
| 0.74 | 0.491 (0.284) | 18.97 ± 1.19 | 0.297 | 16.94 ± 1.06 | 0.89 ± 0.08 |

All ten ⟨x²⟩ values agree with 67/6 (|dev| ≤ 1.6σ).
- **At matched acceptance the two shapes are equivalent within ~10%.** The weighted mean ratio is τ_g/τ_u = 1.03 ± 0.04 overall, and
  1.09 ± 0.05 in the efficient range 0.25–0.45, a hint (1.8σ) that the uniform cube is slightly *better* there.
  Both reach their minimum τ ≈ 4.7–5.2 at acceptance 0.25–0.45.
- At the same acceptance the Gaussian has a larger per-component std (1.16 vs 1.04 at 0.25). Its heavy tails produce occasional long,
  mostly rejected jumps, while the cube proposes more moves of intermediate length.
- At the same per-component std the Gaussian accepts slightly more (left panel), for the same reason.
- The baseline-like point (acc 0.74) is 3.7–4× worse than the optimum for either shape: the step size matters far more than the shape.

## What didn't work / issues
- The 256-chain sweep curves wiggle by more than the error bars suggest (uniform δ = 1.5 gave τ = 3.74, next to 6.11 at δ = 1.25). Since this
  was the second such outlier (exp 04 had one too), I tested whether chains from one seed could be correlated (an RNG/seeding bug would
  bias the chain-mean τ). `output_tau_scatter.txt`: 40 seeds at δ = 1.5, 256 chains × 10⁵: τ = 4.81 ± 0.08 (full ACF in exp 04: 4.72),
  with a relative scatter of 9.8% vs the expected 8.9%, range 3.90–6.07; ⟨x²⟩ deviations have std 0.85. **No sign of correlated chains.**
  The 3.74 was a −2.4σ draw, and the sweep points share seed 8 (common random numbers), so neighbouring points are not independent.
- The script ran 6.5 min, under the 8-minute limit but longer than planned (bisection + 10 long runs).
- When this was run, `common/fast.py` already expected the new "mode switches" output line (exp 10), but the binary hadn't been rebuilt;
  the running script had imported the old module, so it was unaffected. The rebuilt binaries were re-verified (`impl/verify_output.txt`, identical statistics).

## Conclusion
Proposal shape doesn't matter much here: uniform and Gaussian are within ~10% of each other at matched acceptance (the uniform
cube slightly ahead near the optimum). Tuning the acceptance to 0.25–0.45 gains 3–4×; switching the shape gains nothing.
