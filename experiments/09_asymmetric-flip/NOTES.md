# 09 — Breaking the flip

## Goal
Make p asymmetric (a[2] ≠ 0, or unequal weights) and show that the deterministic flip gives a biased answer. Fix it by treating
the flip as a proposal accepted with min(1, p(Fx)/p(x)), and show the bias disappears.

## What changed vs. the previous version
The flip is now a move with two modes in `common/sampler.py` (vectorised log-space sampler, same random walk as before):
- `det`: deterministic F after every 10th accepted step (the original);
- `mh`: F *proposed* and accepted with min(1, p(Fx)/p(x)), which is valid because F is a volume-preserving involution, so the
  proposal is symmetric. Two schedules: `accepted` (after every 10th accepted step, like the original) and
  `steps` (every 10th step, independent of acceptance, a fixed cycle of p-invariant kernels and hence provably correct).
The target supports unequal weights: p ∝ w₊ e^{−|x−a|²} + w₋ e^{−|x+a|²}.

## Parameters
δ = 0.5, n_flip = 10, flip F = negate (x₀, x₁). 200 chains × 50 000 steps, burn-in 2000, start +a, seed 9.
- Case 1: a = (4,4,1), equal weights. Exact ⟨x²⟩ = 33/3 + 1/2 = 11.5, ⟨x₂²⟩ = 1.5, ⟨x_i⟩ = 0, P(x₀>0) = 0.5.
- Case 2: a = (4,4,0), w = 0.8/0.2. Exact ⟨x²⟩ = 67/6, ⟨x₀⟩ = (0.8−0.2)·4 = 2.4, P(x₀>0) = 0.8.

## Results (`output.txt`, `plots/deviations.png`, `plots/trace_case1.png`)
**Case 1, a = (4,4,1):** F maps +a = (4,4,1) to (−4,−4,1), which is *not* −a = (−4,−4,−1).
| flip | ⟨x²⟩ (exact 11.5) | dev | ⟨x₀⟩ dev | P(x₀>0) | flip acceptance |
|---|---|---|---|---|---|
| none | 11.50397 ± 0.00462 | +0.86σ | +3116σ (stuck at +4) | 1.000 | — |
| **det** | **11.26706 ± 0.00557** | **−41.8σ** | −0.10σ | 0.500 | 1 |
| mh / accepted | 11.50198 ± 0.00467 | +0.42σ | +1.37σ | 0.502 | 0.154 |
| mh / steps | 11.50028 ± 0.00507 | +0.06σ | +0.97σ | 0.502 | 0.158 |
| det, full inversion x → −x | 11.49122 ± 0.00487 | −1.80σ | −0.33σ | 0.500 | 1 |

The deterministic flip lands the chain at (−4,−4,+1), one unit away from the −a peak in x₂. With δ = 0.5 that takes ~100 steps
to relax, but the next flip comes after ~14, so x₂ hovers around 0 instead of sitting at ±1 (trace plot). Then ⟨x₂²⟩ ≈ 0.8 instead of 1.5, and ⟨x²⟩ is
too low by 0.23. Note that the symmetric observables ⟨x₀⟩ and P(x₀>0) look perfect: **the bias shows up only in x₂²**.
The MH flip is correct, but accepts only 15% of the time: p(Fx)/p(x) ≈ e^{−|2a₂|²} = e^{−4} near the peak centre, plus the spread.
The *full inversion* x → −x is an exact symmetry again (it maps +a to −a for any a, as long as the weights are equal).
So the cheapest correct fix is the right reflection, not an accept/reject step.

**Case 2, weights 0.8/0.2:** F does map +a to −a, but p(Fx) ≠ p(x).
| flip | ⟨x²⟩ dev | ⟨x₀⟩ (exact 2.4) | P(x₀>0) (exact 0.8) | flip acceptance |
|---|---|---|---|---|
| none | +0.82σ | 3.9993 (+1246σ) | 1.000 | — |
| **det** | +0.07σ | **−0.0007 ± 0.0009 (−2814σ)** | **0.4999 (−3098σ)** | 1 |
| mh / accepted | +2.20σ | 2.4009 ± 0.0030 (+0.30σ) | 0.7998 (−0.48σ) | 0.400 |
| mh / steps | −0.68σ | 2.3996 ± 0.0026 (−0.16σ) | 0.8000 (+0.04σ) | 0.400 |

The deterministic flip forces a 50/50 occupancy whatever the weights. ⟨x²⟩ is blind to this (both peaks have the same x² distribution),
but ⟨x₀⟩ and the mode fraction are wrong by thousands of σ. With MH, flips from the light to the heavy peak are always accepted, and the reverse with
probability w₋/w₊ = 0.25, so the acceptance is 0.8·0.25 + 0.2·1 = 0.40, as observed, and the occupancy comes out at 0.800.

## Is the "accepted-steps" schedule exact for an MH flip?
Proposing the flip after every 10th *accepted* step makes the move depend on the acceptance history. That is not a fixed
composition of p-invariant kernels, so I could not show it is exact for an asymmetric p (for a symmetric p the deterministic
flip is fine by symmetry, see exp 03). `check_schedule.py` tests it at 10× the statistics (1000 chains × 10⁵ steps):
| case | schedule | ⟨x²⟩ dev | ⟨x₀⟩ dev | P(x₀>0) |
|---|---|---|---|---|
| 1 | accepted | −0.31σ | +0.50σ | 0.50020 ± 0.00057 |
| 1 | steps | +1.28σ | −0.37σ | 0.49985 ± 0.00053 |
| 2 | accepted | −1.09σ | +0.31σ | 0.80003 ± 0.00012 |
| 2 | steps | −0.33σ | +0.95σ | 0.80013 ± 0.00010 |
No bias is visible at the 10⁻⁴ level, so any effect of the schedule is tiny here. The step-count schedule is still the one to use,
because it is provably correct and costs nothing.

## What didn't work / issues
- The deterministic flip is silently wrong in both cases, and in case 1 only an observable that isn't symmetric under the flip
  (x₂²) reveals it. Checking ⟨x₀⟩ and the mode fraction alone would have missed it.
- Printing the deviation of P(x₀>0) for "no flip" divides by a zero error, giving `inf` and a RuntimeWarning (as in exp 03), and the bar is clipped in the plot.

## Conclusion
A deterministic move is valid only if it is an exact symmetry of p. With a[2] ≠ 0 the (x₀,x₁) flip gives ⟨x²⟩ −42σ off; with
unequal weights it gives ⟨x₀⟩ = 0 instead of 2.4. Accepting the flip with min(1, p(Fx)/p(x)) removes the bias in both cases (all
|dev| < 2.2σ), at the cost of a lower flip acceptance (15% and 40%). Where a different reflection *is* an exact symmetry
(x → −x for equal weights), use it instead.
