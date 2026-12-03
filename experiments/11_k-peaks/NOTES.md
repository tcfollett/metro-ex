# 11 — More peaks: "jump to another centre"

## Goal
K = 3–5 peaks, some with unequal weights. Replace the flip with a "jump to another centre" proposal accepted by the Metropolis rule, and compare with exact.

## What changed vs. the previous version
New move in `common/sampler.py` (`n_jump`): every 10th step, with k = the centre nearest to x, pick j uniformly among the
other K−1 centres and propose the translation x' = x + m_j − m_k. **The reverse move must exist**: from x' the sampler would
use the centre nearest to x', so the proposal is symmetric only if nearest(x') = j. Proposals with nearest(x') ≠ j are rejected,
and the rest are accepted with min(1, p(x')/p(x)). With q(x→x') = q(x'→x) = 1/(K−1) on the allowed set this is plain Metropolis,
so p is invariant. Random walk as before (log-space, uniform cube) but with **δ = 1.25** (exp 04 optimum).
Peak configurations are in `configs.py` (shared with exp 12/13). The "exact occupancy" is P(nearest centre = k) under p,
from 4·10⁶ iid samples (≈ w_k up to peak overlap).

## Parameters
d = 3, σ² = 1/2. 200 chains × 50 000 steps, burn-in 2000, start at centre 0, seed 11, n_jump = 10.
- K3: ring of radius 4 in the (x₀,x₁) plane, equal weights (min distance 6.9).
- K4: tetrahedron of radius 5, w = 0.4/0.3/0.2/0.1 (min distance 8.2).
- K5: 5 random centres in [−6,6]³ and Dirichlet weights (seed 11). Two centres are only 0.6 apart and form one merged peak.

## Results (`output.txt`, `plots/occupancy.png`)
| config | sampler | ⟨x²⟩ ± err | exact | dev | ⟨x_i⟩ dev (σ) | occupancy χ²/K | jump acc |
|---|---|---|---|---|---|---|---|
| K3 | plain Metropolis | 5.83155 ± 0.00196 | 5.83333 | −0.91 | (+20, −1.8, +1.0) | 808/3 | — |
| K3 | ±flip (x₀,x₁) det | 5.54297 ± 0.00241 | | **−120** | (−8, −0.2, 0.2) | 7.5/3 | — |
| K3 | **centre jumps** | 5.83337 ± 0.00122 | | **+0.03** | (−0.2, −1.5, 0.2) | 7.1/3 | 1.000 |
| K4 | plain Metropolis | 8.83336 ± 0.00239 | 8.83333 | +0.01 | (+2520, +87, +108) | 10²²/4 | — |
| K4 | ±flip det | 8.83498 ± 0.00242 | | +0.68 | (−856, −403, +330) | 5·10⁵/4 | — |
| K4 | **centre jumps** | 8.83547 ± 0.00175 | | **+1.22** | (1.2, −0.3, 0.3) | 1.7/4 | 0.667 |
| K5 | plain Metropolis | 14.880 ± 0.528 | 13.70846 | +2.22 | (−4.9, 1.0, 3.5) | 106/5 | — |
| K5 | ±flip det | 4.14674 ± 0.00420 | | **−2277** | (1334, 2846, −477) | 2·10⁹/5 | — |
| K5 | **centre jumps** | 13.71720 ± 0.01316 | | **+0.66** | (−0.5, −0.4, 0.5) | 1.1/5 | 0.666 |

- **Centre jumps are correct in every case**: ⟨x²⟩ within 1.2σ, all ⟨x_i⟩ within 1.5σ, and the occupancies match the weights,
  e.g. K4: 0.400/0.300/0.200/0.100 (exact 0.4002/0.2999/0.2000/0.0999).
- **The jump acceptance follows from the weights.** For equal weights every jump is accepted (the translation maps a peak exactly onto another),
  and for K4 it is $\sum_k w_k\frac{1}{K-1}\sum_{j\ne k}\min(1,w_j/w_k) = 0.667$, as measured. Unequal weights are handled by
  the accept/reject step, not by the proposal.
- **Plain Metropolis doesn't mix**: K4 spends 99.5% of the time at the starting centre, and K3 78% (a barrier of ≈ 12 at distance 6.9).
  ⟨x²⟩ is *still right* for K3 and K4, because all their centres have the same |m| (ring radius 4, tetrahedron radius 5), so every peak has the
  same ⟨|x|²⟩. The ⟨x_i⟩ are wrong by up to 2500σ. For K5 (centres at different |m|) ⟨x²⟩ also fails, with a huge, unreliable error bar
  (chains sit in different peaks).
- **The ±flip of (x₀, x₁) is simply wrong for K > 2**: it maps a centre onto a point that is not a centre (−120σ for K3, −2277σ for K5).

## What didn't work / issues
- First idea: propose x' = x + m_j − m_i for a uniformly random *ordered pair* (i, j), regardless of where x is. That is symmetric and valid,
  but most proposals start from the wrong centre and are rejected. Using the nearest centre needs the extra "nearest(x') = j" check;
  without it the move would not be reversible and would bias the result. Rejections from this rule are rare here, except between
  the two merged K5 centres.
- For overlapping centres (K5, 0.6 apart) "nearest centre" is not the same thing as "which peak the point came from", so the occupancies are
  compared with the exact Voronoi occupancy (0.177 for centre 1 instead of its weight 0.132).

## Conclusion
A Metropolis-accepted "jump to another centre" generalises the flip to any number of peaks and any weights. It needs the centres
but no symmetry, and gets every occupancy right. Without it the random walk cannot cross barriers of ≈ 12–17, and observables that
differ between peaks come out wrong by thousands of σ.
