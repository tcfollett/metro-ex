# 13 — Parallel tempering

## Goal
Replica exchange with temperatures p^(1/T), using no knowledge of the symmetry. Compare with the flip trick and plain Metropolis on hard
cases (large |a|, K peaks, asymmetric weights).

## What changed vs. the previous version
New sampler `pt.py` (NumPy, vectorised over independent PT ensembles): 10 replicas at temperatures geometric from T = 1 to 40.
Each does the usual log-space random walk on β·log p (β = 1/T) with step δ√T, since a tempered Gaussian peak is √T wider.
After every step, swaps between neighbours are proposed (even pairs on even steps, odd pairs on odd steps) and accepted with
min(1, exp((β_t − β_{t+1})(log p(x_{t+1}) − log p(x_t)))). Statistics come only from the T = 1 replica.
The comparison samplers come from `common/sampler.py` and get **the same number of log p evaluations**:
64 chains × 3·10⁵ steps vs 64 PT ensembles × 3·10⁴ steps × 10 replicas.

## Parameters
d = 3, δ = 1.25, all chains start at centre 0 (+a). PT: 64 ensembles × 30 000 steps (burn-in 2000), T_max = 40 (chosen once, without tuning,
so that the largest barrier, ≈ 72, becomes ≈ 2 at T_max). Others: 64 × 3·10⁵ (burn-in 2·10⁴). Seed 13.
Cases: two equal peaks with |a|² = 32 and 72; two peaks with weights 0.8/0.2; K4 tetrahedron (w .4/.3/.2/.1); K5 random (exp 11).

## Results (`output.txt`, `plots/occupancy_chi2.png`)
| case | sampler | ⟨x²⟩ ± err | exact | dev | ⟨x₀⟩ (exact) | occ. χ²/K | mode switches/chain |
|---|---|---|---|---|---|---|---|
| a=(4,4,0) | plain | 11.16754 ± 0.00200 | 11.16667 | +0.44 | +4.0002 (0) | 5·10¹⁷/2 | 0 |
| | ±flip det | 11.16532 ± 0.00228 | | −0.59 | −0.0001 ± 0.0012 | 1.7/2 | 12 285 |
| | **PT** | 11.17121 ± 0.00331 | | +1.37 | −0.006 ± 0.017 | 0.13/2 | 5 584 |
| a=(6,6,0) | plain | 24.50156 ± 0.00296 | 24.5 | +0.53 | +6.0002 (0) | 5·10¹⁷/2 | 0 |
| | ±flip det | 24.49829 ± 0.00342 | | −0.50 | −0.0004 ± 0.0018 | 1.7/2 | 12 285 |
| | **PT** | 24.48982 ± 0.00448 | | −2.27 | +0.009 ± 0.032 | 0.29/2 | 5 588 |
| w=0.8/0.2 | plain | 11.16754 ± 0.00200 | 11.16667 | +0.44 | +4.0002 (2.4) | 8·10¹⁶/2 | 0 |
| | ±flip det (wrong) | 11.16532 ± 0.00228 | | −0.59 | −0.0001 (2.4) −1981σ | 9·10⁶/2 | 12 285 |
| | ±flip MH | 11.16508 ± 0.00212 | | −0.75 | 2.4007 ± 0.0021 | 0.36/2 | 11 988 |
| | **PT** | 11.16399 ± 0.00338 | | −0.79 | 2.3965 ± 0.0115 | 0.26/2 | 3 762 |
| K4 | plain | 8.83421 ± 0.00180 | 8.83333 | +0.48 | 2.887 (1.155) +3101σ | 5·10¹⁶/4 | 4.6 |
| | centre jumps | 8.83249 ± 0.00148 | | −0.57 | 1.1542 ± 0.0020 | 4.5/4 | 12 002 |
| | **PT** | 8.83187 ± 0.00315 | | −0.46 | 1.1597 ± 0.0065 | 2.5/4 | 7 755 |
| K5 | plain | 14.838 ± 0.591 | 13.70846 | +1.91 | −2.449 ± 0.231 (−2.010) | 15/5 | 1 025 |
| | centre jumps | 13.70166 ± 0.00960 | | −0.71 | −2.0108 ± 0.0029 | 7.5/5 | 14 119 |
| | **PT** | 13.66180 ± 0.03393 | | −1.38 | −1.9986 ± 0.0098 | 6.0/5 | 9 699 |

- **PT is correct in every case** (|dev| ≤ 2.3σ, occupancy χ²/K ≈ 1) **without knowing the symmetry, the peak positions or the weights**.
  It handles unequal weights automatically, because the T = 1 replica samples p itself.
- Swap acceptance is 0.72–0.78 for all neighbour pairs. Each walker makes ≈ 220–270 round trips T = 1 → 40 → 1 per 30 000 steps.
  The deterministic even/odd swap schedule moves walkers almost ballistically along the ladder.
- **PT is the least efficient correct method at equal cost**: its ⟨x²⟩ error is 1.4–2× (two peaks) and 2–3.5× (K peaks) larger than with the flip
  or the centre jumps, and the ⟨x₀⟩ error is 5–18× larger. Only 1 of 10 replicas yields samples, and modes are visited ~2× less often.
  The problem-specific moves are better whenever they apply, but they need knowledge (an exact symmetry, or the centres) that PT doesn't.
- PT doesn't care about the barrier height in this range: |a|² = 32 and 72 give the same swap rates and mode switches, because T_max = 40
  brings both barriers to O(1). Plain Metropolis has no chance for either (0 switches; exp 10 predicts 10¹³+ steps for |a|² = 32).
- Curiosity: plain Metropolis gives *identical* numbers for "equal weights" and "0.8/0.2". With the same seed the chain never leaves +a, and
  near +a the two targets differ only by a constant factor, so the accept/reject decisions are identical. The same holds for the deterministic flip.

## What didn't work / issues
- The first run crashed: "plain Metropolis" was passed `None` instead of an empty dict of options (TypeError). Fixed (`**(kw or {})`) and rerun.
- The round-trip counter first looked impossibly high (159 per 2000 steps). It counts trips of all 10 walkers of an ensemble; the output now
  reports the count per walker.
- The temperature ladder was set once (geometric, 1…40, 10 rungs) and not tuned. A ladder with fewer, better-placed rungs would make PT
  cheaper; it wasn't pursued, since the point was a fair, knowledge-free comparison.
- The run took 5.5 min (under the 8-minute limit) while exp 10 used the other cores, so the wall-clock times in `output.txt` are inflated.

## Conclusion
Parallel tempering solves every hard case here (large separation, asymmetric weights, K peaks) with no problem-specific knowledge.
At the same cost, a move that uses an exact symmetry (flip, or MH-flip for unequal weights) or the known centres (centre jumps) is 2–4× more
precise. PT is the right tool when that knowledge is missing, and the flip is a very effective special case of the same idea.
