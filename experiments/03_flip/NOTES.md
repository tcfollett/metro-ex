# 03 — Flip on vs. off, n_flip sweep

## Goal
Show that $\langle x^2\rangle$ doesn't need the flip ($x^2$ is symmetric under $x\to -x$), but $\langle x_0\rangle$
is badly wrong without it (the chain is stuck at ≈ ±4). Sweep n_flip.

## What changed vs. `02_log-space/metro.py`
One line: `n_flip` is read from the command line (`python metro.py 0` = no flip, default 10).
The original code already treated `n_flip = 0` as "no flip" (`if accepted and n_flip and ...`).
`sweep.py` reuses `metro()` unchanged. `sweep_many.py` repeats the sweep with 200 chains using `common/sampler.py`
(same algorithm, vectorised).

## Parameters
d=3, a=(4,4,0), δ=0.5. `metro.py`: N=1000, 10 batches, seeds 10..19, start +a.
`sweep.py`: N=20000, 10 batches, seeds 10..19; random start signs from seed 99.
`sweep_many.py`: 200 chains × 20000 steps, seed 3; random start signs from seed 99 (99 at +a, 101 at −a).

## Results
**On vs. off** (`output_flip_off.txt`, `output_flip_on.txt`; N=1000, 10 batches, start +a):
| | `<x^2>` | dev | `<x_0>` | dev | frac(x0>0) | acc |
|---|---|---|---|---|---|---|
| flip every 10 | 11.4684 ± 0.1118 | +2.70σ | +0.020 ± 0.030 | +0.66σ | 0.502 | 0.736 |
| no flip | 11.1684 ± 0.1467 | **+0.01σ** | **+3.975 ± 0.037** | **+107σ** | 1.000 | 0.731 |

Without the flip the chain never leaves the +a peak, so $\langle x_0\rangle \approx a_0 = 4$ with a *small* error bar.
All batches agree on the wrong answer, so the error bar gives no warning. $\langle x^2\rangle$ is still right,
because $p(x)$ restricted to one peak has the same $x^2$ distribution as the full mixture.

With random starts (each batch at +a or −a; here 9 vs 1) the batches disagree: $\langle x_0\rangle = 3.2 \pm 0.8$
(+3.9σ), per-batch values ±4. The error bar becomes large but is still meaningless, because the batch values are bimodal.

**n_flip sweep, 200 chains** (`output_sweep_many.txt`, `plots/nflip_sweep_200chains.png`):
- The **error on `<x^2>` is independent of n_flip**: 0.0077–0.0086 for every n_flip, and 0.0077 with no flip at all.
  The flip only changes the sign of $x_0, x_1$, which $x^2$ doesn't see. Its error is set by the slow within-peak
  diffusion (exp 04, 06).
- **`<x_0>` is biased for large n_flip when every chain starts at +a**: +0.018 (7.8σ) at n_flip=100,
  +0.197 (72σ) at 1000, +1.28 at 5000, +4.0 without the flip.
- **With random start signs the bias disappears** (all |dev| ≤ 2.7σ). The price is a larger error on $\langle x_0\rangle$
  when n_flip is large: 0.014 at n_flip=1000, 0.28 with no flip.

## Something unexpected: a finite-run bias from the deterministic flip schedule
This bias is **not** a failure of the flip move, which is exact. It comes from the deterministic schedule plus the common start.
Every chain spends its first n_flip accepted steps (≈ n_flip/0.735 steps) at +a, then alternates. Over N steps that gives
$N\cdot 0.735/n_\text{flip}$ segments, and if the count is odd, +a gets one extra segment in *every* chain.
For n_flip = 1000 and N = 20000: segments of 1360 steps, 14.7 of them, so the time at +a is 7.7 × 1360 = 10 470 steps vs 9520,
frac = 0.5235, and $\langle x_0\rangle \approx 4 \cdot (0.5235 - 0.4765) = 0.19$. The measured value is 0.197.
The bias is ∝ n_flip/N and vanishes as N → ∞. The batch error bar can't see it, because every batch has the same bias.
The same effect explains the 10-batch sweep (`output_sweep.txt`): +5.8σ at n_flip=500, +18.5σ at 1000.
**Fixes:** random start sign, a flip schedule that is random (or by step count, independent of the start), or N ≫ n_flip.
With the baseline n_flip=10 the effect is ≲ 0.002 and invisible.

## What didn't work / issues
- `metro.py 0` prints `dev +inf sigma` and a numpy divide-by-zero RuntimeWarning for the mode fraction, because
  every batch has frac = 1.000 exactly and the error is 0. Left as is: it's the correct and informative outcome. A
  zero-variance observable is a symptom of a non-mixing chain, not something to hide.
- The 10-batch sweep (`output_sweep.txt`) gives noisy `<x^2>` errors (0.013–0.044, with the error-of-the-error ~24%), too noisy
  to see the (absent) trend. That's why the sweep was repeated with 200 chains.

## Conclusion
Flip off: $\langle x^2\rangle$ is unaffected (+0.01σ), $\langle x_0\rangle = 3.97$ is wrong by 107σ with a tiny error bar.
The flip doesn't reduce the $x^2$ error at all; it's needed only for sign-sensitive observables. With a deterministic flip
schedule and a common start, keep n_flip ≪ N (or randomise the start) to avoid an O(n_flip/N) bias in $\langle x_0\rangle$.
