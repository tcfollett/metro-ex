# 01 — Baseline + diagnostics

## Goal
Rerun the original sampler unchanged and add diagnostics: deviation from the exact value in
units of the error bar, unbiased (ddof=1) error, `<x_0>`, `<|x|^2>`, fraction of time in each
mode (sign of `x[0]`), acceptance rate and wall time. Plus plots: trace, marginals, per-batch estimates.

## What changed vs. `baseline/metro.py`
- `prob()` and `metro()` are **unchanged**. Only the batch loop and printing were extended
  (`diff baseline/metro.py experiments/01_baseline/metro.py`).
- Per batch it also records `<x_0>`, `<|x|^2>`, the acceptance rate (returned before, but discarded) and the
  fraction of steps with `x[0] > 0`. Errors are the standard error of the 10 batch values with ddof=1.
- The original three output lines are still printed first, byte-for-byte the same values.
- `check_seeds.py` (extra): imports `prob`/`metro` from `metro.py` unchanged and repeats the experiment
  with other seeds and longer chains, to decide whether the deviation is a bias or a fluctuation.

## Parameters
| d | a | N (steps/batch) | delta | n_flip | x0 (start) | n_batches | seeds | burn-in |
|---|---|---|---|---|---|---|---|---|
| 3 | (4, 4, 0) | 1000 | 0.5 | 10 | a = (4, 4, 0) | 10 | 10..19 | none |

The proposal is uniform in the cube $[-\delta,\delta]^3$.

## Results (`output.txt`)
| quantity | estimate ± error (ddof=1) | exact | deviation |
|---|---|---|---|
| $\langle x^2\rangle$ | 11.4684 ± 0.1118 | 67/6 = 11.1667 | **+2.70σ** (ddof=0: ±0.1061, +2.84σ) |
| $\langle \lvert x\rvert^2\rangle$ | 34.4052 ± 0.3355 | 33.5 | +2.70σ (same numbers ×3) |
| $\langle x_0\rangle$ | +0.0197 ± 0.0300 | 0 | +0.66σ |
| fraction $x_0>0$ | 0.5018 ± 0.0037 | 0.5 | +0.49σ |
| acceptance rate | 0.7355 ± 0.0032 | — | — |
| wall time | 0.19 s | — | — |

The ddof change makes the error bar larger by $\sqrt{10/9} = 1.054$.

## Is the +2.7σ a bug or bad luck? (`output_check_seeds.txt`)
On a fair sampler, a 2.7σ deviation happens about 2% of the time (Student t with 9 dof, two-sided).
Since the baseline is the first thing we look at, it's worth checking:

- **50 independent repeats** of the identical 10-batch experiment (seed sets 10..19, 20..29, …, 500..509):
  deviations have mean +0.01, std 1.22, and only 1/50 (the baseline seeds) exceeds 2.7σ.
  The std of 1.22 is close to the Student-t value $\sqrt{9/7}=1.13$ expected when the error bar itself comes from
  only 10 batches (see `plots/check_seeds_deviations.png`).
- **Pooled 500 batches** (500 000 steps): $\langle x^2\rangle = 11.1821 \pm 0.0228$, +0.67σ.
- **Longer chains**, seeds 1000..1009: N=10⁴ gives 11.1826 ± 0.0421 (+0.38σ), N=10⁵ gives 11.1571 ± 0.0200 (−0.48σ).

So the sampler is unbiased at this precision. Seeds 10..19 with N=1000 happen to be a ~1-in-50 draw.

## Observations
- Mode balance is excellent: the flip every 10 accepted steps (about every 14 steps) makes $x_0$, $x_1$ square
  waves between ±4 (`plots/trace.png`). $\langle x_0\rangle$ and the mode fraction are within 1σ.
- The slow direction is $x_2$ (and the motion inside a mode in general): with $\delta=0.5$ it takes
  O(100) steps to wander across the peak width (trace, bottom panel). This is what limits the error on $\langle x^2\rangle$,
  not the mode hopping. To be quantified in experiments 4 and 6.
- Marginal histograms agree with the exact $\tfrac12\mathcal N(\pm a_i, \tfrac12)$ (`plots/marginals.png`).
- One batch of 1000 steps has a std of 0.51 on $\langle x^2\rangle$, so the 10-batch error of ±0.11 is about 1% relative.

## What didn't work / issues
- Nothing broke. The first suspicion (a 2.7σ bias) was ruled out with `check_seeds.py`, which shows it's a statistical fluctuation.
- Two things to note: the error bar from 10 batches is itself only ~±24% accurate (relative error $\approx 1/\sqrt{2(n-1)}$),
  and N=1000 per batch is short. Experiment 5 addresses both.

## Conclusion
The original sampler is correct. The baseline gives $\langle x^2\rangle = 11.47 \pm 0.11$ vs 11.167 (+2.7σ), a
statistical fluctuation of these particular seeds (500 pooled batches: +0.7σ). The flip mixes the modes well.
The diffusion within each mode is the bottleneck.
