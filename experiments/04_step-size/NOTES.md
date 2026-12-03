# 04 — Step size

## Goal
Sweep δ from 0.05 to 5. Plot the acceptance rate, the error bar and the autocorrelation time vs δ, and find the optimum.

## What changed vs. the previous version
Nothing in the algorithm. This is the log-space sampler of exp 02/03 (n_flip=10), run with the verified C++
implementation (`impl/cpp`, bit-identical to Rust, checked against exact in `impl/verify_output.txt`).
The Python loop would need ~100 min for this sweep; C++ needs 100 s.
`metro.py` is the driver (calls `impl/cpp` via `common/fast.py`).

## Parameters
d=3, a=(4,4,0), n_flip=10, start a, no burn-in, uniform proposal in $[-\delta,\delta]^3$;
19 values of δ; 256 chains × 10⁶ steps each, seed 4, 4 threads. τ of $x^2$ comes from the spread of the 256 chain means
(relative error ≈ $\sqrt{2/255}$ = 9%). τ of $x_0$ likewise, with the exact $\mathrm{Var}(x_0) = 16.5$.
Cross-check: τ from the full autocorrelation function (Sokal window, `common/stats.py`) with the Python sampler,
32 chains × 10⁵ steps, seed 5, for δ = 0.2, 0.5, 1.5.

## Results (`output.txt`, `plots/delta_sweep.png`)
| δ | acc | `<x^2>` dev | τ($x^2$) | τ($x_0$) | error for 10×1000 steps |
|---|---|---|---|---|---|
| 0.05 | 0.973 | −1.35σ | 1287 ± 114 | 0.01 | 1.36 |
| 0.1 | 0.946 | +1.19σ | 346 ± 31 | 0.03 | 0.71 |
| 0.2 | 0.892 | +0.82σ | 78 ± 7 | 0.06 | 0.34 |
| **0.5 (baseline)** | **0.735** | +0.72σ | **14.5 ± 1.3** | 0.22 | **0.145** |
| 1.0 | 0.505 | +0.09σ | 6.1 ± 0.5 | 0.58 | 0.094 |
| **1.25** | **0.410** | −0.71σ | **5.05 ± 0.45** | 0.82 | **0.086** |
| 1.5 | 0.329 | −1.13σ | 5.2 ± 0.5 | 1.2 | 0.087 |
| 2.0 | 0.207 | +0.64σ | 5.4 ± 0.5 | 3.2 | 0.089 |
| 3.0 | 0.082 | −0.66σ | 10.7 ± 1.0 | 12.1 | 0.125 |
| 5.0 | 0.019 | −1.01σ | 48 ± 4 | 51 | 0.265 |

All 19 runs agree with 67/6 (|dev| ≤ 1.7σ, χ²-consistent).

- **Optimum:** a broad minimum of τ ≈ 5 for **δ ≈ 1.25–2 (acceptance 0.2–0.4)**. That's 3× smaller than the baseline
  (δ = 0.5, acc 0.74, τ = 14.5), so the same error bar needs **3× fewer steps**, or the error is 1.7× smaller at fixed N.
  For comparison, the textbook optimum for a Gaussian random walk on a Gaussian target is
  $s = 2.38\sigma/\sqrt d$. With σ = 0.707 and d = 3 that's a per-component std of 0.97, i.e. δ = √3 · 0.97 ≈ 1.7 for the uniform cube, and acceptance ≈ 0.3.
- **Small δ is diffusive:** τ ∝ 1/δ². τ·δ² ≈ 3.1–3.9 for δ ≤ 0.6 (sweep 3.1–3.6; the 1024-chain rechecks give 3.4–3.9). The chain needs ~(σ/δ)² steps to cross a peak.
- **Large δ means few acceptances:** τ ∝ 1/acc. Almost every proposal lands outside the peak.
- **τ of $x_0$ is below 1/2 for δ ≲ 1:** the variance of the chain mean of $x_0$ is *smaller* than for independent samples.
  The flip every 10 accepted steps makes $x_0$ strongly anti-correlated (+4, −4, +4, …), like antithetic sampling.
  As acceptance drops, flips get rare and τ($x_0$) grows to τ($x^2$) at δ ≳ 3.
- Cross-check, full ACF vs chain-mean τ: 80.8 ± 1.8 vs 77.5 ± 6.9 (δ=0.2), 16.7 ± 0.2 vs 14.5 ± 1.3 (δ=0.5),
  4.72 ± 0.03 vs 5.21 ± 0.46 (δ=1.5). They agree within ≤1.7σ. The chain-mean estimator is valid, just noisier.
  `plots/acf_delta0.5.png` shows the ACF at the baseline: it falls to ~0 by lag ~80.

## What didn't work / issues
- **A suspicious point** (and a lesson about the sweep's τ errors): the sweep gave τ = 50.4 ± 4.5 at δ = 0.3 (τδ² = 4.5, against ≈ 3.3 for the neighbours) and 25.2 at δ = 0.4.
  Rechecked with 1024 chains and two other seeds (`output_recheck.txt`): δ=0.3 gives 40.6 ± 1.8 and 37.4 ± 1.7,
  δ=0.4 gives 24.2 and 24.4, δ=0.2 gives 86.7 and 88.6 (sweep: 77.5 ± 6.9, so −1.4σ low), δ=0.5 gives 16.0 ± 0.7 and 16.9 ± 0.8 (sweep 14.5 ± 1.3; full ACF 16.7). So δ=0.3 was a ~2.5σ upward fluctuation of the τ *estimate* (it used the same seed for all δ, so the
  sweep's points are not independent either). No change to the code. The 256-chain τ values are good to ~10% each, but they are correlated across δ
  (common random numbers), so the curve can wiggle by a couple of σ. The best baseline value is τ(δ=0.5) ≈ 16.4.
- The first run of the script hit the 2-minute tool-call timeout and finished in the background. No effect on the results.

## Conclusion
The baseline δ = 0.5 (acceptance 74%) is too timid: **δ ≈ 1.25–1.75 (acceptance 30–40%) cuts τ from 14.5 to ≈ 5**,
a 3× gain in efficiency for free (≈3.2× using the recheck value τ ≈ 16.4 at δ = 0.5). The minimum is flat, so anything with acceptance 0.2–0.45 is within ~10% of optimal.
