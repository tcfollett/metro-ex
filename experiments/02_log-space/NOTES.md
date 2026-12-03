# 02 — Robustness: log-space acceptance

## Goal
Make the sampler robust when started far from the peaks: compute log p with `np.logaddexp`, accept if
$\log u < \Delta\log p$, and cache log p of the current point. Show the original breaks from a far start,
the log version doesn't, and study burn-in.

## What changed vs. `01_baseline/metro.py`
`diff ../01_baseline/metro.py metro.py` (14 lines):
- `prob(x)` → `log_prob(x) = logaddexp(-|x-a|², -|x+a|²)`
- `ratio = p(x')/p(x)` → `log_ratio = log p(x') - log p(x)`; accept if `log_ratio > 0` or `log(z) < log_ratio`
- `logp_cur` is cached and updated on acceptance. The flip doesn't change it, since $p(Fx)=p(x)$.
  That's one `log_prob` call per step instead of two.

`robustness.py` loads `metro()` from both versions unchanged and runs the far-start and burn-in study.
Part D uses the vectorised `common/sampler.py`, the same algorithm with 200 chains at once.

## Parameters
As in exp 01 (d=3, a=(4,4,0), N=1000, δ=0.5, n_flip=10, 10 batches, seeds 10..19), plus far starts
$x_0=(20,20,20)$ and $(c,c,c)$, burn-in ∈ {0, 50, 100, 200, 500}, δ ∈ {0.25, 0.5, 1, 2} for the burn-in time
(200 chains, seed 2, 3000 steps).

## Results
**Same start as before (x0 = a):** the log version reproduces exp 01 **to every printed digit**
(`<x^2> = 11.4684 ± 0.1118`, +2.70σ, acc 0.7355). $r>1 \iff \log r>0$ and $r>z \iff \log z<\log r$
use the same random numbers, so the chains are identical. Wall time dropped from 0.19 s to 0.14 s (cached log p).

**Far start x0 = (20,20,20)** (`output_robustness.txt`, part A): $\log p(x_0) = -912$, so $p(x_0)$ underflows to 0.
| version | `<x^2>` | acceptance | chains that moved | warnings |
|---|---|---|---|---|
| original | 400.0 (error 0) | 0.000 | 0/10 | 10 000 × "invalid value in scalar divide" |
| log-space, no burn-in | 49.8 ± 1.4 (+27σ) | 0.696 | 10/10 | 0 |
| log-space, burn-in 500 | 11.305 ± 0.141 (+0.98σ) | — | 10/10 | 0 |

**Why the original breaks:** `prob(x_cur) = 0`, and the proposal's `prob(x_next)` is usually 0 too, so `ratio = 0/0 = nan`.
Both `nan > 1` and `nan > z` are False, so every proposal is rejected forever. The chain sits at the start,
and the "estimate" is 400 with a zero error bar, a confidently wrong answer.
The threshold (part B, start $(c,c,c)$) is where exp() underflows, $\log p \approx -745$ (smallest subnormal):
works up to c = 18 (log p = −716), still limps along at c = 18.5 (log p = −763; slightly lower acceptance than the
log version, because occasionally a proposal lands back in the representable range and `p'/0 = inf` is accepted),
and is dead for c ≥ 19.

**Burn-in** (part C, log-space, δ=0.5, N=1000 kept steps): the transient is a large positive bias.
| discarded | `<x^2>` | dev |
|---|---|---|
| 0 | 49.81 ± 1.43 | +27.1σ |
| 50 | 33.41 ± 1.32 | +16.8σ |
| 100 | 22.32 ± 1.03 | +10.8σ |
| 200 | 12.65 ± 0.33 | +4.5σ |
| 500 | 11.30 ± 0.14 | +1.0σ |

**Burn-in time vs δ** (part D, steps until log p first exceeds the 1% equilibrium quantile −5.67):
| δ | median | 90% | max |
|---|---|---|---|
| 0.25 | 535 | 589 | 678 |
| 0.5 | 253 | 291 | 317 |
| 1.0 | 127 | 150 | 173 |
| 2.0 | 68 | 85 | 110 |

Far from the peaks the chain drifts deterministically downhill: nearly every step that goes down is accepted, so
progress is proportional to δ and the burn-in time scales as **1/δ**. After that it equilibrates within a few autocorrelation times
(`plots/burnin.png`, `plots/burnin_traces.png`).

## What didn't work / issues
- The original from a far start fails silently apart from RuntimeWarnings: zero acceptance and a zero error bar.
  An acceptance rate of 0 is the tell-tale sign, which is why every run now records it.
- Even with log-space, a far start without burn-in is badly biased (+27σ). The error bar does not catch this either:
  all 10 batches share the same transient. Log-space fixes *robustness*, not *burn-in*.

## Conclusion
Log-space acceptance is strictly better: bit-identical chains where the original works, ~30% faster from caching log p,
and it never gets stuck from far away. Starting at a mode (as the baseline does) needs no burn-in. A far start needs
≳ 2× the arrival time (≈500 steps at δ = 0.5) discarded.
