# 10 — Peak separation without the flip

## Goal
Sweep |a| with the flip switched off, count mode crossings, and find where the plain random walk stops crossing.

## What changed vs. the previous version
n_flip = 0 (plain random-walk Metropolis), run with `impl/cpp`. To count *mode* crossings rather than jitter, a hysteresis counter
was added to all three implementations (verified: C++ = Rust bit for bit, all statistics unchanged; `impl/verify_output.txt`).
With $s = x\cdot a/|a|^2$ (s = +1 at +a, −1 at −a), a switch counts only when s goes from > +½ to < −½ or back.
The old "crossings" (sign changes of x₀) overcount massively near the saddle: at |a|² = 8 there were 1406 sign changes but only 15.5 mode switches per 10⁶ steps.

## Parameters
d = 3, a = |a|·(1,1,0)/√2 with |a| = 0.5 … 5 and √32 (the baseline), δ = 1.25 (optimal) and 0.5 (baseline), no flip,
64 chains × 10⁷ steps (6.4·10⁸ steps per point), seed 10, start +a.
Barrier: log p(±a) − log p(0) = |a|² − ln 2. The two peaks only become separate maxima for |a| > 1/√2 (2|a| > 2σ).

## Results (`output.txt`, `plots/separation.png`)
| \|a\| | \|a\|² | switches per 10⁶ steps (δ=1.25) | (δ=0.5) | frac(x₀>0) δ=1.25 | dev | frac δ=0.5 | dev |
|---|---|---|---|---|---|---|---|
| 1.0 | 1 | 41 200 | 11 900 | 0.5000 | +0.6 | 0.5001 | +0.7 |
| 2.0 | 4 | 3 590 | 674 | 0.5003 | +1.0 | 0.4991 | −1.2 |
| 3.0 | 9 | 61 | 6.9 | 0.5074 ± 0.0027 | +2.8 | 0.5058 ± 0.0092 | +0.6 |
| 3.5 | 12.25 | 4.0 | 0.29 | 0.5016 ± 0.0090 | +0.2 | 0.579 ± 0.031 | +2.5 |
| 4.0 | 16 | 0.14 | 0.008 | **0.693 ± 0.037** | **+5.2** | **0.961 ± 0.019** | **+24** |
| 4.5 | 20.25 | 0.0016 (1 switch in total) | 0 | 0.990 | +51 | 1.000 | ≫ |
| 5.0, √32 | 25, 32 | 0 | 0 | 1.000 | ≫ | 1.000 | ≫ |

⟨x²⟩ is correct at every |a| (|dev| ≤ 2.5σ). The answer is symmetric, so being stuck in one peak doesn't matter for it (exp 03).

- **Arrhenius law:** the switch rate falls as $e^{-\kappa|a|^2}$ with κ = 0.85 (δ = 1.25) and 0.94 (δ = 0.5), fitted for |a| ≥ 2. That's close to the
  expected κ = 1 from the barrier |a|² − ln 2. The remainder is the |a|-dependent prefactor; large steps "tunnel" a little across the
  saddle region, so κ is smaller for δ = 1.25.
- The **larger step size switches 5–30× more often** at the same |a|, but both rates fall by e⁻¹ per unit of |a|².
- **Where the random walk stops crossing** (expected < 1 switch, from the fit):
  for the baseline budget of 10 × 1000 steps, **|a| ≈ 2.5–2.9**; for this run's 6.4·10⁸ steps, |a| ≈ 4.2–4.6.
  In the run itself the last switches happen at |a| = 4.0 (δ = 0.5) and |a| = 4.5 (δ = 1.25, a single switch).
- **The baseline |a| = √32 is hopeless without the flip**: the extrapolated rate is 2·10⁻¹³ per step at δ = 1.25 (one switch per 5·10¹²
  steps ≈ 0.6 days of the 4-thread C++ sampler) and 3·10⁻¹⁵ at δ = 0.5 (≈ 44 days). The deterministic flip does it every 14 steps.
- Before the walk stops completely there is a regime (|a| ≈ 3.5–4) with only a handful of switches per chain. There the mode fraction is wrong
  by 2.5–24σ, and the error bars are themselves unreliable because each chain mean is dominated by one or two long sojourns.

## What didn't work / issues
- The first counter (sign changes of x₀) was useless for this purpose: near |a| ~ 1–3 it counts the jitter at the saddle, not real switches.
  That's why the hysteresis counter was added to all implementations.
- "dev" values like 10⁷σ for the mode fraction when no chain ever switches just mean "every chain at exactly 1.000, error 10⁻⁷". As in
  exp 03, the statistics say nothing useful when nothing moves.

## Conclusion
Without the flip the random walk crosses the barrier at a rate ∝ $e^{-0.85\ldots0.94\,|a|^2}$. With a realistic budget it stops crossing
at |a| ≈ 2.5–4.5, far below the baseline's √32 ≈ 5.66, where one crossing would take 10¹³–10¹⁵ steps. Any observable that tells the
modes apart is then wrong, with a misleadingly small error bar.
