# Log

Chronological diary of everything tried, including failures and dead ends.

## 2026-12-03 — repo setup

- Created the repo structure (`baseline/`, `common/`, `experiments/`, `impl/`, `benchmarks/`),
  `.gitignore`, `requirements.txt` (numpy, matplotlib, scipy) and `PROMPT.md` (the original brief).
- README: target distribution and derivation of the exact values ($\langle x^2\rangle = 67/6$ for the baseline).
- Environment: 4 vCPUs, Python 3.13, numpy 2.5.3, matplotlib 3.11.2, scipy 1.18.1, g++, cmake, cargo available.

## 2026-12-03 — baseline added

- Original code (`metro_overrelx.py`) copied unchanged to `baseline/metro.py`; earlier code and notes put in `history/`.
- Observations from reading it (not changed in the baseline):
  - proposal is `x + (2r-1)*delta`, i.e. uniform in the cube $[-\delta,\delta]^d$ (side $2\delta$);
  - `N = 1000` steps per batch, 10 batches with seeds 10..19, start at `x0 = a` (no burn-in);
  - the module-level `rng = default_rng(10)` is never used: `metro()` reads the global `rng`, which the batch loop
    replaces with `default_rng(10+b)` before each chain;
  - the acceptance rate is returned but not printed; the error uses `std()` with ddof=0;
  - `ratio = prob_next/prob_cur` with no log: fine near the peaks, divides 0/0 far away (that's experiment 2).
- Rerun: `<x^2> = 11.4684 ± 0.1061` vs exact 67/6 = 11.1667, i.e. **+2.84σ**. Suspicious; investigated in exp 01.

## 2026-12-03 — exp 01: baseline + diagnostics

- Added diagnostics around the unchanged `metro()` (mode fraction, `<x_0>`, `<|x|^2>`, acceptance, ddof=1, deviation in σ, plots).
- Result: `<x^2> = 11.4684 ± 0.1118` (ddof=1), exact 11.1667, **+2.70σ**. Acceptance 0.736, mode fraction 0.502 ± 0.004, `<x_0> = 0.02 ± 0.03`.
- The +2.7σ looked like a possible bias. Checked rather than assumed (`check_seeds.py`): across 50 independent seed sets the deviation has
  mean +0.01 and std 1.22 (≈ Student t with 9 dof); 500 pooled batches give +0.67σ; N=10⁵ gives −0.48σ.
  **Conclusion: a fluctuation, not a bug.** Seeds 10..19 are a ~1-in-50 draw.
- Seen in the trace: the flip mixes the modes fast, while the within-mode motion (esp. `x_2`) is slow at δ=0.5.

## 2026-12-03 — common helpers

- `common/exact.py` (mixture moments, iid variance of q = |x|²/d, mode fraction), `common/stats.py` (ddof=1 errors,
  ACF/τ_int with Sokal window, ESS, batch errors, Flyvbjerg–Petersen blocking with Jonsson's automatic rule, R-hat),
  `common/sampler.py` (vectorised log-space sampler for general mixtures: uniform/gauss proposals, det/MH flips, centre jumps),
  `common/plotting.py` (shared style, fixed colour order).
- Sanity check of `common/sampler.py`: 100 chains × 10⁴ steps → 11.1747 ± 0.0148 (+0.54σ), acc 0.735.

## 2026-12-03 — exp 02: log-space robustness

- Log-space version reproduces exp 01 bit-for-bit at x0 = a (same random stream), 30% faster.
- Original from (20,20,20): p underflows to 0, ratio = 0/0 = nan, **0 acceptances**, `<x^2> = 400` with zero error. Breaks at log p ≲ −745 (c ≥ 19 for start (c,c,c)).
- Log version moves fine but needs burn-in: without it +27σ; 500 steps discarded → +1.0σ. Burn-in time ∝ 1/δ (≈250 steps at δ = 0.5).

## 2026-12-03 — exp 03: flip on/off, n_flip sweep

- No flip: `<x^2> = 11.168 ± 0.147` (+0.01σ) but `<x_0> = +3.975 ± 0.037` (+107σ), frac(x0>0) = 1.000. The error bar is tiny and wrong.
- Issue noted: with zero spread the mode-fraction deviation prints `+inf` plus a divide-by-zero warning. Kept, since it's informative.
- n_flip sweep (10 batches) was too noisy for the `<x^2>` error → repeated with 200 chains: the `<x^2>` error is flat (~0.0078) for every n_flip, including off.
- **Surprise:** `<x_0>` becomes biased for large n_flip (+72σ at n_flip=1000, N=20000) when all chains start at +a. Cause: the
  deterministic schedule gives every chain the same extra segment at +a (odd number of segments). Predicted 0.19, measured 0.197.
  Random start signs remove it. Not a flaw of the flip move itself, but a finite-N artefact the error bar can't see.

## 2026-12-03 — optimized implementations + benchmarks

- `impl/cpp` (OpenMP, xoshiro256++), `impl/rust` (std only, same RNG and seeding), `impl/numpy_vec`; common CLI and output.
  τ is estimated from the spread of chain means, so nothing is stored.
- Rust compiler warning "value assigned to `xa` is never read": correct, since the flip updated a cached `x·a` that is recomputed
  every step anyway. Removed in both (results unchanged).
- First Rust output printed `7.7e7` vs C++ `7.7e+07`. Added C-style formatting so the outputs are diffable.
- `impl/verify.py`: 4 setups, all within 3σ; **C++ and Rust bit-identical** in all of them.
- Benchmarks (4 vCPU Xeon @ 2.1 GHz): Python loop 4.4e4 steps/s; numpy_vec 1.4e6 (64 chains) – 1.1e7 (8192 chains);
  C++ 2.3e7 (1 thr) → 9.3e7 (4 thr, efficiency 1.00); Rust 2.0e7 → 7.3e7 (0.90). τ_ref = 15.7 ± 1.0.
  Rust is ~12% slower than C++ single-threaded (probably bounds checks in the inner loop; not chased further).

## 2026-12-03 — exp 04: step-size sweep (C++)

- 19 values δ = 0.05…5, 256 chains × 10⁶ steps each (100 s total). All `<x^2>` within 1.7σ of exact.
- Optimum τ ≈ 5 at δ ≈ 1.25–2 (acceptance 0.2–0.4); baseline δ = 0.5 (acc 0.74) has τ ≈ 16, so it's **3× less efficient**.
- τ ∝ 1/δ² for small δ (diffusion), ∝ 1/acc for large δ. τ(x_0) < 1/2 for δ ≲ 1: the flip makes x_0 antithetic.
- Suspicious τ at δ = 0.3 (50 vs trend ~37). Rechecked with 1024 chains, 2 seeds → 37–41: an estimator fluctuation
  (points correlated across δ by the shared seed). Full-ACF cross-check agrees within 1.7σ.

## 2026-12-03 — exp 05: run length and batches (C++, replicas)

- Meta-experiment: the baseline "10 batches" procedure repeated 100–2000 times to compare true vs estimated errors.
- True error ∝ N^−0.500 (10³…10⁶); error·√N = 4.79 vs theory √(2τ Var/10) = 4.78.
- At a fixed budget the true error doesn't depend on n_b. The scatter of the error bar is 1/√(2(n_b−1)), and deviations are Student-t:
  P(|dev|>3) = 23% for 2 batches, 10% for 3, 1.3% for 10.

## 2026-12-03 — exp 06: error analysis

- Stored 10 × 2¹⁷ steps; true errors from 1024 C++ chains. τ(x²) = 16.6, ESS 3%. Naive error 5.8× too small;
  blocking 0.96, τ-corrected 1.02, batch means 0.94 × true.
- **Failure found:** the ACF/Sokal τ of x₀ with the flip is 1.83 → error 2.9× too large. The ACF oscillates (flip period ~28 steps);
  the window stops at W = 11. Summing to W ≳ 500 gives 0.22–0.24 (= true). Blocking is right. Documented, code kept.
- R-hat: without the flip, R-hat(x₀) = 6.1 with dispersed starts, but **1.000 with all chains at +a** (false convergence).

## 2026-12-03 — exp 07: dimension (C++)

- Flip generalised to "negate all components with a_i ≠ 0" (= original for a=(4,4,0,…); full inversion for a_i = 4).
- 42 runs all correct (χ²/ndf 1.26). One 3.1σ mode fraction (A, d=10) rechecked with 3 seeds → fluctuation.
- δ ∝ 1/√d: acceptance constant, τ ∝ d (≈1.8 d at acc 0.4). Fixed δ = 0.5: acceptance 0.86 → 0.15; it crosses the optimum around d ≈ 30–50.
- Variant B (a_i = 4): relative error ~ independent of d, since Var(q) ∝ 1/d cancels τ ∝ d. The flip mixes modes 56 apart at d=50.

## 2026-12-03 — WIP checkpoint

- Committed in-progress scripts for exp 08–13 (no results yet, except exp 12, which ran) and a not-yet-verified change to all three
  implementations: a hysteresis "mode switches" counter (x·a/|a|² crossing ∓1/2) needed for exp 10. Verified before use (see exp 10).

## 2026-12-03 — exp 09: breaking the flip

- a = (4,4,1): deterministic (x₀,x₁) flip gives `<x^2> = 11.267` vs 11.5 (**−42σ**); ⟨x₀⟩ and the mode fraction look perfect, and only x₂² shows the bias.
  MH flip (acc 15%) is correct; the full inversion x → −x (an exact symmetry) is also correct, with acc 100%.
- w = 0.8/0.2: deterministic flip forces 50/50 → ⟨x₀⟩ = 0 instead of 2.4 (−2800σ). MH flip: acc 0.40 (= 0.8·0.25 + 0.2), occupancy 0.800.
- Open question tested: is the MH flip on the "every 10th accepted step" schedule exact? No bias at 10× statistics (P(x₀>0) ± 1e-4).
  The step-count schedule is used/recommended anyway, since it's provably correct.

## 2026-12-03 — exp 08: proposal shape (C++)

- Matched acceptance (bisection): τ_g/τ_u = 1.09, 1.15, 1.09, 1.02, 0.89 at acc 0.25…0.74, weighted mean 1.03 ± 0.04. No real difference;
  the uniform cube is maybe ~9% better near the optimum (1.8σ).
- Suspected a correlated-chain/seeding problem (two τ outliers now). Tested 40 seeds: τ scatter 9.8% vs 8.9% expected, mean matches the ACF. Not a bug.
- Rebuilt the C++/Rust binaries with the mode-switch counter after exp 08 finished; `impl/verify.py` passes, results identical to before, C++ = Rust.

## 2026-12-03 — exp 11: K peaks with centre jumps

- K3 ring / K4 tetrahedron (w .4/.3/.2/.1) / K5 random: centre jumps correct everywhere (|dev| ≤ 1.2σ, occupancy χ²/K ≤ 2.4), jump acc 1.0 / 0.667 / 0.666.
- Plain Metropolis stuck (K4: 99.5% at start); ⟨x²⟩ still right for K3/K4 only because all centres have equal |m|. The ±flip is wrong (−120σ, −2277σ).
- Design point: the nearest-centre jump needs the "nearest(x') = j" check to stay reversible.

## 2026-12-03 — exp 12: iid reference

- iid sampling: 11.15977 ± 0.02253 (−0.31σ) for 10 × 1000 samples, error ≈ 0.027 vs 0.149 for the MCMC baseline → 2τ = 30 (τ = 15.2).
- Exact iid variance Var(|x|²/d) = 7.278 confirmed (true errors match the formula). K-peak references for exp 11/13.

## 2026-12-03 — exp 10: separation without the flip (C++)

- Rate of mode switches ∝ exp(−0.85|a|²) (δ = 1.25), exp(−0.94|a|²) (δ = 0.5); expected ≈ exp(−(|a|² − ln 2)).
- The random walk stops crossing at |a| ≈ 2.5–2.9 for 10⁴ steps and ≈ 4.2–4.6 for 6.4·10⁸ steps; baseline |a|² = 32 would need 10¹³–10¹⁵ steps per crossing.
- ⟨x²⟩ correct everywhere; the mode fraction is wrong by 5–24σ at |a| = 4 and fully stuck above 4.5.
- Note: exp 12's files all went into the WIP checkpoint commit (its NOTES were already written then), so there's no separate exp 12 commit.

## 2026-12-03 — exp 13: parallel tempering

- First run crashed (`None` passed as kwargs) → fixed and rerun. Round-trip counter clarified (per walker).
- PT (10 temps 1…40, ladder not tuned) correct on all 5 hard cases with no knowledge of the symmetry; swap acc 0.72–0.78.
- At equal log p evaluations the flip / MH flip / centre jumps are 1.4–3.5× more precise on ⟨x²⟩ and 5–18× on ⟨x₀⟩.

## Report and conclusions

- Wrote `report/report.tex`, a 12-page PDF compiled with pdflatex (TeX Live installed via apt). It covers the derivation, implementations and benchmarks, one section per experiment with key tables and plots, the summary table, conclusions and reproduction steps. Plots are included directly from `experiments/*/plots/`.
- Every number in the report was cross-checked against the `output*.txt`/`NOTES.md` files.
  One fix came out of this: the equal-cost precision gain of the symmetry and centre-jump moves over PT was first written as "2–4×". The data gives 1.4–3.5× on ⟨x²⟩.
- README: added the Conclusions section, a link to the PDF and the rebuild command.
