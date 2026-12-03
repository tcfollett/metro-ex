# Metropolis MCMC on a two-peak Gaussian mixture

A series of reproducible experiments on a simple Metropolis sampler, plus optimized
NumPy / C++ / Rust implementations. The original brief is in [`PROMPT.md`](PROMPT.md);
the day-by-day diary (including failures) is in [`LOG.md`](LOG.md).
A 12-page LaTeX report with all results, tables and plots is in
[`report/report.pdf`](report/report.pdf) (source `report/report.tex`).

## Layout

| Path | Contents |
|---|---|
| `baseline/metro.py` | the original code, unchanged |
| `experiments/NN_name/` | one folder per experiment: `metro.py` (exact code run), `output.txt`, `plots/`, `NOTES.md` |
| `common/` | shared helpers (exact values, autocorrelation/ESS, blocking, plotting) |
| `impl/` | optimized samplers: `numpy_vec/`, `cpp/`, `rust/` |
| `benchmarks/` | speed comparisons and thread scaling |
| `report/` | LaTeX report (`report.tex`, compiled `report.pdf`) |

## Target distribution

$$
p(\mathbf{x}) \propto e^{-|\mathbf{x}-\mathbf{a}|^2} + e^{-|\mathbf{x}+\mathbf{a}|^2},
\qquad \mathbf{x}\in\mathbb{R}^d,
$$

with baseline $d=3$, $\mathbf{a}=(4,4,0)$.

**Sampler.** Random-walk Metropolis with a uniform proposal
$\mathbf{x}' = \mathbf{x} + \delta\,(2\mathbf{r}-1)$, $r_i\sim U(0,1)$, i.e. uniform in the cube $[-\delta,\delta]^d$, accepted with probability $\min(1, p(\mathbf{x}')/p(\mathbf{x}))$.
Every `n_flip` accepted steps a deterministic "flip" $x_0\to -x_0,\ x_1\to -x_1$ is applied.
That map $F$ is an involution that preserves volume and, because $a_2=0$ and the two peaks
have equal weight, satisfies $p(F\mathbf{x}) = p(\mathbf{x})$. So it leaves $p$ invariant and lets
the chain hop between the modes at $\pm\mathbf{a}$, which are otherwise separated by a barrier of
height $\sim e^{-|\mathbf{a}|^2} = e^{-32}$.

## Exact results

**Single Gaussian.** A peak $e^{-\beta|\mathbf{x}-\mathbf{m}|^2}$ is a normal density
$\mathcal{N}(\mathbf{m}, \sigma^2 I)$ with
$$
\beta = \frac{1}{2\sigma^2} \;\Longrightarrow\; \sigma^2 = \frac{1}{2\beta},
$$
so for $\beta = 1$, $\sigma^2 = \tfrac12$. Each component is independent, with
$\langle x_i\rangle = m_i$ and $\langle x_i^2\rangle = \operatorname{Var}(x_i) + m_i^2 = \sigma^2 + m_i^2$.

**Mixture of $K$ peaks.** For
$p(\mathbf{x}) = \sum_k w_k\, \mathcal{N}(\mathbf{x};\mathbf{m}_k,\sigma^2 I)$ with $\sum_k w_k = 1$,
the expectation of any $f$ is the weighted sum of the per-peak expectations
(linearity of the integral). All peaks have the same width, so all have the same normalization
$(\pi/\beta)^{d/2}$, and the unnormalized weights in front of the exponentials are the true mixture weights. Hence
$$
\langle x_i\rangle = \sum_k w_k\, m_{k,i},
\qquad
\langle x_i^2\rangle = \sigma^2 + \sum_k w_k\, m_{k,i}^2 .
$$

**Two equal peaks at $\pm\mathbf{a}$** ($w_\pm = \tfrac12$, $\sigma^2=\tfrac12$):
$$
\langle x_i\rangle = 0,\qquad
\langle x_i^2\rangle = a_i^2 + \tfrac12,\qquad
\langle |\mathbf{x}|^2\rangle = |\mathbf{a}|^2 + \tfrac d2,
$$
and the quantity the code estimates, `(seq**2).mean()`, averages over steps **and** components:
$$
\langle x^2\rangle \equiv \frac1d\sum_i \langle x_i^2\rangle = \frac{|\mathbf{a}|^2}{d} + \frac12 .
$$

Baseline ($d=3$, $\mathbf{a}=(4,4,0)$, $|\mathbf{a}|^2=32$):

| quantity | exact |
|---|---|
| $\langle x^2\rangle$ | $32/3 + 1/2 = 67/6 \approx 11.1667$ |
| $\langle \lvert\mathbf{x}\rvert^2\rangle$ | $32 + 3/2 = 33.5$ |
| $\langle x_0\rangle$ | $0$ |
| fraction of time with $x_0>0$ | $1/2$ (up to the $\approx 10^{-15}$ mass of each peak on the wrong side of $x_0=0$) |

Every result in this repo is reported as an estimate $\pm$ error, together with the deviation
$(\text{estimate}-\text{exact})/\text{error}$ in units of the error bar.

## Results summary

_(errors with ddof=1; deviation = (estimate − exact)/error; details in each experiment's `NOTES.md`)_

| # | experiment | key parameters | $\langle x^2\rangle$ ± err | exact | dev (σ) | acc. rate | takeaway |
|---|---|---|---|---|---|---|---|
| 01 | baseline + diagnostics | d=3, a=(4,4,0), N=1000, δ=0.5, n_flip=10, 10 batches | 11.468 ± 0.112 | 11.167 | +2.70 | 0.736 | correct sampler; +2.7σ is a seed fluctuation (500 batches: +0.7σ) |
| 02 | log-space, far start | as 01 but x0=(20,20,20), burn-in 500 | 11.305 ± 0.141 | 11.167 | +0.98 | 0.70 | original never moves from far away (p underflows, 0/0); log-space works but needs burn-in ∝ 1/δ |
| 03 | flip off | as 01, n_flip = off | 11.168 ± 0.147 | 11.167 | +0.01 | 0.731 | x² fine without flip, but <x_0> = 3.97 ± 0.04 (+107σ); x² error independent of n_flip; large n_flip + common start biases <x_0> |
| 04 | step size | δ = 0.05…5, 256 chains × 10⁶ (C++); best δ = 1.25 | 11.16629 ± 0.00053 | 11.16667 | −0.71 | 0.41 | optimum δ ≈ 1.25–1.75 (acc 0.25–0.4): τ ≈ 5 vs 16 at the baseline δ = 0.5 → 3× fewer steps |
| 05 | run length, batches | N = 10³…10⁶ × 10 batches, 100 replicas; n_b = 2…100 at 10⁵ steps, 2000 replicas | (N = 10⁶: true err 0.0045, est. 0.0051) | 11.167 | mean −0.02 | 0.735 | error ∝ N^−0.500; error bar scatter 1/√(2(n_b−1)); deviations are Student t → use ≥ 20 batches |
| 06 | error analysis | 10 × 2¹⁷ steps, δ = 0.5, stored chains; R-hat with 8 chains | 11.16692 ± 0.01275 (blocking) | 11.16667 | +0.02 | 0.735 | τ = 16.6, naive error 5.8× too small; blocking ≈ true; ACF-window τ fails for oscillating x₀; R-hat blind if all chains start in one mode |
| 07 | dimension | d = 1…50; fixed \|a\| or a_i = 4; δ = 0.5, 0.5√(3/d), 1.25√(3/d); 128 × 2·10⁶ (C++); e.g. B, d=50, 1.25√(3/d) | 16.49936 ± 0.00059 | 16.5 | −1.08 | 0.38 | all 42 runs correct (χ²/ndf 1.26); δ ∝ 1/√d keeps acc constant and τ ∝ d; flip must negate all components with a_i ≠ 0 |
| 08 | proposal shape | uniform vs Gaussian at matched acc 0.25…0.74, 512 × 10⁶ (C++); e.g. acc 0.25 Gaussian | 11.16727 ± 0.00038 | 11.16667 | +1.58 | 0.25 | shape barely matters (τ_g/τ_u = 1.03 ± 0.04); step size matters 4× more |
| 09 | asymmetric p | a = (4,4,1) equal w, and a = (4,4,0) w = 0.8/0.2; 200 × 5·10⁴, δ = 0.5 | det: 11.26706 ± 0.00557 / MH: 11.50028 ± 0.00507 | 11.5 | −41.8 / +0.06 | 0.735 | deterministic flip biased (−42σ in x², or ⟨x₀⟩ = 0 instead of 2.4); MH-accepted flip fixes it |
| 10 | separation, no flip | \|a\| = 0.5…√32, 64 × 10⁷ (C++), δ = 1.25; e.g. \|a\| = 4 | ⟨x²⟩ ok everywhere; frac(x₀>0) = 0.693 ± 0.037 at \|a\| = 4 | 0.5 | +5.2 (frac) | 0.41 | switch rate ∝ e^{−0.85\|a\|²}; random walk stops crossing at \|a\| ≈ 2.5–4.5 (budget-dependent); √32 needs ~10¹³ steps |
| 11 | K peaks, centre jumps | K = 3, 4, 5 (unequal w), 200 × 5·10⁴, δ = 1.25; e.g. K4 | 8.83547 ± 0.00175 | 8.83333 | +1.22 | 0.41 | jump-to-another-centre (Metropolis-accepted) gets all occupancies right; plain RW stuck (99.5% in one peak), ±flip wrong |
| 12 | iid reference | 10 × 1000 direct samples | 11.15977 ± 0.02253 | 11.16667 | −0.31 | — | iid error 0.027 vs MCMC 0.149 for the same budget: one MCMC step ≈ 1/30 sample (1/10 at optimal δ) |
| 13 | parallel tempering | 10 temps 1…40, 64 ensembles × 3·10⁴; equal-cost comparison; e.g. K4 tetrahedron | 8.83187 ± 0.00315 | 8.83333 | −0.46 | 0.41 (T=1) | PT correct on all hard cases with no knowledge of the symmetry; symmetry moves / centre jumps 2–4× more precise at equal cost |

## Implementations and benchmarks

See [`impl/README.md`](impl/README.md) and [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md). All implementations agree with the exact values; C++ and Rust are bit-identical.

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs. Date: 2026-12-03. Problem: d=3 a=(4,4,0) delta=0.5 n_flip=10.

ESS/s = steps/s / (2 τ_ref), τ_ref = 15.66 ± 0.98 (integrated autocorrelation time of x², from 512 C++ chains). C++/Rust: 64 chains × 1e+06 steps, best of 3.

| implementation | threads | config | steps/s | ESS/s | speed-up vs Python loop |
|---|---|---|---|---|---|
| python loop (exp 02) | 1 | 8 chains | 4.39e+04 | 1.4e+03 | 1× |
| numpy_vec | 1 | 64 chains | 1.41e+06 | 4.5e+04 | 32× |
| numpy_vec | 1 | 1024 chains | 8.35e+06 | 2.67e+05 | 190× |
| numpy_vec | 1 | 8192 chains | 1.11e+07 | 3.54e+05 | 253× |
| cpp | 1 | 64 chains | 2.33e+07 | 7.42e+05 | 529× |
| cpp | 2 | 64 chains | 4.45e+07 | 1.42e+06 | 1013× |
| cpp | 4 | 64 chains | 9.27e+07 | 2.96e+06 | 2111× |
| rust | 1 | 64 chains | 2.04e+07 | 6.5e+05 | 463× |
| rust | 2 | 64 chains | 3.94e+07 | 1.26e+06 | 896× |
| rust | 4 | 64 chains | 7.3e+07 | 2.33e+06 | 1663× |

Thread scaling (steps/s, parallel efficiency = speed-up / threads):

| threads | cpp steps/s | cpp eff. | rust steps/s | rust eff. |
|---|---|---|---|---|
| 1 | 2.33e+07 | 1.00 | 2.04e+07 | 1.00 |
| 2 | 4.45e+07 | 0.96 | 3.94e+07 | 0.97 |
| 4 | 9.27e+07 | 1.00 | 7.3e+07 | 0.90 |

![ESS per second](benchmarks/plots/ess_per_s.png)
![thread scaling](benchmarks/plots/thread_scaling.png)

## Conclusions

**What mattered**

1. **Mode mixing.** Without the flip, or parallel tempering, or centre jumps, the chain never leaves its peak for |a| ≳ 4 (switch rate ∝ e^(−0.85|a|²); |a|²=32 would need ~10¹³–10¹⁵ steps).
   Sign-sensitive observables are then wrong by thousands of σ, with tiny error bars (exp 03, 10, 13).
2. **Validity of the flip.** A deterministic flip is exact only for an exact symmetry of p. Otherwise it is wrong by 42σ to 2800σ (exp 09, 11).
   Accepting it with min(1, p(Fx)/p(x)) fixes that. The centre-jump move generalises it to K peaks with any weights.
3. **Step size.** δ = 0.5 (acceptance 0.74) is 3× less efficient than δ ≈ 1.25–1.75 (acceptance 0.25–0.4): τ goes from 16 to 5 (exp 04).
   In d dimensions, scale δ ∝ 1/√d; τ then grows only ∝ d (exp 07).
4. **Honest errors.** Naive errors are 5.8× too small (exp 06). Blocking is the most robust estimator.
   With 10 batches the error bar is itself uncertain by ±24%, so judge deviations with Student t (exp 05).
5. **Log-space acceptance.** It is needed for robustness: the original gets stuck forever at 0/0 from a far start (exp 02).

**What did not matter:** the proposal shape (uniform vs Gaussian, τ ratio 1.03 ± 0.04), `n_flip` for ⟨x²⟩, and how a fixed budget is split into chains.

**Surprises**

- The original's +2.7σ was pure chance (1 in 50 seed sets).
- A deterministic flip schedule with a common start biases ⟨x₀⟩ at large `n_flip`.
- The ACF/Sokal τ fails for the oscillating x₀ correlations (2.9× wrong), while blocking works.
- R̂ = 1.000 for chains that are all stuck in the same mode.
- The asymmetric-flip bias shows only in x₂².
- One baseline MCMC step is worth ~1/30 of an iid sample.

**Performance:** C++/OpenMP reaches 9.3·10⁷ steps/s on 4 cores, 2100× the original Python loop. Rust reaches 7.3·10⁷ steps/s and is bit-identical.

## Reproducing

```bash
pip install -r requirements.txt            # numpy, scipy, matplotlib
(cd impl/cpp && make)                      # C++17 + OpenMP  -> impl/cpp/build/metro_cpp
(cd impl/rust && cargo build --release)    # Rust, no deps   -> impl/rust/target/release/metro_rust
(cd impl && python verify.py)              # all implementations vs exact, cpp == rust bit for bit
(cd report && pdflatex report.tex && pdflatex report.tex)   # rebuild the PDF report
```

Every experiment runs from its own folder and writes `output*.txt` and `plots/`. All seeds are fixed, so outputs are reproducible.
C++/Rust results don't depend on the number of threads (each chain has its own seeded stream); only the timings change.

| experiment | command(s) (inside `experiments/NN_name/`) | approx. time (4 cores) |
|---|---|---|
| 01 | `python metro.py > output.txt`; `python check_seeds.py > output_check_seeds.txt` | 35 s |
| 02 | `python metro.py > output.txt`; `python robustness.py > output_robustness.txt` | 15 s |
| 03 | `python metro.py 0 > output_flip_off.txt`; `python metro.py 10 > output_flip_on.txt`; `python sweep.py > output_sweep.txt`; `python sweep_many.py > output_sweep_many.txt` | 3 min |
| 04 | `python metro.py > output.txt` (C++) | 2 min |
| 05 | `python metro.py > output.txt` (C++) | 1.5 min |
| 06 | `python metro.py > output.txt`; `python check_tau_x0.py > output_check_tau_x0.txt` | 40 s |
| 07 | `python metro.py A > output_A.txt`; `python metro.py B > output_B.txt`; `python plot.py` (C++, restartable) | 7 min |
| 08 | `python metro.py > output.txt` (C++) | 6.5 min |
| 09 | `python metro.py > output.txt`; `python check_schedule.py > output_check_schedule.txt` | 3 min |
| 10 | `python metro.py > output.txt` (C++) | 6 min |
| 11 | `python metro.py > output.txt` | 1.5 min |
| 12 | `python metro.py > output.txt` | 10 s |
| 13 | `python metro.py > output.txt` | 3–5 min |
| benchmarks | `python benchmarks/run_benchmarks.py --build [--max-threads 64]` (from the repo root) | 1.5 min |
