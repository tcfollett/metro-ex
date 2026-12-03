# Original project brief

This is the brief the project was started from, kept verbatim for reference.

---

I'm running a series of experiments on a Metropolis MCMC sampler and want the whole thing
kept as a clean, reproducible GitHub repo. My original code is in `metro.py` in this folder.

## Context
- The code samples p(x) ∝ exp(-|x-a|²) + exp(-|x+a|²) in d dimensions (currently d=3,
  a=(4,4,0)) using a uniform random-walk proposal of size delta, plus a "flip" move that
  reflects x[0], x[1] every n_flip accepted steps so the chain can jump between the two modes.
  The flip is valid only because p is symmetric under that reflection (a[2]=0, equal weights).
- It estimates <x²> = (seq**2).mean() (averaged over steps AND components) using 10
  independent batches (separate chains, seeds 10..19) for the error bar.
- Exact answers (derive these in the README):
  - two equal peaks at ±a: <x_i²> = a_i² + 1/2, so <x²> = |a|²/d + 1/2
    (= 67/6 ≈ 11.167 for the baseline) and <|x|²> = |a|² + d/2
  - general width exp(-β|x-m|²): σ² = 1/(2β)
  - K peaks with centres m_k and weights w_k: <x_i²> = σ² + Σ_k w_k m_{k,i}²
  - <x_i> = Σ_k w_k m_{k,i} (= 0 for symmetric ±a)
  Always compare results against the exact value and report the deviation in units of
  the error bar.

## Repo setup (do this first)
1. `git init`, move my code to `baseline/metro.py` unchanged, and commit it.
2. Create this structure:
   - `README.md`: project overview, the target distribution, the exact results with a
     short derivation, and (at the end) a summary table of all experiments
   - `LOG.md`: chronological diary of everything tried, including failures and dead ends
   - `common/`: shared helpers (exact values, autocorrelation/ESS, blocking analysis,
     plotting) once they're needed in more than one experiment
   - `experiments/NN_short-name/` for each experiment, containing:
     - `metro.py` (or a script calling the shared code): the exact version that was run
     - `output.txt`: raw printed output
     - `plots/`: trace plots, histograms, sweeps etc. (matplotlib, PNG)
     - `NOTES.md`: goal, what changed vs. the previous version, parameters, results
       vs. exact, acceptance rate, what didn't work and why, conclusion
   - `impl/`: optimized implementations (see below)
   - `benchmarks/`: speed comparisons
3. Add a `.gitignore` (Python, C++ build dirs, Rust `target/`) and a `requirements.txt`.

## Workflow for each experiment
- Start from the most relevant previous version and make only the requested change,
  so diffs between versions stay readable.
- Fix seeds so every run is reproducible. Record seeds, N, delta, n_flip, d, a, n_batches.
- Record for every run: estimate ± error, exact value, deviation in σ, acceptance rate,
  fraction of time in each mode (sign of x[0]), <x_0> ± error, and wall time.
- If something breaks or gives a wrong answer, don't silently fix it. Record the problem,
  the cause, and the fix in NOTES.md and LOG.md, then rerun.
- Make one git commit per experiment, with a clear message like
  "exp 03: step-size sweep".
- After each experiment, give me a short summary: result ± error, exact value, deviation
  in σ, and a one-line takeaway. Then wait for me before starting the next one unless
  I've said to run several in a row.

## Experiments (in this order)
1. **Baseline + diagnostics**: rerun the original and add the extra diagnostics above
   (mode fraction, <x_0>, deviation in σ, unbiased std with ddof=1).
2. **Robustness**: switch to log-space (log p via np.logaddexp, accept if log u < Δlog p,
   cache log p of the current point). Show the original underflows/breaks when starting
   far away (e.g. x0 = (20,20,20)), and that the log version doesn't. Study burn-in.
3. **Flip on vs. off**: show <x²> is unaffected (x² is symmetric) but <x_0> is badly wrong
   without the flip (stuck at ≈ ±4). Also sweep n_flip.
4. **Step size**: sweep delta (≈0.05 to 5). Plot acceptance rate, error bar, and
   autocorrelation time vs. delta, and find the optimum.
5. **Run length and batches**: vary N and n_batches. Check error ∝ 1/√N and how reliable
   the error bar itself is with few batches.
6. **Error analysis**: integrated autocorrelation time τ, ESS = N/(2τ), naive vs. batch vs.
   blocking (Flyvbjerg–Petersen) errors, and Gelman–Rubin R-hat across chains (with and
   without the flip).
7. **Dimension**: sweep d (e.g. 1, 2, 3, 5, 10, 20, 50) in two variants: fixed |a|, and
   a_i = 4 in every component. Fixed delta vs. delta ∝ 1/√d.
8. **Proposal shape**: uniform cube vs. Gaussian proposal at matched acceptance.
9. **Breaking the flip**: make p asymmetric (a[2] ≠ 0, or unequal weights) and show the
   deterministic flip gives a biased answer. Fix it by treating the flip as a proposal
   accepted with min(1, p(Fx)/p(x)), and show the bias disappears.
10. **Peak separation without the flip**: sweep |a| and count mode crossings; find where
    the plain random walk stops crossing.
11. **More peaks**: K peaks (e.g. 3–5, possibly unequal weights). Replace the flip with a
    "jump to another centre" proposal accepted by the Metropolis rule. Compare with exact.
12. **Exact sampling reference**: draw iid samples from the mixture directly (pick a peak,
    sample its Gaussian) as the best-possible error for the same number of samples.
13. **Parallel tempering**: replica exchange with temperatures p^(1/T), no knowledge of
    the symmetry. Compare with the flip trick and plain Metropolis on hard cases
    (large |a|, K peaks, asymmetric weights).
I may add, skip or reorder experiments as we go.

## Optimized / parallel implementations
Build optimized CPU versions of the sampler (log-space, cached log p, running f64 sums of
x² and x instead of storing the chain unless asked) and benchmark them:
1. `impl/numpy_vec/`: vectorized NumPy, state shape (n_chains, d), all chains stepped at once.
2. `impl/cpp/`: C++17, one chain per thread with OpenMP, -O3 -march=native, per-chain
   xoshiro256++ (or std::mt19937_64) seeded independently. CMake or a Makefile.
   Optionally a pybind11 wrapper so Python can call it.
3. `impl/rust/`: same algorithm, std::thread::scope (or rayon), zero dependencies if
   practical (handwritten xoshiro256++), built with --release.
All implementations must take the same parameters (d, a, delta, n_flip, N, n_chains,
seed) and print the same output format. Verify every implementation gives the exact
answer within error. Benchmark steps/sec and ESS/sec, and thread scaling (1, 2, 4, ... up
to all cores). Put results in `benchmarks/` with a plot, and add a table to the README.
Once the fast versions are verified, use them for the large sweeps (dimension, step size,
separation) where the Python loop is too slow.

## At the end
When I say we're done, update README.md with:
- a results table (experiment, key parameters, <x²> ± error, exact, deviation in σ,
  acceptance rate, takeaway)
- the benchmark table and plot
- a short overall conclusion: what mattered, what didn't, and any surprises
- instructions to build and reproduce any experiment or implementation
Then help me create the GitHub repo and push it.

## Cloud session notes
- This runs in a Claude Code cloud VM (~4 vCPUs). After every experiment: commit AND push.
- Keep any single run under ~8 minutes; split big sweeps into chunks and save partial results.
- Install Python deps with pip and add them to requirements.txt.
- Thread-scaling benchmarks go up to 4 threads here; make the benchmark script easy to
  rerun on a bigger machine.

add this prompt to the repo as well
