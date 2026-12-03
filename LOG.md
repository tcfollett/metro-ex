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
