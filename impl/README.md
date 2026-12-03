# Optimized implementations

Three implementations of the same algorithm (the sampler of `experiments/02_log-space`, i.e. the original
with log-space acceptance and a cached log p): uniform proposal in $[-\delta,\delta]^d$ (or Gaussian with
`--proposal gauss`), accept if $\log u < \Delta\log p$, and a deterministic flip of the components with
$a_i \ne 0$ after every `n_flip`-th accepted step. For the baseline that is exactly $x_0, x_1$, as in the original
code. For $a_i = 4\ \forall i$ (exp 07), flipping only $x_0, x_1$ would *not* be a symmetry of $p$.
No chain is stored: each chain keeps running f64 sums of $q = |x|^2/d$, $q^2$, $x_0$, $[x_0>0]$, acceptances and
sign changes of $x_0$ (mode crossings).

| | `numpy_vec/metro_vec.py` | `cpp/` | `rust/` |
|---|---|---|---|
| parallelism | all chains as one `(n_chains, d)` array | OpenMP, one chain per thread (dynamic schedule) | `std::thread::scope`, chains pulled from an atomic counter |
| RNG | numpy PCG64, one stream for all chains | xoshiro256++ per chain, seeded by splitmix64(seed ^ (chain+1)·C) | identical to C++ |
| dependencies | numpy | C++17 + OpenMP | none (std only) |

`log p` uses $\log(e^{-|x-a|^2}+e^{-|x+a|^2}) = -(|x|^2+|a|^2) + |2x\cdot a| + \operatorname{log1p}(e^{-2|2x\cdot a|})$,
which costs one `exp` and one `log1p` per step and never underflows.

## Common interface
```
--d 3 --a 4,4,0 --delta 0.5 --n-flip 10 --N 1e6 --n-chains 64 --seed 42
[--threads T] [--burn B] [--proposal uniform|gauss] [--x0 20,20,20] [--per-chain]
```
`--a 4` with `--d 10` means $a_i = 4$ for all $i$. `--n-flip 0` disables the flip. The output format is the same for
all three (see `verify_output.txt`). Errors are the standard error over chains (ddof=1). $\tau$ is estimated from the
spread of the chain means, $\tau = N\,\mathrm{Var}(\bar q_c)/(2\,\mathrm{Var}(q))$, which has a relative error of
about $\sqrt{2/(n_\text{chains}-1)}$ (18% for 64 chains).

## Build and run
```bash
cd impl/cpp && make            # or: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
./build/metro_cpp --N 1e6 --n-chains 64 --threads 4
```
```bash
cd impl/rust && cargo build --release
./target/release/metro_rust --N 1e6 --n-chains 64 --threads 4
```
```bash
python impl/numpy_vec/metro_vec.py --N 1e5 --n-chains 1024
```
```bash
cd impl && python verify.py    # all implementations vs exact; cpp vs rust bit-identical
```

## Verification (`verify_output.txt`)
Four setups (baseline; Gaussian proposal from (20,20,20) with burn-in; d=10 with $a_i=4$; d=1 with n_flip=3).
All estimates of $\langle x^2\rangle$, $\langle x_0\rangle$ and the mode fraction are within 3σ of exact for all three
implementations, and **C++ and Rust produce bit-identical statistics** (same RNG, same order of floating-point
operations, same libm), which is a strong check that both implement the same algorithm.

A pybind11 wrapper was not built. The Python analysis scripts call the binaries via `subprocess` and parse
`--per-chain` output, which was enough.
