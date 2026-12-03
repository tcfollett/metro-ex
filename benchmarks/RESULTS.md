# Benchmark results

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
