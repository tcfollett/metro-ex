"""Exp 07: dimension sweep with the C++ sampler.

Variant A (fixed |a| = sqrt(32)): d=1: a=(sqrt 32); d=2: a=(4,4); d>=3: a=(4,4,0,...,0)
                                   exact <x^2> = 32/d + 1/2
Variant B (a_i = 4 for all i):     exact <x^2> = 16.5, |a| = 4 sqrt(d)
Flip = negate all components with a_i != 0 (for variant A d>=3 that is x_0, x_1 as in the original;
for variant B it is the full inversion x -> -x, the only reflection that maps +a to -a).
Step sizes: fixed delta = 0.5;  delta = 0.5 sqrt(3/d);  delta = 1.25 sqrt(3/d) (exp-04 optimum, scaled).
128 chains x 2e6 steps, seed 7, n_flip 10, start a.

usage: python metro.py [A|B]   (default: both; results are appended to results_<variant>.jsonl)
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, "../..")
from common.fast import run as fast

DIMS = [1, 2, 3, 5, 10, 20, 50]
NC, N = 128, int(2e6)


def a_vec(variant, d):
    if variant == "A":
        if d == 1:
            return [np.sqrt(32.0)]
        a = np.zeros(d)
        a[:2] = 4.0
        return a.tolist()
    return [4.0] * d


def deltas(d):
    return {"fixed 0.5": 0.5, "0.5 sqrt(3/d)": 0.5 * np.sqrt(3 / d), "1.25 sqrt(3/d)": 1.25 * np.sqrt(3 / d)}


variants = sys.argv[1:] or ["A", "B"]
for v in variants:
    fn = f"results_{v}.jsonl"
    done = set()
    if os.path.exists(fn):
        done = {(r["d"], r["rule"]) for r in map(json.loads, open(fn))}
    print(f"=== variant {v}: {'fixed |a| = sqrt(32)' if v == 'A' else 'a_i = 4'}; {NC} chains x {N:.0e} steps, seed 7")
    print("   d  rule              delta    acc     <x^2> +- err            exact     dev     tau(x^2)   "
          "<x_0> dev  frac dev  ESS/s     time")
    for d in DIMS:
        for rule, dl in deltas(d).items():
            if (d, rule) in done:
                continue
            a = a_vec(v, d)
            r = fast(d=d, a=a, delta=dl, n_flip=10, N=N, n_chains=NC, seed=7, threads=4)
            rec = dict(variant=v, d=d, rule=rule, delta=dl, acc=r["acceptance"], x2=r["x2"], err=r["x2_err"],
                       exact=r["x2_exact"], dev=r["x2_dev"], tau=r["tau_int"], x0_dev=r["x0_dev"],
                       pos_dev=r["pos_dev"], var_x2=r["var_x2"], ess_s=r["ESS_per_s"], time=r["time_s"],
                       steps_s=r["steps_per_s"], cmd=r["cmd"])
            with open(fn, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  {d:2d}  {rule:15s}  {dl:6.4f}  {r['acceptance']:.4f}  {r['x2']:10.5f} +- {r['x2_err']:.5f}  "
                  f"{r['x2_exact']:8.4f}  {r['x2_dev']:+6.2f}  {r['tau_int']:9.2f}   {r['x0_dev']:+6.2f}   "
                  f"{r['pos_dev']:+6.2f}  {r['ESS_per_s']:.2e}  {r['time_s']:5.1f}s", flush=True)
