"""Is a Metropolis-accepted flip on the 'every n_flip-th ACCEPTED step' schedule exact? The schedule depends on the
acceptance history, which is not a fixed composition of p-invariant kernels. Compare it with the fixed 'every n_flip
steps' schedule at high statistics: 1000 chains x 1e5 steps (burn 2000), seed 99."""
import sys
import numpy as np
sys.path.insert(0, "../..")
from common.sampler import Mixture, run
from common.exact import two_peaks
from common.stats import mean_err

for cname, a, wp in (("case 1: a=(4,4,1), equal", np.array([4.0, 4.0, 1.0]), 0.5),
                     ("case 2: a=(4,4,0), w=0.8/0.2", np.array([4.0, 4.0, 0.0]), 0.8)):
    ex = two_peaks(a, wp)
    mix = Mixture.two_peaks(a, wp)
    print(f"=== {cname}")
    for sch in ("accepted", "steps"):
        r = run(mix, 1000, 100_000, 0.5, seed=99, x0=a, burn=2000, flip="mh", flip_mask=[0, 1], schedule=sch, n_flip=10)
        out = []
        for name, v, e in (("<x^2>", r["q"], ex["x2"]), ("<x_0>", r["x"][:, 0], ex["mean_i"][0]),
                           ("<x_2>", r["x"][:, 2], ex["mean_i"][2]), ("P(x0>0)", r["pos"], ex["frac_pos"])):
            m, s = mean_err(v)
            out.append(f"{name} {m:+.5f} +- {s:.5f} ({(m - e) / s:+5.2f} s)")
        print(f"  mh/{sch:9s} " + " | ".join(out), flush=True)
