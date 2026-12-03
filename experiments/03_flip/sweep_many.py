"""Exp 03 part C: n_flip sweep with 200 chains (vectorised common/sampler.py, same algorithm),
start at +a (as before) vs. random sign of the start per chain."""
import sys
import numpy as np
sys.path.insert(0, "../..")
from common.plotting import plt, save, COLORS, EXACT
from common.stats import mean_err
from common.exact import two_peaks
from common.sampler import Mixture, run

a = np.array([4.0, 4.0, 0.0])
ex = two_peaks(a)
mix = Mixture.two_peaks(a)
n_ch, N = 200, 20000
signs = np.random.default_rng(99).choice([-1.0, 1.0], n_ch)
print(f"200 chains x {N} steps, delta=0.5, seed 3; random starts: {int((signs > 0).sum())} at +a, {int((signs < 0).sum())} at -a")
print(" n_flip | start +a:  <x^2> +- err   dev    <x_0> +- err      dev  | random start: <x_0> +- err     dev")
res = []
for nf in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000, 0]:
    kw = dict(flip="det", n_flip=nf) if nf else {}
    r1 = run(mix, n_ch, N, 0.5, seed=3, x0=a, **kw)
    r2 = run(mix, n_ch, N, 0.5, seed=3, x0=signs[:, None] * a, **kw)
    q, qe = mean_err(r1["q"])
    x1, x1e = mean_err(r1["x"][:, 0])
    x2, x2e = mean_err(r2["x"][:, 0])
    res.append((nf, q, qe, x1, x1e, x2, x2e))
    print(f" {nf if nf else 'off':>6} | {q:9.4f} +- {qe:.4f} {(q - ex['x2']) / qe:+5.2f}  "
          f"{x1:+8.4f} +- {x1e:.4f} {x1 / x1e:+8.2f} |       {x2:+8.4f} +- {x2e:.4f} {x2 / x2e:+6.2f}")
res = np.array(res)
fin = res[res[:, 0] > 0]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(fin[:, 0], fin[:, 2], "o-", color=COLORS[0], label="$<x^2>$ error, 200 chains")
ax[0].axhline(res[-1, 2], color=COLORS[0], ls=":", lw=1, label="no flip")
ax[0].set_xscale("log")
ax[0].set_ylim(0, None)
ax[0].set_xlabel("n_flip")
ax[0].set_ylabel("error bar")
ax[0].legend()
ax[1].errorbar(fin[:, 0], fin[:, 3], fin[:, 4], fmt="o-", color=COLORS[0], capsize=2, label="all chains start at +a")
ax[1].errorbar(fin[:, 0] * 1.08, fin[:, 5], fin[:, 6], fmt="s-", color=COLORS[1], capsize=2, label="random start sign")
ax[1].axhline(0, color=EXACT, lw=0.8, ls="--", label="exact 0")
ax[1].set_xscale("log")
ax[1].set_xlabel("n_flip")
ax[1].set_ylabel("$<x_0>$")
ax[1].legend()
fig.suptitle("200 chains × 20000 steps: deterministic flip schedule + common start gives a finite-N bias in <x_0>")
save(fig, "plots/nflip_sweep_200chains.png")
