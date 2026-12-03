"""Exp 11: K peaks, possibly unequal weights. The flip is replaced by a "jump to another centre" move:
every n_jump steps, k = nearest centre of x, j uniform among the other K-1, x' = x + m_j - m_k, rejected unless the
nearest centre of x' is j (so that the reverse move exists and the proposal is symmetric), otherwise accepted with
min(1, p(x')/p(x)). (common/sampler.py, log-space, vectorised.)

Compared with plain Metropolis (no jumps) and with the old deterministic +-flip of (x_0, x_1) (wrong here).
200 chains x 50000 steps, burn-in 2000, delta = 1.25 (exp-04 optimum), n_jump = 10, seed 11, chains start at centre 0.
Occupancy = fraction of steps whose nearest centre is k; its exact value is P(nearest = k) under p, computed from 4e6 iid samples
(it differs from w_k only by the tiny overlap of the peaks).
"""
import sys, time, json
import numpy as np
sys.path.insert(0, "../..")
from common.sampler import Mixture, run
from common.exact import mixture
from common.stats import mean_err
from common.plotting import plt, save, COLORS, EXACT
from configs import configs, min_distance

NC, N, BURN, DELTA = 200, 50000, 2000, 1.25
t_all = time.perf_counter()
allres = []
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for ci, (name, (m, w)) in enumerate(configs().items()):
    mix = Mixture(m, w)
    ex = mixture(m, w)
    # exact Voronoi occupancy from iid samples
    rng = np.random.default_rng(111)
    k = rng.choice(len(w), 4_000_000, p=w)
    xs = m[k] + rng.standard_normal((len(k), 3)) * np.sqrt(0.5)
    occ_ex = np.bincount(mix.nearest(xs), minlength=len(w)) / len(k)
    print(f"=== {name}: K={len(w)}, min centre distance {min_distance(m):.2f}")
    print(f"    centres = {np.round(m, 3).tolist()}")
    print(f"    weights = {np.round(w, 4).tolist()}")
    print(f"    exact <x^2> = {ex['x2']:.5f}, <x_i> = {np.round(ex['mean_i'], 4).tolist()}, "
          f"Voronoi occupancy = {np.round(occ_ex, 4).tolist()}")
    for vname, kw in (("plain Metropolis", {}), ("+-flip (x0,x1), det", dict(flip="det", flip_mask=[0, 1])),
                      ("centre jumps", dict(n_jump=10))):
        t0 = time.perf_counter()
        r = run(mix, NC, N, DELTA, seed=11, x0=m[0], burn=BURN, **kw)
        qm, qe = mean_err(r["q"])
        xm = r["x"].mean(0)
        xe = r["x"].std(0, ddof=1) / np.sqrt(NC)
        om = r["occ"].mean(0)
        oe = r["occ"].std(0, ddof=1) / np.sqrt(NC)
        chi2_occ = np.sum(((om - occ_ex) / np.maximum(oe, 1e-12)) ** 2)
        ja = r["jump_acc"].sum() / max(r["jump_try"], 1)
        rec = dict(config=name, variant=vname, x2=qm, err=qe, exact=ex["x2"], dev=(qm - ex["x2"]) / qe,
                   x=xm.tolist(), x_err=xe.tolist(), x_exact=ex["mean_i"].tolist(), occ=om.tolist(), occ_err=oe.tolist(),
                   occ_exact=occ_ex.tolist(), acc=r["acc"].mean(), jump_acc=ja, wall=time.perf_counter() - t0)
        allres.append(rec)
        devx = (xm - ex["mean_i"]) / np.where(xe > 0, xe, np.nan)
        print(f"  {vname:22s} <x^2> = {qm:9.5f} +- {qe:.5f} ({rec['dev']:+8.2f} s) | <x_i> dev "
              f"{np.round(devx, 1).tolist()} | occupancy {np.round(om, 3).tolist()} (chi2 {chi2_occ:.3g}/{len(w)}) | "
              f"acc {rec['acc']:.3f}" + (f", jump acc {ja:.3f}" if kw.get("n_jump") else "") + f" | {rec['wall']:.0f}s",
              flush=True)
    print()
    # occupancy plot
    ax = axs[ci]
    K = len(w)
    xk = np.arange(K)
    ax.bar(xk - 0.27, occ_ex, 0.26, color="#bbbbbb", label="exact")
    for j, vname in enumerate(("plain Metropolis", "centre jumps")):
        rr = [r for r in allres if r["config"] == name and r["variant"] == vname][0]
        ax.bar(xk + (j * 0.27), rr["occ"], 0.26, yerr=rr["occ_err"], color=COLORS[j], label=vname, capsize=2)
    ax.set_xticks(xk)
    ax.set_xticklabels([f"{i}\nw={w[i]:.2f}" for i in range(K)], fontsize=8)
    ax.set_title(name, fontsize=9)
    ax.set_ylabel("fraction of time nearest to centre k")
    ax.legend(fontsize=7.5)
save(fig, "plots/occupancy.png")
json.dump(allres, open("results.json", "w"), indent=1)
print(f"wall time {time.perf_counter() - t_all:.0f} s")
