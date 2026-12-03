"""Exp 09: break the symmetry the flip relies on, and fix it with a Metropolis-accepted flip.

Case 1: a = (4, 4, 1), equal weights.  F = flip of (x_0, x_1) maps +a=(4,4,1) to (-4,-4,1), NOT to -a.
Case 2: a = (4, 4, 0), weights 0.8 / 0.2.  F maps +a to -a but p(Fx) != p(x).
Flip variants (common/sampler.py, log-space, vectorised; uniform proposal delta=0.5; flip every n_flip=10):
  det          deterministic flip after every 10th accepted step (original)
  mh/accepted  flip proposed after every 10th accepted step, accepted with min(1, p(Fx)/p(x))
  mh/steps     flip proposed every 10th step, accepted with min(1, p(Fx)/p(x))
  det inversion (case 1 only): deterministic x -> -x, which IS a symmetry of the equal-weight mixture for any a
200 chains x 50000 steps, start +a, burn-in 2000, seed 9.
"""
import sys, time, json
import numpy as np
sys.path.insert(0, "../..")
from common.sampler import Mixture, run
from common.exact import two_peaks
from common.stats import mean_err
from common.plotting import plt, save, COLORS, EXACT

NC, N, BURN = 200, 50000, 2000
cases = {
    "case 1: a=(4,4,1), w=0.5/0.5": (np.array([4.0, 4.0, 1.0]), 0.5),
    "case 2: a=(4,4,0), w=0.8/0.2": (np.array([4.0, 4.0, 0.0]), 0.8),
}
variants = [("no flip", dict()),
            ("det", dict(flip="det", flip_mask=[0, 1])),
            ("mh/accepted", dict(flip="mh", flip_mask=[0, 1], schedule="accepted")),
            ("mh/steps", dict(flip="mh", flip_mask=[0, 1], schedule="steps"))]
t_all = time.perf_counter()
out = []
for cname, (a, wp) in cases.items():
    ex = two_peaks(a, wp)
    mix = Mixture.two_peaks(a, wp)
    print(f"=== {cname}:  exact <x^2> = {ex['x2']:.5f}, <x_i^2> = {np.round(ex['x2_i'], 4).tolist()}, "
          f"<x_i> = {np.round(ex['mean_i'], 4).tolist()}, P(x_0>0) = {ex['frac_pos']:.4f}")
    vs = variants + ([("det inversion", dict(flip="det", flip_mask=[0, 1, 2]))] if a[2] != 0 else [])
    for vname, kw in vs:
        t0 = time.perf_counter()
        r = run(mix, NC, N, 0.5, seed=9, x0=a, burn=BURN, n_flip=10, store=False, **kw)
        # per-component second moments from the final-state-free running sums: recompute via q only is not enough,
        # so also run a stored-free estimate of <x_i^2> using x and q: <x^2> from q, <x_i> from x
        qm, qe = mean_err(r["q"])
        x0m, x0e = mean_err(r["x"][:, 0])
        x2m, x2e = mean_err(r["x"][:, 2])
        pm, pe = mean_err(r["pos"])
        fa = r["flip_acc"].sum() / max(r["flip_try"], 1)
        rec = dict(case=cname, variant=vname, x2=qm, x2_err=qe, x2_exact=ex["x2"], dev=(qm - ex["x2"]) / qe,
                   x0=x0m, x0_err=x0e, x0_exact=ex["mean_i"][0], xz=x2m, xz_err=x2e, pos=pm, pos_err=pe,
                   pos_exact=ex["frac_pos"], acc=r["acc"].mean(), flip_acc=fa, wall=time.perf_counter() - t0)
        out.append(rec)
        print(f"  {vname:14s} <x^2> = {qm:.5f} +- {qe:.5f} ({rec['dev']:+7.2f} sigma) | "
              f"<x_0> = {x0m:+.4f} +- {x0e:.4f} ({(x0m - ex['mean_i'][0]) / x0e:+7.2f} s) | "
              f"<x_2> = {x2m:+.4f} +- {x2e:.4f} ({(x2m - ex['mean_i'][2]) / x2e:+6.2f} s) | "
              f"P(x0>0) = {pm:.4f} +- {pe:.4f} ({(pm - ex['frac_pos']) / pe:+7.2f} s) | acc {rec['acc']:.3f}, "
              f"flip acc {fa:.3f} | {rec['wall']:.0f}s", flush=True)
    print()
json.dump(out, open("results.json", "w"), indent=1)
print(f"wall time {time.perf_counter() - t_all:.0f} s")

# where does the deterministic flip put the chain? (case 1) -> short stored run for a trace plot
a, wp = cases["case 1: a=(4,4,1), w=0.5/0.5"]
mix = Mixture.two_peaks(a, wp)
fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
for i, (vname, kw) in enumerate([("det", dict(flip="det", flip_mask=[0, 1])),
                                 ("mh/steps", dict(flip="mh", flip_mask=[0, 1], schedule="steps"))]):
    r = run(mix, 1, 600, 0.5, seed=10, x0=a, store=True, n_flip=10, **kw)
    ax[i].plot(r["chain"][0, :, 0] / 4, lw=0.8, color=COLORS[0], label="$x_0/4$")
    ax[i].plot(r["chain"][0, :, 2], lw=0.8, color=COLORS[1], label="$x_2$")
    ax[i].axhline(1, color=EXACT, lw=0.5, ls="--")
    ax[i].axhline(-1, color=EXACT, lw=0.5, ls="--")
    ax[i].set_title(f"case 1, {vname}")
    ax[i].legend(loc="upper right", ncols=2)
ax[1].set_xlabel("step")
save(fig, "plots/trace_case1.png")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for k, cname in enumerate(cases):
    rr = [r for r in out if r["case"] == cname]
    names = [r["variant"] for r in rr]
    dv = [r["dev"] for r in rr]
    dpos = [(r["pos"] - r["pos_exact"]) / r["pos_err"] for r in rr]
    y = np.arange(len(rr))
    ax[k].barh(y - 0.2, np.clip(dv, -50, 50), 0.38, color=COLORS[0], label="<x²> deviation")
    ax[k].barh(y + 0.2, np.clip(dpos, -50, 50), 0.38, color=COLORS[1], label="P(x₀>0) deviation")
    ax[k].set_yticks(y)
    ax[k].set_yticklabels(names)
    ax[k].invert_yaxis()
    ax[k].axvline(0, color=EXACT, lw=0.6)
    for s in (-3, 3):
        ax[k].axvline(s, color="#999999", lw=0.6, ls=":")
    ax[k].set_xlabel("deviation from exact (σ), clipped at ±50")
    ax[k].set_title(cname)
    ax[k].legend(fontsize=7.5)
save(fig, "plots/deviations.png")
