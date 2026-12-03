"""Exp 08: uniform-cube vs Gaussian proposal (C++ sampler, --proposal uniform|gauss).

uniform: x' = x + delta * U[-1,1]^d       (per-component std delta/sqrt(3))
gauss  : x' = x + s * N(0, 1)^d           (per-component std s)
1) both swept over their scale (256 chains x 1e6 steps, seed 8): acceptance and tau of x^2;
2) matched acceptance: for target acceptances 0.25, 0.35, 0.45, 0.6, 0.74 the scale of each proposal is found by
   bisection (short runs), then a long run (512 chains x 1e6, seed 80) gives tau and the error.
d=3, a=(4,4,0), n_flip=10, start a.
"""
import sys, json, time
import numpy as np
sys.path.insert(0, "../..")
from common.fast import run as fast
from common.plotting import plt, save, COLORS, EXACT

base = dict(d=3, a=[4, 4, 0], n_flip=10, threads=4)
t0 = time.perf_counter()

print("1) scale sweep, 256 chains x 1e6 steps, seed 8")
print("   proposal  scale   per-comp std   acc      <x^2> dev   tau(x^2)")
sweep = {"uniform": [], "gauss": []}
for prop, scales in (("uniform", [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]),
                     ("gauss", [0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.5, 1.8, 2.4])):
    for sc in scales:
        r = fast(delta=sc, N=1e6, n_chains=256, seed=8, proposal=prop, **base)
        std = sc / np.sqrt(3) if prop == "uniform" else sc
        sweep[prop].append(dict(scale=sc, std=std, acc=r["acceptance"], tau=r["tau_int"], dev=r["x2_dev"]))
        print(f"   {prop:8s}  {sc:5.2f}   {std:6.3f}        {r['acceptance']:.4f}   {r['x2_dev']:+6.2f}    {r['tau_int']:7.2f}",
              flush=True)


def find_scale(prop, target, lo, hi):
    """bisection on log-scale for the acceptance target (acceptance decreases with scale)"""
    for _ in range(18):
        mid = np.sqrt(lo * hi)
        acc = fast(delta=mid, N=2e5, n_chains=32, seed=81, proposal=prop, **base)["acceptance"]
        lo, hi = (mid, hi) if acc > target else (lo, mid)
    return np.sqrt(lo * hi)


print("\n2) matched acceptance (bisection with 32 x 2e5 steps; then 512 chains x 1e6 steps, seed 80)")
print("   target   proposal  scale   per-comp std   acc      <x^2> +- err           dev     tau            ratio tau_g/tau_u")
matched = []
for target in (0.25, 0.35, 0.45, 0.6, 0.74):
    res = {}
    for prop in ("uniform", "gauss"):
        sc = find_scale(prop, target, 0.02, 20.0)
        r = fast(delta=sc, N=1e6, n_chains=512, seed=80, proposal=prop, **base)
        te = r["tau_int"] * np.sqrt(2 / 511)
        res[prop] = dict(scale=sc, acc=r["acceptance"], tau=r["tau_int"], tau_err=te, x2=r["x2"], err=r["x2_err"],
                         dev=r["x2_dev"], std=sc / np.sqrt(3) if prop == "uniform" else sc)
    ratio = res["gauss"]["tau"] / res["uniform"]["tau"]
    ratio_e = ratio * np.sqrt((res["gauss"]["tau_err"] / res["gauss"]["tau"]) ** 2 + (res["uniform"]["tau_err"] / res["uniform"]["tau"]) ** 2)
    for prop in ("uniform", "gauss"):
        q = res[prop]
        print(f"   {target:.2f}     {prop:8s}  {q['scale']:.4f}  {q['std']:.4f}        {q['acc']:.4f}   "
              f"{q['x2']:.5f} +- {q['err']:.5f}  {q['dev']:+6.2f}  {q['tau']:6.2f} +- {q['tau_err']:.2f}"
              + (f"    {ratio:.3f} +- {ratio_e:.3f}" if prop == "gauss" else ""), flush=True)
    matched.append(dict(target=target, ratio=ratio, ratio_err=ratio_e, **{p: res[p] for p in res}))
json.dump(dict(sweep=sweep, matched=matched), open("results.json", "w"), indent=1)
print(f"\nwall time {time.perf_counter() - t0:.0f} s")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for i, prop in enumerate(("uniform", "gauss")):
    s = sweep[prop]
    ax[0].plot([q["std"] for q in s], [q["acc"] for q in s], "o-", color=COLORS[i], label=prop)
    ax[1].plot([q["acc"] for q in s], [q["tau"] for q in s], "o-", color=COLORS[i], label=f"{prop} (sweep)")
    ax[1].errorbar([m[prop]["acc"] for m in matched], [m[prop]["tau"] for m in matched],
                   [m[prop]["tau_err"] for m in matched], fmt="D", mfc="none", color=COLORS[i], capsize=2,
                   label=f"{prop} (matched acceptance, 512 chains)")
ax[0].set_xlabel("per-component proposal std (uniform: δ/√3, gauss: s)")
ax[0].set_ylabel("acceptance rate")
ax[0].legend()
ax[1].set_xlabel("acceptance rate")
ax[1].set_ylabel("τ of $x^2$")
ax[1].set_yscale("log")
ax[1].legend(fontsize=7.5)
save(fig, "plots/proposal_shape.png")
