"""Exp 13: parallel tempering vs plain Metropolis vs the symmetry-based moves on hard cases.

PT: 10 temperatures geometric from T=1 to T=40, delta*sqrt(T) proposals, swaps every step; 64 independent PT ensembles
x 30000 steps (burn 2000). The other samplers get the SAME number of log p evaluations: 64 chains x 300000 steps
(burn 20000). delta = 1.25 everywhere (exp-04 optimum for a single peak), d = 3, all chains start at centre 0.
Errors: spread over the 64 independent ensembles/chains.
"""
import sys, json, time
import numpy as np
sys.path.insert(0, "../..")
sys.path.insert(0, "../11_k-peaks")
from common.sampler import Mixture, run
from common.exact import mixture
from common.stats import mean_err
from common.plotting import plt, save, COLORS, EXACT
from configs import configs
from pt import run_pt

NE, NPT, BPT = 64, 30000, 2000
TEMPS = np.geomspace(1, 40, 10)
NPL, BPL = NPT * len(TEMPS), BPT * len(TEMPS)
DELTA = 1.25
cfg = configs()
a4, a6 = np.array([4.0, 4.0, 0.0]), np.array([6.0, 6.0, 0.0])
cases = {
    "2 peaks a=(4,4,0), equal": (np.stack([a4, -a4]), np.array([0.5, 0.5]),
                                 [("±flip det (exact symmetry)", dict(flip="det", flip_mask=[0, 1]))]),
    "2 peaks a=(6,6,0), equal": (np.stack([a6, -a6]), np.array([0.5, 0.5]),
                                 [("±flip det (exact symmetry)", dict(flip="det", flip_mask=[0, 1]))]),
    "2 peaks a=(4,4,0), w=0.8/0.2": (np.stack([a4, -a4]), np.array([0.8, 0.2]),
                                     [("±flip det (wrong)", dict(flip="det", flip_mask=[0, 1])),
                                      ("±flip MH", dict(flip="mh", flip_mask=[0, 1], schedule="steps"))]),
    "K4 tetrahedron r=5, w=.4/.3/.2/.1": (*cfg["K4 tetrahedron r=5, w=.4/.3/.2/.1"], [("centre jumps", dict(n_jump=10))]),
    "K5 random, random w": (*cfg["K5 random (seed 11), random w"], [("centre jumps", dict(n_jump=10))]),
}
print(f"PT temperatures: {np.round(TEMPS, 2).tolist()}")
print(f"budget per sampler: {NE} x {NPL} = {NE * NPL:.2e} log p evaluations (+ burn-in)\n")
t_all = time.perf_counter()
res = []
for cname, (m, w, special) in cases.items():
    mix = Mixture(m, w)
    ex = mixture(m, w)
    rng = np.random.default_rng(131)
    k = rng.choice(len(w), 4_000_000, p=w)
    occ_ex = np.bincount(mix.nearest(m[k] + rng.standard_normal((len(k), 3)) * np.sqrt(0.5)), minlength=len(w)) / len(k)
    print(f"=== {cname}: exact <x^2> = {ex['x2']:.5f}, <x_0> = {ex['mean_i'][0]:+.4f}, occupancy {np.round(occ_ex, 3).tolist()}")
    samplers = [("plain Metropolis", None)] + special + [("parallel tempering", "PT")]
    for sname, kw in samplers:
        t0 = time.perf_counter()
        if kw == "PT":
            r = run_pt(mix, NE, NPT, DELTA, TEMPS, seed=13, x0=m[0], burn=BPT)
            extra = (f" | swap acc {np.round(r['swap_acc'], 2).tolist()} | round trips T_min->T_max->T_min "
                     f"per walker {r['round_trips'].mean() / len(TEMPS):.1f}")
            sw = r["switches"]
        else:
            r = run(mix, NE, NPL, DELTA, seed=13, x0=m[0], burn=BPL, **(kw or {}))
            sw = r["cross"]
            extra = ""
        qm, qe = mean_err(r["q"])
        x0m, x0e = mean_err(r["x"][:, 0])
        om = r["occ"].mean(0)
        oe = r["occ"].std(0, ddof=1) / np.sqrt(NE)
        chi2 = float(np.sum(((om - occ_ex) / np.maximum(oe, 1e-9)) ** 2))
        rec = dict(case=cname, sampler=sname, x2=qm, err=qe, exact=ex["x2"], dev=(qm - ex["x2"]) / qe if qe else np.inf,
                   x0=x0m, x0_err=x0e, x0_exact=ex["mean_i"][0], occ=om.tolist(), occ_err=oe.tolist(),
                   occ_exact=occ_ex.tolist(), chi2_occ=chi2, K=len(w), switches=float(np.mean(sw)),
                   acc=float(np.mean(r["acc"] if kw != "PT" else r["acc"][0])), wall=time.perf_counter() - t0)
        res.append(rec)
        print(f"  {sname:28s} <x^2> = {qm:9.5f} +- {qe:.5f} ({rec['dev']:+8.2f} s) | <x_0> = {x0m:+.4f} +- {x0e:.4f} "
              f"({(x0m - ex['mean_i'][0]) / x0e if x0e else np.inf:+8.2f} s) | occ chi2 {chi2:9.3g}/{len(w)} | "
              f"mode switches/chain {np.mean(sw):8.1f} | {rec['wall']:.0f}s{extra}", flush=True)
    print()
json.dump(res, open("results.json", "w"), indent=1)
print(f"wall time {time.perf_counter() - t_all:.0f} s")

fig, ax = plt.subplots(figsize=(10, 4.5))
cn = list(cases)
names = ["plain Metropolis", "symmetry move", "parallel tempering"]
for j, nm in enumerate(names):
    ys = []
    for c in cn:
        rr = [r for r in res if r["case"] == c]
        if nm == "symmetry move":
            rr = [r for r in rr if r["sampler"] not in ("plain Metropolis", "parallel tempering")][-1:]
        else:
            rr = [r for r in rr if r["sampler"] == nm]
        ys.append(rr[0]["chi2_occ"] / rr[0]["K"])
    ax.bar(np.arange(len(cn)) + (j - 1) * 0.27, np.maximum(ys, 1e-2), 0.26, color=COLORS[j], label=nm)
ax.axhline(1, color=EXACT, lw=0.8, ls="--", label="χ²/K = 1 (correct)")
ax.set_yscale("log")
ax.set_xticks(np.arange(len(cn)))
ax.set_xticklabels([c.replace(", ", "\n", 1) for c in cn], fontsize=8)
ax.set_ylabel("χ²/K of the mode occupancies vs exact")
ax.set_title("same number of log p evaluations; symmetry move = flip (MH flip for unequal weights) or centre jumps")
ax.legend(fontsize=8)
save(fig, "plots/occupancy_chi2.png")
