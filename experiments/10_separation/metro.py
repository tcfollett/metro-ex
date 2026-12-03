"""Exp 10: peak separation WITHOUT the flip. a = |a| (1,1,0)/sqrt(2), n_flip = 0.

Mode switches (impl/cpp): transitions between s = x.a/|a|^2 > +1/2 and s < -1/2 (hysteresis, so jitter around
the saddle is not counted). Barrier: log p(peak) - log p(saddle at 0) = |a|^2 - ln 2 (+ e^{-4|a|^2} terms), so an
Arrhenius/Kramers rate ~ exp(-|a|^2) is expected.
64 chains x 1e7 steps per |a| (6.4e8 steps), seed 10, start +a, delta = 1.25 (exp-04 optimum) and 0.5 (baseline).
"""
import sys, json, time
import numpy as np
sys.path.insert(0, "../..")
from common.fast import run as fast
from common.plotting import plt, save, COLORS, EXACT

NC, N = 64, int(1e7)
seps = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, np.sqrt(32)]
t_all = time.perf_counter()
res = []
print(f"no flip, {NC} chains x {N:.0e} steps, seed 10, start +a")
print(" delta   |a|    |a|^2   acc     switches/chain   rate per step        <x^2> dev   <x_0> +- err        dev     "
      "frac(x0>0)          dev")
for delta in (1.25, 0.5):
    for s in seps:
        a = [s / np.sqrt(2), s / np.sqrt(2), 0.0]
        r = fast(d=3, a=a, delta=delta, n_flip=0, N=N, n_chains=NC, seed=10, threads=4, per_chain=True)
        sw = r["switches"]
        tot = sw.sum()
        rate = tot / (NC * N)
        rate_err = np.sqrt(max(tot, 1)) / (NC * N)
        rec = dict(delta=delta, sep=s, a2=s * s, acc=r["acceptance"], sw_mean=sw.mean(), sw_total=int(tot),
                   chains_with_switch=int((sw > 0).sum()), rate=rate, rate_err=rate_err, x2_dev=r["x2_dev"],
                   x0=r["x0"], x0_err=r["x0_err"], x0_dev=r["x0_dev"], pos=r["pos"], pos_err=r["pos_err"],
                   pos_dev=r["pos_dev"])
        res.append(rec)
        print(f" {delta:4.2f}  {s:5.3f}  {s * s:6.2f}  {r['acceptance']:.4f}  {sw.mean():14.1f}   "
              f"{rate:.3e} +- {rate_err:.1e}  {r['x2_dev']:+6.2f}   {r['x0']:+.4f} +- {r['x0_err']:.4f}  {r['x0_dev']:+8.2f}   "
              f"{r['pos']:.4f} +- {r['pos_err']:.4f}  {r['pos_dev']:+8.2f}", flush=True)
    print()
json.dump(res, open("results.json", "w"), indent=1)

for delta in (1.25, 0.5):
    rr = [r for r in res if r["delta"] == delta and r["sw_total"] >= 20 and r["sep"] >= 2]
    A2 = np.array([r["a2"] for r in rr])
    lr = np.log([r["rate"] for r in rr])
    k, c = np.polyfit(A2, lr, 1)
    print(f"delta={delta}: fit rate = exp({c:.2f} {k:+.3f} |a|^2) for |a| >= 2 (points with >= 20 switches); "
          f"expected slope -1")
    base = np.exp(c + k * 32)
    print(f"   extrapolation to the baseline |a|^2 = 32: rate {base:.1e}/step -> one switch every {1 / base:.1e} steps "
          f"= {1 / base / 9.3e7 / 86400:.1f} days of the 4-thread C++ sampler (9.3e7 steps/s)")
    for budget, name in ((1e4, "baseline budget 10 x 1000"), (6.4e8, "this run")):
        a2_stop = (np.log(1 / budget) - c) / k
        print(f"   expected < 1 switch in {budget:.0e} steps ({name}) for |a| > {np.sqrt(a2_stop):.2f}")
print(f"\nwall time {time.perf_counter() - t_all:.0f} s")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for i, delta in enumerate((1.25, 0.5)):
    rr = [r for r in res if r["delta"] == delta]
    A2 = np.array([r["a2"] for r in rr])
    rate = np.array([r["rate"] for r in rr])
    ok = rate > 0
    ax[0].errorbar(A2[ok], rate[ok], [r["rate_err"] for r, o in zip(rr, ok) if o], fmt="o", color=COLORS[i],
                   capsize=2, label=f"δ = {delta}")
    for r in rr:
        if r["rate"] == 0:
            ax[0].plot(r["a2"], 1 / (NC * N), "v", color=COLORS[i], mfc="none")
    fitp = [r for r in rr if r["sw_total"] >= 20 and r["sep"] >= 2]
    k, c = np.polyfit([r["a2"] for r in fitp], np.log([r["rate"] for r in fitp]), 1)
    xx = np.linspace(2, 33, 50)
    ax[0].plot(xx, np.exp(c + k * xx), color=COLORS[i], lw=0.8, ls="--", label=f"fit ∝ exp({k:.2f} |a|²)")
    ax[1].plot([r["sep"] for r in rr], [abs(r["pos"] - 0.5) for r in rr], "o-", color=COLORS[i], label=f"δ = {delta}")
ax[0].axhline(1 / (NC * N), color=EXACT, lw=0.6, ls=":", label="1 switch in the whole run (▽ = none seen)")
ax[0].set_yscale("log")
ax[0].set_ylim(1e-14, 1)
ax[0].set_xlabel("$|a|^2$ (barrier ≈ $|a|^2$ − ln 2)")
ax[0].set_ylabel("mode switches per step")
ax[0].legend(fontsize=7.5)
ax[1].axhline(0.5, color=EXACT, lw=0.6, ls=":", label="stuck in one mode")
ax[1].set_xlabel("|a|")
ax[1].set_ylabel("|fraction(x₀>0) − 1/2|")
ax[1].set_yscale("log")
ax[1].legend()
save(fig, "plots/separation.png")
