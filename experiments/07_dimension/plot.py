"""Plots and summary table for exp 07 from results_A.jsonl / results_B.jsonl."""
import sys, json
import numpy as np
sys.path.insert(0, "../..")
from common.plotting import plt, save, COLORS, EXACT

rows = [json.loads(l) for v in "AB" for l in open(f"results_{v}.jsonl")]
rules = ["fixed 0.5", "0.5 sqrt(3/d)", "1.25 sqrt(3/d)"]
labels = {"fixed 0.5": "δ = 0.5", "0.5 sqrt(3/d)": "δ = 0.5·√(3/d)", "1.25 sqrt(3/d)": "δ = 1.25·√(3/d)"}
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for i, v in enumerate("AB"):
    for j, rule in enumerate(rules):
        rr = sorted([r for r in rows if r["variant"] == v and r["rule"] == rule], key=lambda r: r["d"])
        d = np.array([r["d"] for r in rr])
        ax[i, 0].plot(d, [r["acc"] for r in rr], "o-", color=COLORS[j], label=labels[rule])
        ax[i, 1].plot(d, [r["tau"] for r in rr], "o-", color=COLORS[j], label=labels[rule])
        # error relative to exact value, per sqrt(step): sqrt(2 tau Var(q)) / exact
        ax[i, 2].plot(d, [np.sqrt(2 * r["tau"] * r["var_x2"]) / r["exact"] for r in rr], "o-", color=COLORS[j],
                      label=labels[rule])
    title = "A: |a| = √32 fixed" if v == "A" else "B: a_i = 4"
    ax[i, 0].set_ylabel(f"{title}\nacceptance")
    ax[i, 1].set_ylabel("τ of $x^2$")
    ax[i, 1].set_yscale("log")
    ax[i, 2].set_ylabel("relative error × √N  (√(2τ Var q) / exact)")
    ax[i, 2].set_yscale("log")
    for k in range(3):
        ax[i, k].set_xscale("log")
        ax[i, k].set_xticks([1, 2, 3, 5, 10, 20, 50])
        ax[i, k].set_xticklabels(["1", "2", "3", "5", "10", "20", "50"])
        ax[i, k].set_xlabel("d")
    ax[i, 0].legend()
dd = np.array([1, 50])
ax[0, 1].plot(dd, 5 * dd / 3, color=EXACT, ls="--", lw=0.8, label="∝ d")
ax[0, 1].legend()
save(fig, "plots/dimension.png")

with open("summary.md", "w") as f:
    f.write("| variant | d | δ rule | δ | acc | <x²> ± err | exact | dev (σ) | τ | <x_0> dev | ESS/s |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    for r in sorted(rows, key=lambda r: (r["variant"], r["d"], rules.index(r["rule"]))):
        f.write(f"| {r['variant']} | {r['d']} | {r['rule']} | {r['delta']:.3f} | {r['acc']:.3f} | {r['x2']:.5f} ± {r['err']:.5f} | "
                f"{r['exact']:.4f} | {r['dev']:+.2f} | {r['tau']:.1f} | {r['x0_dev']:+.2f} | {r['ess_s']:.2e} |\n")
devs = np.array([r["dev"] for r in rows])
print(f"{len(rows)} runs; <x^2> deviations: mean {devs.mean():+.2f}, std {devs.std():.2f}, max |dev| {np.abs(devs).max():.2f}, "
      f"chi2/ndf = {np.mean(devs**2):.2f}")
