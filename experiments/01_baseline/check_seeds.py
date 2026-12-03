"""Is the +2.7 sigma of the baseline a fluctuation or a bias?
Reuses metro() from metro.py unchanged (imported without running its main part)
and repeats the 10-batch experiment with fresh, non-overlapping seed sets,
plus a few longer runs."""
import time
import numpy as np

src = open("metro.py").read()
src = src[:src.index("t0 = time.perf_counter()")]   # definitions only
ns = {}
exec(src, ns)
exact = np.sum(ns["a"]**2) / ns["d"] + 0.5


def run(seeds, N):
    est = []
    for s in seeds:
        ns["rng"] = np.random.default_rng(s)
        seq, _ = ns["metro"](N, ns["delta"], ns["start"])
        est.append((seq**2).mean())
    est = np.array(est)
    return est


t0 = time.perf_counter()
print("A) 50 repeats of the 10-batch experiment, N=1000, seed sets 10..19, 20..29, ..., 500..509")
devs, all_est = [], []
for k in range(50):
    est = run(range(10 + 10 * k, 20 + 10 * k), 1000)
    all_est.append(est)
    devs.append((est.mean() - exact) / (est.std(ddof=1) / np.sqrt(10)))
devs = np.array(devs)
all_est = np.concatenate(all_est)
print(f"   deviation (sigma): mean {devs.mean():+.2f}, std {devs.std(ddof=1):.2f}, "
      f"|dev|>2.7 in {np.sum(np.abs(devs) > 2.7)}/50 repeats")
print(f"   first repeat (seeds 10..19, = baseline) dev {devs[0]:+.2f}")
m, e = all_est.mean(), all_est.std(ddof=1) / np.sqrt(len(all_est))
print(f"   pooled 500 batches: <x^2> = {m:.4f} +- {e:.4f}  exact {exact:.4f}  dev {(m - exact) / e:+.2f} sigma")
print(f"   spread of single-batch estimates (N=1000): std {all_est.std(ddof=1):.4f}")
print()
print("B) 10 batches, longer chains, seeds 1000..1009")
for N in (10_000, 100_000):
    est = run(range(1000, 1010), N)
    m, e = est.mean(), est.std(ddof=1) / np.sqrt(10)
    print(f"   N={N:6d}: <x^2> = {m:.4f} +- {e:.4f}  dev {(m - exact) / e:+.2f} sigma")
print(f"\nwall time {time.perf_counter() - t0:.1f} s")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(devs, bins=np.arange(-4, 4.01, 0.5), density=True, alpha=0.6, label="50 repeats")
xs = np.linspace(-4, 4, 300)
ax.plot(xs, stats.t.pdf(xs, df=9), "k", lw=1, label="Student t, 9 dof")
ax.axvline(devs[0], color="r", ls="--", label="baseline seeds 10..19")
ax.set_xlabel("deviation of <x^2> from exact (units of the 10-batch error)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("plots/check_seeds_deviations.png", dpi=120)
