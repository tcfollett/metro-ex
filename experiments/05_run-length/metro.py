"""Exp 05: run length N and number of batches.

Every "experiment" = n_batches independent chains (batches) of N steps -> mean +- std(ddof=1)/sqrt(n_batches),
exactly as in the baseline, but repeated R times (replicas) with the C++ sampler (--per-chain) so that the
*true* error (spread of the replica means) can be compared with the *estimated* error bars.
Baseline parameters: d=3, a=(4,4,0), delta=0.5, n_flip=10, start a.
"""
import sys, time, json
import numpy as np
from scipy import stats
sys.path.insert(0, "../..")
from common.fast import run as fast
from common.plotting import plt, save, COLORS, EXACT
from common.exact import two_peaks

ex = two_peaks([4, 4, 0])["x2"]
t_all = time.perf_counter()


def replicas(n_batches, N, R, seed):
    r = fast(d=3, a=[4, 4, 0], delta=0.5, n_flip=10, N=N, n_chains=n_batches * R, seed=seed, threads=4,
             per_chain=True)
    q = r["q"].reshape(R, n_batches)
    m = q.mean(1)
    e = q.std(1, ddof=1) / np.sqrt(n_batches)
    return m, e, r["acceptance"]


print("A) error vs run length N, 10 batches, R=100 replicas (1000 chains), seed 50+k")
print("       N    true err (std of R means)   mean est. err   est/true   mean dev   frac |dev|<1  acc")
A = []
for k, N in enumerate([1000, 3000, 10_000, 30_000, 100_000, 300_000, 1_000_000]):
    m, e, acc = replicas(10, N, 100, 50 + k)
    true = m.std(ddof=1)
    dev = (m - ex) / e
    A.append((N, true, true / np.sqrt(2 * 99), e.mean(), dev.mean(), np.mean(np.abs(dev) < 1)))
    print(f"  {N:8d}   {true:.5f} +- {true / np.sqrt(198):.5f}       {e.mean():.5f}      {e.mean() / true:.3f}"
          f"     {dev.mean():+.3f}      {np.mean(np.abs(dev) < 1):.2f}       {acc:.4f}", flush=True)
A = np.array(A)
slope, icpt = np.polyfit(np.log(A[:, 0]), np.log(A[:, 1]), 1)
print(f"   fit true err ∝ N^{slope:.3f}  (expected -0.5); err*sqrt(N) = "
      f"{np.mean(A[:, 1] * np.sqrt(A[:, 0])):.3f}; theory sqrt(2 tau Var(x^2)/10) with tau≈15.7: "
      f"{np.sqrt(2 * 15.7 * 7.278 / 10):.3f}")

print()
print("B) number of batches at a fixed budget of 1e5 steps, R=2000 replicas, seed 70+k")
print("   n_b      N/batch  true err   mean est.  spread(est)/mean  theory 1/sqrt(2(n-1))  coverage|dev|<1  t-theory  |dev|>3")
B = []
for k, nb in enumerate([2, 3, 5, 10, 20, 50, 100]):
    N = 100_000 // nb
    m, e, acc = replicas(nb, N, 2000, 70 + k)
    true = m.std(ddof=1)
    dev = (m - ex) / e
    cov = np.mean(np.abs(dev) < 1)
    cov_t = stats.t.cdf(1, nb - 1) - stats.t.cdf(-1, nb - 1)
    rel = e.std(ddof=1) / e.mean()
    B.append(dict(nb=nb, N=N, true=true, est=e.mean(), rel=rel, rel_th=1 / np.sqrt(2 * (nb - 1)), cov=cov,
                  cov_t=cov_t, out3=np.mean(np.abs(dev) > 3), out3_t=2 * stats.t.sf(3, nb - 1),
                  dev=dev.tolist(), ratio=(e / true).tolist()))
    print(f"  {nb:4d}  {N:9d}   {true:.5f}   {e.mean():.5f}     {rel:.3f}            {1 / np.sqrt(2 * (nb - 1)):.3f}"
          f"              {cov:.3f}         {cov_t:.3f}   {np.mean(np.abs(dev) > 3):.3f} (t: {2 * stats.t.sf(3, nb - 1):.3f})",
          flush=True)
json.dump(dict(A=A.tolist(), B=B), open("results.json", "w"))
print(f"\nwall time {time.perf_counter() - t_all:.0f} s")

# ---- plots ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].errorbar(A[:, 0], A[:, 1], A[:, 2], fmt="o", color=COLORS[0], capsize=2, label="true error (spread of 100 replicas)")
ax[0].plot(A[:, 0], A[:, 3], "s", color=COLORS[1], mfc="none", label="mean estimated error (10 batches)")
NN = np.logspace(3, 6, 50)
ax[0].plot(NN, np.exp(icpt) * NN**slope, color=EXACT, lw=0.8, ls="--", label=f"fit ∝ N^{slope:.3f}")
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel("N (steps per batch)")
ax[0].set_ylabel("error of $<x^2>$")
ax[0].legend()
nbs = [b["nb"] for b in B]
ax[1].plot(nbs, [b["rel"] for b in B], "o", color=COLORS[0], label="relative spread of the error bar")
ax[1].plot(nbs, [b["rel_th"] for b in B], color=EXACT, lw=0.8, ls="--", label="1/√(2(n−1))")
ax[1].plot(nbs, [b["cov"] for b in B], "s", color=COLORS[1], label="coverage P(|dev| < 1)")
ax[1].plot(nbs, [b["cov_t"] for b in B], color=COLORS[1], lw=0.8, label="Student t, n−1 dof")
ax[1].axhline(0.6827, color="#999999", lw=0.8, ls=":", label="normal 68.3%")
ax[1].set_xscale("log")
ax[1].set_xlabel("number of batches (total 1e5 steps)")
ax[1].legend(fontsize=7.5)
save(fig, "plots/run_length_batches.png")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
xs = np.linspace(-6, 6, 400)
for i, nb in enumerate((3, 10, 100)):
    b = [b for b in B if b["nb"] == nb][0]
    dv = np.clip(b["dev"], -6, 6)
    ax[i].hist(dv, bins=np.linspace(-6, 6, 49), density=True, color=COLORS[0], alpha=0.7, label="2000 replicas")
    ax[i].plot(xs, stats.t.pdf(xs, nb - 1), color=EXACT, lw=1, label=f"t, {nb - 1} dof")
    ax[i].plot(xs, stats.norm.pdf(xs), color=COLORS[1], lw=1, ls="--", label="normal")
    ax[i].set_title(f"{nb} batches")
    ax[i].set_xlabel("(estimate − exact) / error")
ax[0].legend()
save(fig, "plots/deviation_distributions.png")
