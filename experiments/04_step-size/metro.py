"""Exp 04: step-size sweep with the C++ sampler (impl/cpp = log-space version of the original algorithm).

For each delta: 256 chains x 1e6 steps, seed 4, start a, n_flip=10.
tau_int of x^2 from the spread of chain means (impl/cpp); tau of x_0 likewise, using the exact Var(x_0) = 16.5.
Cross-check of tau against the full ACF (common/stats.tau_int) for three deltas with the Python sampler.
"""
import sys, time, json
import numpy as np
sys.path.insert(0, "../..")
from common.fast import run as fast
from common.plotting import plt, save, COLORS, EXACT
from common.stats import tau_int, tau_err
from common.exact import two_peaks
from common.sampler import Mixture, run as pyrun

a = [4.0, 4.0, 0.0]
ex = two_peaks(a)
var_x0 = ex["x2_i"][0] - ex["mean_i"][0] ** 2           # 16.5
NC, N = 256, int(1e6)
deltas = [0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0]
print(f"d=3 a={a} n_flip=10, {NC} chains x {N:.0e} steps, seed 4, x0=a, threads 4 (impl/cpp)")
print("  delta   acc      <x^2> +- err         dev    tau(x^2)        tau(x_0)    ESS/step   err(10x1000 steps)  time")
rows = []
t_all = time.perf_counter()
for dl in deltas:
    r = fast(d=3, a=a, delta=dl, n_flip=10, N=N, n_chains=NC, seed=4, threads=4)
    tau = r["tau_int"]
    tau_e = tau * np.sqrt(2 / (NC - 1))
    tau0 = r["x0_err"] ** 2 * NC * N / (2 * var_x0)
    # error the baseline setup (10 batches x 1000 steps) would have at this delta
    err_base = np.sqrt(2 * tau * r["var_x2"] / 1e4)
    rows.append(dict(delta=dl, acc=r["acceptance"], x2=r["x2"], err=r["x2_err"], dev=r["x2_dev"], tau=tau,
                     tau_err=tau_e, tau0=tau0, err_base=err_base, time=r["time_s"], x0=r["x0"], x0_err=r["x0_err"]))
    print(f"  {dl:5.3f}  {r['acceptance']:.4f}  {r['x2']:9.5f} +- {r['x2_err']:.5f}  {r['x2_dev']:+6.2f}  "
          f"{tau:8.2f} +- {tau_e:6.2f}  {tau0:8.2f}   {1 / (2 * tau):.4f}     {err_base:.4f}          {r['time_s']:.1f}s",
          flush=True)
json.dump(rows, open("sweep_delta.json", "w"), indent=1)
best = min(rows, key=lambda r: r["tau"])
print(f"\noptimum (min tau of x^2): delta = {best['delta']}, acceptance {best['acc']:.3f}, tau = {best['tau']:.2f}"
      f"  (baseline delta=0.5: tau = {[r for r in rows if r['delta'] == 0.5][0]['tau']:.2f})")
print(f"sweep wall time {time.perf_counter() - t_all:.0f} s")

print("\ncross-check: tau from the full ACF (Sokal window), Python sampler, 32 chains x 1e5 steps, seed 5")
mix = Mixture.two_peaks(a)
check = []
for dl in (0.2, 0.5, 1.5):
    rr = pyrun(mix, 32, 100_000, dl, seed=5, flip="det", n_flip=10, store=True)
    q = (rr["chain"] ** 2).mean(-1)
    t, W = tau_int(q)
    te = tau_err(t, W, q.size)
    cpp_t = [r for r in rows if r["delta"] == dl][0]
    check.append((dl, t, te, cpp_t["tau"], cpp_t["tau_err"]))
    print(f"  delta={dl}: ACF tau = {t:.2f} +- {te:.2f} (window {W}),  chain-mean tau (cpp) = "
          f"{cpp_t['tau']:.2f} +- {cpp_t['tau_err']:.2f}")
    if dl == 0.5:
        from common.stats import acf
        rho05 = acf(q, 400)
del rr

# ---- plots ----
D = np.array([r["delta"] for r in rows])
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
ax[0, 0].plot(D, [r["acc"] for r in rows], "o-", color=COLORS[0])
ax[0, 0].set_ylabel("acceptance rate")
ax[0, 1].errorbar(D, [r["tau"] for r in rows], [r["tau_err"] for r in rows], fmt="o-", color=COLORS[0],
                  capsize=2, label="τ of $x^2$")
ax[0, 1].plot(D, [r["tau0"] for r in rows], "s-", color=COLORS[1], label="τ of $x_0$")
ax[0, 1].errorbar([c[0] for c in check], [c[1] for c in check], [c[2] for c in check], fmt="D", color=EXACT,
                  mfc="none", capsize=2, label="τ of $x^2$ from full ACF (check)")
ax[0, 1].set_yscale("log")
ax[0, 1].set_ylabel("integrated autocorrelation time τ")
ax[0, 1].legend()
ax[1, 0].plot(D, [r["err_base"] for r in rows], "o-", color=COLORS[0])
ax[1, 0].axvline(best["delta"], color=EXACT, ls="--", lw=0.8)
ax[1, 0].set_yscale("log")
ax[1, 0].set_ylabel("error of $<x^2>$ for 10 × 1000 steps")
ax[1, 1].plot([r["acc"] for r in rows], [1 / (2 * r["tau"]) for r in rows], "o-", color=COLORS[0])
ax[1, 1].set_xlabel("acceptance rate")
ax[1, 1].set_ylabel("ESS per step = 1/(2τ)")
for a_ in (ax[0, 0], ax[0, 1], ax[1, 0]):
    a_.set_xscale("log")
    a_.set_xlabel("δ (proposal: uniform in [−δ, δ]³)")
    a_.axvline(0.5, color=MUTED if False else "#999999", ls=":", lw=0.8)
fig.suptitle(f"step-size sweep, {NC} chains × {N:.0e} steps; optimum δ ≈ {best['delta']} (dashed), baseline δ = 0.5 (dotted)")
save(fig, "plots/delta_sweep.png")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(rho05, color=COLORS[0])
ax.axhline(0, color=EXACT, lw=0.6)
ax.set_xlabel("lag (steps)")
ax.set_ylabel("autocorrelation of $x^2$")
ax.set_title("δ = 0.5 (baseline)")
save(fig, "plots/acf_delta0.5.png")
