"""Exp 06: error analysis on stored chains (common/sampler.py = the log-space algorithm, vectorised).

Baseline parameters (d=3, a=(4,4,0), delta=0.5, n_flip=10), 10 chains ("batches") of N = 2^17 steps each.
For <x^2> and <x_0>: tau_int (ACF, Sokal window), ESS, and the errors
  naive      sigma / sqrt(N_total)                (ignores autocorrelation)
  batch      std(10 chain means) / sqrt(10)       (the baseline method)
  tau        sigma * sqrt(2 tau / N_total)
  blocking   Flyvbjerg-Petersen per chain (Jonsson's automatic level), combined over chains
compared with the *true* error from 1024 independent C++ chains of the same length.
Then Gelman-Rubin R-hat with and without the flip, for different starting points.
"""
import sys, time
import numpy as np
sys.path.insert(0, "../..")
from common.sampler import Mixture, run
from common.stats import tau_int, tau_err, acf, blocking, batch_err, gelman_rubin, split_rhat
from common.exact import two_peaks
from common.fast import run as fast
from common.plotting import plt, save, COLORS, EXACT

a = np.array([4.0, 4.0, 0.0])
ex = two_peaks(a)
mix = Mixture.two_peaks(a)
NC, N = 10, 2**17
t0 = time.perf_counter()

print("true errors from 1024 C++ chains of the same length (seed 60): std(chain means)/sqrt(10)")
ref = fast(d=3, a=a, delta=0.5, n_flip=10, N=N, n_chains=1024, seed=60, threads=4, per_chain=True)
true_q = ref["q"].std(ddof=1) / np.sqrt(NC)
true_x0 = ref["x0s"].std(ddof=1) / np.sqrt(NC)
print(f"   true error of <x^2> for 10 x {N}: {true_q:.5f} (+- {true_q / np.sqrt(2 * 1023):.5f})")
print(f"   true error of <x_0> for 10 x {N}: {true_x0:.6f} (+- {true_x0 / np.sqrt(2 * 1023):.6f})")
print()

results = {}
for label, kw in (("flip on (n_flip=10)", dict(flip="det", n_flip=10)), ("flip off", {})):
    r = run(mix, NC, N, 0.5, seed=6, x0=a, store=True, **kw)
    ch = r["chain"]
    obs = {"<x^2>": (ch**2).mean(-1), "<x_0>": ch[:, :, 0]}
    exact = {"<x^2>": ex["x2"], "<x_0>": 0.0}
    print(f"=== {label}: 10 chains x {N} steps, seed 6, start a, acceptance {r['acc'].mean():.4f}")
    results[label] = {}
    for name, x in obs.items():
        m = x.mean()
        sig = x.std(ddof=1)
        tau, W = tau_int(x)
        te = tau_err(tau, W, x.size)
        ntot = x.size
        e_naive = sig / np.sqrt(ntot)
        e_batch = x.mean(1).std(ddof=1) / np.sqrt(NC)
        e_inbatch = np.sqrt(np.mean([batch_err(c, 32) ** 2 for c in x])) / np.sqrt(NC)
        e_tau = sig * np.sqrt(2 * max(tau, 0) / ntot)
        blk = [blocking(c) for c in x]
        e_blk = np.sqrt(np.sum([b[0] ** 2 for b in blk])) / NC
        results[label][name] = dict(blk=blk, rho=acf(x, 300), tau=tau)
        print(f"  {name}: mean {m:+.5f}  exact {exact[name]:+.5f}   sigma(single step) {sig:.4f}")
        print(f"     tau_int = {tau:.3f} +- {te:.3f} (window {W}),  ESS = {ntot / (2 * tau):.0f} of {ntot} steps"
              if tau > 0 else f"     tau_int = {tau:.3f} (window {W})")
        for en, e in (("naive", e_naive), ("batch (10 chains)", e_batch), ("batch means (32/chain)", e_inbatch),
                      ("tau-corrected", e_tau), ("blocking", e_blk)):
            ref_e = true_q if name == "<x^2>" else true_x0
            line = f"     {en:24s} {e:.6f}   dev {(m - exact[name]) / e:+8.2f} sigma"
            if label.startswith("flip on"):
                line += f"   ratio to true error {e / ref_e:.2f}"
            print(line)
        print(f"     blocking levels chosen per chain: {[b[1] for b in blk]}")
    print()

# ---- R-hat ----
print("=== Gelman-Rubin R-hat (8 chains x 20000 steps, seed 7; R-hat < 1.01 is the usual criterion)")
starts = {"all at +a": np.tile(a, (8, 1)),
          "half +a / half -a": np.array([a if i % 2 == 0 else -a for i in range(8)]),
          "dispersed (+-a, +-(20,20,20))": np.array([s * v for v in (a, np.array([20, 20, 20.0]))
                                                     for s in (1, -1, 1, -1)])}
rhat_runs = {}
print(f"  {'start':32s} {'flip':5s}  R-hat <x^2>   R-hat x_0   split-R-hat x_0   <x_0>")
for sname, x0 in starts.items():
    for fl in ("det", None):
        r = run(mix, 8, 20000, 0.5, seed=7, x0=x0, store=True, flip=fl, n_flip=10, burn=0)
        ch = r["chain"]
        q = (ch**2).mean(-1)[:, 1000:]       # discard 1000 burn-in steps
        x0c = ch[:, 1000:, 0]
        rq, rx, srx = gelman_rubin(q), gelman_rubin(x0c), split_rhat(x0c)
        print(f"  {sname:32s} {'on' if fl else 'off':5s}  {rq:10.4f}  {rx:10.3f}   {srx:12.3f}     {x0c.mean():+.3f}")
        if sname == "half +a / half -a":
            rhat_runs[fl] = ch
print()
print("  R-hat of x_0 vs number of steps (half +a / half -a start):")
ns_ = np.unique(np.logspace(2, np.log10(20000), 25).astype(int))
curves = {}
for fl, ch in rhat_runs.items():
    curves[fl] = [gelman_rubin(ch[:, :n, 0]) for n in ns_]
    print(f"    flip {'on ' if fl else 'off'}: " + "  ".join(f"n={n}: {v:.3f}" for n, v in zip(ns_[::6], curves[fl][::6])))
print(f"\nwall time {time.perf_counter() - t0:.0f} s")

# ---- plots ----
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for i, label in enumerate(results):
    for j, name in enumerate(("<x^2>", "<x_0>")):
        rho = results[label][name]["rho"]
        ax[j].plot(rho, color=COLORS[i], label=f"{label} (τ = {results[label][name]['tau']:.2f})")
for j, name in enumerate(("$x^2$", "$x_0$")):
    ax[j].axhline(0, color=EXACT, lw=0.6)
    ax[j].set_xlabel("lag (steps)")
    ax[j].set_ylabel(f"autocorrelation of {name}")
    ax[j].legend()
ax[1].set_xlim(0, 60)
save(fig, "plots/acf.png")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for j, name in enumerate(("<x^2>", "<x_0>")):
    blk = results["flip on (n_flip=10)"][name]["blk"]
    for c in range(3):
        lv = np.array(blk[c][2])
        ax[j].errorbar(lv[:, 0] + 0.08 * c, lv[:, 2], lv[:, 3], fmt="o-", ms=3, capsize=1.5, color=COLORS[c],
                       label=f"chain {c}")
        ax[j].plot(blk[c][1] + 0.08 * c, blk[c][0], "*", ms=12, color=COLORS[c])
    ax[j].set_xlabel("blocking level (block size 2^level)")
    ax[j].set_ylabel(f"error of {name} from one chain")
    ax[j].set_title(f"{name}, flip on (★ = level chosen automatically)")
    ax[j].legend()
save(fig, "plots/blocking.png")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
for i, fl in enumerate(("det", None)):
    ax.plot(ns_, curves[fl], "o-", ms=3, color=COLORS[i], label=f"flip {'on' if fl else 'off'}")
ax.axhline(1.01, color=EXACT, ls="--", lw=0.8, label="1.01")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("steps per chain")
ax.set_ylabel("R-hat of $x_0$")
ax.set_title("8 chains, half started at +a, half at −a")
ax.legend()
save(fig, "plots/rhat.png")
