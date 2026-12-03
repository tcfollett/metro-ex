"""Exp 02: original (linear p) vs log-space sampler started far from the peaks, and burn-in.

metro() of both versions is loaded unchanged from ../01_baseline/metro.py and ./metro.py.
"""
import sys, time, warnings
import numpy as np
sys.path.insert(0, "../..")
from common.plotting import plt, save, COLORS, EXACT
from common.stats import mean_err, fmt
from common.exact import two_peaks
from common.sampler import Mixture, run


def load(path):
    src = open(path).read()
    ns = {}
    exec(src[:src.index("t0 = time.perf_counter()")], ns)
    return ns


orig = load("../01_baseline/metro.py")
logv = load("metro.py")
a = orig["a"]
d = orig["d"]
exact = two_peaks(a)
far = np.array([20.0, 20.0, 20.0])


def batches(ns, N, x0, seeds, burn=0):
    est, x0m, acc, moved = [], [], [], []
    for s in seeds:
        ns["rng"] = np.random.default_rng(s)
        seq, ac = ns["metro"](burn + N, ns["delta"], x0)
        seq = seq[burn:]
        est.append((seq**2).mean())
        x0m.append(seq[:, 0].mean())
        acc.append(ac)
        moved.append(np.any(seq != x0))
    return np.array(est), np.array(x0m), np.array(acc), np.array(moved)


print("=" * 78)
print("A) start far away, x0 = (20, 20, 20), N=1000, 10 batches, seeds 10..19, no burn-in")
print(f"   log p(x0) = {logv['log_prob'](far):.1f};  p(x0) = exp(log p) = {np.exp(logv['log_prob'](far))}")
seeds = range(10, 20)
for name, ns in (("original (p ratio)", orig), ("log-space", logv)):
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        est, x0m, acc, moved = batches(ns, 1000, far, seeds)
    m, e = mean_err(est)
    print(f"-- {name}: wall {time.perf_counter() - t0:.2f} s, "
          f"{len(w)} RuntimeWarnings (first: {str(w[0].message) if w else '-'})")
    print("   " + fmt("<x^2>", m, e, exact["x2"]) if e > 0 else f"   <x^2> = {m:.4f} with error 0 (all batches identical)")
    print(f"   acceptance {acc.mean():.4f}, chains that ever moved: {moved.sum()}/10, <x_0> = {x0m.mean():+.4f}")

print()
print("B) where does the original break? start x0 = (c, c, c), 10 batches of 200 steps")
print("   c    log p(x0)   original: chains moved / acc     log-space: acc")
for c in (10, 15, 17, 18, 18.5, 19, 20, 30):
    x0 = np.full(d, float(c))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, acc_o, mv = batches(orig, 200, x0, seeds)
    _, _, acc_l, _ = batches(logv, 200, x0, seeds)
    print(f"  {c:5.1f}  {logv['log_prob'](x0):9.1f}     {mv.sum():2d}/10  {acc_o.mean():.3f}"
          f"              {acc_l.mean():.3f}")
print("   (exp underflows to 0 below log p ~ -745; then ratio = 0/0 = nan and every proposal is rejected)")

print()
print("C) log-space, far start: bias of <x^2> vs burn-in (10 batches, N=1000 kept steps, seeds 10..19)")
for burn in (0, 50, 100, 200, 500):
    est, x0m, acc, _ = batches(logv, 1000, far, seeds, burn)
    m, e = mean_err(est)
    print("   " + fmt(f"burn={burn:4d}", m, e, exact["x2"], w=9))

print()
print("D) burn-in time vs delta: 200 chains from (20,20,20) (vectorised sampler, same algorithm)")
mix = Mixture.two_peaks(a)
# equilibrium: log p ~ -chi2_3/2 near a peak; 99% of equilibrium samples have log p > -5.67 (+log 2 ignored)
thr = -5.67
T = 3000
curves = {}
for delta in (0.25, 0.5, 1.0, 2.0):
    r = run(mix, 200, T, delta, seed=2, x0=far, flip="det", n_flip=10, store=True)
    ch = r["chain"]
    lp = mix.logp(ch.reshape(-1, d)).reshape(200, T)
    hit = np.argmax(lp > thr, axis=1)
    reached = (lp > thr).any(axis=1)
    curves[delta] = ((ch**2).mean(-1).mean(0), lp.mean(0))
    print(f"   delta={delta:4.2f}: steps to reach log p > {thr}: median {np.median(hit[reached]):6.0f}, "
          f"90% {np.quantile(hit[reached], 0.9):6.0f}, max {hit[reached].max():6d}  "
          f"(reached {reached.sum()}/200)")
    if delta == 0.5:
        lp_05 = lp
        q_05 = (ch**2).mean(-1)

# ---- plots ----
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for i, (delta, (q, lpm)) in enumerate(curves.items()):
    ax[0].plot(np.arange(1, T + 1), q, color=COLORS[i], lw=1.2, label=f"δ = {delta}")
    ax[1].plot(np.arange(1, T + 1), lpm, color=COLORS[i], lw=1.2, label=f"δ = {delta}")
ax[0].axhline(exact["x2"], color=EXACT, lw=0.8, ls="--", label="exact 67/6")
ax[0].set_yscale("log")
ax[0].set_xscale("log")
ax[0].set_xlabel("step")
ax[0].set_ylabel("$x^2$ (mean over components), avg of 200 chains")
ax[0].legend()
ax[1].axhline(thr, color=EXACT, lw=0.8, ls="--", label="1% equilibrium quantile")
ax[1].set_xscale("log")
ax[1].set_ylim(-1000, 10)
ax[1].set_xlabel("step")
ax[1].set_ylabel("log p, avg of 200 chains")
ax[1].legend()
fig.suptitle("burn-in from x0 = (20, 20, 20), log-space sampler")
save(fig, "plots/burnin.png")

fig, ax = plt.subplots(figsize=(8, 3.5))
for c in range(5):
    ax.plot(lp_05[c, :400], lw=0.8)
ax.axhline(thr, color=EXACT, lw=0.8, ls="--")
ax.set_ylim(-1000, 10)
ax.set_xlabel("step")
ax.set_ylabel("log p")
ax.set_title("five chains from (20,20,20), δ = 0.5; the original sampler never leaves the start")
save(fig, "plots/burnin_traces.png")
