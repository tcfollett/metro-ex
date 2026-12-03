"""Exp 03: flip on/off with random starts, and an n_flip sweep.
Uses metro() from ./metro.py unchanged (n_flip is a module global read by metro())."""
import sys, time
import numpy as np
sys.path.insert(0, "../..")
from common.plotting import plt, save, COLORS, EXACT
from common.stats import mean_err, fmt
from common.exact import two_peaks

src = open("metro.py").read()
src = src[:src.index("t0 = time.perf_counter()")]
ns = {}
exec(src.replace("int(sys.argv[1]) if len(sys.argv) > 1 else 10", "10"), ns)
a, d, delta = ns["a"], ns["d"], ns["delta"]
ex = two_peaks(a)


def batches(n_flip, N, seeds, starts):
    ns["n_flip"] = n_flip
    q, x0, pos, acc, cross = [], [], [], [], []
    for s, st in zip(seeds, starts):
        ns["rng"] = np.random.default_rng(s)
        seq, ac = ns["metro"](N, delta, st)
        q.append((seq**2).mean())
        x0.append(seq[:, 0].mean())
        pos.append((seq[:, 0] > 0).mean())
        acc.append(ac)
        cross.append(np.sum(np.diff(np.sign(seq[:, 0])) != 0))
    return map(np.array, (q, x0, pos, acc, cross))


print("A) flip off, each batch starts at +a or -a at random (sign from seed 99), N=1000, seeds 10..19")
signs = np.random.default_rng(99).choice([-1.0, 1.0], 10)
starts = [s * a for s in signs]
print(f"   start signs: {signs.astype(int).tolist()}")
for nf in (0, 10):
    q, x0, pos, acc, cross = batches(nf, 1000, range(10, 20), starts)
    print(f"   n_flip={nf:2d}: " + fmt("<x^2>", *mean_err(q), ex["x2"], w=6))
    print(f"              " + fmt("<x_0>", *mean_err(x0), 0.0, w=6))
    print(f"              per-batch <x_0>: {np.round(x0, 2).tolist()}")

print()
print("B) n_flip sweep, start +a, N=20000, 10 batches, seeds 10..19")
N = 20000
nfs = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 5000, 0]
rows = []
hdr = (" n_flip   <x^2> +- err        dev     <x_0> +- err       dev     frac(x0>0)       "
       "acc    mode switches/batch   time")
print(hdr)
for nf in nfs:
    t0 = time.perf_counter()
    q, x0, pos, acc, cross = batches(nf, N, range(10, 20), [a] * 10)
    wall = time.perf_counter() - t0
    qm, qe = mean_err(q)
    xm, xe = mean_err(x0)
    pm, pe = mean_err(pos)
    rows.append((nf, qm, qe, xm, xe, pm, pe, acc.mean(), cross.mean()))
    print(f" {nf if nf else 'off':>6}  {qm:8.4f} +- {qe:6.4f}  {(qm - ex['x2']) / qe:+6.2f}   "
          f"{xm:+7.4f} +- {xe:6.4f}  {xm / xe if xe else np.inf:+8.2f}   {pm:.3f} +- {pe:.3f}   "
          f"{acc.mean():.4f}   {cross.mean():9.1f}        {wall:5.1f}s")
rows = np.array(rows)
np.savetxt("sweep_nflip.txt", rows, header="n_flip(0=off) x2 x2_err x0 x0_err frac frac_err acc switches",
           fmt="%.6g")

# plots
fin = rows[rows[:, 0] > 0]
off = rows[rows[:, 0] == 0][0]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(fin[:, 0], fin[:, 2], "o-", color=COLORS[0], label="$<x^2>$ error")
ax[0].axhline(off[2], color=COLORS[0], ls=":", lw=1, label="$<x^2>$ error, no flip")
ax[0].plot(fin[:, 0], fin[:, 4], "s-", color=COLORS[1], label="$<x_0>$ error")
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel("n_flip (accepted steps between flips)")
ax[0].set_ylabel("error bar (10 batches × 20000 steps)")
ax[0].legend()
ax[1].errorbar(fin[:, 0], fin[:, 3], fin[:, 4], fmt="s-", color=COLORS[1], capsize=2, label="$<x_0>$")
ax[1].axhline(0, color=EXACT, lw=0.8, ls="--", label="exact 0")
ax[1].axhline(off[3], color=COLORS[1], ls=":", lw=1, label=f"no flip: {off[3]:.2f}")
ax[1].set_xscale("log")
ax[1].set_xlabel("n_flip")
ax[1].set_ylabel("$<x_0>$")
ax[1].legend()
save(fig, "plots/nflip_sweep.png")

# trace comparison
fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
for i, nf in enumerate((10, 0)):
    ns["n_flip"] = nf
    ns["rng"] = np.random.default_rng(10)
    seq, _ = ns["metro"](2000, delta, a)
    ax[i].plot(seq[:, 0], lw=0.6, color=COLORS[0])
    ax[i].axhline(0, color=EXACT, lw=0.6, ls="--")
    ax[i].set_ylabel("$x_0$")
    ax[i].set_title(f"n_flip = {nf if nf else 'off'}")
ax[1].set_xlabel("step")
save(fig, "plots/trace_on_off.png")
