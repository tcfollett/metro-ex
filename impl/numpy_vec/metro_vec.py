"""Vectorised NumPy Metropolis sampler: state (n_chains, d), all chains stepped at once.
Same algorithm, parameters and output format as impl/cpp and impl/rust (the random
streams differ: one numpy Generator(PCG64) seeded with `seed` drives all chains).

usage: python metro_vec.py --d 3 --a 4,4,0 --delta 0.5 --n-flip 10 --N 100000 --n-chains 64 --seed 42
                           [--burn B] [--proposal uniform|gauss] [--x0 x,y,z] [--per-chain]
"""
import argparse
import time
import numpy as np


def log_p(x2, xa, a2):
    # logaddexp(-|x-a|^2, -|x+a|^2) = -(|x|^2+|a|^2) + |2x.a| + log1p(exp(-2|2x.a|))
    t = np.abs(2.0 * xa)
    return -(x2 + a2) + t + np.log1p(np.exp(-2.0 * t))


def run(d=3, a=(4, 4, 0), delta=0.5, n_flip=10, N=100_000, n_chains=64, seed=42,
        burn=0, proposal="uniform", x0=None):
    a = np.asarray(a, float)
    if a.size == 1 and d > 1:
        a = np.full(d, float(a[0]))
    rng = np.random.default_rng(seed)
    x = np.tile(a if x0 is None else np.asarray(x0, float), (n_chains, 1))
    sign = np.where(a != 0.0, -1.0, 1.0)
    a2 = a @ a
    x2 = (x * x).sum(1)
    lp = log_p(x2, x @ a, a2)
    n_acc = np.zeros(n_chains, np.int64)
    acc_stat = np.zeros(n_chains, np.int64)
    s_q = np.zeros(n_chains)
    s_q2 = np.zeros(n_chains)
    s_x0 = np.zeros(n_chains)
    s_pos = np.zeros(n_chains)
    cross = np.zeros(n_chains, np.int64)
    prev = np.sign(x[:, 0])
    xa = x @ a
    mode = np.where(xa >= 0, 1, -1)       # mode switches with hysteresis (see impl/cpp)
    sw = np.zeros(n_chains, np.int64)
    t0 = time.perf_counter()
    for t in range(burn + N):
        if proposal == "gauss":
            xn = x + delta * rng.standard_normal((n_chains, d))
        else:
            xn = x + (2.0 * rng.random((n_chains, d)) - 1.0) * delta
        nx2 = np.einsum("ij,ij->i", xn, xn)
        nxa = xn @ a
        lpn = log_p(nx2, nxa, a2)
        acc = np.log(rng.random(n_chains)) < lpn - lp
        x = np.where(acc[:, None], xn, x)
        x2 = np.where(acc, nx2, x2)
        lp = np.where(acc, lpn, lp)
        xa = np.where(acc, nxa, xa)
        n_acc += acc
        if n_flip > 0:
            f = acc & (n_acc % n_flip == 0)
            x = np.where(f[:, None], x * sign, x)       # log p and |x|^2 unchanged
            xa = np.where(f, -xa, xa)
        switched = np.zeros(n_chains, bool)
        if a2 > 0:
            s = xa / a2
            down = (mode > 0) & (s < -0.5)
            up = (mode < 0) & (s > 0.5)
            mode = np.where(down, -1, np.where(up, 1, mode))
            switched = down | up
        if t >= burn:
            sw += switched
            acc_stat += acc
            q = x2 / d
            s_q += q
            s_q2 += q * q
            s_x0 += x[:, 0]
            s_pos += x[:, 0] > 0
            sg = np.sign(x[:, 0])
            cross += (sg != prev) & (prev != 0)
            prev = sg
        elif t == burn - 1:
            prev = np.sign(x[:, 0])
    wall = time.perf_counter() - t0
    return dict(q=s_q / N, q2=s_q2 / N, x0=s_x0 / N, pos=s_pos / N, acc=acc_stat / N,
                cross=cross, sw=sw, wall=wall, a=a)


def mean_err(v):
    v = np.asarray(v, float)
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan)


def report(r, d, delta, n_flip, N, n_chains, seed, burn, proposal, per_chain=False):
    qm, qe = mean_err(r["q"])
    xm, xe = mean_err(r["x0"])
    pm, pe = mean_err(r["pos"])
    a = r["a"]
    exact = a @ a / d + 0.5
    varq = np.mean(r["q2"] - r["q"] ** 2)
    tau = qe**2 * n_chains * N / (2 * varq)
    total = float(N) * n_chains
    ess = total / (2 * tau)
    wall = r["wall"]
    print("impl         : numpy_vec")
    print(f"d            : {d}")
    print("a            : " + " ".join(f"{v:g}" for v in a))
    print(f"delta        : {delta:g}")
    print(f"n_flip       : {n_flip}")
    print(f"N            : {N}")
    print(f"n_chains     : {n_chains}")
    print(f"seed         : {seed}")
    print(f"threads      : 1")
    print(f"burn         : {burn}")
    print(f"proposal     : {proposal}")
    print(f"<x^2>        : {qm:.6f} +- {qe:.6f}   exact {exact:.6f}   dev {(qm - exact) / qe:+.2f} sigma")
    print(f"<x_0>        : {xm:+.6f} +- {xe:.6f}   exact {0:.6f}   dev {xm / xe:+.2f} sigma")
    print(f"frac(x0>0)   : {pm:.6f} +- {pe:.6f}   exact {0.5:.6f}   dev {(pm - 0.5) / pe:+.2f} sigma")
    print(f"acceptance   : {r['acc'].mean():.6f}")
    print(f"crossings    : {r['cross'].mean():.2f} per chain")
    print(f"mode switches: {r['sw'].mean():.2f} per chain")
    print(f"var(x^2)     : {varq:.6f}")
    print(f"tau_int      : {tau:.4f}")
    print(f"ESS          : {ess:.1f}")
    print(f"time_s       : {wall:.4f}")
    print(f"steps_per_s  : {total / wall:.4e}")
    print(f"ESS_per_s    : {ess / wall:.4e}")
    if per_chain:
        print("chain     <x^2>        <x_0>       frac   acc       crossings  switches")
        for c in range(n_chains):
            print(f"{c:5d}  {r['q'][c]:.8f}  {r['x0'][c]:+.8f}  {r['pos'][c]:.6f}  {r['acc'][c]:.6f}  {r['cross'][c]}  {r['sw'][c]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--a", default="4,4,0")
    ap.add_argument("--delta", type=float, default=0.5)
    ap.add_argument("--n-flip", type=int, default=10)
    ap.add_argument("--N", type=float, default=100_000)
    ap.add_argument("--n-chains", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=1, help="ignored (numpy is single-threaded here)")
    ap.add_argument("--burn", type=float, default=0)
    ap.add_argument("--proposal", default="uniform", choices=["uniform", "gauss"])
    ap.add_argument("--x0", default=None)
    ap.add_argument("--per-chain", action="store_true")
    g = ap.parse_args()
    a = [float(v) for v in g.a.split(",")]
    x0 = None if g.x0 is None else [float(v) for v in g.x0.split(",")]
    N, burn = int(g.N), int(g.burn)
    r = run(g.d, a, g.delta, g.n_flip, N, g.n_chains, g.seed, burn, g.proposal, x0)
    report(r, g.d, g.delta, g.n_flip, N, g.n_chains, g.seed, burn, g.proposal, g.per_chain)
