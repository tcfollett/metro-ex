"""Exp 12: exact (iid) sampling from the mixture: pick peak k with prob w_k, then x = m_k + N(0, 1/2 I).
This is the best possible error for a given number of samples; MCMC with autocorrelation time tau needs
2*tau times more steps for the same error (statistical inefficiency).

1) baseline (d=3, a=(4,4,0)), same budget as the original code: 10 batches x 1000 samples, seeds 10..19
2) error vs N, 10 batches, 200 replicas -> compare with the exact iid error sqrt(Var(q)/(10 N)) and with MCMC
3) K-peak configurations of exp 11
"""
import sys, json, time
import numpy as np
sys.path.insert(0, "../..")
sys.path.insert(0, "../11_k-peaks")
from common.exact import two_peaks, mixture
from common.stats import mean_err, fmt
from common.plotting import plt, save, COLORS, EXACT
from configs import configs


def iid(m, w, n, rng, beta=1.0):
    k = rng.choice(len(w), n, p=w)
    return m[k] + rng.standard_normal((n, m.shape[1])) * np.sqrt(0.5 / beta)


a = np.array([4.0, 4.0, 0.0])
m2 = np.stack([a, -a])
w2 = np.array([0.5, 0.5])
ex = two_peaks(a)
sd_q = np.sqrt(ex["var_q"])
print(f"exact: <x^2> = {ex['x2']:.5f}, Var(q) = Var(|x|^2/d) = {ex['var_q']:.5f} "
      f"(= (4|a|^2 sigma^2 + 2 d sigma^4)/d^2), sd = {sd_q:.4f}")
print()
print("1) baseline budget: 10 batches x 1000 iid samples, seeds 10..19")
q, x0, pos = [], [], []
for s in range(10, 20):
    x = iid(m2, w2, 1000, np.random.default_rng(s))
    q.append((x**2).mean())
    x0.append(x[:, 0].mean())
    pos.append((x[:, 0] > 0).mean())
qm, qe = mean_err(q)
print("   " + fmt("<x^2>", qm, qe, ex["x2"], w=12))
print("   " + fmt("<x_0>", *mean_err(x0), 0.0, w=12))
print("   " + fmt("frac(x0>0)", *mean_err(pos), 0.5, w=12))
print(f"   expected iid error: sqrt(Var(q)/10^4) = {sd_q / 100:.4f};  MCMC baseline (exp 01/05): 0.149 for the same budget")
print(f"   -> statistical inefficiency 2 tau = (0.1487 / {sd_q / 100:.4f})^2 = {(0.1487 / (sd_q / 100))**2:.1f}, "
      f"tau = {(0.1487 / (sd_q / 100))**2 / 2:.1f}  (exp 04/06: tau ~ 16)")
print()

print("2) error vs N (10 batches, 200 replicas, seed 12)")
rng = np.random.default_rng(12)
rows = []
for N in (1000, 10_000, 100_000):
    reps = []
    for _ in range(200):
        x = iid(m2, w2, 10 * N, rng).reshape(10, N, 3)
        reps.append((x**2).mean((1, 2)))
    reps = np.array(reps)                     # (200, 10)
    means = reps.mean(1)
    ests = reps.std(1, ddof=1) / np.sqrt(10)
    th = sd_q / np.sqrt(10 * N)
    rows.append((N, means.std(ddof=1), ests.mean(), th))
    print(f"   N={N:6d}: true error {means.std(ddof=1):.5f}, mean estimated {ests.mean():.5f}, exact formula {th:.5f}; "
          f"MCMC (tau=16.4, delta=0.5) {th * np.sqrt(2 * 16.4):.5f}, MCMC at optimal delta (tau=5.1) {th * np.sqrt(2 * 5.1):.5f}")
print()

print("3) K-peak configurations (exp 11), 10 batches x 10^5 iid samples, seed 13")
rng = np.random.default_rng(13)
kres = []
for name, (m, w) in configs().items():
    e = mixture(m, w)
    q = [(iid(m, w, 100_000, rng) ** 2).mean() for _ in range(10)]
    qm, qe = mean_err(q)
    print(f"   {name:34s} " + fmt("<x^2>", qm, qe, e["x2"], w=6) + f"   (exact iid error {np.sqrt(e['var_q'] / 1e6):.5f})")
    kres.append(dict(config=name, x2=qm, err=qe, exact=e["x2"], err_exact=float(np.sqrt(e["var_q"] / 1e6))))
json.dump(dict(rows=rows, kpeaks=kres, baseline=dict(x2=qm, err=qe)), open("results.json", "w"), indent=1)

rows = np.array(rows)
fig, ax = plt.subplots(figsize=(6.5, 4))
NN = np.logspace(3, 5, 20)
ax.plot(NN, sd_q / np.sqrt(10 * NN), color=EXACT, lw=1, label="iid, exact $\\sqrt{Var(q)/(10N)}$")
ax.plot(rows[:, 0], rows[:, 1], "o", color=COLORS[0], label="iid, true error (200 replicas)")
ax.plot(NN, sd_q * np.sqrt(2 * 16.4) / np.sqrt(10 * NN), color=COLORS[1], label="MCMC δ = 0.5 (τ = 16.4)")
ax.plot(NN, sd_q * np.sqrt(2 * 5.1) / np.sqrt(10 * NN), color=COLORS[2], label="MCMC δ = 1.25 (τ = 5.1)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("samples per batch (10 batches)")
ax.set_ylabel("error of $<x^2>$")
ax.legend()
save(fig, "plots/iid_vs_mcmc.png")
