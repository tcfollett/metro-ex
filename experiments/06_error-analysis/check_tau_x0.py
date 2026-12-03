"""Why does the ACF-based tau of x_0 (flip on) give a 2.9x too large error? Sum the ACF over longer windows."""
import sys
import numpy as np
sys.path.insert(0, "../..")
from common.sampler import Mixture, run
from common.stats import acf, tau_int
from common.plotting import plt, save, COLORS, EXACT

a = np.array([4.0, 4.0, 0.0])
r = run(Mixture.two_peaks(a), 10, 2**17, 0.5, seed=6, x0=a, store=True, flip="det", n_flip=10)
x0 = r["chain"][:, :, 0]
rho = acf(x0, 3000)
print("tau(W) = 1/2 + sum_{t=1..W} rho(t) for x_0, flip on (same chains as metro.py):")
for W in (5, 11, 14, 20, 28, 50, 100, 200, 500, 1000, 2000):
    print(f"   W = {W:5d}: tau = {0.5 + rho[1:W + 1].sum():+.4f}")
t, W = tau_int(x0)
print(f"Sokal automatic window (W >= 5 tau): tau = {t:.3f} at W = {W}")
print("first lags of rho:", np.round(rho[:30], 3).tolist())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(rho[:120], color=COLORS[0])
ax[0].axhline(0, color=EXACT, lw=0.6)
ax[0].axvline(W, color=COLORS[1], ls="--", lw=0.8, label=f"Sokal window W = {W}")
ax[0].set_xlabel("lag")
ax[0].set_ylabel("autocorrelation of $x_0$ (flip on)")
ax[0].legend()
Ws = np.arange(1, 3000)
ax[1].plot(Ws, 0.5 + np.cumsum(rho[1:3000]), color=COLORS[0])
ax[1].axhline(0.22, color=EXACT, ls="--", lw=0.8, label="τ ≈ 0.22 implied by the true error")
ax[1].axvline(W, color=COLORS[1], ls="--", lw=0.8, label="Sokal window")
ax[1].set_xscale("log")
ax[1].set_xlabel("summation window W")
ax[1].set_ylabel("τ(W)")
ax[1].legend()
save(fig, "plots/tau_x0_window.png")
