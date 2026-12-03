import sys
import numpy as np
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(10)

d = 3
N = 1000
delta = 0.5                 
a_len = 4.0                 
n_flip = int(sys.argv[1]) if len(sys.argv) > 1 else 10   # 0 = no flip

a = np.zeros(d)             
a[0] = a_len
a[1] = a_len               

start = a.copy()            

def log_prob(x):
    return np.logaddexp(-np.sum((x - a)**2), -np.sum((x + a)**2))

def metro(n_steps, delta, x_start):

    x_cur = x_start
    logp_cur = log_prob(x_cur)      # cached; the flip leaves it unchanged (p(Fx) = p(x))
    sequence = []
    n_accepted = 0

    for _ in range(n_steps):
        rand_r = rng.uniform(0, 1, d)
        x_next = x_cur + (2*rand_r-1)*delta

        logp_next = log_prob(x_next)
        log_ratio = logp_next - logp_cur

        accepted = False
        if log_ratio > 0:
            x_cur = x_next
            logp_cur = logp_next
            n_accepted += 1
            accepted = True
        else:
            rand_z = rng.uniform(0, 1)
            if np.log(rand_z) < log_ratio:
                x_cur = x_next
                logp_cur = logp_next
                n_accepted += 1
                accepted = True

        if accepted and n_flip and n_accepted % n_flip == 0:
            x_cur = x_cur.copy()
            x_cur[0] = -x_cur[0]
            x_cur[1] = -x_cur[1]

        sequence.append(x_cur)

    return np.array(sequence), n_accepted / n_steps


t0 = time.perf_counter()
# batches

n_batches = 10
seeds = [10 + b for b in range(n_batches)]
batch_estimates = []
batch_x0 = []            # <x_0> per batch
batch_absx2 = []         # <|x|^2> per batch
batch_acc = []           # acceptance rate per batch
batch_pos = []           # fraction of steps with x[0] > 0 per batch
chains = []
for b in range(n_batches):
    rng = np.random.default_rng(seeds[b])
    seq_b, acc_b = metro(N, delta, start)
    batch_estimates.append((seq_b**2).mean())
    batch_x0.append(seq_b[:, 0].mean())
    batch_absx2.append((seq_b**2).sum(axis=1).mean())
    batch_acc.append(acc_b)
    batch_pos.append((seq_b[:, 0] > 0).mean())
    chains.append(seq_b)
batch_estimates = np.array(batch_estimates)
batch_mean = batch_estimates.mean()
batch_error = batch_estimates.std() / np.sqrt(n_batches)
wall = time.perf_counter() - t0


def mean_err(v):
    """mean and standard error of the mean with the unbiased (ddof=1) std"""
    v = np.asarray(v)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


# exact values for two equal peaks at +-a with sigma^2 = 1/2
exact_x2 = np.sum(a**2) / d + 0.5
exact_absx2 = np.sum(a**2) + d / 2
x2_m, x2_e = mean_err(batch_estimates)
x0_m, x0_e = mean_err(batch_x0)
ax2_m, ax2_e = mean_err(batch_absx2)
pos_m, pos_e = mean_err(batch_pos)
acc_m, acc_e = mean_err(batch_acc)

print(f"parameters             : d={d} a={a.tolist()} N={N} delta={delta} n_flip={n_flip} "
      f"x0={start.tolist()} n_batches={n_batches} seeds={seeds[0]}..{seeds[-1]}")
print()
print("--- original output ---")
print(f"batches                : {n_batches}")
print(f"<x^2> batch average    : {batch_mean}")
print(f"batch error            : {batch_error}")
print(f"time: {wall:.1f} s")
print()
print("--- diagnostics (errors use ddof=1) ---")
print(f"<x^2>                  : {x2_m:.4f} +- {x2_e:.4f}   exact {exact_x2:.4f}   "
      f"dev {(x2_m - exact_x2) / x2_e:+.2f} sigma")
print(f"  (ddof=0 error        : {batch_error:.4f}   dev {(batch_mean - exact_x2) / batch_error:+.2f} sigma)")
print(f"<|x|^2>                : {ax2_m:.4f} +- {ax2_e:.4f}   exact {exact_absx2:.4f}   "
      f"dev {(ax2_m - exact_absx2) / ax2_e:+.2f} sigma")
print(f"<x_0>                  : {x0_m:+.4f} +- {x0_e:.4f}   exact 0   dev {x0_m / x0_e:+.2f} sigma")
print(f"fraction x_0 > 0       : {pos_m:.4f} +- {pos_e:.4f}   exact 0.5   dev {(pos_m - 0.5) / pos_e:+.2f} sigma")
print(f"acceptance rate        : {acc_m:.4f} +- {acc_e:.4f}")
print(f"wall time              : {wall:.2f} s")
print()
print(" batch  seed   <x^2>    <x_0>   frac(x0>0)  acc")
for b in range(n_batches):
    print(f"  {b:3d}  {seeds[b]:4d}  {batch_estimates[b]:7.4f}  {batch_x0[b]:+7.4f}   "
          f"{batch_pos[b]:.3f}     {batch_acc[b]:.3f}")

# ---- plots ----
import os
os.makedirs("plots", exist_ok=True)

fig, ax = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
for i in range(d):
    ax[i].plot(chains[0][:, i], lw=0.6)
    ax[i].axhline(a[i], color="k", lw=0.5, ls="--")
    ax[i].axhline(-a[i], color="k", lw=0.5, ls="--")
    ax[i].set_ylabel(f"$x_{i}$")
ax[-1].set_xlabel("step")
ax[0].set_title(f"trace, batch 0 (seed {seeds[0]})")
fig.tight_layout()
fig.savefig("plots/trace.png", dpi=120)

allseq = np.concatenate(chains)
fig, ax = plt.subplots(1, d, figsize=(12, 3.5))
for i in range(d):
    xs = np.linspace(-a[i] - 3, a[i] + 3, 400) if a[i] else np.linspace(-3, 3, 400)
    # marginal of a component: 0.5 N(a_i, 1/2) + 0.5 N(-a_i, 1/2)
    pdf = 0.5 * (np.exp(-(xs - a[i])**2) + np.exp(-(xs + a[i])**2)) / np.sqrt(np.pi)
    ax[i].hist(allseq[:, i], bins=80, density=True, alpha=0.6, label="MCMC")
    ax[i].plot(xs, pdf, "k", lw=1, label="exact")
    ax[i].set_xlabel(f"$x_{i}$")
ax[0].legend()
fig.suptitle(f"marginals, all {n_batches} batches ({n_batches * N} steps)")
fig.tight_layout()
fig.savefig("plots/marginals.png", dpi=120)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.errorbar(range(n_batches), batch_estimates, fmt="o", label="batch $<x^2>$")
ax.axhline(exact_x2, color="k", label="exact 67/6")
ax.axhspan(x2_m - x2_e, x2_m + x2_e, alpha=0.2, label="mean $\\pm$ error")
ax.set_xlabel("batch")
ax.set_ylabel("$<x^2>$")
ax.legend()
fig.tight_layout()
fig.savefig("plots/batches.png", dpi=120)
