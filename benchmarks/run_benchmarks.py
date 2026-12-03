"""Speed benchmarks: steps/s, ESS/s and thread scaling for all implementations.

    python benchmarks/run_benchmarks.py [--build] [--max-threads T] [--reps R] [--quick]

Run from the repo root. Threads go 1, 2, 4, ... up to --max-threads (default: all cores),
so the same command works on a bigger machine. Writes benchmarks/results.json,
benchmarks/RESULTS.md and benchmarks/plots/*.png.

All implementations run the same algorithm, so they share the same autocorrelation time tau;
ESS/s = steps/s / (2 tau_ref) with tau_ref measured once from a long C++ run (the per-run
tau estimates from a few chains are much noisier than the speed differences).
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CPP = os.path.join(ROOT, "impl/cpp/build/metro_cpp")
RUST = os.path.join(ROOT, "impl/rust/target/release/metro_rust")
NPV = [sys.executable, os.path.join(ROOT, "impl/numpy_vec/metro_vec.py")]


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, check=True, **kw).stdout


def field(out, key):
    return float(re.search(re.escape(key) + r"\s*:\s*([-+\d.eE]+)", out).group(1))


def best_of(cmd, reps):
    """Run cmd reps times, return output of the fastest run."""
    best = None
    for _ in range(reps):
        out = sh(cmd)
        if best is None or field(out, "time_s") < field(best, "time_s"):
            best = out
    return best


def python_loop(N, n_chains):
    """The scalar Python loop of experiments/02_log-space/metro.py (log-space, cached log p)."""
    src = open(os.path.join(ROOT, "experiments/02_log-space/metro.py")).read()
    ns = {}
    exec(src[:src.index("t0 = time.perf_counter()")], ns)
    t0 = time.perf_counter()
    for c in range(n_chains):
        ns["rng"] = np.random.default_rng(c)
        ns["metro"](N, ns["delta"], ns["start"])
    return N * n_chains / (time.perf_counter() - t0)


def cpu_info():
    model = platform.processor()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return f"{model}, {os.cpu_count()} logical CPUs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="build cpp (make) and rust (cargo) first")
    ap.add_argument("--max-threads", type=int, default=os.cpu_count())
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    g = ap.parse_args()
    if g.build:
        sh(["make"], cwd=os.path.join(ROOT, "impl/cpp"))
        sh(["cargo", "build", "--release"], cwd=os.path.join(ROOT, "impl/rust"))

    q = 0.25 if g.quick else 1.0
    threads = []
    t = 1
    while t < g.max_threads:
        threads.append(t)
        t *= 2
    threads.append(g.max_threads)
    n_chains = max(64, 4 * g.max_threads)
    N = int(1e6 * q)
    res = dict(machine=cpu_info(), date=time.strftime("%Y-%m-%d"), params="d=3 a=(4,4,0) delta=0.5 n_flip=10",
               n_chains=n_chains, N=N)

    print("reference tau (cpp, 512 chains x 1e6 steps, all threads) ...", flush=True)
    out = sh([CPP, "--N", str(int(1e6 * q)), "--n-chains", "512", "--seed", "7", "--threads", str(g.max_threads)])
    tau = field(out, "tau_int")
    tau_err = tau * np.sqrt(2 / 511)
    res["tau_ref"], res["tau_ref_err"] = tau, tau_err
    print(f"   tau_ref = {tau:.2f} +- {tau_err:.2f}")

    rows = []
    print("python loop (exp 02 code) ...", flush=True)
    sps = python_loop(int(20000 * q), 8)
    rows.append(dict(impl="python loop (exp 02)", threads=1, config="8 chains", steps_per_s=sps))
    for nc in (64, 1024, 8192):
        Nn = int(max(2000, 2e7 * q / nc))
        print(f"numpy_vec, {nc} chains ...", flush=True)
        out = best_of(NPV + ["--N", str(Nn), "--n-chains", str(nc)], 1)
        rows.append(dict(impl="numpy_vec", threads=1, config=f"{nc} chains", steps_per_s=field(out, "steps_per_s"),
                         x2=out.split("<x^2>")[1].split("\n")[0]))
    scaling = {}
    for name, exe in (("cpp", CPP), ("rust", RUST)):
        scaling[name] = []
        for th in threads:
            print(f"{name}, {th} threads ...", flush=True)
            out = best_of([exe, "--N", str(N), "--n-chains", str(n_chains), "--threads", str(th), "--seed", "1"], g.reps)
            sps = field(out, "steps_per_s")
            scaling[name].append((th, sps))
            rows.append(dict(impl=name, threads=th, config=f"{n_chains} chains", steps_per_s=sps,
                             x2=out.split("<x^2>")[1].split("\n")[0]))
    for r in rows:
        r["ESS_per_s"] = r["steps_per_s"] / (2 * tau)
    base = rows[0]["steps_per_s"]
    for r in rows:
        r["speedup_vs_python"] = r["steps_per_s"] / base
    res["rows"], res["scaling"] = rows, scaling
    json.dump(res, open(os.path.join(ROOT, "benchmarks/results.json"), "w"), indent=1)

    # markdown table
    lines = [f"# Benchmark results\n",
             f"Machine: {res['machine']}. Date: {res['date']}. Problem: {res['params']}.\n",
             f"ESS/s = steps/s / (2 τ_ref), τ_ref = {tau:.2f} ± {tau_err:.2f} (integrated autocorrelation time of x², "
             f"from 512 C++ chains). C++/Rust: {n_chains} chains × {N:.0e} steps, best of {g.reps}.\n",
             "| implementation | threads | config | steps/s | ESS/s | speed-up vs Python loop |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['impl']} | {r['threads']} | {r['config']} | {r['steps_per_s']:.3g} | "
                     f"{r['ESS_per_s']:.3g} | {r['speedup_vs_python']:.0f}× |")
    lines += ["", "Thread scaling (steps/s, parallel efficiency = speed-up / threads):", "",
              "| threads | " + " | ".join(f"{n} steps/s | {n} eff." for n in scaling) + " |",
              "|---|" + "---|---|" * len(scaling)]
    for i, th in enumerate(threads):
        cells = []
        for n in scaling:
            s = scaling[n][i][1]
            cells += [f"{s:.3g}", f"{s / scaling[n][0][1] / th:.2f}"]
        lines.append(f"| {th} | " + " | ".join(cells) + " |")
    open(os.path.join(ROOT, "benchmarks/RESULTS.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # plots
    from common.plotting import plt, save, COLORS, EXACT
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, n in enumerate(scaling):
        th = np.array([s[0] for s in scaling[n]])
        sp = np.array([s[1] for s in scaling[n]])
        ax[0].plot(th, sp, "o-", color=COLORS[i], label=n)
        ax[1].plot(th, sp / sp[0], "o-", color=COLORS[i], label=n)
    ax[1].plot(th, th, color=EXACT, ls="--", lw=0.8, label="ideal")
    for a_ in ax:
        a_.set_xscale("log", base=2)
        a_.set_xticks(th)
        a_.set_xticklabels([str(t) for t in th])
        a_.set_xlabel("threads")
        a_.legend()
    ax[0].set_yscale("log")
    ax[0].set_ylabel("steps / s")
    ax[1].set_ylabel("speed-up vs 1 thread")
    fig.suptitle(f"thread scaling, {n_chains} chains × {N:.0e} steps ({res['machine']})", fontsize=9)
    save(fig, os.path.join(ROOT, "benchmarks/plots/thread_scaling.png"))

    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"{r['impl']}\n{r['threads']} thr, {r['config']}" for r in rows]
    ax.barh(range(len(rows)), [r["ESS_per_s"] for r in rows], color=COLORS[0], height=0.6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("effective samples of $x^2$ per second (ESS/s)")
    for i, r in enumerate(rows):
        ax.text(r["ESS_per_s"] * 1.1, i, f"{r['ESS_per_s']:.2g}", va="center", fontsize=7.5, color="#191919")
    ax.grid(axis="y", visible=False)
    save(fig, os.path.join(ROOT, "benchmarks/plots/ess_per_s.png"))


if __name__ == "__main__":
    main()
