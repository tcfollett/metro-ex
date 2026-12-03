"""Call the compiled samplers (impl/cpp, impl/rust) from Python and parse their output."""
import os
import re
import subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = {"cpp": os.path.join(ROOT, "impl/cpp/build/metro_cpp"),
       "rust": os.path.join(ROOT, "impl/rust/target/release/metro_rust")}


def ensure_built():
    if not os.path.exists(BIN["cpp"]):
        subprocess.run(["make"], cwd=os.path.join(ROOT, "impl/cpp"), check=True, capture_output=True)


def run(impl="cpp", per_chain=False, **kw):
    """run(d=3, a=[4,4,0], delta=0.5, n_flip=10, N=1e6, n_chains=64, seed=1, threads=4, burn=0,
    proposal='uniform', x0=None). Returns a dict of the printed fields; with per_chain=True also
    arrays q, x0, pos, acc, cross per chain. The raw output is in r['raw']."""
    ensure_built()
    cmd = [BIN[impl]]
    for k, v in kw.items():
        if v is None:
            continue
        if isinstance(v, (list, tuple, np.ndarray)):
            v = ",".join(f"{float(x):.17g}" for x in v)
        cmd += ["--" + k.replace("_", "-"), str(v)]
    if per_chain:
        cmd.append("--per-chain")
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    r = {"raw": out, "cmd": " ".join(os.path.relpath(c, ROOT) if c.startswith(ROOT) else c for c in cmd)}
    for key, name in (("<x^2>", "x2"), ("<x_0>", "x0"), ("frac(x0>0)", "pos")):
        m = re.search(re.escape(key) + r"\s*:\s*(\S+) \+- (\S+)\s+exact (\S+)\s+dev (\S+)", out)
        r[name], r[name + "_err"], r[name + "_exact"], r[name + "_dev"] = (float(v) for v in m.groups())
    for key in ("acceptance", "crossings", "mode switches", "var(x^2)", "tau_int", "ESS", "time_s", "steps_per_s", "ESS_per_s"):
        r[key.replace("(x^2)", "_x2").replace(" ", "_")] = float(re.search(re.escape(key) + r"\s*:\s*(\S+)", out).group(1))
    if per_chain:
        rows = [l.split() for l in out.split("switches\n", 1)[1].strip().splitlines()]
        arr = np.array(rows, float)
        r.update(q=arr[:, 1], x0s=arr[:, 2], poss=arr[:, 3], accs=arr[:, 4], crosses=arr[:, 5], switches=arr[:, 6])
    return r
