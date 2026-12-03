"""Verify all implementations against the exact answer (|dev| < 3 sigma for <x^2>, <x_0>, frac)
and check that cpp and rust produce bit-identical statistics.
Run from impl/ after building:  (cd cpp && make) ; (cd rust && cargo build --release)"""
import re
import subprocess
import sys

CPP = ["./cpp/build/metro_cpp"]
RUST = ["./rust/target/release/metro_rust"]
NPV = [sys.executable, "numpy_vec/metro_vec.py"]

CASES = [
    ("baseline d=3 a=(4,4,0)", "--N 1e6 --n-chains 64 --seed 1", "--N 5e4 --n-chains 256 --seed 1"),
    ("gauss proposal, far start + burn-in", "--N 1e6 --n-chains 64 --seed 2 --proposal gauss --delta 0.7 --x0 20,20,20 --burn 2000",
     "--N 5e4 --n-chains 256 --seed 2 --proposal gauss --delta 0.7 --x0 20,20,20 --burn 2000"),
    ("d=10, a_i=4, delta=0.2", "--d 10 --a 4 --delta 0.2 --N 1e6 --n-chains 64 --seed 3",
     "--d 10 --a 4 --delta 0.2 --N 5e4 --n-chains 256 --seed 3"),
    ("d=1, a=(3), n_flip=3", "--d 1 --a 3 --n-flip 3 --delta 1.0 --N 1e6 --n-chains 64 --seed 4",
     "--d 1 --a 3 --n-flip 3 --delta 1.0 --N 5e4 --n-chains 256 --seed 4"),
]


def parse(out):
    r = {}
    for key in ("<x^2>", "<x_0>", "frac(x0>0)"):
        m = re.search(re.escape(key) + r"\s*:\s*([-+\d.e]+) \+- ([\d.e]+)\s+exact ([-\d.e]+)\s+dev ([-+\d.einf]+)", out)
        r[key] = tuple(float(v) for v in m.groups())
    r["acc"] = float(re.search(r"acceptance\s*:\s*([\d.]+)", out).group(1))
    r["tau"] = float(re.search(r"tau_int\s*:\s*([\d.]+)", out).group(1))
    return r


def stats_part(out):
    return "\n".join(l for l in out.splitlines() if not re.match(r"(impl|time_s|steps_per_s|ESS_per_s)", l))


ok = True
for name, args, npargs in CASES:
    print(f"== {name}")
    outs = {}
    for impl, cmd, a in (("cpp", CPP, args), ("rust", RUST, args), ("numpy_vec", NPV, npargs)):
        out = subprocess.run(cmd + a.split(), capture_output=True, text=True, check=True).stdout
        outs[impl] = out
        r = parse(out)
        line = f"   {impl:9s} acc {r['acc']:.4f}  tau {r['tau']:6.2f}"
        for key in ("<x^2>", "<x_0>", "frac(x0>0)"):
            est, err, ex, dv = r[key]
            good = abs(dv) < 3
            ok &= good
            line += f" | {key} {est:.5f}±{err:.5f} (exact {ex:g}) {dv:+.2f}σ{'' if good else ' FAIL'}"
        print(line)
    same = stats_part(outs["cpp"]) == stats_part(outs["rust"])
    ok &= same
    print(f"   cpp vs rust statistics bit-identical: {same}")
print("ALL OK" if ok else "SOME CHECKS FAILED")
