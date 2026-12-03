//! Metropolis sampler for p(x) ∝ exp(-|x-a|^2) + exp(-|x+a|^2); same algorithm, RNG,
//! seeding and output format as impl/cpp. Zero dependencies: std::thread::scope + handwritten xoshiro256++.
//!
//! usage: metro_rust --d 3 --a 4,4,0 --delta 0.5 --n-flip 10 --N 1000000 --n-chains 8 --seed 42
//!                   [--threads T] [--burn B] [--proposal uniform|gauss] [--x0 x,y,z] [--per-chain]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn splitmix64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

struct Xoshiro256pp {
    s: [u64; 4],
    spare: Option<f64>,
}

impl Xoshiro256pp {
    fn new(seed: u64, chain: u64) -> Self {
        let mut sm = seed ^ (chain + 1).wrapping_mul(0xD1B54A32D192ED03);
        let mut s = [0u64; 4];
        for w in s.iter_mut() {
            *w = splitmix64(&mut sm);
        }
        Self { s, spare: None }
    }
    #[inline(always)]
    fn next(&mut self) -> u64 {
        let s = &mut self.s;
        let r = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    #[inline(always)]
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    #[inline(always)]
    fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.uniform();
        let u2 = self.uniform();
        let r = (-2.0 * (-u1).ln_1p()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * th.sin());
        r * th.cos()
    }
}

#[derive(Clone)]
struct Params {
    d: usize,
    a: Vec<f64>,
    delta: f64,
    n_flip: u64,
    n: u64,
    n_chains: usize,
    seed: u64,
    threads: usize,
    burn: u64,
    gauss: bool,
    x0: Vec<f64>,
    per_chain: bool,
}

#[derive(Default, Clone, Copy)]
struct ChainStats {
    q: f64,
    q2: f64,
    x0: f64,
    pos: f64,
    acc: u64,
    cross: u64,
    sw: u64,
}

#[inline(always)]
fn log_p(x2: f64, xa: f64, a2: f64) -> f64 {
    let t = (2.0 * xa).abs();
    -(x2 + a2) + t + (-2.0 * t).exp().ln_1p()
}

fn sign(v: f64) -> i32 {
    (v > 0.0) as i32 - (v < 0.0) as i32
}

fn run_chain(p: &Params, c: usize) -> ChainStats {
    let d = p.d;
    let mut rng = Xoshiro256pp::new(p.seed, c as u64);
    let mut x: Vec<f64> = if p.x0.is_empty() { p.a.clone() } else { p.x0.clone() };
    let mut xn = vec![0.0; d];
    let mask: Vec<bool> = p.a.iter().map(|&v| v != 0.0).collect();
    let a2: f64 = p.a.iter().map(|v| v * v).sum();
    let mut x2 = 0.0;
    let mut xa = 0.0; // x.a of the current point
    for i in 0..d {
        x2 += x[i] * x[i];
        xa += x[i] * p.a[i];
    }
    let mut lp = log_p(x2, xa, a2);
    let mut n_acc: u64 = 0;
    let mut st = ChainStats::default();
    let mut prev = sign(x[0]);
    // mode switches with hysteresis (see impl/cpp)
    let mut mode: i32 = if xa >= 0.0 { 1 } else { -1 };
    let total = p.burn + p.n;
    for t in 0..total {
        let mut nx2 = 0.0;
        let mut nxa = 0.0;
        if p.gauss {
            for i in 0..d {
                xn[i] = x[i] + p.delta * rng.normal();
                nx2 += xn[i] * xn[i];
                nxa += xn[i] * p.a[i];
            }
        } else {
            for i in 0..d {
                xn[i] = x[i] + (2.0 * rng.uniform() - 1.0) * p.delta;
                nx2 += xn[i] * xn[i];
                nxa += xn[i] * p.a[i];
            }
        }
        let lpn = log_p(nx2, nxa, a2);
        let dl = lpn - lp;
        let accept = dl > 0.0 || rng.uniform().ln() < dl;
        if accept {
            std::mem::swap(&mut x, &mut xn);
            x2 = nx2;
            xa = nxa;
            lp = lpn;
            n_acc += 1;
            if t >= p.burn {
                st.acc += 1;
            }
            if p.n_flip > 0 && n_acc % p.n_flip == 0 {
                for i in 0..d {
                    if mask[i] {
                        x[i] = -x[i];
                    }
                }
                xa = -xa;
            }
        }
        let mut switched = false;
        if a2 > 0.0 {
            let s = xa / a2;
            if mode > 0 && s < -0.5 {
                mode = -1;
                switched = true;
            } else if mode < 0 && s > 0.5 {
                mode = 1;
                switched = true;
            }
        }
        if t >= p.burn {
            st.sw += switched as u64;
            let q = x2 / d as f64;
            st.q += q;
            st.q2 += q * q;
            st.x0 += x[0];
            st.pos += (x[0] > 0.0) as u64 as f64;
            let sg = sign(x[0]);
            if sg != prev && prev != 0 {
                st.cross += 1;
            }
            prev = sg;
        } else if t + 1 == p.burn {
            prev = sign(x[0]);
        }
    }
    let n = p.n as f64;
    st.q /= n;
    st.q2 /= n;
    st.x0 /= n;
    st.pos /= n;
    st
}

/// C-style %.4e formatting (e.g. 7.4593e+07) so the output matches impl/cpp
fn sci(v: f64) -> String {
    let s = format!("{:.4e}", v);
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    format!("{}e{}{:02}", m, if e < 0 { '-' } else { '+' }, e.abs())
}

fn parse_list(s: &str) -> Vec<f64> {
    s.split(',').map(|v| v.trim().parse::<f64>().expect("bad number")).collect()
}

fn mean_err(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let s: f64 = v.iter().map(|x| (x - m) * (x - m)).sum();
    let e = if v.len() > 1 { (s / (n - 1.0) / n).sqrt() } else { f64::NAN };
    (m, e)
}

fn main() {
    let mut p = Params {
        d: 3,
        a: vec![4.0, 4.0, 0.0],
        delta: 0.5,
        n_flip: 10,
        n: 1_000_000,
        n_chains: 8,
        seed: 42,
        threads: 0,
        burn: 0,
        gauss: false,
        x0: vec![],
        per_chain: false,
    };
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        let k = args[i].as_str();
        let val = |i: usize| -> &str {
            args.get(i + 1).unwrap_or_else(|| panic!("missing value for {}", k)).as_str()
        };
        match k {
            "--d" => p.d = val(i).parse().unwrap(),
            "--a" => p.a = parse_list(val(i)),
            "--delta" => p.delta = val(i).parse().unwrap(),
            "--n-flip" => p.n_flip = val(i).parse().unwrap(),
            "--N" => p.n = val(i).parse::<f64>().unwrap() as u64,
            "--n-chains" => p.n_chains = val(i).parse().unwrap(),
            "--seed" => p.seed = val(i).parse().unwrap(),
            "--threads" => p.threads = val(i).parse().unwrap(),
            "--burn" => p.burn = val(i).parse::<f64>().unwrap() as u64,
            "--proposal" => p.gauss = val(i) == "gauss",
            "--x0" => p.x0 = parse_list(val(i)),
            "--per-chain" => {
                p.per_chain = true;
                i += 1;
                continue;
            }
            _ => {
                eprintln!("unknown option {}", k);
                std::process::exit(1);
            }
        }
        i += 2;
    }
    if p.a.len() == 1 && p.d > 1 {
        p.a = vec![p.a[0]; p.d];
    }
    assert!(p.a.len() == p.d && (p.x0.is_empty() || p.x0.len() == p.d), "a and x0 must have d components");
    let threads = if p.threads > 0 {
        p.threads
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    };

    let mut stats = vec![ChainStats::default(); p.n_chains];
    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    {
        // dynamic scheduling: each thread pulls the next chain index
        let results: Vec<Vec<(usize, ChainStats)>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|_| {
                    let p = &p;
                    let next = &next;
                    s.spawn(move || {
                        let mut out = Vec::new();
                        loop {
                            let c = next.fetch_add(1, Ordering::Relaxed);
                            if c >= p.n_chains {
                                break;
                            }
                            out.push((c, run_chain(p, c)));
                        }
                        out
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for v in results {
            for (c, st) in v {
                stats[c] = st;
            }
        }
    }
    let wall = t0.elapsed().as_secs_f64();

    let q: Vec<f64> = stats.iter().map(|s| s.q).collect();
    let x0: Vec<f64> = stats.iter().map(|s| s.x0).collect();
    let pos: Vec<f64> = stats.iter().map(|s| s.pos).collect();
    let nc = p.n_chains as f64;
    let acc = stats.iter().map(|s| s.acc as f64 / p.n as f64).sum::<f64>() / nc;
    let cross = stats.iter().map(|s| s.cross as f64).sum::<f64>() / nc;
    let sw = stats.iter().map(|s| s.sw as f64).sum::<f64>() / nc;
    let varq = stats.iter().map(|s| s.q2 - s.q * s.q).sum::<f64>() / nc;
    let (qm, qe) = mean_err(&q);
    let (xm, xe) = mean_err(&x0);
    let (pm, pe) = mean_err(&pos);
    let a2: f64 = p.a.iter().map(|v| v * v).sum();
    let exact = a2 / p.d as f64 + 0.5;
    let tau = qe * qe * nc * p.n as f64 / (2.0 * varq);
    let total = p.n as f64 * nc;
    let ess = total / (2.0 * tau);

    println!("impl         : rust");
    println!("d            : {}", p.d);
    println!("a            : {}", p.a.iter().map(|v| format!("{}", v)).collect::<Vec<_>>().join(" "));
    println!("delta        : {}", p.delta);
    println!("n_flip       : {}", p.n_flip);
    println!("N            : {}", p.n);
    println!("n_chains     : {}", p.n_chains);
    println!("seed         : {}", p.seed);
    println!("threads      : {}", threads);
    println!("burn         : {}", p.burn);
    println!("proposal     : {}", if p.gauss { "gauss" } else { "uniform" });
    println!("<x^2>        : {:.6} +- {:.6}   exact {:.6}   dev {:+.2} sigma", qm, qe, exact, (qm - exact) / qe);
    println!("<x_0>        : {:+.6} +- {:.6}   exact {:.6}   dev {:+.2} sigma", xm, xe, 0.0, xm / xe);
    println!("frac(x0>0)   : {:.6} +- {:.6}   exact {:.6}   dev {:+.2} sigma", pm, pe, 0.5, (pm - 0.5) / pe);
    println!("acceptance   : {:.6}", acc);
    println!("crossings    : {:.2} per chain", cross);
    println!("mode switches: {:.2} per chain", sw);
    println!("var(x^2)     : {:.6}", varq);
    println!("tau_int      : {:.4}", tau);
    println!("ESS          : {:.1}", ess);
    println!("time_s       : {:.4}", wall);
    println!("steps_per_s  : {}", sci(total / wall));
    println!("ESS_per_s    : {}", sci(ess / wall));
    if p.per_chain {
        println!("chain     <x^2>        <x_0>       frac   acc       crossings  switches");
        for (c, s) in stats.iter().enumerate() {
            println!("{:5}  {:.8}  {:+.8}  {:.6}  {:.6}  {}  {}", c, s.q, s.x0, s.pos, s.acc as f64 / p.n as f64, s.cross, s.sw);
        }
    }
}
