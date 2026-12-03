// Metropolis sampler for p(x) ∝ exp(-|x-a|^2) + exp(-|x+a|^2), one chain per OpenMP thread.
// Log-space acceptance with cached log p, running f64 sums (no stored chain), xoshiro256++.
// Counts sign changes of x_0 (crossings) and mode switches between x.a/|a|^2 > 1/2 and < -1/2 (hysteresis).
//
// usage: metro_cpp --d 3 --a 4,4,0 --delta 0.5 --n-flip 10 --N 1000000 --n-chains 8 --seed 42
//                  [--threads T] [--burn B] [--proposal uniform|gauss] [--x0 x,y,z] [--per-chain]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <omp.h>

// ---------------- RNG: splitmix64 seeding + xoshiro256++ ----------------
static inline uint64_t splitmix64(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
struct Xoshiro256pp {
    uint64_t s[4];
    explicit Xoshiro256pp(uint64_t seed, uint64_t chain) {
        // independent stream per chain: mix seed and chain index through splitmix64
        uint64_t sm = seed ^ ((chain + 1) * 0xD1B54A32D192ED03ULL);
        for (auto &w : s) w = splitmix64(sm);
    }
    inline uint64_t next() {
        const uint64_t r = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return r;
    }
    inline double uniform() { return (next() >> 11) * 0x1.0p-53; }  // [0,1)
    // standard normal via Box-Muller (one spare cached)
    bool has_spare = false; double spare = 0;
    inline double normal() {
        if (has_spare) { has_spare = false; return spare; }
        double u1 = uniform(), u2 = uniform();
        double r = std::sqrt(-2.0 * std::log1p(-u1));   // 1-u1 in (0,1]
        double th = 2.0 * M_PI * u2;
        spare = r * std::sin(th); has_spare = true;
        return r * std::cos(th);
    }
};

struct Params {
    int d = 3; std::vector<double> a{4, 4, 0}; double delta = 0.5; long n_flip = 10;
    long N = 1000000; int n_chains = 8; uint64_t seed = 42; int threads = 0; long burn = 0;
    bool gauss = false; std::vector<double> x0; bool per_chain = false;
};

struct ChainStats { double q = 0, q2 = 0, x0 = 0, pos = 0; long acc = 0, cross = 0, sw = 0; };

// log p(x) = logaddexp(-|x-a|^2, -|x+a|^2) = -(|x|^2+|a|^2) + |2 x.a| + log1p(exp(-2|2 x.a|))
static inline double log_p(double x2, double xa, double a2) {
    double t = std::fabs(2.0 * xa);
    return -(x2 + a2) + t + std::log1p(std::exp(-2.0 * t));
}

static ChainStats run_chain(const Params &P, int c) {
    const int d = P.d;
    Xoshiro256pp rng(P.seed, (uint64_t)c);
    std::vector<double> x(P.x0.empty() ? P.a : P.x0), xn(d);
    std::vector<char> mask(d);
    double a2 = 0;
    for (int i = 0; i < d; i++) { a2 += P.a[i] * P.a[i]; mask[i] = P.a[i] != 0.0; }
    double x2 = 0, xa = 0;   // |x|^2 and x.a of the current point
    for (int i = 0; i < d; i++) { x2 += x[i] * x[i]; xa += x[i] * P.a[i]; }
    double lp = log_p(x2, xa, a2);
    long n_acc = 0;
    ChainStats st;
    int prev = (x[0] > 0) - (x[0] < 0);
    // mode switches with hysteresis: s = x.a/|a|^2 is +1 at +a and -1 at -a; a switch is counted when s crosses
    // the far threshold (-1/2 coming from +a, +1/2 coming from -a)
    int mode = xa >= 0 ? 1 : -1;
    const long total = P.burn + P.N;
    for (long t = 0; t < total; t++) {
        double nx2 = 0, nxa = 0;
        if (P.gauss) {
            for (int i = 0; i < d; i++) {
                xn[i] = x[i] + P.delta * rng.normal();
                nx2 += xn[i] * xn[i]; nxa += xn[i] * P.a[i];
            }
        } else {
            for (int i = 0; i < d; i++) {
                xn[i] = x[i] + (2.0 * rng.uniform() - 1.0) * P.delta;
                nx2 += xn[i] * xn[i]; nxa += xn[i] * P.a[i];
            }
        }
        double lpn = log_p(nx2, nxa, a2);
        double dl = lpn - lp;
        bool accept = dl > 0.0 || std::log(rng.uniform()) < dl;
        if (accept) {
            x.swap(xn); x2 = nx2; xa = nxa; lp = lpn; n_acc++;
            if (t >= P.burn) st.acc++;
            if (P.n_flip > 0 && n_acc % P.n_flip == 0) {      // F leaves |x|^2 and log p unchanged
                for (int i = 0; i < d; i++) if (mask[i]) x[i] = -x[i];
                xa = -xa;
            }
        }
        bool switched = false;
        if (a2 > 0) {
            double s = xa / a2;
            if (mode > 0 && s < -0.5) { mode = -1; switched = true; }
            else if (mode < 0 && s > 0.5) { mode = 1; switched = true; }
        }
        if (t >= P.burn) {
            st.sw += switched;
            double q = x2 / d;
            st.q += q; st.q2 += q * q; st.x0 += x[0]; st.pos += x[0] > 0;
            int sg = (x[0] > 0) - (x[0] < 0);
            if (sg != prev && prev != 0) st.cross++;
            prev = sg;
        } else if (t == P.burn - 1) {
            prev = (x[0] > 0) - (x[0] < 0);
        }
    }
    double n = (double)P.N;
    st.q /= n; st.q2 /= n; st.x0 /= n; st.pos /= n;
    return st;
}

static std::vector<double> parse_list(const char *s) {
    std::vector<double> v; std::string str(s); size_t p = 0;
    while (p <= str.size()) {
        size_t q = str.find(',', p); if (q == std::string::npos) q = str.size();
        v.push_back(std::atof(str.substr(p, q - p).c_str())); p = q + 1;
    }
    return v;
}

static void mean_err(const std::vector<double> &v, double &m, double &e) {
    m = 0; for (double x : v) m += x; m /= v.size();
    double s = 0; for (double x : v) s += (x - m) * (x - m);
    e = v.size() > 1 ? std::sqrt(s / (v.size() - 1) / v.size()) : NAN;
}

int main(int argc, char **argv) {
    Params P;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto val = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(1); } return argv[++i]; };
        if (k == "--d") P.d = std::atoi(val());
        else if (k == "--a") P.a = parse_list(val());
        else if (k == "--delta") P.delta = std::atof(val());
        else if (k == "--n-flip") P.n_flip = std::atol(val());
        else if (k == "--N") P.N = (long)std::atof(val());
        else if (k == "--n-chains") P.n_chains = std::atoi(val());
        else if (k == "--seed") P.seed = std::strtoull(val(), nullptr, 10);
        else if (k == "--threads") P.threads = std::atoi(val());
        else if (k == "--burn") P.burn = (long)std::atof(val());
        else if (k == "--proposal") P.gauss = std::string(val()) == "gauss";
        else if (k == "--x0") P.x0 = parse_list(val());
        else if (k == "--per-chain") P.per_chain = true;
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    if ((int)P.a.size() == 1 && P.d > 1) P.a.assign(P.d, P.a[0]);   // --a 4 means a_i = 4 for all i
    if ((int)P.a.size() != P.d || (!P.x0.empty() && (int)P.x0.size() != P.d)) {
        fprintf(stderr, "a and x0 must have d components\n"); return 1;
    }
    if (P.threads > 0) omp_set_num_threads(P.threads);
    int threads_used = P.threads > 0 ? P.threads : omp_get_max_threads();

    std::vector<ChainStats> S(P.n_chains);
    auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 1)
    for (int c = 0; c < P.n_chains; c++) S[c] = run_chain(P, c);
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<double> q(P.n_chains), x0(P.n_chains), pos(P.n_chains);
    double acc = 0, cross = 0, sw = 0, varq = 0;
    for (int c = 0; c < P.n_chains; c++) {
        q[c] = S[c].q; x0[c] = S[c].x0; pos[c] = S[c].pos;
        acc += (double)S[c].acc / P.N; cross += S[c].cross; sw += S[c].sw; varq += S[c].q2 - S[c].q * S[c].q;
    }
    acc /= P.n_chains; cross /= P.n_chains; sw /= P.n_chains; varq /= P.n_chains;
    double qm, qe, xm, xe, pm, pe;
    mean_err(q, qm, qe); mean_err(x0, xm, xe); mean_err(pos, pm, pe);
    double a2 = 0; for (double v : P.a) a2 += v * v;
    double exact = a2 / P.d + 0.5;
    // tau from the spread of chain means: Var(chain mean) = 2 tau Var(q) / N
    double tau = qe * qe * P.n_chains * P.N / (2.0 * varq);
    double total = (double)P.N * P.n_chains;
    double ess = total / (2.0 * tau);

    printf("impl         : cpp\n");
    printf("d            : %d\n", P.d);
    printf("a            :"); for (double v : P.a) printf(" %g", v); printf("\n");
    printf("delta        : %g\n", P.delta);
    printf("n_flip       : %ld\n", P.n_flip);
    printf("N            : %ld\n", P.N);
    printf("n_chains     : %d\n", P.n_chains);
    printf("seed         : %llu\n", (unsigned long long)P.seed);
    printf("threads      : %d\n", threads_used);
    printf("burn         : %ld\n", P.burn);
    printf("proposal     : %s\n", P.gauss ? "gauss" : "uniform");
    printf("<x^2>        : %.6f +- %.6f   exact %.6f   dev %+.2f sigma\n", qm, qe, exact, (qm - exact) / qe);
    printf("<x_0>        : %+.6f +- %.6f   exact %.6f   dev %+.2f sigma\n", xm, xe, 0.0, xm / xe);
    printf("frac(x0>0)   : %.6f +- %.6f   exact %.6f   dev %+.2f sigma\n", pm, pe, 0.5, (pm - 0.5) / pe);
    printf("acceptance   : %.6f\n", acc);
    printf("crossings    : %.2f per chain\n", cross);
    printf("mode switches: %.2f per chain\n", sw);
    printf("var(x^2)     : %.6f\n", varq);
    printf("tau_int      : %.4f\n", tau);
    printf("ESS          : %.1f\n", ess);
    printf("time_s       : %.4f\n", wall);
    printf("steps_per_s  : %.4e\n", total / wall);
    printf("ESS_per_s    : %.4e\n", ess / wall);
    if (P.per_chain) {
        printf("chain     <x^2>        <x_0>       frac   acc       crossings  switches\n");
        for (int c = 0; c < P.n_chains; c++)
            printf("%5d  %.8f  %+.8f  %.6f  %.6f  %ld  %ld\n", c, S[c].q, S[c].x0, S[c].pos,
                   (double)S[c].acc / P.N, S[c].cross, S[c].sw);
    }
    return 0;
}
