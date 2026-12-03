"""Parallel tempering (replica exchange), vectorised over independent PT ensembles.

Replica t samples p(x)^(1/T_t) with a uniform random-walk proposal of size delta*sqrt(T_t) (a tempered Gaussian peak
is sqrt(T) wider). After every step, swaps between neighbouring temperatures are proposed (even pairs on even
steps, odd pairs on odd steps) and accepted with min(1, exp((b_t - b_{t+1}) (log p(x_{t+1}) - log p(x_t)))).
No knowledge of the symmetry or of the peak positions is used. Statistics are taken from the T = 1 replica.
"""
import time
import numpy as np


def run_pt(mix, n_ens, N, delta, temps, seed, x0, burn=0):
    rng = np.random.default_rng(seed)
    T = np.asarray(temps, float)
    nT, d = len(T), mix.d
    beta = 1.0 / T
    X = np.tile(np.asarray(x0, float), (n_ens, nT, 1))
    lp = mix.logp(X.reshape(-1, d)).reshape(n_ens, nT)       # untempered log p
    step = (delta * np.sqrt(T))[None, :, None]
    acc = np.zeros(nT)
    sw_try = np.zeros(nT - 1)
    sw_acc = np.zeros(nT - 1)
    s_q = np.zeros(n_ens)
    s_x = np.zeros((n_ens, d))
    s_pos = np.zeros(n_ens)
    occ = np.zeros((n_ens, mix.K))
    switches = np.zeros(n_ens)
    prev = mix.nearest(X[:, 0])
    # replica labels for round trips: a walker's trip counts when it goes from T_min to T_max and back
    label = np.tile(np.arange(nT), (n_ens, 1))
    last_end = np.full((n_ens, nT), -1)          # per walker: last extreme visited (0 = cold, 1 = hot)
    last_end[:, 0] = 0
    last_end[:, -1] = 1
    round_trips = np.zeros(n_ens)
    t0 = time.perf_counter()
    pairs_even = np.arange(0, nT - 1, 2)
    pairs_odd = np.arange(1, nT - 1, 2)
    rows = np.arange(n_ens)[:, None]
    for t in range(burn + N):
        Xn = X + (2 * rng.random(X.shape) - 1) * step
        lpn = mix.logp(Xn.reshape(-1, d)).reshape(n_ens, nT)
        ok = np.log(rng.random((n_ens, nT))) < beta * (lpn - lp)
        X = np.where(ok[..., None], Xn, X)
        lp = np.where(ok, lpn, lp)
        if t >= burn:
            acc += ok.mean(0)
        pr = pairs_even if t % 2 == 0 else pairs_odd
        if len(pr):
            dlt = (beta[pr] - beta[pr + 1]) * (lp[:, pr + 1] - lp[:, pr])
            sw = np.log(rng.random((n_ens, len(pr)))) < dlt
            i0 = pr[None, :].repeat(n_ens, 0)
            r_ = rows.repeat(len(pr), 1)
            a_, b_ = i0[sw], i0[sw] + 1
            rr = r_[sw]
            X[rr, a_], X[rr, b_] = X[rr, b_].copy(), X[rr, a_].copy()
            lp[rr, a_], lp[rr, b_] = lp[rr, b_].copy(), lp[rr, a_].copy()
            label[rr, a_], label[rr, b_] = label[rr, b_].copy(), label[rr, a_].copy()
            if t >= burn:
                sw_try[pr] += n_ens
                sw_acc[pr] += sw.sum(0)
        # round trips: walker at the cold end that last visited the hot end completes a trip
    # (summed over all walkers of an ensemble)
        cold, hot = label[:, 0], label[:, -1]
        ii = np.arange(n_ens)
        done = last_end[ii, cold] == 1
        if t >= burn:
            round_trips += done
        last_end[ii, cold] = 0
        last_end[ii, hot] = 1
        if t >= burn:
            x = X[:, 0]
            s_q += (x * x).mean(1)
            s_x += x
            s_pos += x[:, 0] > 0
            k = mix.nearest(x)
            occ[np.arange(n_ens), k] += 1
            switches += k != prev
            prev = k
    return dict(q=s_q / N, x=s_x / N, pos=s_pos / N, occ=occ / N, switches=switches, acc=acc / N,
                swap_acc=sw_acc / np.maximum(sw_try, 1), round_trips=round_trips, wall=time.perf_counter() - t0)
