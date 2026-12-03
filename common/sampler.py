"""General log-space Metropolis sampler, vectorised over chains (state shape (n_chains, d)).

Target: equal-width Gaussian mixture  p(x) ∝ sum_k w_k exp(-beta |x - m_k|^2).

Moves (each step):
  1. random walk: x' = x + delta * u, u uniform in [-1,1]^d ('uniform', as in the
     original code) or standard normal ('gauss'); accept if log U < log p(x') - log p(x).
  2. optional flip F (negate the components in flip_mask):
       flip='det' : applied deterministically, as in the original code
       flip='mh'  : proposed, accepted with min(1, p(Fx)/p(x))
     schedule='accepted': after every n_flip-th accepted random-walk step (original)
     schedule='steps'   : every n_flip-th step, independent of acceptance
  3. optional jump between centres every n_jump steps: k = nearest centre of x,
     j uniform among the others, x' = x + m_j - m_k; rejected unless the nearest
     centre of x' is j (so the reverse move exists), else accepted with
     min(1, p(x')/p(x)). The proposal is then symmetric -> plain Metropolis rule.

Everything uses the cached log p of the current point.
"""
import time
import numpy as np


class Mixture:
    def __init__(self, centres, weights=None, beta=1.0):
        self.m = np.atleast_2d(np.asarray(centres, float))
        self.K, self.d = self.m.shape
        w = np.full(self.K, 1.0 / self.K) if weights is None else np.asarray(weights, float)
        self.w = w / w.sum()
        self.logw = np.log(self.w)
        self.beta = beta

    @classmethod
    def two_peaks(cls, a, w_plus=0.5, beta=1.0):
        a = np.asarray(a, float)
        return cls(np.stack([a, -a]), [w_plus, 1 - w_plus], beta)

    def logp(self, x):
        """log p (unnormalised) for x of shape (n, d)."""
        d2 = ((x[:, None, :] - self.m[None, :, :]) ** 2).sum(-1)       # (n, K)
        return np.logaddexp.reduce(self.logw - self.beta * d2, axis=1)

    def nearest(self, x):
        return ((x[:, None, :] - self.m[None, :, :]) ** 2).sum(-1).argmin(1)


def run(mix, n_chains, N, delta, seed, x0=None, proposal="uniform",
        flip=None, n_flip=10, flip_mask=None, schedule="accepted",
        n_jump=0, burn=0, store=False, beta=1.0):
    """Run n_chains independent chains for burn + N steps; statistics use the last N.

    beta: inverse temperature applied on top of the mixture (p^beta), for tempering.
    Returns a dict of per-chain statistics (and the stored chain if store=True).
    """
    rng = np.random.default_rng(seed)
    d = mix.d
    if x0 is None:
        x0 = mix.m[0]
    x = np.array(np.broadcast_to(np.asarray(x0, float), (n_chains, d)))
    lp = beta * mix.logp(x)
    if flip is not None:
        mask = np.zeros(d, bool)
        mask[list(flip_mask) if flip_mask is not None else [0, 1]] = True
        sign = np.where(mask, -1.0, 1.0)
    n_acc = np.zeros(n_chains, np.int64)
    n_acc_stat = np.zeros(n_chains, np.int64)
    flip_acc = np.zeros(n_chains, np.int64)
    flip_try = 0
    jump_acc = np.zeros(n_chains, np.int64)
    jump_try = 0
    s_q = np.zeros(n_chains)
    s_q2 = np.zeros(n_chains)
    s_x = np.zeros((n_chains, d))
    s_pos = np.zeros(n_chains)
    occ = np.zeros((n_chains, mix.K))
    cross = np.zeros(n_chains, np.int64)
    prev_sign = np.sign(x[:, 0])
    chain = np.empty((n_chains, N, d)) if store else None
    rows = np.arange(n_chains)
    t0 = time.perf_counter()

    for t in range(burn + N):
        # 1. random walk
        if proposal == "uniform":
            step = (2 * rng.random((n_chains, d)) - 1) * delta
        else:
            step = rng.standard_normal((n_chains, d)) * delta
        xn = x + step
        lpn = beta * mix.logp(xn)
        acc = np.log(rng.random(n_chains)) < lpn - lp
        x[acc] = xn[acc]
        lp[acc] = lpn[acc]
        n_acc += acc
        if t >= burn:
            n_acc_stat += acc
        # 2. flip
        if flip is not None:
            if schedule == "accepted":
                due = acc & (n_acc % n_flip == 0)
            else:
                due = np.full(n_chains, (t + 1) % n_flip == 0)
            if due.any():
                flip_try += int(due.sum())
                if flip == "det":
                    x[due] *= sign
                    lp[due] = beta * mix.logp(x[due])   # unchanged if p is F-symmetric
                    flip_acc += due
                else:
                    xf = x[due] * sign
                    lpf = beta * mix.logp(xf)
                    ok = np.log(rng.random(len(xf))) < lpf - lp[due]
                    idx = np.flatnonzero(due)[ok]
                    x[idx] = xf[ok]
                    lp[idx] = lpf[ok]
                    flip_acc[idx] += 1
        # 3. jump between centres
        if n_jump and (t + 1) % n_jump == 0:
            jump_try += n_chains
            k = mix.nearest(x)
            j = (k + rng.integers(1, mix.K, n_chains)) % mix.K
            xj = x + mix.m[j] - mix.m[k]
            lpj = beta * mix.logp(xj)
            ok = (mix.nearest(xj) == j) & (np.log(rng.random(n_chains)) < lpj - lp)
            x[ok] = xj[ok]
            lp[ok] = lpj[ok]
            jump_acc += ok
        if t >= burn:
            q = (x * x).mean(1)
            s_q += q
            s_q2 += q * q
            s_x += x
            sg = x[:, 0] > 0
            s_pos += sg
            sgn = np.sign(x[:, 0])
            cross += (sgn != prev_sign) & (prev_sign != 0)
            prev_sign = sgn
            if mix.K > 1:
                occ[rows, mix.nearest(x)] += 1
            if store:
                chain[:, t - burn] = x
        elif t == burn - 1:
            prev_sign = np.sign(x[:, 0])

    wall = time.perf_counter() - t0
    out = dict(q=s_q / N, q2=s_q2 / N, x=s_x / N, pos=s_pos / N, acc=n_acc_stat / N,
               occ=occ / N, cross=cross, flip_acc=flip_acc, flip_try=flip_try,
               jump_acc=jump_acc, jump_try=jump_try, wall=wall, x_final=x, lp_final=lp)
    if store:
        out["chain"] = chain
    return out
