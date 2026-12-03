"""Error analysis: standard errors, autocorrelation time, ESS, blocking, R-hat."""
import numpy as np
from scipy import stats as _st


def mean_err(v, ddof=1):
    """Mean and standard error of the mean of independent values (ddof=1)."""
    v = np.asarray(v, float)
    return v.mean(), v.std(ddof=ddof) / np.sqrt(len(v))


def dev(est, err, exact):
    """Deviation from the exact value in units of the error bar."""
    return (est - exact) / err if err > 0 else np.inf * np.sign(est - exact)


def fmt(name, est, err, exact, w=22):
    return (f"{name:<{w}}: {est:.5f} +- {err:.5f}   exact {exact:.5f}   "
            f"dev {dev(est, err, exact):+.2f} sigma")


def acf(x, max_lag=None):
    """Normalised autocorrelation function of x (1-D, or 2-D = several chains,
    averaged over chains using each chain's own mean)."""
    x = np.atleast_2d(np.asarray(x, float))
    n = x.shape[1]
    x = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(x, n=2 * n, axis=1)
    c = np.fft.irfft(f * np.conj(f), axis=1)[:, :n].mean(axis=0)
    c /= c[0]
    return c if max_lag is None else c[:max_lag]


def tau_int(x, c=5.0):
    """Integrated autocorrelation time tau = 1/2 + sum_{t>=1} rho(t), with
    Sokal's automatic window (smallest W with W >= c*tau(W)).
    Var(mean) = 2 tau sigma^2 / N, ESS = N / (2 tau).
    Returns (tau, window)."""
    rho = acf(x)
    taus = 0.5 + np.cumsum(rho[1:])
    for W in range(1, len(taus)):
        if W >= c * taus[W - 1]:
            return taus[W - 1], W
    return taus[-1], len(taus)


def tau_err(tau, W, n):
    """Madras-Sokal estimate of the statistical error of tau."""
    return tau * np.sqrt(2.0 * (2 * W + 1) / n)


def ess(n, tau):
    return n / (2.0 * tau)


def batch_err(x, n_batches):
    """Error of the mean from non-overlapping batch means of one chain."""
    x = np.asarray(x, float)
    m = len(x) // n_batches
    b = x[: m * n_batches].reshape(n_batches, m).mean(axis=1)
    return b.std(ddof=1) / np.sqrt(n_batches)


def blocking(x):
    """Flyvbjerg-Petersen blocking with the automatic stopping rule of
    M. Jonsson, Phys. Rev. E 98, 043304 (2018).
    Returns (error, chosen_level, levels) where levels is a list of
    (level, n_blocks, naive_error, error_of_error) for plotting."""
    x = np.asarray(x, float)
    k = int(np.floor(np.log2(len(x))))
    x = x[len(x) - 2**k:]                 # keep the last 2^k points
    n = len(x)
    s, gamma, levels = np.zeros(k), np.zeros(k), []
    for i in range(k):
        nb = len(x)
        mu = x.mean()
        gamma[i] = np.sum((x[:-1] - mu) * (x[1:] - mu)) / nb
        s[i] = np.var(x)
        if nb > 1:
            e = np.sqrt(s[i] / (nb - 1))
            levels.append((i, nb, e, e / np.sqrt(2 * (nb - 1))))
        x = 0.5 * (x[0::2] + x[1::2])
    M = (np.cumsum(((gamma / s) ** 2 * 2 ** np.arange(1, k + 1)[::-1])[::-1]))[::-1]
    q = _st.chi2.ppf(0.99, np.arange(1, k + 1))
    for lvl in range(k):
        if M[lvl] < q[lvl]:
            break
    else:
        lvl = k - 1
    err = np.sqrt(s[lvl] / 2 ** (k - lvl))
    return err, lvl, levels


def gelman_rubin(chains):
    """Potential scale reduction factor R-hat (Gelman et al., BDA3, without
    splitting) for chains of shape (m, n)."""
    c = np.asarray(chains, float)
    m, n = c.shape
    means = c.mean(axis=1)
    B = n * means.var(ddof=1)
    W = c.var(axis=1, ddof=1).mean()
    var_hat = (n - 1) / n * W + B / n
    return np.sqrt(var_hat / W)


def split_rhat(chains):
    c = np.asarray(chains, float)
    h = c.shape[1] // 2
    return gelman_rubin(np.concatenate([c[:, :h], c[:, h:2 * h]]))
