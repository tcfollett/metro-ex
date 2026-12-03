"""Exact moments of an equal-width Gaussian mixture

    p(x) ∝ sum_k w_k exp(-beta |x - m_k|^2),   sigma^2 = 1/(2 beta).

All components have the same width, hence the same normalisation, so the
(normalised) prefactors w_k are the true mixture weights.
"""
import numpy as np
from math import erf, sqrt


def sigma2(beta=1.0):
    return 1.0 / (2.0 * beta)


def mixture(centres, weights=None, beta=1.0):
    """Exact moments. Returns a dict with
    mean_i  : <x_i> = sum_k w_k m_ki
    x2_i    : <x_i^2> = sigma^2 + sum_k w_k m_ki^2
    x2      : <x^2> = mean over components of x2_i   (what (seq**2).mean() estimates)
    absx2   : <|x|^2>
    var_q   : variance of q = |x|^2/d for an iid draw (for iid error bars)
    frac_pos: P(x_0 > 0)
    """
    m = np.atleast_2d(np.asarray(centres, float))
    K, d = m.shape
    w = np.full(K, 1.0 / K) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    s2 = sigma2(beta)
    mean_i = w @ m
    x2_i = s2 + w @ m**2
    # per component: |x|^2 = |m|^2 + 2 m.xi + |xi|^2 with xi ~ N(0, s2 I)
    e1 = np.sum(m**2, 1) + d * s2                       # E|x|^2
    var1 = 4 * np.sum(m**2, 1) * s2 + 2 * d * s2**2     # Var|x|^2
    e2 = var1 + e1**2                                   # E|x|^4
    var_absx2 = w @ e2 - (w @ e1) ** 2
    s = sqrt(s2)
    frac_pos = float(sum(wk * 0.5 * (1 + erf(mk / (s * sqrt(2)))) for wk, mk in zip(w, m[:, 0])))
    return dict(mean_i=mean_i, x2_i=x2_i, x2=x2_i.mean(), absx2=x2_i.sum(),
                var_q=var_absx2 / d**2, frac_pos=frac_pos)


def two_peaks(a, w_plus=0.5, beta=1.0):
    """Peaks at +a and -a with weights w_plus, 1-w_plus."""
    a = np.asarray(a, float)
    return mixture(np.stack([a, -a]), [w_plus, 1 - w_plus], beta)


if __name__ == "__main__":
    e = two_peaks([4, 4, 0])
    print(e)
    assert abs(e["x2"] - 67 / 6) < 1e-12 and abs(e["absx2"] - 33.5) < 1e-12
