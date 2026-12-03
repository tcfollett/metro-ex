"""Peak configurations shared by exp 11, 12 and 13 (d = 3, beta = 1)."""
import numpy as np


def configs():
    c = {}
    ang = 2 * np.pi * np.arange(3) / 3
    c["K3 ring r=4, equal"] = (np.stack([4 * np.cos(ang), 4 * np.sin(ang), np.zeros(3)], 1), np.ones(3) / 3)
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3) * 5
    c["K4 tetrahedron r=5, w=.4/.3/.2/.1"] = (tet, np.array([0.4, 0.3, 0.2, 0.1]))
    rng = np.random.default_rng(11)
    m5 = rng.uniform(-6, 6, (5, 3))
    w5 = rng.dirichlet(np.ones(5))
    c["K5 random (seed 11), random w"] = (m5, w5)
    return c


def min_distance(m):
    d = np.sqrt(((m[:, None] - m[None]) ** 2).sum(-1))
    return d[np.triu_indices(len(m), 1)].min()
