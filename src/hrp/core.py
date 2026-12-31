"""The three allocation methods of the paper: HRP (stages 1-3), inverse variance (IVP) and long-only minimum
variance (the CLA portfolio the paper's code returns). Ported from the paper's Python 2 code to NumPy."""
from __future__ import annotations

import warnings

import numpy as np
import scipy.cluster.hierarchy as sch


def correl_dist(corr: np.ndarray) -> np.ndarray:
    """d_ij = sqrt((1 - rho_ij) / 2), a proper metric (Appendix A.1)."""
    return np.sqrt(np.clip((1 - corr) / 2.0, 0.0, None))


def dist_of_dist(d: np.ndarray) -> np.ndarray:
    """Euclidean distance between the columns of D (Stage 1, second step)."""
    diff = d[:, :, None] - d[:, None, :]
    return np.sqrt((diff ** 2).sum(axis=0))


def tree(corr: np.ndarray, method: str = "single") -> np.ndarray:
    """Linkage matrix. As in the paper's code, scipy receives the N x N distance matrix as N observations, so it
    clusters on the Euclidean distance between its columns, the paper's d-tilde."""
    with warnings.catch_warnings():               # scipy warns that a square matrix looks like distances; here it is
        warnings.simplefilter("ignore")            # meant to be read as observations, exactly as in the paper's code
        return sch.linkage(correl_dist(corr), method)


def quasi_diag(link: np.ndarray) -> list[int]:
    """Stage 2: replace each cluster by its two constituents, top down, keeping the order (Code snippet 1)."""
    link = link.astype(int)
    n = link[-1, 3]
    order = [link[-1, 0], link[-1, 1]]
    while max(order) >= n:
        out = []
        for i in order:
            out.extend([link[i - n, 0], link[i - n, 1]] if i >= n else [i])
        order = out
    return [int(i) for i in order]


def ivp(cov: np.ndarray) -> np.ndarray:
    w = 1.0 / np.diag(cov)
    return w / w.sum()


def cluster_var(cov: np.ndarray, items: list[int]) -> float:
    c = cov[np.ix_(items, items)]
    w = ivp(c)
    return float(w @ c @ w)


def rec_bipart(cov: np.ndarray, order: list[int]) -> np.ndarray:
    """Stage 3: split each list in half by count and share weight in inverse proportion to cluster variance."""
    w = np.ones(cov.shape[0])
    clusters = [order]
    while clusters:
        clusters = [c[j:k] for c in clusters for j, k in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters), 2):
            a, b = clusters[i], clusters[i + 1]
            va, vb = cluster_var(cov, a), cluster_var(cov, b)
            alpha = 1 - va / (va + vb)
            w[a] *= alpha
            w[b] *= 1 - alpha
    return w


def hrp(cov: np.ndarray, corr: np.ndarray, method: str = "single") -> np.ndarray:
    return rec_bipart(cov, quasi_diag(tree(corr, method)))


def min_var(cov: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Long-only, fully invested minimum variance by an active-set method.

    Free set F: w_F = S_FF^-1 1 / (1' S_FF^-1 1). Drop the most negative weight until all are non-negative, then add
    back any excluded asset whose marginal variance is below the multiplier (KKT check). The upper bound of 1 cannot
    bind with full investment unless one asset takes everything, which the KKT check also covers.
    """
    n = cov.shape[0]
    free = list(range(n))
    for _ in range(4 * n):
        while True:
            c = cov[np.ix_(free, free)]
            x = np.linalg.solve(c, np.ones(len(free)))
            wf = x / x.sum()
            if wf.min() >= -tol:
                break
            free.pop(int(wf.argmin()))
        w = np.zeros(n)
        w[free] = np.clip(wf, 0, None)
        w /= w.sum()
        g = cov @ w
        lam = float(w @ g)
        out = [i for i in range(n) if i not in free]
        viol = [i for i in out if g[i] < lam - 1e-14]
        if not viol:
            return w
        free = sorted(free + [min(viol, key=lambda i: g[i])])
    return w


def equal(cov: np.ndarray) -> np.ndarray:
    return np.full(cov.shape[0], 1.0 / cov.shape[0])
