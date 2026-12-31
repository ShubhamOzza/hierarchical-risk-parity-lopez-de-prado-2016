"""The paper's two data generators (Appendices A.3 and A.4) and the Monte Carlo loop."""
from __future__ import annotations

import random

import numpy as np

from . import core


def py2_randint(rng: random.Random, a: int, b: int) -> int:
    """Python 2's random.randint(a, b): a + int(random() * (b - a + 1)). Python 3 draws differently."""
    return a + int(rng.random() * (b - a + 1))


def example_data(cfg: dict) -> tuple[np.ndarray, list[int]]:
    """Appendix A.3: size0 standard normal series, then size1 noisy copies of randomly chosen ones."""
    e = cfg["example"]
    np.random.seed(seed=e["seed"])
    rng = random.Random(e["seed"])
    x = np.random.normal(0, 1, size=(e["n_obs"], e["size0"]))
    draw = (lambda: py2_randint(rng, 0, e["size0"] - 1)) if e["py2_randint"] else (lambda: rng.randint(0, e["size0"] - 1))
    cols = [draw() for _ in range(e["size1"])]
    y = x[:, cols] + np.random.normal(0, e["sigma1"], size=(e["n_obs"], len(cols)))
    return np.append(x, y, axis=1), cols


def mc_data(m: dict, rs: np.random.RandomState, rng: random.Random) -> tuple[np.ndarray, list[int], dict]:
    """Appendix A.4: as above plus two common shocks (on cols[0] and the first copy) and two specific shocks."""
    x = rs.normal(m["mu0"], m["sigma0"], size=(m["n_obs"], m["size0"]))
    cols = [py2_randint(rng, 0, m["size0"] - 1) for _ in range(m["size1"])]
    y = x[:, cols] + rs.normal(0, m["sigma0"] * m["sigma1F"], size=(m["n_obs"], len(cols)))
    x = np.append(x, y, axis=1)
    if not m.get("shocks", True):
        return x, cols, {}
    p1 = rs.randint(m["s_length"], m["n_obs"] - 1, size=2)
    x[np.ix_(p1, [cols[0], m["size0"]])] = np.array([[-0.5, -0.5], [2, 2]])
    p2 = rs.randint(m["s_length"], m["n_obs"] - 1, size=2)
    x[p2, cols[-1]] = np.array([-0.5, 2])
    return x, cols, {"common_days": p1.tolist(), "common_assets": [cols[0], m["size0"]], "specific_days": p2.tolist(),
                     "specific_asset": cols[-1]}


METHODS = {"ivp": lambda cov, corr: core.ivp(cov), "hrp": core.hrp, "cla": lambda cov, corr: core.min_var(cov)}


def one_run(x: np.ndarray, m: dict, keep_weights: bool = False):
    """Out-of-sample returns of each method, rebalancing every rebal days on the last s_length days."""
    r = {k: [] for k in METHODS}
    weights = {k: [] for k in METHODS}
    for p in range(m["s_length"], m["n_obs"], m["rebal"]):
        xs = x[p - m["s_length"]:p]
        cov, corr = np.cov(xs, rowvar=False), np.corrcoef(xs, rowvar=False)
        xo = x[p:p + m["rebal"]]
        for k, f in METHODS.items():
            w = f(cov, corr)
            r[k].append(xo @ w)
            if keep_weights:
                weights[k].append(w)
    r = {k: np.concatenate(v) for k, v in r.items()}
    return (r, weights) if keep_weights else r


def monte_carlo(cfg: dict) -> dict:
    m = cfg["monte_carlo"]
    rs = np.random.RandomState(m["seed"])
    rng = random.Random(m["seed"])
    term = {k: np.empty(m["n_iters"]) for k in METHODS}
    first = None
    for it in range(m["n_iters"]):
        x, cols, shocks = mc_data(m, rs, rng)
        if it == 0:
            r, w = one_run(x, m, keep_weights=True)
            first = {"weights": {k: np.array(v).tolist() for k, v in w.items()}, "shocks": shocks, "cols": cols}
        else:
            r = one_run(x, m)
        for k in METHODS:
            term[k][it] = np.prod(1 + r[k]) - 1
    return {"terminal": term, "first": first}
