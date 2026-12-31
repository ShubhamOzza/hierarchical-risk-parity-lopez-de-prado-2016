"""The paper's rolling design on real daily returns: estimate on the last s_length days, hold for rebal days."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core

METHODS = {"ivp": lambda cov, corr: core.ivp(cov), "hrp": core.hrp, "cla": lambda cov, corr: core.min_var(cov),
           "ew": lambda cov, corr: core.equal(cov)}


def backtest(X: pd.DataFrame, s_length: int, rebal: int) -> dict:
    x = X.to_numpy()
    rets = {k: [] for k in METHODS}
    W = {k: [] for k in METHODS}
    cond, dates = [], []
    for p in range(s_length, len(x), rebal):
        xs = x[p - s_length:p]
        cov, corr = np.cov(xs, rowvar=False), np.corrcoef(xs, rowvar=False)
        cond.append(float(np.linalg.cond(cov)))
        dates.append(X.index[p])
        xo = x[p:p + rebal]
        for k, f in METHODS.items():
            w = f(cov, corr)
            W[k].append(w)
            rets[k].append(pd.Series(xo @ w, index=X.index[p:p + rebal]))
    out = {"ret": {k: pd.concat(v) for k, v in rets.items()},
           "weights": {k: pd.DataFrame(np.array(v), index=dates, columns=X.columns) for k, v in W.items()},
           "cond": pd.Series(cond, index=dates)}
    return out


def stats(bt: dict) -> dict:
    s = {}
    for k, r in bt["ret"].items():
        w = bt["weights"][k]
        top5 = np.sort(w.to_numpy(), axis=1)[:, ::-1][:, :5].sum(axis=1)
        s[k] = {"vol": float(r.std(ddof=1) * np.sqrt(252)), "var_daily": float(r.var(ddof=1)),
                "mean": float(r.mean() * 252), "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(252)),
                "turnover": float(w.diff().abs().sum(axis=1).iloc[1:].mean()),
                "top5": float(top5.mean()), "eff_n": float((1 / (w ** 2).sum(axis=1)).mean()),
                "max_w": float(w.max(axis=1).mean()), "zero_share": float((w < 1e-6).to_numpy().mean())}
    return s


def stationary_indices(n: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    """Politis and Romano (1994) stationary bootstrap: blocks of geometric length, wrapping around."""
    idx = np.empty(n, dtype=int)
    i = rng.integers(n)
    for t in range(n):
        if t > 0 and rng.random() < 1.0 / mean_block:
            i = rng.integers(n)
        idx[t] = i
        i = (i + 1) % n
    return idx


def var_ratio_test(a: pd.Series, b: pd.Series, reps: int, mean_block: int, seed: int) -> dict:
    """Ratio var(a) / var(b) and the bootstrap share of resamples with a ratio at or above 1 (one-sided p)."""
    x, y = a.to_numpy(), b.loc[a.index].to_numpy()
    rng = np.random.default_rng(seed)
    ratios = np.empty(reps)
    for k in range(reps):
        i = stationary_indices(len(x), mean_block, rng)
        ratios[k] = x[i].var(ddof=1) / y[i].var(ddof=1)
    return {"ratio": float(x.var(ddof=1) / y.var(ddof=1)), "p": float((ratios >= 1).mean()),
            "ci": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]}
