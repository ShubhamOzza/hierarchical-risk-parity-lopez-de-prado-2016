"""Figures, all drawn from the run's own data (static PNGs, white surface, palette from vizstyle).

    PYTHONPATH=src python -m hrp.figures      # redraw from reports/cache/run.pkl
"""
from __future__ import annotations

import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.cluster.hierarchy as sch
from matplotlib.colors import LinearSegmentedColormap

from . import vizstyle as V
from .config import ROOT, load_config, load_targets

FIG = ROOT / "figures"
COL = {"hrp": V.SERIES[0], "cla": V.SERIES[1], "ivp": V.SERIES[2], "ew": V.NEUTRAL}
LAB = {"hrp": "HRP", "cla": "Minimum variance (CLA)", "ivp": "Inverse variance (IVP)", "ew": "Equal weight"}


def _save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)


def corr_fig(ex):
    c, order = ex["corr"], ex["order"]
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff"] + V.BLUE_RAMP)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    labs = [str(i + 1) for i in range(len(c))]
    for ax, m, lab, title in ((axs[0], c, labs, "Original order (Exhibit 4)"),
                              (axs[1], c[np.ix_(order, order)], [labs[i] for i in order], "After quasi-diagonalization (Exhibit 6)")):
        im = ax.imshow(m, cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(len(lab)), lab)
        ax.set_yticks(range(len(lab)), lab)
        ax.grid(False)
        ax.set_title(title)
    fig.colorbar(im, ax=axs, shrink=0.8, label="Correlation")
    _save(fig, "fig1_correlation.png")


def dendro_fig(ex):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sch.dendrogram(ex["link"], labels=[str(i + 1) for i in range(len(ex["corr"]))], ax=ax,
                   color_threshold=0, above_threshold_color=V.SERIES[0])
    ax.set_ylabel("Distance between merging clusters")
    ax.set_xlabel("Series")
    ax.set_title("Stage 1 on the paper's example: the tree (Exhibit 5)")
    ax.grid(axis="x", visible=False)
    _save(fig, "fig2_dendrogram.png")


def weights_fig(res, tg):
    n = res["numerical"]["weights"]
    P = np.array([tg["exhibit7"]["weights"][str(i)] for i in range(1, 11)])
    x = np.arange(10)
    fig, ax = plt.subplots(figsize=(10, 3.9))
    for j, k in enumerate(("cla", "hrp", "ivp")):
        ax.bar(x + (j - 1) * 0.27, n[k], width=0.25, color=COL[k], label=f"{LAB[k]}, mine")
        ax.scatter(x + (j - 1) * 0.27, P[:, j], marker="_", s=160, color=V.INK, lw=1.6, zorder=3,
                   label="paper, Exhibit 7" if j == 0 else None)
    ax.set_xticks(x, [str(i + 1) for i in x])
    ax.set_xlabel("Asset")
    ax.set_ylabel("Weight")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title("The three allocations on the paper's example, mine (bars) against the paper (ticks)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.grid(axis="x", visible=False)
    _save(fig, "fig3_weights.png")


def mc_fig(res, tg, term):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ks = ("cla", "ivp", "hrp")
    v = [res["mc"]["var"][k] for k in ks]
    short = {"cla": "CLA", "ivp": "IVP", "hrp": "HRP"}
    bars = axs[0].bar([short[k] for k in ks], v, color=[COL[k] for k in ks], width=0.6)
    axs[0].scatter(range(3), [tg["monte_carlo"]["var"][k] for k in ks], marker="_", s=600, color=V.INK, lw=2, zorder=3,
                   label="paper")
    for b, val in zip(bars, v):
        axs[0].text(b.get_x() + b.get_width() / 2, val / 2, f"{val:.4f}", ha="center", color="white", fontsize=9)
    axs[0].set_ylabel("Variance of the out-of-sample return")
    axs[0].set_title(f"{res['mc']['n_iters']:,} Monte Carlo runs: mine (bars), paper (ticks)")
    axs[0].legend(loc="upper right")
    axs[0].grid(axis="x", visible=False)
    lo, hi = np.percentile(np.concatenate([term[k] for k in ks]), [1, 99])
    bins = np.linspace(lo, hi, 60)
    for k in ks:
        axs[1].hist(term[k], bins=bins, histtype="step", lw=1.6, color=COL[k], label=LAB[k])
    axs[1].set_xlabel("Return over the 260 out-of-sample days")
    axs[1].set_ylabel("Runs")
    axs[1].set_title("Distribution of the out-of-sample returns")
    axs[1].legend(loc="upper right", fontsize=8)
    _save(fig, "fig4_monte_carlo.png")


def alloc_fig(res):
    f = res["mc"]["first"]
    sh = f["shocks"]
    hot = {sh["specific_asset"]: (V.SERIES[1], f"asset {sh['specific_asset'] + 1}, specific shock")}
    for a in sh["common_assets"]:
        hot[a] = (V.SERIES[0], None)
    hot[sh["common_assets"][0]] = (V.SERIES[0], f"assets {sh['common_assets'][0] + 1} and {sh['common_assets'][1] + 1}, common shock")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, k in zip(axs, ("ivp", "hrp", "cla")):
        w = np.array(f["weights"][k])
        reb = np.arange(1, len(w) + 1)
        for a in range(w.shape[1]):
            if a not in hot:
                ax.plot(reb, w[:, a], color=V.NEUTRAL, lw=1, alpha=0.8)
        for a, (c, lab) in hot.items():
            ax.plot(reb, w[:, a], color=c, lw=2, label=lab)
        ax.set_title(f"{LAB[k]} (Exhibit 8)")
        ax.set_xlabel("Rebalance")
    axs[0].set_ylabel("Weight")
    axs[0].legend(loc="upper left", fontsize=7.5)
    _save(fig, "fig5_allocations.png")


def real_fig(res):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ks = ("cla", "hrp", "ivp", "ew")
    for ax, (u, lab) in zip(axs, (("ind10", "10 industries"), ("ind49", "49 industries"))):
        v = [res["real"][u]["stats"][k]["vol"] for k in ks]
        bars = ax.bar([LAB[k].replace(" (", "\n(") for k in ks], v, color=[COL[k] for k in ks], width=0.6)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.002, f"{val:.1%}", ha="center", color=V.INK, fontsize=9)
        ax.set_title(f"{lab}, {res['real'][u]['first_oos'][:4]} to {res['real'][u]['last'][:4]}")
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_ylim(0, max(v) * 1.15)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Annualised out-of-sample volatility")
    _save(fig, "fig6_real_volatility.png")


def conc_fig(bts):
    w = bts["ind49"]["weights"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for k in ("cla", "hrp", "ivp"):
        e = 1 / (w[k] ** 2).sum(axis=1)
        ax.plot(e.index, e.rolling(12, min_periods=1).mean(), color=COL[k], label=LAB[k])
    ax.axhline(w["ew"].shape[1], color=V.NEUTRAL, ls="--", lw=1.2)
    ax.text(w["ew"].index[5], w["ew"].shape[1] - 3, "equal weight", color=V.INK_2, fontsize=8.5)
    ax.set_ylabel("Effective number of holdings")
    ax.set_title("49 industries: how many industries each method really holds (12-rebalance average)")
    ax.legend(loc="center right")
    _save(fig, "fig7_concentration.png")


def make_all(run, res, cfg, tg):
    V.apply()
    corr_fig(run["ex"])
    dendro_fig(run["ex"])
    weights_fig(res, tg)
    mc_fig(res, tg, run["mc_terminal"])
    alloc_fig(res)
    real_fig(res)
    conc_fig(run["bts"])


if __name__ == "__main__":
    run = pickle.loads((ROOT / "reports" / "cache" / "run.pkl").read_bytes())
    res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
    make_all(run, res, load_config(), load_targets())
