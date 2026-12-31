"""One run: Examples 1-2, the numerical example (Exhibits 4-7), the Monte Carlo (Exhibit 8 and p.10), the two real
industry universes, the claims, reports/results.json and the figures.

    PYTHONPATH=src python -m hrp.run_all
"""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
import pandas as pd

from . import core, data, real, sim
from .config import ROOT, load_config, load_targets

REPORTS = ROOT / "reports"


def _r(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    raise TypeError(type(x))


def examples(tg: dict) -> dict:
    rho = np.array(tg["example1"]["rho"])
    d = core.correl_dist(rho)
    dt = core.dist_of_dist(d)
    link = core.tree(rho)
    return {"d": d.tolist(), "dtilde": dt.tolist(), "first_cluster": [int(link[0, 0]) + 1, int(link[0, 1]) + 1],
            "first_distance": float(link[0, 2]),
            "d_maxdiff": float(np.abs(d - np.array(tg["example1"]["d"])).max()),
            "dtilde_maxdiff": float(np.abs(dt - np.array(tg["example2"]["dtilde"])).max())}


def numerical(cfg: dict, tg: dict) -> tuple[dict, dict]:
    x, cols = sim.example_data(cfg)
    cov, corr = np.cov(x, rowvar=False), np.corrcoef(x, rowvar=False)
    link = core.tree(corr)
    order = core.quasi_diag(link)
    W = {"cla": core.min_var(cov), "hrp": core.rec_bipart(cov, order), "ivp": core.ivp(cov)}
    P = np.array([tg["exhibit7"]["weights"][str(i)] for i in range(1, 11)])
    gap = {k: float(np.abs(W[k] - P[:, j]).max()) for j, k in enumerate(("cla", "hrp", "ivp"))}
    top5 = {k: float(np.sort(w)[::-1][:5].sum()) for k, w in W.items()}
    res = {"cols": [c + 1 for c in cols],
           "parents": {str(cfg["example"]["size0"] + i + 1): c + 1 for i, c in enumerate(cols)},
           "order": [o + 1 for o in order], "weights": {k: w.tolist() for k, w in W.items()}, "max_gap": gap,
           "sigma": {k: float(np.sqrt(w @ cov @ w)) for k, w in W.items()},
           "condition_number": float(np.linalg.cond(cov)), "top5": top5,
           "cla_zeros": int((W["cla"] < 1e-8).sum()), "leaves_match_scipy": bool(order == list(
               __import__("scipy.cluster.hierarchy", fromlist=["leaves_list"]).leaves_list(link)))}
    return res, {"corr": corr, "link": link, "order": order}


def main() -> None:
    t0 = time.time()
    cfg, tg = load_config(), load_targets()
    REPORTS.mkdir(exist_ok=True)
    res: dict = {"examples": examples(tg)}
    res["numerical"], ex = numerical(cfg, tg)

    mc = sim.monte_carlo(cfg)
    term = mc["terminal"]
    v = {k: float(a.var(ddof=1)) for k, a in term.items()}
    res["mc"] = {"var": v, "sd": {k: float(a.std(ddof=1)) for k, a in term.items()},
                 "mean": {k: float(a.mean()) for k, a in term.items()},
                 "cla_excess": v["cla"] / v["hrp"] - 1, "ivp_excess": v["ivp"] / v["hrp"] - 1,
                 "sharpe_gain": float(np.sqrt(v["cla"] / v["hrp"]) - 1), "n_iters": cfg["monte_carlo"]["n_iters"],
                 "first": mc["first"]}
    # Monte Carlo standard errors of the two excess ratios, by resampling the runs
    rng = np.random.default_rng(cfg["monte_carlo"]["seed"])
    bs = []
    for _ in range(1000):
        i = rng.integers(0, len(term["hrp"]), len(term["hrp"]))
        h = term["hrp"][i].var(ddof=1)
        bs.append((term["cla"][i].var(ddof=1) / h - 1, term["ivp"][i].var(ddof=1) / h - 1))
    bs = np.array(bs)
    res["mc"]["cla_excess_se"], res["mc"]["ivp_excess_se"] = float(bs[:, 0].std()), float(bs[:, 1].std())

    import copy
    c2 = copy.deepcopy(cfg)
    c2["monte_carlo"]["shocks"] = cfg["post_hoc"]["mc_no_shocks"]["shocks"]
    t2 = sim.monte_carlo(c2)["terminal"]
    v2 = {k: float(a.var(ddof=1)) for k, a in t2.items()}
    res["post_hoc"] = {"no_shocks": {"var": v2, "cla_excess": v2["cla"] / v2["hrp"] - 1, "ivp_excess": v2["ivp"] / v2["hrp"] - 1,
                                     "order_paper": bool(v2["cla"] > v2["ivp"] > v2["hrp"])}}

    rc = cfg["real"]
    res["real"], bts = {}, {}
    for name in rc["universes"]:
        X = data.industries(cfg, name)
        bt = real.backtest(X, rc["s_length"], rc["rebal"])
        bts[name] = bt
        st = real.stats(bt)
        b = rc["bootstrap"]
        tests = {f"hrp_vs_{o}": real.var_ratio_test(bt["ret"]["hrp"], bt["ret"][o], b["reps"], b["mean_block"], b["seed"])
                 for o in ("cla", "ivp", "ew")}
        tests["cla_vs_ivp"] = real.var_ratio_test(bt["ret"]["cla"], bt["ret"]["ivp"], b["reps"], b["mean_block"], b["seed"])
        r0 = bt["ret"]["hrp"]
        split = pd.Timestamp("2007-12-31")
        sub = {k: {"to_2007": float(s[s.index <= split].std() * np.sqrt(252)), "from_2008": float(s[s.index > split].std() * np.sqrt(252))}
               for k, s in bt["ret"].items()}
        res["real"][name] = {"n_assets": int(X.shape[1]), "first": str(X.index[0].date()), "last": str(X.index[-1].date()),
                             "first_oos": str(r0.index[0].date()), "n_oos_days": int(len(r0)),
                             "n_rebalances": int(len(bt["cond"])), "cond_median": float(bt["cond"].median()),
                             "cond_max": float(bt["cond"].max()), "stats": st, "tests": tests, "sub_vol": sub,
                             "max_abs_day": float(X.abs().to_numpy().max()), "max_abs_day_industry": str(X.abs().max().idxmax()),
                             "days_over_20pct": int((X.abs() > 0.2).to_numpy().sum())}

    claims(res, cfg, tg)
    run = {"ex": ex, "mc_terminal": term, "bts": bts}
    REPORTS.joinpath("cache").mkdir(exist_ok=True)
    (REPORTS / "cache" / "run.pkl").write_bytes(pickle.dumps(run))
    from . import figures
    figures.make_all(run, res, cfg, tg)
    tables(res, tg)
    res["runtime_s"] = time.time() - t0
    (REPORTS / "results.json").write_text(json.dumps(res, indent=1, default=_r), encoding="utf-8")
    print(f"{res['n_pass']}/{res['n_claims']} claims; {res['runtime_s']:.0f}s")
    print("  post hoc no shocks", res["post_hoc"])
    for k, c in res["claims"].items():
        print(f"  {k:28s} {c['pass']!s:5s} {c['value']}")


def claims(res: dict, cfg: dict, tg: dict) -> None:
    C, n, mc, R = cfg["claims"], res["numerical"], res["mc"], res["real"]
    cl = {}
    tol = 0.5 * 10 ** -C["c1_examples_dp"]
    cl["c1_examples"] = {"value": max(res["examples"]["d_maxdiff"], res["examples"]["dtilde_maxdiff"]),
                         "pass": bool(max(res["examples"]["d_maxdiff"], res["examples"]["dtilde_maxdiff"]) <= tol)}
    want = {k: int(v) for k, v in tg["cluster_map"]["parents"].items()}
    cl["c2_cluster_map"] = {"value": n["parents"], "pass": bool(n["parents"] == want)}
    g = max(n["max_gap"].values())
    cl["c3_exhibit7_weights"] = {"value": g, "pass": bool(g <= C["c3_weights_pp"] / 100 + 1e-12)}
    t4 = 0.5 * 10 ** -C["c4_sigma_dp"]
    gaps = [abs(n["sigma"]["hrp"] - tg["sigma"]["hrp"]), abs(n["sigma"]["cla"] - tg["sigma"]["cla"]),
            abs(n["condition_number"] - tg["condition_number"]["value"])]
    cl["c4_sigma_condition"] = {"value": max(gaps), "pass": bool(max(gaps) <= t4)}
    tc = tg["concentration"]
    g5 = max(abs(n["top5"]["cla"] - tc["cla_top5"]), abs(n["top5"]["hrp"] - tc["hrp_top5"]))
    cl["c5_concentration"] = {"value": g5, "zeros": n["cla_zeros"],
                              "pass": bool(g5 <= C["c5_top5_pp"] / 100 + 1e-12 and n["cla_zeros"] == tc["cla_zeros"])}
    v = mc["var"]
    cl["c6_mc_order"] = {"value": v, "pass": bool(v["cla"] > v["ivp"] > v["hrp"])}
    tm = tg["monte_carlo"]
    e1, e2 = abs(mc["cla_excess"] - tm["cla_excess"]) * 100, abs(mc["ivp_excess"] - tm["ivp_excess"]) * 100
    cl["c7_mc_excess"] = {"value": [mc["cla_excess"], mc["ivp_excess"]],
                          "pass": bool(e1 <= C["c7_mc_excess_pp"]["cla"] and e2 <= C["c7_mc_excess_pp"]["ivp"])}
    rel = {k: v[k] / tm["var"][k] - 1 for k in v}
    cl["c8_mc_levels"] = {"value": rel, "pass": bool(max(abs(x) for x in rel.values()) <= C["c8_mc_level_rel"])}
    cl["c9_real49_hrp_below_cla"] = {"value": R["ind49"]["tests"]["hrp_vs_cla"]["ratio"], "p": R["ind49"]["tests"]["hrp_vs_cla"]["p"],
                                     "pass": bool(R["ind49"]["tests"]["hrp_vs_cla"]["p"] < C["c9_real49_hrp_below_cla_p"])}
    cl["c10_real10_hrp_below_cla"] = {"value": R["ind10"]["tests"]["hrp_vs_cla"]["ratio"], "p": R["ind10"]["tests"]["hrp_vs_cla"]["p"],
                                      "pass": bool(R["ind10"]["tests"]["hrp_vs_cla"]["p"] < C["c10_real10_hrp_below_cla_p"])}
    cl["c11_real49_hrp_below_ivp"] = {"value": R["ind49"]["tests"]["hrp_vs_ivp"]["ratio"], "p": R["ind49"]["tests"]["hrp_vs_ivp"]["p"],
                                      "pass": bool(R["ind49"]["tests"]["hrp_vs_ivp"]["p"] < C["c11_real49_hrp_below_ivp_p"])}
    to = {u: (R[u]["stats"]["hrp"]["turnover"], R[u]["stats"]["cla"]["turnover"]) for u in R}
    cl["c12_turnover"] = {"value": to, "pass": bool(all(a < b for a, b in to.values()))}
    res["claims"], res["n_claims"], res["n_pass"] = cl, len(cl), sum(c["pass"] for c in cl.values())


LAB = {"cla": "Minimum variance (CLA)", "hrp": "HRP", "ivp": "Inverse variance (IVP)", "ew": "Equal weight (1/N)"}
CLAIM = {"c1_examples": "Examples 1-2: distance matrices equal the paper's to 4 decimals",
         "c2_cluster_map": "Exhibit 5: the same perturbation map (6-3, 7-1, 8-5, 9-2, 10-2)",
         "c3_exhibit7_weights": "Exhibit 7: every weight of all three methods within 0.01 points",
         "c4_sigma_condition": "Portfolio sigmas and condition number equal the paper's to 4 decimals",
         "c5_concentration": "Top-5 shares within 0.01 points and 3 zero CLA weights",
         "c6_mc_order": "Monte Carlo: out-of-sample variance CLA above IVP above HRP",
         "c7_mc_excess": "Monte Carlo: CLA/HRP within 15 points of 72.47%, IVP/HRP within 10 of 38.24%",
         "c8_mc_levels": "Monte Carlo: each variance within 10% of the paper's",
         "c9_real49_hrp_below_cla": "49 industries: HRP variance below minimum variance (p below 0.05)",
         "c10_real10_hrp_below_cla": "10 industries: HRP variance below minimum variance (p below 0.05)",
         "c11_real49_hrp_below_ivp": "49 industries: HRP variance below inverse variance (p below 0.05)",
         "c12_turnover": "HRP turnover below minimum variance in both universes"}


def _val(c):
    v = c["value"]
    if isinstance(v, float):
        return f"{v:.4g}" + (f" (p = {c['p']:.3f})" if "p" in c else "")
    if isinstance(v, list):
        return ", ".join(f"{x:.1%}" for x in v)
    if isinstance(v, dict) and all(isinstance(x, float) for x in v.values()):
        return ", ".join(f"{k} {x:.4g}" for k, x in v.items())
    if isinstance(v, dict) and all(isinstance(x, (list, tuple)) for x in v.values()):
        return ", ".join(f"{k} {a:.3f} vs {b:.3f}" for k, (a, b) in v.items())
    return "matches" if c["pass"] else str(v)


def tables(res: dict, tg: dict) -> None:
    T: dict = {}
    T["claims"] = {"columns": ["Claim", "Value", "Result"],
                   "rows": [{"Claim": CLAIM[k], "Value": _val(c), "Result": "pass" if c["pass"] else "fail"}
                            for k, c in res["claims"].items()]}
    n = res["numerical"]
    rows = []
    for i in range(10):
        p = tg["exhibit7"]["weights"][str(i + 1)]
        rows.append({"Asset": str(i + 1), "CLA mine": f"{n['weights']['cla'][i]:.2%}", "CLA paper": f"{p[0]:.2%}",
                     "HRP mine": f"{n['weights']['hrp'][i]:.2%}", "HRP paper": f"{p[1]:.2%}",
                     "IVP mine": f"{n['weights']['ivp'][i]:.2%}", "IVP paper": f"{p[2]:.2%}"})
    T["exhibit7"] = {"columns": list(rows[0]), "rows": rows}
    mc, tm = res["mc"], tg["monte_carlo"]
    T["mc"] = {"columns": ["Method", "Variance, mine", "Variance, paper", "Excess over HRP, mine", "Excess over HRP, paper"],
               "rows": [{"Method": LAB[k], "Variance, mine": f"{mc['var'][k]:.4f}", "Variance, paper": f"{tm['var'][k]:.4f}",
                         "Excess over HRP, mine": "" if k == "hrp" else f"{mc[k + '_excess']:.1%}",
                         "Excess over HRP, paper": "" if k == "hrp" else f"{tm[k + '_excess']:.2%}"} for k in ("cla", "ivp", "hrp")]}
    for u, lab in (("ind10", "10"), ("ind49", "49")):
        R = res["real"][u]
        rows = []
        for k in ("cla", "hrp", "ivp", "ew"):
            s = R["stats"][k]
            rows.append({"Method": LAB[k], "Volatility": f"{s['vol']:.2%}", "Return": f"{s['mean']:.1%}", "Sharpe": f"{s['sharpe']:.2f}",
                         "Turnover per rebalance": f"{s['turnover']:.1%}", "Top-5 share": f"{s['top5']:.0%}",
                         "Effective N": f"{s['eff_n']:.1f}", "Vol to 2007": f"{R['sub_vol'][k]['to_2007']:.1%}",
                         "Vol from 2008": f"{R['sub_vol'][k]['from_2008']:.1%}"})
        T[f"real{lab}"] = {"columns": list(rows[0]), "rows": rows}
    rows = []
    for u, lab in (("ind10", "10 industries"), ("ind49", "49 industries")):
        for t, tl in (("hrp_vs_cla", "HRP / minimum variance"), ("hrp_vs_ivp", "HRP / inverse variance"),
                      ("hrp_vs_ew", "HRP / equal weight"), ("cla_vs_ivp", "Minimum variance / inverse variance")):
            x = res["real"][u]["tests"][t]
            rows.append({"Universe": lab, "Variance ratio": tl, "Ratio": f"{x['ratio']:.3f}",
                         "95% interval": f"{x['ci'][0]:.3f} to {x['ci'][1]:.3f}", "p (ratio at or above 1)": f"{x['p']:.3f}"})
    T["tests"] = {"columns": list(rows[0]), "rows": rows}
    ph = res["post_hoc"]["no_shocks"]
    T["post_hoc"] = {"columns": ["Method", "Variance with the paper's shocks", "Variance without shocks", "Excess over HRP without shocks"],
                     "rows": [{"Method": LAB[k], "Variance with the paper's shocks": f"{mc['var'][k]:.4f}",
                               "Variance without shocks": f"{ph['var'][k]:.5f}",
                               "Excess over HRP without shocks": "" if k == "hrp" else f"{ph[k + '_excess']:.1%}"} for k in ("cla", "ivp", "hrp")]}
    res["tables"] = T


if __name__ == "__main__":
    main()
