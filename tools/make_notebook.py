"""Write notebooks/HRP_Replication.ipynb (executed afterwards with nbconvert).

Examples 1-2, the numerical example, a short Monte Carlo and the data profile run live in the notebook. The full
Monte Carlo and the real-data backtests are read from reports/, written by `python -m hrp.run_all`. Numbers in the
prose are {{tokens}} filled from reports/results.json, paper/targets.json and config.yaml by tools/render.py.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "HRP_Replication.ipynb"

CELLS = [
("md", """# Does Hierarchical Risk Parity beat minimum variance out of sample? Replicating Lopez de Prado (2016)

Replication of Lopez de Prado, M. (2016), "Building diversified portfolios that outperform out of sample", Journal of
Portfolio Management 42(4), 59-69. An independent project for my portfolio; the idea came from a set of quant project
posts that built efficient frontiers, which is exactly the tool this paper says is unstable.

Short version. Minimum-variance portfolios need the inverse of a covariance matrix, and small estimation errors in that
matrix move the weights a lot. The paper proposes Hierarchical Risk Parity (HRP): cluster the assets into a tree, order
the covariance matrix along the tree, then split the money top down in inverse proportion to each branch's variance.
No matrix is inverted. In the paper's Monte Carlo, HRP has a lower out-of-sample variance than both the minimum-variance
portfolio and inverse-variance risk parity.

Main results. The paper's numerical example reproduces to rounding (the largest gap in Exhibit 7 is
{{results.claims.c3_exhibit7_weights.value:.4%}}), and my own Monte Carlo lands within a few percent of its variances,
with the same ranking. On real returns the ranking changes. On the 10 and 49 Kenneth French industry portfolios
from {{results.real.ind49.first_oos}} to {{results.real.ind49.last}}, minimum variance has the lowest out-of-sample
volatility; HRP's variance is {{results.real.ind49.tests.hrp_vs_cla.ratio:.2f}} times as large on 49 industries. HRP
does beat inverse variance there. A post hoc run shows why the simulation differs: it adds one-day shocks of -50% and
+200%, and without them minimum variance wins in the simulation too. {{results.n_pass}} of my {{results.n_claims}}
pre-registered claims hold."""),

("md", """## 0. Setup

The package `hrp` in `src/` holds the code. `config.yaml` holds every setting and was committed before any simulation
was run or any return downloaded. `paper/targets.json` holds the paper's numbers, read from its text by
`tools/extract_targets.py` with page references, and `reports/results.json` what the run produced."""),

("code", """import json, sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import copy, numpy as np, pandas as pd
from IPython.display import Image, display
from hrp import core, sim, data
from hrp.config import load_config, load_targets
cfg, tg = load_config(), load_targets()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
tab = lambda name: pd.DataFrame(res["tables"][name]["rows"])
fig = lambda name: display(Image(str(ROOT / "figures" / name)))
pd.set_option("display.width", 220, "display.max_columns", 20)"""),

("md", """## 1. The paper in one page

For a T x N matrix of returns with covariance V and correlation rho:

```
Stage 1, tree clustering (p.5)
    d_ij      = sqrt((1 - rho_ij) / 2)                          # a proper metric on the assets
    dtilde_ij = Euclidean distance between columns i and j of D  # a distance of distances
    merge the closest pair, update distances by single linkage (nearest point), repeat N - 1 times
Stage 2, quasi-diagonalization (p.7)
    walk the tree top down, replacing each cluster by its two children -> an order of the assets
Stage 3, recursive bisection (p.8)
    start with one list in tree order and all weights 1
    split every list into two halves by count; for each half, V~ = w' V w with w = inverse-variance weights
    alpha = 1 - V~_1 / (V~_1 + V~_2); multiply the first half's weights by alpha, the second's by 1 - alpha
    repeat until every list has one asset
Benchmarks
    CLA: long-only, fully invested minimum variance (the last turning point of the critical line algorithm)
    IVP: w_i proportional to 1 / V_ii
Monte Carlo (p.10, Appendix A.4): 10 series, 520 days, one common and one specific pair of shocks;
    estimate on the last 260 days, rebalance every 22, repeat 10,000 times; compare the variance of the
    out-of-sample 260-day return
```

Paper against this replication:

| | Paper | This replication |
|---|---|---|
| Code | Python 2, its own CLA package | Python 3 and NumPy; CLA's minimum-variance point solved by an active-set method |
| Numerical example | Seed 12345, Appendix A.3 | Same seed; Python 2's `randint` emulated, because Python 3 draws different integers |
| Monte Carlo | 10,000 runs, no seed given | 10,000 runs, seed {{config.monte_carlo.seed}} |
| Monte Carlo volatility | Text: {{targets.monte_carlo.text_sigma:.0%}} a day; code: 1% | The code's {{config.monte_carlo.sigma0:.0%}} |
| Real data | None | Kenneth French daily 10 and 49 industry portfolios, {{results.real.ind49.first}} to {{results.real.ind49.last}} |

Design choices that are mine, with the reason:

| Choice | What I did | Why |
|---|---|---|
| CLA solver | Active set: drop negative weights, re-add any excluded asset whose marginal variance is below the multiplier | The minimum-variance portfolio with these bounds is unique, so any exact method gives CLA's answer; the tests check it against a general solver |
| Real universes | Value-weighted industry portfolios | Free, daily, long history, and 49 assets is large enough for the covariance matrix to be poorly conditioned |
| Real-data design | Same 260-day look-back and 22-day rebalance as the Monte Carlo | Keeps the only change the data |
| Fourth method | Equal weight (1/N) on real data | DeMiguel, Garlappi and Uppal (2009), which the paper cites, show it is hard to beat |
| Significance | Stationary bootstrap of daily out-of-sample returns, blocks of about {{config.real.bootstrap.mean_block}} days | Daily returns are autocorrelated in volatility, so resampling days one by one would be too optimistic |"""),

("md", """## 2. Examples 1 and 2: from correlation to distance

The paper shows the first two steps on a 3 x 3 correlation matrix. The cell recomputes them."""),

("code", """rho = np.array(tg["example1"]["rho"])
d = core.correl_dist(rho)
dt = core.dist_of_dist(d)
print("d:\\n", d.round(4), "\\nd-tilde:\\n", dt.round(4))
link = core.tree(rho)
print("first cluster:", int(link[0, 0]) + 1, "and", int(link[0, 1]) + 1, "at distance", round(link[0, 2], 4))"""),

("md", """Both matrices match the paper to four decimals (largest gap {{results.examples.dtilde_maxdiff:.1e}}, which is rounding).
Items 1 and 2 merge first, as in Example 3. One detail of the paper's code matters here: it passes the square
distance matrix to scipy's `linkage`, which treats each row as an observation and so measures the Euclidean distance
between rows. That is the paper's d-tilde, so the code and the text agree."""),

("md", """## 3. The numerical example (Exhibits 4 to 7)

Ten series: five independent standard normals, and five noisy copies of randomly chosen ones. The paper's seed is
12345. Its code uses Python 2's `random.randint`, which draws different integers from Python 3's under the same seed,
so the cell emulates the Python 2 rule and shows both."""),

("code", """x, cols = sim.example_data(cfg)
c3 = copy.deepcopy(cfg); c3["example"]["py2_randint"] = False
print("Python 2 rule, copies 6-10 come from:", [c + 1 for c in cols])
print("Python 3 rule would give:            ", [c + 1 for c in sim.example_data(c3)[1]])
cov, corr = np.cov(x, rowvar=False), np.corrcoef(x, rowvar=False)
order = core.quasi_diag(core.tree(corr))
print("tree order:", [o + 1 for o in order], "| condition number:", round(np.linalg.cond(cov), 4))"""),

("md", """With the Python 2 rule, series 6 copies 3, 7 copies 1, 8 copies 5, and 9 and 10 both copy 2: the map in Exhibit 5's
caption (claim 2). Python 3's rule would have produced a different example. The condition number is
{{results.numerical.condition_number:.4f}}, the paper's {{targets.condition_number.value}}."""),

("code", """fig("fig2_dendrogram.png")
fig("fig1_correlation.png")"""),

("md", """The tree finds the planted structure: each copy joins its original near the bottom, and series 4, the only one
without a copy, has no close neighbour and joins the tree high up. Reordering the correlation matrix along the tree (right panel)
puts the correlated groups in blocks along the diagonal, which is what Stage 2 is for."""),

("code", """W = {"CLA": core.min_var(cov), "HRP": core.rec_bipart(cov, order), "IVP": core.ivp(cov)}
print({k: round(float(np.sqrt(w @ cov @ w)), 4) for k, w in W.items()}, "portfolio sd")
tab("exhibit7")"""),

("code", """fig("fig3_weights.png")"""),

("md", """Every weight matches Exhibit 7 to two decimals, for all three methods (claim 3). The portfolio standard deviations
are {{results.numerical.sigma.hrp:.4f}} for HRP and {{results.numerical.sigma.cla:.4f}} for CLA, as in the paper (claim 4). CLA
puts {{results.numerical.top5.cla:.2%}} in its top five holdings and nothing in {{results.numerical.cla_zeros}} assets; HRP puts
{{results.numerical.top5.hrp:.2%}} in its top five (claim 5). The paper's point is visible: CLA buys a small reduction in risk
in-sample by dropping a third of the assets."""),

("code", """{k: res["claims"][k] for k in ("c1_examples", "c2_cluster_map", "c3_exhibit7_weights", "c4_sigma_condition", "c5_concentration")}"""),

("md", """## 4. The Monte Carlo

Each run draws 520 days of ten series with daily volatility {{config.monte_carlo.sigma0:.0%}}, five of them noisy copies,
then overwrites four cells: a common shock of -50% and +200% on one original and its first copy, and a specific shock
of the same sizes on one other series, all inside the out-of-sample half. Each method is estimated on the last 260 days
and held for 22, twelve times, and the run's score is its compounded 260-day out-of-sample return. A short live run
shows the loop; the stored run has {{results.mc.n_iters}} draws."""),

("code", """m = dict(cfg["monte_carlo"]); rs = np.random.RandomState(0); rng = __import__("random").Random(0)
term = {k: [] for k in sim.METHODS}
for _ in range(200):
    xx, _, _ = sim.mc_data(m, rs, rng)
    for k, r in sim.one_run(xx, m).items():
        term[k].append(np.prod(1 + r) - 1)
print("200 live runs, variance:", {k: round(float(np.var(v, ddof=1)), 4) for k, v in term.items()})
tab("mc")"""),

("code", """fig("fig4_monte_carlo.png")"""),

("md", """The full run reproduces the result. The variances are {{results.mc.var.cla:.4f}} for CLA, {{results.mc.var.ivp:.4f}} for IVP
and {{results.mc.var.hrp:.4f}} for HRP, against the paper's {{targets.monte_carlo.var.cla}}, {{targets.monte_carlo.var.ivp}} and
{{targets.monte_carlo.var.hrp}}. CLA's variance is {{results.mc.cla_excess:.1%}} above HRP's (paper {{targets.monte_carlo.cla_excess:.2%}},
my Monte Carlo standard error {{results.mc.cla_excess_se:.1%}}) and IVP's {{results.mc.ivp_excess:.1%}} (paper
{{targets.monte_carlo.ivp_excess:.2%}}). Claims 6, 7 and 8 pass. The paper's Sharpe ratio arithmetic also checks: the
square root of one plus CLA's excess, minus one, gives {{results.mc.sharpe_gain:.1%}} here against its {{targets.monte_carlo.sharpe_gain:.1%}}.

One statement does not hold as written. The paper says the mean out-of-sample returns are essentially zero. The mean
260-day return here is {{results.mc.mean.hrp:.1%}} for HRP and {{results.mc.mean.cla:.1%}} for CLA, because a +200% day
dominates the compounding. Daily means are close to zero, which is probably what the paper meant."""),

("code", """fig("fig5_allocations.png")"""),

("md", """The first run shows Exhibit 8's behaviour. After the specific shock (orange), IVP and HRP cut that asset; HRP moves
the weight towards its correlated neighbours, IVP spreads it over everything. After the common shock (blue), none of the
three holds either asset any more. CLA's weights jump around from one rebalance to the next, as the paper describes."""),

("md", """## 5. Real data: Kenneth French industry portfolios

The paper tests HRP only on simulated data. I ran the same design on daily value-weighted industry returns. The cell
loads both universes and profiles them."""),

("code", """for u in cfg["real"]["universes"]:
    X = data.industries(cfg, u)
    c = X.corr().to_numpy()[np.triu_indices(X.shape[1], 1)]
    print(f"{u}: {X.shape[1]} industries, {len(X)} days, {X.index[0].date()} to {X.index[-1].date()}, "
          f"median pairwise correlation {np.median(c):.2f}, annualised vol {X.std().min() * 252 ** .5:.0%} to {X.std().max() * 252 ** .5:.0%}")
pd.Series({u: res["real"][u]["cond_median"] for u in res["real"]}).round(0).rename("median condition number of the 260-day covariance")"""),

("md", """All {{results.real.ind49.n_assets}} industries have complete data from {{results.real.ind49.first}}, so none was dropped. The
first portfolio is formed after 260 days, so the out-of-sample period starts on {{results.real.ind49.first_oos}} and covers
{{results.real.ind49.n_oos_days}} days and {{results.real.ind49.n_rebalances}} rebalances. The 49-industry covariance matrix has a
median condition number of {{results.real.ind49.cond_median:.0f}}, larger than the paper's example but far from singular,
because 260 days is several times 49."""),

("code", """display(tab("real10"))
tab("real49")"""),

("code", """fig("fig6_real_volatility.png")"""),

("md", """Minimum variance has the lowest out-of-sample volatility in both universes: {{results.real.ind10.stats.cla.vol:.1%}} on 10
industries and {{results.real.ind49.stats.cla.vol:.1%}} on 49, against {{results.real.ind10.stats.hrp.vol:.1%}} and
{{results.real.ind49.stats.hrp.vol:.1%}} for HRP. Minimum variance was the lowest both before and after 2008. Equal weight is the most volatile,
and HRP and inverse variance sit between. Returns and Sharpe ratios differ little across methods and I registered no
claim on them."""),

("code", """tab("tests")"""),

("md", """The bootstrap leaves no doubt about the direction. HRP's variance is {{results.real.ind49.tests.hrp_vs_cla.ratio:.2f}} times
minimum variance's on 49 industries (95% interval {{results.real.ind49.tests.hrp_vs_cla.ci.0:.2f}} to
{{results.real.ind49.tests.hrp_vs_cla.ci.1:.2f}}) and {{results.real.ind10.tests.hrp_vs_cla.ratio:.2f}} times on 10, so claims 9 and
10 fail. Against inverse variance HRP does better on 49 industries (ratio {{results.real.ind49.tests.hrp_vs_ivp.ratio:.3f}},
p below 0.001, claim 11 passes) and ties on 10 (ratio {{results.real.ind10.tests.hrp_vs_ivp.ratio:.3f}},
p = {{results.real.ind10.tests.hrp_vs_ivp.p:.2f}}).

Claim 12 fails as well. HRP trades {{results.real.ind49.stats.hrp.turnover:.1%}} of the portfolio per rebalance on 49 industries
against {{results.real.ind49.stats.cla.turnover:.1%}} for minimum variance (10 industries: {{results.real.ind10.stats.hrp.turnover:.1%}}
against {{results.real.ind10.stats.cla.turnover:.1%}}). Minimum variance keeps holding the same few low-volatility industries,
while single-linkage trees change shape from one window to the next, and with them where the bisection cuts."""),

("code", """fig("fig7_concentration.png")"""),

("md", """The concentration the paper warns about is real. Minimum variance holds an effective
{{results.real.ind49.stats.cla.eff_n:.1f}} of 49 industries on average, HRP {{results.real.ind49.stats.hrp.eff_n:.1f}}. On these data
that concentration was not punished. Industry portfolios do not jump the way the simulation's assets do: the largest
one-day move of any of the 49 in the sample is {{results.real.ind49.max_abs_day:.1%}} ({{results.real.ind49.max_abs_day_industry}}),
far from the simulation's +200%."""),

("md", """## 6. Post hoc: the Monte Carlo without its shocks

I added this after the first run, and it scores no claim. If the shocks are what make HRP win in the simulation, removing
them should bring back the real-data ranking. The cell shows the stored run: same seed, same design, no shocks."""),

("code", """tab("post_hoc")"""),

("md", """Without the shocks, minimum variance has the lowest variance ({{results.post_hoc.no_shocks.cla_excess:.1%}} relative to HRP)
and HRP still beats inverse variance ({{results.post_hoc.no_shocks.ivp_excess:.1%}}). That is the real-data ranking. So the
paper's headline result depends on one-day shocks of a size that broad industry portfolios do not have. For single
stocks, where a one-day fall of 50% does happen, the paper's setting is closer to reality."""),

("md", """## 7. Re-evaluation

### Claims

Each claim is scored as registered."""),

("code", """tab("claims")"""),

("md", """### What replicates

Everything the paper computes. Examples 1 and 2, the numerical example's tree, weights, standard deviations, condition
number and concentration, and the Monte Carlo's ranking and levels.

### What does not, and why, most likely cause first

1. HRP does not beat minimum variance on real returns (claims 9 and 10). The likeliest cause is the design of the
   simulation: its advantage comes from large one-day shocks, and the post hoc run without them gives the real-data
   ranking. The second cause is the universe: industry portfolios are themselves diversified, so idiosyncratic jumps
   are small.
2. HRP's turnover is slightly higher than minimum variance's (claim 12). Single-linkage trees are unstable from window
   to window, which moves HRP's weights even when the covariance changes little.

### What I got wrong

I wrote the real-data claims expecting the simulation's ranking to carry over, without asking what in the simulation
produced it. Reading Appendix A.4's shock lines before registering would have told me to register a no-shock control.

### Against my proposal

The proposal expected smaller gaps on real data. The gap kept its size and flipped its sign against minimum variance,
while the comparison with inverse variance went the paper's way.

### Changes after pre-registration

None to the registered design. The no-shock Monte Carlo in section 6 is post hoc.

### If I took this further

Single stocks instead of industries, where jumps are common; other linkages (average or Ward), which the paper invites
and which should give more stable trees; and a shrunk covariance (Ledoit and Wolf 2003) for minimum variance, which is
the fairer modern benchmark.

### Limitations

One historical path per universe. Weights are held fixed between rebalances (daily rebalancing to target), as in the
paper's code, and no costs are charged."""),

("md", """## 8. Wrap up

Does Hierarchical Risk Parity beat minimum variance out of sample? In the paper's simulation, yes, and I reproduced that
exactly where the paper gives its seed and closely where it does not. On real industry returns from
{{results.real.ind49.first_oos}} to {{results.real.ind49.last}}, no: minimum variance had the lowest volatility in both
universes, and HRP only beat inverse-variance risk parity. The difference comes from the -50% and +200% shocks in the
simulation; take them out and the simulation agrees with the data. HRP is a sound way to avoid inverting a covariance
matrix and to spread risk across clusters, but on these data its lower variance did not appear.

## References

- Lopez de Prado, M. (2016). Building diversified portfolios that outperform out of sample. Journal of Portfolio
  Management 42(4), 59-69. SSRN 2708678.
- Bailey, D. H. and Lopez de Prado, M. (2013). An open-source implementation of the critical-line algorithm for
  portfolio optimization. Algorithms 6(1), 169-196.
- DeMiguel, V., Garlappi, L. and Uppal, R. (2009). Optimal versus naive diversification: how inefficient is the 1/N
  portfolio strategy? Review of Financial Studies 22(5), 1915-1953.
- Ledoit, O. and Wolf, M. (2003). Improved estimation of the covariance matrix of stock returns with an application to
  portfolio selection. Journal of Empirical Finance 10(5), 603-621.
- Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. Journal of the American Statistical Association
  89(428), 1303-1313.
- Fama, E. F. and French, K. R. Industry portfolios. Kenneth French's data library."""),
]

CURRENCY = re.compile(r"(?<![\\$])\$(?=\d[\d,]*(?:\.\d+)?(?![\d\\^_{}]))")


def escape_dollars(md: str) -> str:
    """Write "$5" as "\\$5" so Jupyter and GitHub do not read two amounts as one formula.

    Code and any paragraph with real math (a backslash, ^, _ or braces between dollar signs) are left as they are.
    """
    chunks = re.split(r"(```.*?```)", md, flags=re.S)
    for i, chunk in enumerate(chunks):
        if chunk.startswith("```"):
            continue
        paras = re.split(r"(\n\s*\n)", chunk)
        for j, para in enumerate(paras):
            if re.search(r"\$[^$\n]*[\\^_{}][^$\n]*\$", re.sub(r"`[^`\n]*`", "", para)):
                continue
            bits = re.split(r"(`[^`\n]*`)", para)
            paras[j] = "".join(b if b.startswith("`") else CURRENCY.sub(r"\\$", b) for b in bits)
        chunks[i] = "".join(paras)
    return "".join(chunks)


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(escape_dollars(render_text(text, ctx))))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
