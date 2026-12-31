# Does Hierarchical Risk Parity beat minimum variance out of sample? A replication of Lopez de Prado (2016)

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

A replication of Lopez de Prado (2016), "Building diversified portfolios that outperform out of sample" (Journal of
Portfolio Management 42(4), 59-69), done as an independent project for my portfolio. The idea came from a set of quant
project posts that built efficient frontiers; no code was taken from them.

HRP clusters assets into a tree from their correlations, orders the covariance matrix along the tree, and splits the
money top down in inverse proportion to each branch's variance, so no matrix is inverted. The paper reproduces a
numerical example and a Monte Carlo in which HRP has lower out-of-sample variance than the long-only minimum-variance
portfolio (CLA) and inverse-variance risk parity (IVP). I reproduced both and then ran the same design on the Kenneth
French 10 and 49 daily industry portfolios, {{results.real.ind49.first_oos}} to {{results.real.ind49.last}}.

Start with the notebook: [`notebooks/HRP_Replication.ipynb`](notebooks/HRP_Replication.ipynb). Every number here and
there is read from `reports/results.json`; the tests fail if either document falls out of date.

## Results in one table

{{results.n_pass}} of {{results.n_claims}} pre-registered claims hold.

{{table:claims}}

## Exhibit 7: the three allocations on the paper's example

{{table:exhibit7}}

## The Monte Carlo, {{results.mc.n_iters}} runs

{{table:mc}}

## Real data: 49 industries

{{table:real49}}

## Real data: 10 industries

{{table:real10}}

## Variance ratios with stationary-bootstrap intervals

{{table:tests}}

## Post hoc: the Monte Carlo without its shocks

{{table:post_hoc}}

## What matched and what did not

- The paper's example reproduces to rounding: Exhibit 7's weights (largest gap {{results.claims.c3_exhibit7_weights.value:.4%}}),
  sigma {{results.numerical.sigma.hrp:.4f}} for HRP and {{results.numerical.sigma.cla:.4f}} for CLA, condition number
  {{results.numerical.condition_number:.4f}}. This needed Python 2's `randint` rule, emulated.
- The Monte Carlo gives the paper's ranking and levels: CLA's variance is {{results.mc.cla_excess:.1%}} above HRP's
  (paper {{targets.monte_carlo.cla_excess:.2%}}), IVP's {{results.mc.ivp_excess:.1%}} (paper {{targets.monte_carlo.ivp_excess:.2%}}).
- On real returns minimum variance has the lowest volatility: {{results.real.ind49.stats.cla.vol:.1%}} against HRP's
  {{results.real.ind49.stats.hrp.vol:.1%}} on 49 industries, {{results.real.ind10.stats.cla.vol:.1%}} against
  {{results.real.ind10.stats.hrp.vol:.1%}} on 10. HRP beats IVP on 49 industries and ties it on 10, and trades slightly more
  than minimum variance.
- Without the simulation's -50% and +200% one-day shocks (post hoc), minimum variance wins the Monte Carlo too.

## Changes after pre-registration

None to the registered design. The no-shock Monte Carlo is post hoc; see `HISTORY.md`.

## What is in the repo

| Path | What it is |
|---|---|
| `notebooks/HRP_Replication.ipynb` | the write-up, executed, every step explained |
| `src/hrp/` | HRP, IVP and minimum variance (`core.py`), the paper's generators and Monte Carlo (`sim.py`), the real-data backtest and bootstrap (`real.py`), data, figures, runner |
| `config.yaml` | every setting, committed before any result, plus the labelled post hoc block |
| `paper/targets.json` | the paper's numbers with pages, read from its text by `tools/extract_targets.py` |
| `reports/results.json` | every result |
| `figures/` | the seven figures |
| `docs/proposal.md`, `docs/index.html` | the plan written first; the project page |
| `HISTORY.md`, `MODEL_CARD.md` | research log; what the method is for and not for |
| `tests/` | the paper's examples, HRP properties, the minimum-variance solver against a general solver, stored results, sync tests |

## How to run it

```
pip install -r requirements.txt
PYTHONPATH=src python -m hrp.run_all       # about {{results.runtime_s:.0f}} seconds once data are cached
python tools/render.py                     # README.md, MODEL_CARD.md and docs/index.html
python tools/make_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
pytest -q
```

## Data

Kenneth French's daily value-weighted 10 and 49 industry portfolios, downloaded on first run into `data/` and not
committed. The simulations need no data.

## Limitations

- One historical path per universe, and industry portfolios rather than single stocks.
- Weights are rebalanced to target daily between rebalance dates, as in the paper's code, and no costs are charged.
- The Monte Carlo uses my seed; the paper gives none.

Paper: https://doi.org/{{config.paper.doi}}. Project page: https://shubhamozza.github.io/hierarchical-risk-parity-lopez-de-prado-2016/. Portfolio:
https://shubhamozza.github.io/shubhamoza.github.io/.
