# Does Hierarchical Risk Parity beat minimum variance out of sample? A replication of Lopez de Prado (2016)

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

A replication of Lopez de Prado (2016), "Building diversified portfolios that outperform out of sample" (Journal of
Portfolio Management 42(4), 59-69), done as an independent project for my portfolio. The idea came from a set of quant
project posts that built efficient frontiers; no code was taken from them.

HRP clusters assets into a tree from their correlations, orders the covariance matrix along the tree, and splits the
money top down in inverse proportion to each branch's variance, so no matrix is inverted. The paper reproduces a
numerical example and a Monte Carlo in which HRP has lower out-of-sample variance than the long-only minimum-variance
portfolio (CLA) and inverse-variance risk parity (IVP). I reproduced both and then ran the same design on the Kenneth
French 10 and 49 daily industry portfolios, 1991-01-11 to 2025-12-31.

Start with the notebook: [`notebooks/HRP_Replication.ipynb`](notebooks/HRP_Replication.ipynb). Every number here and
there is read from `reports/results.json`; the tests fail if either document falls out of date.

## Results in one table

9 of 12 pre-registered claims hold.

| Claim | Value | Result |
|---|---|---|
| Examples 1-2: distance matrices equal the paper's to 4 decimals | 4.447e-05 | pass |
| Exhibit 5: the same perturbation map (6-3, 7-1, 8-5, 9-2, 10-2) | matches | pass |
| Exhibit 7: every weight of all three methods within 0.01 points | 4.067e-05 | pass |
| Portfolio sigmas and condition number equal the paper's to 4 decimals | 2.009e-05 | pass |
| Top-5 shares within 0.01 points and 3 zero CLA weights | 4.588e-05 | pass |
| Monte Carlo: out-of-sample variance CLA above IVP above HRP | ivp 0.09423, hrp 0.068, cla 0.1184 | pass |
| Monte Carlo: CLA/HRP within 15 points of 72.47%, IVP/HRP within 10 of 38.24% | 74.2%, 38.6% | pass |
| Monte Carlo: each variance within 10% of the paper's | ivp 0.01545, hrp 0.01344, cla 0.02368 | pass |
| 49 industries: HRP variance below minimum variance (p below 0.05) | 1.559 (p = 1.000) | fail |
| 10 industries: HRP variance below minimum variance (p below 0.05) | 1.314 (p = 1.000) | fail |
| 49 industries: HRP variance below inverse variance (p below 0.05) | 0.9374 (p = 0.000) | pass |
| HRP turnover below minimum variance in both universes | ind10 0.150 vs 0.135, ind49 0.245 vs 0.229 | fail |

## Exhibit 7: the three allocations on the paper's example

| Asset | CLA mine | CLA paper | HRP mine | HRP paper | IVP mine | IVP paper |
|---|---|---|---|---|---|---|
| 1 | 14.44% | 14.44% | 7.00% | 7.00% | 10.36% | 10.36% |
| 2 | 19.93% | 19.93% | 7.59% | 7.59% | 10.28% | 10.28% |
| 3 | 19.73% | 19.73% | 10.84% | 10.84% | 10.36% | 10.36% |
| 4 | 19.87% | 19.87% | 19.03% | 19.03% | 10.25% | 10.25% |
| 5 | 18.68% | 18.68% | 9.72% | 9.72% | 10.31% | 10.31% |
| 6 | 0.00% | 0.00% | 10.19% | 10.19% | 9.74% | 9.74% |
| 7 | 5.86% | 5.86% | 6.62% | 6.62% | 9.80% | 9.80% |
| 8 | 1.49% | 1.49% | 9.10% | 9.10% | 9.65% | 9.65% |
| 9 | 0.00% | 0.00% | 7.12% | 7.12% | 9.64% | 9.64% |
| 10 | 0.00% | 0.00% | 12.79% | 12.79% | 9.61% | 9.61% |

## The Monte Carlo, 10000 runs

| Method | Variance, mine | Variance, paper | Excess over HRP, mine | Excess over HRP, paper |
|---|---|---|---|---|
| Minimum variance (CLA) | 0.1184 | 0.1157 | 74.2% | 72.47% |
| Inverse variance (IVP) | 0.0942 | 0.0928 | 38.6% | 38.24% |
| HRP | 0.0680 | 0.0671 |  |  |

## Real data: 49 industries

| Method | Volatility | Return | Sharpe | Turnover per rebalance | Top-5 share | Effective N | Vol to 2007 | Vol from 2008 |
|---|---|---|---|---|---|---|---|---|
| Minimum variance (CLA) | 12.44% | 10.2% | 0.82 | 22.9% | 84% | 5.1 | 9.5% | 14.7% |
| HRP | 15.53% | 12.1% | 0.78 | 24.5% | 25% | 34.3 | 12.0% | 18.3% |
| Inverse variance (IVP) | 16.04% | 12.3% | 0.77 | 3.9% | 21% | 38.6 | 12.6% | 18.7% |
| Equal weight (1/N) | 17.89% | 12.9% | 0.72 | 0.0% | 10% | 49.0 | 13.7% | 21.1% |

## Real data: 10 industries

| Method | Volatility | Return | Sharpe | Turnover per rebalance | Top-5 share | Effective N | Vol to 2007 | Vol from 2008 |
|---|---|---|---|---|---|---|---|---|
| Minimum variance (CLA) | 13.46% | 10.7% | 0.80 | 13.5% | 99% | 2.6 | 11.0% | 15.4% |
| HRP | 15.43% | 11.8% | 0.76 | 15.0% | 70% | 7.8 | 12.5% | 17.8% |
| Inverse variance (IVP) | 15.50% | 12.0% | 0.78 | 3.3% | 67% | 8.3 | 12.7% | 17.7% |
| Equal weight (1/N) | 17.06% | 12.7% | 0.74 | 0.0% | 50% | 10.0 | 14.0% | 19.5% |

## Variance ratios with stationary-bootstrap intervals

| Universe | Variance ratio | Ratio | 95% interval | p (ratio at or above 1) |
|---|---|---|---|---|
| 10 industries | HRP / minimum variance | 1.314 | 1.265 to 1.370 | 1.000 |
| 10 industries | HRP / inverse variance | 0.991 | 0.977 to 1.005 | 0.099 |
| 10 industries | HRP / equal weight | 0.818 | 0.793 to 0.843 | 0.000 |
| 10 industries | Minimum variance / inverse variance | 0.754 | 0.720 to 0.789 | 0.000 |
| 49 industries | HRP / minimum variance | 1.559 | 1.486 to 1.640 | 1.000 |
| 49 industries | HRP / inverse variance | 0.937 | 0.924 to 0.949 | 0.000 |
| 49 industries | HRP / equal weight | 0.754 | 0.733 to 0.779 | 0.000 |
| 49 industries | Minimum variance / inverse variance | 0.601 | 0.569 to 0.633 | 0.000 |

## Post hoc: the Monte Carlo without its shocks

| Method | Variance with the paper's shocks | Variance without shocks | Excess over HRP without shocks |
|---|---|---|---|
| Minimum variance (CLA) | 0.1184 | 0.00527 | -5.9% |
| Inverse variance (IVP) | 0.0942 | 0.00627 | 11.9% |
| HRP | 0.0680 | 0.00560 |  |

## What matched and what did not

- The paper's example reproduces to rounding: Exhibit 7's weights (largest gap 0.0041%),
  sigma 0.4640 for HRP and 0.4486 for CLA, condition number
  150.9324. This needed Python 2's `randint` rule, emulated.
- The Monte Carlo gives the paper's ranking and levels: CLA's variance is 74.2% above HRP's
  (paper 72.47%), IVP's 38.6% (paper 38.24%).
- On real returns minimum variance has the lowest volatility: 12.4% against HRP's
  15.5% on 49 industries, 13.5% against
  15.4% on 10. HRP beats IVP on 49 industries and ties it on 10, and trades slightly more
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
PYTHONPATH=src python -m hrp.run_all       # about 261 seconds once data are cached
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

Paper: https://doi.org/10.3905/jpm.2016.42.4.059. Project page: https://shubhamozza.github.io/hierarchical-risk-parity-lopez-de-prado-2016/. Portfolio:
https://shubhamozza.github.io/shubhamoza.github.io/.
