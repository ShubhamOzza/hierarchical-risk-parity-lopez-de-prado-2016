# Method card: Hierarchical Risk Parity

<!-- MODEL_CARD.md is generated from MODEL_CARD.template.md by tools/render.py. -->

Lopez de Prado's (2016) allocation: cluster the assets by the correlation distance sqrt((1 - rho) / 2) with single
linkage, order them along the tree, then split weights top down by halving each list and sharing money in inverse
proportion to each half's inverse-variance portfolio variance. Long only, fully invested, no matrix inversion.

## Intended use

Studying risk-based allocation, and as a stable alternative when a covariance matrix is too poorly conditioned to
invert.

## Out of scope

Investment advice or live allocation. On the real data here it did not deliver lower variance than minimum variance.

## Data

Simulated data from the paper's own generators; Kenneth French's daily 10 and 49 industry portfolios,
{{results.real.ind49.first}} to {{results.real.ind49.last}}.

## Evaluation

All pass bars were fixed in config.yaml before any result existed. {{results.n_pass}} of {{results.n_claims}} claims hold.
Out-of-sample volatility on 49 industries: HRP {{results.real.ind49.stats.hrp.vol:.1%}}, minimum variance
{{results.real.ind49.stats.cla.vol:.1%}}, inverse variance {{results.real.ind49.stats.ivp.vol:.1%}}, equal weight
{{results.real.ind49.stats.ew.vol:.1%}}.

## Limitations

Single-linkage trees can change shape between windows, which moves the weights. The bisection splits lists by count in
tree order, not at the tree's own branches, so the split can cut through a cluster.
