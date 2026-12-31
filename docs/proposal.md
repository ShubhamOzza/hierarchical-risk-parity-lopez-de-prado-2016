# Proposal: does Hierarchical Risk Parity beat minimum variance out of sample?

Written before running any simulation or downloading any return.

## Question

Lopez de Prado (2016) argues that minimum-variance portfolios built by inverting a covariance matrix are unstable and
concentrated, and that a tree-based allocation, Hierarchical Risk Parity (HRP), gives lower variance out of sample even
though minimum variance is the other method's own objective. I want to check the paper's numbers exactly where the
paper gives its code and seed, check its Monte Carlo where it does not, and then test the claim on real returns, which
the paper does not do.

## Design

1. Examples 1 and 2 (p.5): the correlation-to-distance step on the paper's 3 x 3 matrix.
2. The numerical example (Appendix A.3, Exhibits 4-7): the paper's own data generator with its seed. The code is
   Python 2, whose `random.randint` draws differently from Python 3's, so I emulate the Python 2 rule.
3. The Monte Carlo (Appendix A.4): 10,000 runs of 520 days, 260-day look-back, rebalancing every 22 days, with the
   paper's shocks. The paper sets no seed, so only the pattern and rough levels can match.
4. Real data: Kenneth French's 10 and 49 daily industry portfolios, 1990 to 2025, with the same look-back and
   rebalancing, HRP against minimum variance (the paper's CLA portfolio), inverse variance and 1/N.

CLA here means the long-only minimum-variance portfolio, which is the last turning point of the critical line
algorithm that the paper's code returns. I solve it with an active-set method and check it against a general solver.

## Known weaknesses

- The paper's text gives a 10% standard deviation for the Monte Carlo and its code uses 1%; I follow the code.
- Industry portfolios are already diversified, so real-data gaps between methods will be smaller than in the
  simulation, which adds idiosyncratic jumps on purpose.
- Out-of-sample variance on one historical path is one draw; the bootstrap treats days as the unit of resampling.

## Pass bars

All fixed in config.yaml before any result existed.
