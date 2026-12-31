# Research log

One entry per commit, mistakes included.

## 1. Pre-registration (config.yaml, paper targets and the proposal)

Read the SSRN version of the paper (May 2016) and wrote tools/extract_targets.py, which reads every target number from
the paper's text by pattern, with its page, into paper/targets.json. The first two versions of the extractor misread
the printed matrices (the PDF text writes ".3873" as ". 3873", and one pattern swallowed the zeros); I fixed the
tokenizer and checked the matrices by eye against the paper before committing.

Before writing config.yaml I checked one thing that is not a result: under seed 12345, emulating Python 2's
`randint` gives the column map that Exhibit 5 describes, and Python 3's `randint` does not. That decided the
`py2_randint` setting. No simulation, weight or return was computed before this commit.

The paper's Monte Carlo text says the returns have a 10% standard deviation; its code says 1%. I follow the code and
record the gap.

## 2. Code, the three experiments and the first results

Ported the paper's HRP code to Python 3 and NumPy (integer division in the bisection, a list version of the
quasi-diagonalization that I check against scipy's leaf order), and wrote a long-only minimum-variance solver as an
active-set method in place of the paper's CLA package. Nine of the twelve registered claims pass.

The paper's example reproduces to rounding: every Exhibit 7 weight of all three methods, both portfolio standard
deviations and the condition number. The Monte Carlo, with my own seed, lands close to the paper: the variance
ordering is the same and each level is within a few percent.

All three real-data claims about minimum variance fail. On both the 10 and the 49 industry portfolios from 1991 to
2025, the minimum-variance portfolio has the lowest out-of-sample volatility of the four methods, and its turnover is
slightly lower than HRP's. HRP beats inverse variance on 49 industries (claim 11 passes) and ties it on 10.

That raised a question the registered claims do not answer: why does HRP win in the paper's simulation and lose on
real returns? The simulation inserts one-day returns of -50% and +200% into three of the ten series. Post hoc, I ran
the same Monte Carlo with the same seed and no shocks (config.yaml, post_hoc). Minimum variance then has the lowest
variance, as on real data. This is labelled post hoc everywhere and scores no claim.

A smaller thing I noticed: the paper says all mean out-of-sample returns are essentially zero. With its own shocks the
mean 260-day return is far from zero for all three methods, because a +200% day dominates the compounding. The
statement holds for daily means, which is probably what the paper meant.

Figure fixes before committing: percent axes with ticks every 2.5 points rounded to whole numbers (12% shown for
12.5%), so I moved the ticks to every 5 points; overlapping method names under the Monte Carlo bars; a legend sitting
on a line in the concentration figure.

## 3. Notebook, documents, tests and the portfolio card

Wrote the notebook builder and executed the notebook, rendered README.md, MODEL_CARD.md and docs/index.html, and added
tests: the paper's examples, the leaf order against scipy, a two-asset HRP case, the minimum-variance solver against
scipy's general solver on five random matrices, and the Python 2 column map.

While writing I wanted to say that industry portfolios do not jump like the simulation's assets, so I added the largest
one-day move in each universe to the results instead of asserting it. I also silenced scipy's warning that the square
matrix passed to `linkage` looks like a distance matrix: the paper's code passes it on purpose, to be read as
observations, and the comment in `core.py` says so.
