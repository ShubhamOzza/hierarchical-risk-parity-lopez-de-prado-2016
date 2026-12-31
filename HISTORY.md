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
