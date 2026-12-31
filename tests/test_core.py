import numpy as np
from scipy.cluster.hierarchy import leaves_list
from scipy.optimize import minimize

from hrp import core, sim
from hrp.config import load_config, load_targets


def _cov(n=8, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(300, n)) @ rng.normal(size=(n, n)) * 0.01
    return np.cov(x, rowvar=False), np.corrcoef(x, rowvar=False)


def test_examples_match_paper():
    tg = load_targets()
    d = core.correl_dist(np.array(tg["example1"]["rho"]))
    assert np.allclose(d, tg["example1"]["d"], atol=5e-5)
    assert np.allclose(core.dist_of_dist(d), tg["example2"]["dtilde"], atol=5e-5)


def test_quasi_diag_is_scipy_leaf_order():
    cov, corr = _cov()
    link = core.tree(corr)
    assert core.quasi_diag(link) == leaves_list(link).tolist()


def test_hrp_weights_valid_and_two_asset_case():
    cov, corr = _cov()
    w = core.hrp(cov, corr)
    assert np.isclose(w.sum(), 1) and (w > 0).all()
    c2 = np.array([[0.04, 0.01], [0.01, 0.01]])
    w2 = core.rec_bipart(c2, [0, 1])
    assert np.allclose(w2, [0.2, 0.8])          # inverse variance for two assets: 1/0.04 : 1/0.01


def test_min_var_matches_general_solver():
    for seed in range(5):
        cov, _ = _cov(10, seed)
        w = core.min_var(cov)
        n = len(w)
        opt = minimize(lambda v: v @ cov @ v, np.full(n, 1 / n), bounds=[(0, 1)] * n,
                       constraints={"type": "eq", "fun": lambda v: v.sum() - 1}, method="SLSQP",
                       options={"ftol": 1e-15, "maxiter": 1000})
        assert w @ cov @ w <= opt.fun + 1e-12
        assert np.allclose(w, opt.x, atol=1e-4)


def test_example_cluster_map_needs_python2_rule():
    cfg = load_config()
    _, cols = sim.example_data(cfg)
    assert [c + 1 for c in cols] == [3, 1, 5, 2, 2]
