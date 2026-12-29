import numpy as np
from prismatic import utils


def test_weightedregression_line():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 10, 200)
    y = 2.5*x + 1.0 + rng.normal(0, 0.1, x.size)
    w = np.ones_like(x)
    m, merr, b, berr = utils.weightedregression(x, y, w)
    assert abs(m-2.5) < 0.01
    assert abs(b-1.0) < 0.05


def test_weightedregression_zero_intercept():
    x = np.linspace(1, 10, 50)
    y = 3.0*x
    m, merr = utils.weightedregression(x, y, np.ones_like(x), zero=True)
    assert abs(m-3.0) < 1e-10
