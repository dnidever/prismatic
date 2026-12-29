import numpy as np
from prismatic import gauss


def test_gpars_recovers_center_and_sigma():
    cens = [10.3, 12.0, 9.7]
    sigs = [1.5, 2.0, 1.2]
    n = 25
    xprof = np.zeros((3, n), int)
    yprof = np.zeros((3, n))
    npix = np.full(3, n)
    for i, (c, s) in enumerate(zip(cens, sigs)):
        xprof[i] = np.arange(n)
        yprof[i] = 100*np.exp(-0.5*(xprof[i]-c)**2/s**2)
    pars = gauss.gpars(xprof, yprof, npix)
    assert np.allclose(pars[:, 1], cens, atol=0.05)
    assert np.allclose(pars[:, 2], sigs, rtol=0.05)


def test_quadratic_bisector_few_points():
    # fewer than 3 points used to return None, which numba rejects
    x = np.array([0., 1.])
    y = np.array([1., 3.])
    assert gauss.quadratic_bisector(x, y) == 1.0
