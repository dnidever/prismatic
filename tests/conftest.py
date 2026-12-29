import numpy as np
import pytest


def make_traces_image(nx=600, ny=200, seed=1):
    """Synthetic image with three Gaussian traces: curved, tilted, curved."""
    rng = np.random.default_rng(seed)
    x = np.arange(nx)
    xc = nx/2
    ycen = [50 + 10*((x-xc)/xc)**2,
            100 + 0.01*(x-xc),
            150 - 8*((x-xc)/xc)**2]
    sig = [1.5, 2.0, 1.8]
    amp = [1000., 600., 800.]
    y = np.arange(ny)[:, None]
    im = np.zeros((ny, nx))
    for yc, s, a in zip(ycen, sig, amp):
        im += a*np.exp(-0.5*(y-yc[None, :])**2/s**2)
    noise = 3.0
    im += rng.normal(0, noise, im.shape)
    err = np.full_like(im, noise)
    truth = {'x': x, 'ycen': ycen, 'sigma': sig, 'amp': amp,
             'flux': [a*s*np.sqrt(2*np.pi) for a, s in zip(amp, sig)]}
    return im, err, truth


@pytest.fixture(scope='session')
def traces_image():
    return make_traces_image()


@pytest.fixture(scope='session')
def tracelist(traces_image):
    from prismatic import trace
    im, err, truth = traces_image
    return trace.trace(im)
