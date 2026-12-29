import numpy as np
from prismatic.specperfect import PSF


def test_psf_fit_recovers_flux():
    psf = PSF([1.2, 1.0, 0.0])
    xtrace = np.arange(4, 16, 1.0)
    ytrace = np.full(xtrace.size, 6.0)
    flux = np.linspace(50, 100, xtrace.size)
    bbox = (0, 12, 0, 20)
    im = psf.model(xtrace, ytrace, flux=flux, bbox=bbox)
    f2, c2 = psf.fit(im, xtrace, ytrace)
    # spectroperfectionism returns resolution-convolved fluxes: their sum
    #  is conserved and they stay close to the input for a smooth spectrum
    assert np.isclose(np.sum(np.real(f2)), np.sum(flux), rtol=1e-6)
    assert np.allclose(np.real(f2)[2:-2], flux[2:-2], rtol=0.05)
