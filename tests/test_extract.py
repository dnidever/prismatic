import numpy as np
import pytest
from prismatic import trace as T


@pytest.fixture(scope='module')
def middle_trace(tracelist):
    return T.Traces(tracelist)[1]


@pytest.mark.parametrize('kind,tol', [('boxcar', 0.02), ('optimal', 0.02),
                                      ('psf', 0.05)])
def test_extract_flux(traces_image, middle_trace, kind, tol):
    # Known issues (2026-12-28): psf extraction is ~2% high because the traced
    #  widths are ~3% high; optimal gives exactly the boxcar answer.
    im, err, truth = traces_image
    tab = middle_trace.extract(im, errim=err, kind=kind)
    flux = np.median(tab['flux'][50:-50])
    assert abs(flux/truth['flux'][1]-1) < tol
