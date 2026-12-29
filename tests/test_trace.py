import numpy as np
import pytest
from prismatic import trace as T


def test_trace_finds_all(tracelist):
    assert len(tracelist) == 3


def test_trace_centers(traces_image, tracelist):
    im, err, truth = traces_image
    x = truth['x'][50:-50]
    for tr, ycen in zip(tracelist, truth['ycen']):
        yfit = np.polyval(tr['tcoef'], x)
        assert np.max(np.abs(yfit-ycen[50:-50])) < 0.05


def test_trace_sigmas(traces_image, tracelist):
    # Known issue: widths come out ~3% high (2026-12-28).
    im, err, truth = traces_image
    x = truth['x'][50:-50]
    for tr, sig in zip(tracelist, truth['sigma']):
        sfit = np.median(np.polyval(tr['sigcoef'], x))
        assert abs(sfit/sig-1) < 0.06


def test_traces_container(tracelist):
    trs = T.Traces(tracelist)
    assert len(trs) == 3
    assert [t.index for t in trs] == [1, 2, 3]
    assert trs[0].ymin < trs[1].ymin < trs[2].ymin


def test_poly_trace():
    coef = [0.001, -0.5, 100.0]
    tr = T.Trace(coef, kind='poly')
    out = tr(x=np.array([0., 10., 20.]))
    assert np.allclose(out[:, 1], np.polyval(coef, out[:, 0]))


def test_vertex_trace_not_implemented():
    with pytest.raises(NotImplementedError):
        T.Trace(np.array([[0., 1.], [10., 2.], [20., 4.]]), kind='vertex')
