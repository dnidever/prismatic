"""Fibre flat-fielding and sky subtraction.

- **Throughput**: each fibre's flat spectrum, divided by the median flat
  spectrum of all fibres at the same wavelength (the lamp's shape cancels),
  and smoothed. Without wavelengths, the comparison is made at the same s.
- **Sky fibres**: after the throughput correction, the fibres with the
  least light whose spectra agree with each other. They can also be given.
- **Sky model**: a least-squares cubic B-spline in wavelength, fitted to
  all sky-fibre samples together. The fibres sample the sky at different
  sub-pixel phases, so the spline can be finer than one fibre's sampling,
  as in Kelson (2003). Densities per unit wavelength are fitted, so fibres
  with slightly different dispersions agree.
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.interpolate import BSpline

from ..extract.linear import Spectrum

__all__ = ['fiber_throughput', 'find_sky_fibers', 'sky_model', 'flatfield_and_sky']


def _density(sp):
    """Flux per unit s, and its inverse variance."""
    w = np.where(sp.width > 0, sp.width, np.nan)
    return sp.flux/w, sp.ivar*w**2


def fiber_throughput(flat_spectra, smooth=51):
    """Relative throughput t_i(s) of each fibre (median 1 over fibres)."""
    dens = []
    waves = []
    for sp in flat_spectra:
        d, _ = _density(sp)
        if sp.wave is not None:
            # per unit wavelength
            dl = np.abs(np.gradient(sp.wave, sp.s))
            d = d/np.where(dl > 0, dl, np.nan)
        dens.append(d)
        waves.append(sp.wave if sp.wave is not None else sp.s)
    # common reference: median over fibres at the same wavelength (or s)
    lo = max(np.nanmin(w) for w in waves)
    hi = min(np.nanmax(w) for w in waves)
    out = []
    for d, w in zip(dens, waves):
        others = [np.interp(w, w2[np.isfinite(d2)], d2[np.isfinite(d2)], left=np.nan, right=np.nan)
                  for d2, w2 in zip(dens, waves)]
        ref = np.nanmedian(np.array(others), axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            r = d/ref
        good = np.isfinite(r)
        if good.sum() < 10:
            out.append(np.full(d.size, np.nan))
            continue
        rr = np.interp(np.arange(r.size), np.nonzero(good)[0], r[good])
        rr = median_filter(rr, min(smooth, max(3, (rr.size//2)*2 - 1)), mode='nearest')
        out.append(rr)
    # normalize to a median of 1 over fibres
    med = np.nanmedian([np.nanmedian(t) for t in out])
    return [t/med for t in out]


def find_sky_fibers(spectra, throughput, frac=1.3, minsky=2):
    """Indices of fibres that look like sky: the faintest group.

    A fibre is sky if its throughput-corrected median flux is within `frac`
    of the faintest fibres' level (the median of the faintest `minsky`).
    """
    lev = []
    for sp, t in zip(spectra, throughput):
        d, _ = _density(sp)
        lev.append(np.nanmedian(d/t))
    lev = np.array(lev)
    order = np.argsort(lev)
    base = np.median(lev[order[:minsky]])
    sky = [int(i) for i in order if lev[i] <= frac*base]
    return sky, lev


def sky_model(spectra, throughput, sky_idx, knot_pix=0.8, ridge=1e-6):
    """B-spline sky density in wavelength from the sky fibres.

    Returns a function sky(wave) giving the density per unit wavelength (per
    unit s if there are no wavelengths).
    """
    xs, ys, ws = [], [], []
    disp = []
    for i in sky_idx:
        sp = spectra[i]
        d, iv = _density(sp)
        t = throughput[i]
        w = sp.wave if sp.wave is not None else sp.s
        dl = np.abs(np.gradient(w, sp.s))
        disp.append(np.median(dl))
        ok = np.isfinite(d) & (iv > 0) & np.isfinite(t) & (t > 0)
        xs.append(w[ok])
        ys.append((d/t/dl)[ok])
        ws.append((iv*t**2*dl**2)[ok])
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    wt = np.concatenate(ws)
    o = np.argsort(x)
    x, y, wt = x[o], y[o], wt[o]
    step = knot_pix*np.median(disp)
    inner = np.arange(x[0] + step, x[-1] - step/2, step)
    k = 3
    knots = np.concatenate([[x[0]]*(k+1), inner, [x[-1]]*(k+1)])
    B = BSpline.design_matrix(x, knots, k).tocsr()
    sw = np.sqrt(wt/np.median(wt))
    from scipy.sparse import diags
    from scipy.sparse.linalg import lsqr
    A = diags(sw) @ B
    c = lsqr(A, y*sw, damp=np.sqrt(ridge))[0]
    # iterate once with outlier rejection (cosmic rays left in a sky fibre)
    r = (y - B @ c)*np.sqrt(wt)
    good = np.abs(r) < 5*1.4826*np.median(np.abs(r))
    A = diags(sw*good) @ B
    c = lsqr(A, y*sw*good, damp=np.sqrt(ridge))[0]
    spl = BSpline(knots, c, k, extrapolate=False)
    return spl


def flatfield_and_sky(spectra, throughput, sky_idx=None, log=None, name=''):
    """Throughput-corrected, sky-subtracted copies of fibre spectra.

    Flux in the returned spectra is per sample (like the input) divided by
    the fibre's relative throughput, minus the sky; `sky` holds the sky that
    was subtracted (same units).  Returns (spectra, sky_idx).
    """
    if sky_idx is None:
        sky_idx, lev = find_sky_fibers(spectra, throughput)
        if log is not None:
            log.add('sky', name, {'sky_fibers': sky_idx},
                    evidence={'levels': [float(v) for v in lev]})
    spl = sky_model(spectra, throughput, sky_idx) if len(sky_idx) >= 1 else None
    out = []
    for i, (sp, t) in enumerate(zip(spectra, throughput)):
        w = sp.wave if sp.wave is not None else sp.s
        dl = np.abs(np.gradient(w, sp.s))
        tt = np.where(np.isfinite(t) & (t > 0), t, np.nan)
        flux = sp.flux/tt
        ivar = sp.ivar*tt**2
        sky = None
        if spl is not None:
            sky = spl(w)*dl*sp.width
            flux = flux - np.nan_to_num(sky, nan=0.0)
            bad = ~np.isfinite(sky)
            ivar = np.where(bad, 0.0, ivar)
        m = sp.mask.copy()
        out.append(Spectrum(sp.id, sp.s, flux, np.nan_to_num(ivar), m, sp.coverage, sky=sky,
                            wave=sp.wave, width=sp.width,
                            meta=dict(sp.meta, throughput=t, sky_fiber=i in sky_idx)))
    return out, sky_idx
