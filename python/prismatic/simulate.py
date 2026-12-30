"""Synthetic raw data: a night of calibration and science frames.

:func:`simulate_night` writes FITS files the way a spectrograph would.
They have:

- an overscan strip and a bias level;
- gain and read noise;
- dark current and hot pixels;
- cosmic rays that scale with exposure time;
- fiber or slit apertures with wavelength-dependent flats;
- arcs from a (random) lamp line list;
- science frames with sky lines and objects.

These are used to test the automatic layer.  They are also a quick way to
try Prismatic without real data::

    truth = simulate_night('night/', kind='fiber')
    result = prismatic.reduce('night/', linelist=truth['linelist'])
"""

import os
import json
import numpy as np
from astropy.io import fits

from .aperture import Trace, Aperture, Centerline, SmoothFunction

__all__ = ['simulate_night', 'random_lamp']


def random_lamp(n=600, wmin=3500.0, wmax=9500.0, seed=21):
    """Make a random "lamp" line list.

    Wavelengths are uniform in ``[wmin, wmax]``; strengths follow a Pareto
    distribution (shape 1.2) plus 0.05, so a few lines are much stronger
    than the rest.

    Parameters
    ----------
    n : int, optional
        Number of lines.  Default 600.
    wmin, wmax : float, optional
        Wavelength range.  Defaults 3500.0 and 9500.0.
    seed : int, optional
        Random seed.  Default 21.

    Returns
    -------
    w : numpy.ndarray
        Line wavelengths, sorted.
    s : numpy.ndarray
        Relative line strengths.
    """
    rng = np.random.default_rng(seed)
    w = np.sort(rng.uniform(wmin, wmax, n))
    s = rng.pareto(1.2, n) + 0.05
    return w, s


def _line_spectrum(lam, wave, strength, sigma_lam):
    """Sum of unit-area Gaussian lines on a wavelength grid.

    Only lines within 5 sigma of the grid are added.

    Parameters
    ----------
    lam : numpy.ndarray
        Wavelength grid.
    wave : numpy.ndarray
        Line wavelengths.
    strength : numpy.ndarray
        Line strengths (the area of each Gaussian).
    sigma_lam : float
        Gaussian sigma, in wavelength units.

    Returns
    -------
    numpy.ndarray
        The spectrum on `lam`.
    """
    out = np.zeros_like(lam)
    sel = (wave > lam.min() - 5*sigma_lam) & (wave < lam.max() + 5*sigma_lam)
    for w, s in zip(wave[sel], strength[sel]):
        out += s*np.exp(-0.5*((lam - w)/sigma_lam)**2)/(np.sqrt(2*np.pi)*sigma_lam)
    return out


def simulate_night(outdir, kind='fiber', shape=(256, 1024), naper=8, seed=0,
                   nbias=5, ndark=2, nflat=3, narc=2, nsci=3, nstd=1,
                   headers='full', wrong_header=None, overscan=24, bias_level=1000.0,
                   gain=1.5, readnoise=4.0, dark_current=0.003, cr_rate=0.4,
                   lam0=6200.0, disp=0.6, prefix='r', oversample=4):
    """Write a synthetic night of raw frames to `outdir`.

    The frames are written in the order biases, darks, flats, arcs,
    science frames, standards, as ``<prefix>0001.fits`` and so on.  Each
    image is the light-sensitive area plus an overscan strip on the right,
    in ADU, rounded and clipped to 0-65535.

    Parameters
    ----------
    outdir : str
        Output directory (created if needed).
    kind : {'fiber', 'slit'}, optional
        Fibers (narrow Gaussian traces) or a slit mask (slitlets with
        tilted lines and objects inside).  Default 'fiber'.
    shape : tuple of int, optional
        ``(ny, nx)`` size of the light-sensitive area (the overscan is
        added to the right).  Default (256, 1024).
    naper : int, optional
        Number of fibers or slitlets.  Default 8.
    seed : int, optional
        Random seed.  Default 0.
    nbias, ndark, nflat, narc, nsci, nstd : int, optional
        Number of bias, dark, flat, arc, science and standard frames.
        Defaults 5, 2, 3, 2, 3, 1.
    headers : {'full', 'partial', 'none'}, optional
        'full' writes IMAGETYP/OBJECT; 'partial' only EXPTIME; 'none'
        writes no type, exposure or object keys at all.  Default 'full'.
    wrong_header : int, optional
        Index of a frame whose IMAGETYP is deliberately wrong.  Default
        None.
    overscan : int, optional
        Width of the overscan strip in pixels.  Default 24.
    bias_level : float, optional
        Bias level in ADU.  Default 1000.0.
    gain : float, optional
        Gain in electrons per ADU.  Default 1.5.
    readnoise : float, optional
        Read noise in electrons.  Default 4.0.
    dark_current : float, optional
        Dark current in electrons per second per pixel.  Default 0.003.
    cr_rate : float, optional
        Cosmic rays per second per million pixels.  Default 0.4.
    lam0 : float, optional
        Central wavelength of the spectra.  Default 6200.0.
    disp : float, optional
        Dispersion in A per pixel.  Default 0.6.
    prefix : str, optional
        File name prefix.  Default 'r'.
    oversample : int, optional
        Subpixel oversampling used to render the apertures.  Default 4.

    Returns
    -------
    truth : dict
        Files and true types, wavelength solution, line list, aperture
        positions, detector parameters.  Also written to ``truth.json``.
        Two entries are added that are not in the file: ``'lam_of_x'``
        (the wavelength function ``lam_of_x(x, shift)``) and
        ``'aperture_objects'`` (the aperture objects used).

    Notes
    -----
    Light levels are per pixel (flats ~20000 e, strong arc lines ~10^4 e,
    sky ~50 e continuum in 900 s), so fibers and slits look alike in
    counts.  In fiber mode every fourth fiber (index 3, 7, ...) is a sky
    fiber with no object.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    ny, nx = shape
    linew, lines = random_lamp(seed=21)
    # sky lines: a different random list, fewer and stronger
    sr = np.random.default_rng(99)
    skyw = np.sort(sr.uniform(3500, 9500, 250))
    skys = sr.pareto(1.0, 250) + 0.1

    # wavelength along x, the same function for all apertures up to a shift
    def lam_of_x(x, shift):
        """Wavelength at column `x` of an aperture shifted by `shift` pixels."""
        t = (x + shift - nx/2)/(nx/2)
        return lam0 + disp*(nx/2)*(t - 0.04*t**2 + 0.01*t**3)

    apers, shifts, truth_aps = [], [], []
    if kind == 'fiber':
        spacing = (ny - 40)/naper
        for i in range(naper):
            y0 = 20 + spacing*(i + 0.5)
            cl = Centerline.from_poly([1.5e-5, -0.01, y0 + 0.01*nx/2 - 1.5e-5*(nx/2)**2], 2, nx-3)
            sig = rng.uniform(1.2, 1.8)
            apers.append(Trace(cl, sigma=sig))
            shifts.append(rng.uniform(-3, 3))
            truth_aps.append({'y0': float(y0), 'sigma': float(sig)})
        thr = rng.uniform(0.7, 1.0, naper)
    else:
        spacing = (ny - 20)/naper
        for i in range(naper):
            y0 = 10 + spacing*(i + 0.5)
            half = 0.5*spacing - 3.0
            x0 = rng.uniform(2, nx*0.15)
            x1 = nx - 3 - rng.uniform(0, nx*0.15)
            cl = Centerline.from_poly([1e-5, 0.008, y0 - 0.008*nx/2 - 1e-5*(nx/2)**2], x0, x1)
            tilt = SmoothFunction.poly([rng.uniform(-0.06, 0.06), 0.02], [0, cl.length])
            apers.append(Aperture(cl, lower=-half, upper=half, tilt=tilt))
            shifts.append(rng.uniform(-60, 60) + (x0 - 2))
            truth_aps.append({'y0': float(y0), 'half_width': float(half),
                              'x0': float(x0), 'x1': float(x1)})
        thr = np.ones(naper)

    def flux_fn(ap, shift, spec_of_lam):
        """Interpolator of a spectrum along an aperture, as a function of arc length."""
        sg = np.linspace(-2, ap.length + 2, int(ap.length*2) + 10)
        xg, _ = ap.centerline(np.clip(sg, 0, ap.length))
        xg = np.where(sg < 0, xg + sg, np.where(sg > ap.length, xg + sg - ap.length, xg))
        fg = spec_of_lam(lam_of_x(xg, shift))
        return lambda s: np.interp(s, sg, fg)

    sig_lam = 2.5/2.355*disp

    def lampspec(lam):          # quartz: smooth, red-rising
        """Quartz lamp spectrum (smooth, rising to the red)."""
        return 2500.0*(lam/6000.0)**1.5*np.exp(-((lam - 6800)/3500)**2)

    def arcspec(lam):
        """Arc lamp spectrum."""
        return 1500.0*disp*_line_spectrum(lam, linew, lines, sig_lam)

    def skyspec(lam):
        """Sky spectrum: a flat continuum plus emission lines."""
        return 3.0 + 30.0*disp*_line_spectrum(lam, skyw, skys, sig_lam)

    def objspec(lam, amp):      # continuum with a few absorption lines
        """Object spectrum: a continuum of amplitude `amp` with a few absorption lines."""
        a = np.ones_like(lam)
        for w in (4861.3, 5175.0, 5892.9, 6562.8, 8542.1, 8662.1):
            a -= 0.4*np.exp(-0.5*((lam - w)/3.0)**2)
        return amp*(lam/6000.0)**-1.0*a

    def crosswidth(ap):
        # pixels across an aperture: spectra below are per pixel, so light
        # filling a wide slit is spread over more of them
        """Width of an aperture across the dispersion, in pixels."""
        if kind == 'fiber':
            # a fiber's total light does not depend on its image width
            return np.sqrt(2*np.pi)*1.5
        return float(ap.upper(0.0) - ap.lower(0.0))

    def render(spec_of_lam, which=None, perpix=True):
        """Render a spectrum into all apertures (or those in `which`) as an image."""
        im = np.zeros(shape)
        for i, (ap, sh) in enumerate(zip(apers, shifts)):
            if which is not None and i not in which:
                continue
            f = crosswidth(ap) if perpix else 1.0
            im += thr[i]*f*ap.render(shape, flux=flux_fn(ap, sh, spec_of_lam), oversample=oversample)
        return im

    flat_t = render(lampspec)
    arc_t = render(arcspec)
    sky_t = render(skyspec)
    obj_amp = rng.uniform(5, 40, naper)
    obj_t = np.zeros(shape)
    obj_info = []
    for i, (ap, sh) in enumerate(zip(apers, shifts)):
        if kind == 'fiber':
            if i % 4 == 3:          # sky fibers
                obj_info.append(None)
                continue
            prof_ap = ap
        else:
            uc = rng.uniform(-0.4, 0.4)*ap.upper(0.0)
            from .aperture import GaussianProfile
            prof_ap = Aperture(ap.centerline, profile=GaussianProfile(1.6, center=uc),
                               lower=ap.lower, upper=ap.upper, tilt=ap.tilt)
        obj_t += thr[i]*prof_ap.render(shape, flux=flux_fn(ap, sh, lambda l: objspec(l, obj_amp[i])),
                                       oversample=oversample)
        obj_info.append(float(obj_amp[i]))
    std_t = render(lambda l: objspec(l, 3000.0), which=[naper//2], perpix=False)

    hot = rng.random(shape) < 2e-4
    hot_rate = np.where(hot, rng.uniform(0.5, 5.0, shape), 0.0)      # e/s

    plan = ([('bias', 0.0)]*nbias + [('dark', 300.0)]*ndark + [('flat', 8.0)]*nflat +
            [('arc', 4.0)]*narc + [('science', 900.0)]*nsci + [('standard', 30.0)]*nstd)
    # observing order: calibrations, then the science frames, then the standards
    order = list(range(len(plan)))
    files, types = [], []
    t0 = 60000.0
    for k, idx in enumerate(order):
        ftype, texp = plan[idx]
        elec = np.zeros(shape)
        if ftype == 'flat':
            elec += flat_t*texp*rng.uniform(0.97, 1.03)
        elif ftype == 'arc':
            elec += arc_t*texp
        elif ftype == 'science':
            elec += (sky_t + obj_t)*texp/60.0
        elif ftype == 'standard':
            elec += (sky_t*0.2 + std_t)*texp/60.0
        elec += (dark_current + hot_rate)*texp
        elec = rng.poisson(np.maximum(elec, 0)).astype(float)
        # cosmic rays (also on biases: a short readout time)
        ncr = rng.poisson(cr_rate*max(texp, 2.0)*nx*ny/1e6)
        for c in range(ncr):
            cy, cx = rng.integers(0, ny), rng.integers(0, nx)
            ln = rng.integers(1, 4)
            ang = rng.uniform(0, np.pi)
            e = rng.uniform(500, 20000)
            for j in range(ln):
                yy = int(round(cy + j*np.sin(ang)))
                xx = int(round(cx + j*np.cos(ang)))
                if 0 <= yy < ny and 0 <= xx < nx:
                    elec[yy, xx] += e
        adu = elec/gain + bias_level + rng.normal(0, readnoise/gain, shape)
        full = np.empty((ny, nx + overscan))
        full[:, :nx] = adu
        full[:, nx:] = bias_level + rng.normal(0, readnoise/gain, (ny, overscan))
        full = np.clip(np.round(full), 0, 65535).astype(np.int32)
        hdr = fits.Header()
        hdr['INSTRUME'] = 'SIMSPEC'
        hdr['DATE-OBS'] = _mjd_to_iso(t0 + k*0.01)
        if headers in ('full', 'partial'):
            hdr['EXPTIME'] = texp
        if headers == 'full':
            label = ftype.upper() if ftype != 'science' else 'OBJECT'
            if ftype == 'standard':
                label = 'OBJECT'
            if wrong_header is not None and k == wrong_header:
                label = 'FLAT' if ftype != 'flat' else 'BIAS'
            hdr['IMAGETYP'] = label
            hdr['OBJECT'] = {'science': 'field1', 'standard': 'HD000'}.get(ftype, ftype)
        name = os.path.join(outdir, '{:s}{:04d}.fits'.format(prefix, k+1))
        fits.PrimaryHDU(full, header=hdr).writeto(name, overwrite=True)
        files.append(os.path.basename(name))
        types.append(ftype)

    truth = {'files': files, 'types': types, 'kind': kind, 'shape': list(shape),
             'overscan': overscan, 'bias_level': bias_level, 'gain': gain,
             'readnoise': readnoise, 'naper': naper, 'apertures': truth_aps,
             'shifts': [float(s) for s in shifts], 'lam0': lam0, 'disp': disp,
             'linelist': [float(w) for w in linew], 'linestrength': [float(s) for s in lines],
             'objects': obj_info, 'throughput': [float(v) for v in thr]}
    with open(os.path.join(outdir, 'truth.json'), 'w') as f:
        json.dump(truth, f)
    truth['lam_of_x'] = lam_of_x
    truth['aperture_objects'] = apers
    return truth


def _mjd_to_iso(mjd):
    """Convert a modified Julian date to an ISO time string.

    Parameters
    ----------
    mjd : float
        Modified Julian date.

    Returns
    -------
    str
        The time in ISO format (``YYYY-MM-DDThh:mm:ss.sss``).
    """
    from astropy.time import Time
    return Time(mjd, format='mjd').isot
