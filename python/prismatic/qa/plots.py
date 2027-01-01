"""Plots of the QA report, made with matplotlib's Agg backend.

Every function writes one PNG and returns nothing.  Long spectra are
reduced to at most a few thousand points before plotting
(:func:`decimate`), so a plot costs about the same for any spectrograph.
"""

import numpy as np

__all__ = ['decimate', 'robust_limits', 'plot_apertures', 'plot_wave_summary',
           'plot_aperture_wave', 'plot_spectrum_grid', 'plot_aperture_spectra',
           'plot_doppler', 'plot_lsf']

# colors: data, model/fit, accent, muted
C_DATA = '#222222'
C_MODEL = '#d62728'
C_ACCENT = '#1f77b4'
C_MUTED = '#999999'
C_BAD = '#ff7f0e'


def _pyplot():
    """Import pyplot with the Agg backend (no display needed).

    Returns
    -------
    module
        ``matplotlib.pyplot``.
    """
    import matplotlib
    matplotlib.use('Agg', force=False)
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path, dpi=80, colors=64):
    """Save a figure as a palette PNG and close it.

    The rendered image is reduced to `colors` colors (median cut) before
    it is written: plots of noisy spectra fill their panels with
    anti-aliased lines, and a palette makes their files about three times
    smaller with no visible change.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    path : str
        Output PNG file.
    dpi : int, optional
        Resolution.  Default 80.
    colors : int or None, optional
        Number of palette colors (at most 256); None writes a full-color
        PNG.  Default 64.
    """
    plt = _pyplot()
    try:
        if colors is None:
            raise ValueError('full color')
        from PIL import Image
        fig.set_dpi(dpi)
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        Image.fromarray(np.ascontiguousarray(rgb)).quantize(
            colors=int(colors), method=Image.Quantize.MEDIANCUT).save(path)
    except Exception:
        fig.savefig(path, dpi=dpi)
    plt.close(fig)


def decimate(x, y, nmax=2000, mode='envelope', extra=()):
    """Reduce a spectrum to at most about `nmax` points for plotting.

    Parameters
    ----------
    x, y : array_like
        Abscissa (sorted or not) and values.
    nmax : int, optional
        Largest number of points returned.  Default 2000.
    mode : {'envelope', 'mean'}, optional
        ``'envelope'``: each bin gives its minimum and maximum (in the order
        they occur), so single-sample features such as cosmic rays or
        narrow lines stay visible.  ``'mean'``: each bin gives its mean.
        NaNs are ignored in both.  Default ``'envelope'``.
    extra : sequence of array_like, optional
        More arrays on the same samples, reduced by their bin means (e.g.
        the errors or a model).  Default none.

    Returns
    -------
    x, y : numpy.ndarray
        The reduced arrays (unchanged copies if already short enough).
    extra : list of numpy.ndarray
        The reduced `extra` arrays.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    extra = [np.asarray(e, float) for e in extra]
    n = x.size
    per = 2 if mode == 'envelope' else 1
    if n <= nmax:
        return x.copy(), y.copy(), [e.copy() for e in extra]
    nb = max(1, nmax//per)
    b = int(np.ceil(n/float(nb)))
    m = (n//b)*b
    tail = n - m

    def blocks(a):
        """Rows of `b` samples (a shorter last row padded with NaN)."""
        main = a[:m].reshape(-1, b)
        if tail:
            last = np.full((1, b), np.nan)
            last[0, :tail] = a[m:]
            main = np.vstack([main, last])
        return main

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        xb = np.nanmean(blocks(x), axis=1)
        eb = [np.nanmean(blocks(e), axis=1) for e in extra]
        yb = blocks(y)
        if mode == 'mean':
            return xb, np.nanmean(yb, axis=1), eb
        good = np.isfinite(yb)
        any_good = good.any(axis=1)
        lo = np.where(good, yb, np.inf).argmin(axis=1)
        hi = np.where(good, yb, -np.inf).argmax(axis=1)
        rows = np.arange(yb.shape[0])
        ylo, yhi = yb[rows, lo], yb[rows, hi]
        ylo[~any_good] = np.nan
        yhi[~any_good] = np.nan
        first = lo <= hi
        y1 = np.where(first, ylo, yhi)
        y2 = np.where(first, yhi, ylo)
    # the two points of a bin sit at its center, slightly apart
    dx = np.nanmedian(np.abs(np.diff(xb)))/4 if xb.size > 1 else 0.0
    xo = np.column_stack([xb - dx, xb + dx]).ravel()
    yo = np.column_stack([y1, y2]).ravel()
    return xo, yo, [np.repeat(e, 2) for e in eb]


def robust_limits(y, lo=0.5, hi=99.5, pad=0.08):
    """Plot limits that ignore the extreme samples (cosmic rays, edges).

    Parameters
    ----------
    y : array_like
        Values.
    lo, hi : float, optional
        Percentiles kept.  Defaults 0.5 and 99.5.
    pad : float, optional
        Fraction of the range added on each side.  Default 0.08.

    Returns
    -------
    tuple of float or None
        ``(ymin, ymax)``, or None if `y` has fewer than two finite values.
    """
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if y.size < 2:
        return None
    a, b = np.percentile(y, [lo, hi])
    if not b > a:
        a, b = a - 1.0, b + 1.0
    d = (b - a)*pad
    return a - d, b + d


def _display_limits(image):
    """Gray-scale limits for an image: an asinh-like stretch of the percentiles.

    Parameters
    ----------
    image : numpy.ndarray
        The image.

    Returns
    -------
    vmin, vmax : float
        The 1st and 99.7th percentiles of the finite pixels.
    """
    v = image[np.isfinite(image)]
    if v.size == 0:
        return 0.0, 1.0
    if v.size > 400000:
        v = v[::v.size//400000 + 1]
    a, b = np.percentile(v, [1.0, 99.7])
    return float(a), float(b) if b > a else float(a) + 1.0


def plot_apertures(image, apertures, path, binning=1, thumb=None, thumb_width=640,
                   title='', labels=True, highlight=()):
    """Draw the apertures on an image (usually the master flat).

    Parameters
    ----------
    image : numpy.ndarray
        The (possibly binned) image.
    apertures : ApertureSet
        The apertures, in unbinned pixel coordinates of the data section.
    path : str
        Output PNG, at about one screen pixel per image pixel (at most
        2400 pixels on the longer side).
    binning : int, optional
        Block-averaging factor of `image`.  Default 1.
    thumb : str, optional
        Also write a small version here.  Default None.
    thumb_width : int, optional
        Width of the thumbnail, pixels.  Default 640.
    title : str, optional
        Plot title.  Default none.
    labels : bool, optional
        Write each aperture's id next to it.  Default True.
    highlight : sequence of int, optional
        Indices of apertures drawn in orange instead of cyan (e.g. those
        without a reliable wavelength solution).  Default none.
    """
    plt = _pyplot()
    from matplotlib.colors import AsinhNorm
    ny, nx = image.shape
    vmin, vmax = _display_limits(image)
    extent = (-0.5, nx*binning - 0.5, -0.5, ny*binning - 0.5)
    hl = set(int(i) for i in highlight)
    # full-size: about one figure pixel per image pixel
    scale = min(1.0, 2400.0/max(nx, ny))
    for out, wpx, lw, fs in ((path, max(nx, ny)*scale*nx/max(nx, ny), 0.6, 6),
                             (thumb, thumb_width, 0.5, 0)):
        if out is None:
            continue
        w_in = max(wpx, 300)/100.0
        h_in = w_in*ny/float(nx)
        fig = plt.figure(figsize=(w_in, h_in + (0.3 if title and fs else 0.0)))
        ax = fig.add_axes([0, 0, 1, h_in/(h_in + (0.3 if title and fs else 0.0))])
        ax.imshow(image, origin='lower', cmap='gray', extent=extent, interpolation='nearest',
                  norm=AsinhNorm(linear_width=max((vmax - vmin)*0.05, 1e-10), vmin=vmin, vmax=vmax),
                  aspect='auto')
        for j, ap in enumerate(apertures):
            color = C_BAD if j in hl else '#00e5ff'
            try:
                s = np.linspace(0.0, float(ap.length), 60)
                lo, up = ap.extent(s)
                for u in (lo, up):
                    x, y = ap.to_pixel(s, u)
                    ax.plot(x, y, color=color, lw=lw, alpha=0.8)
                if labels and fs:
                    x, y = ap.to_pixel(np.array([float(ap.length)/2]), np.array([0.0]))
                    ax.text(float(x[0]), float(y[0]), str(ap.id), color=color, fontsize=fs,
                            ha='center', va='center', alpha=0.9)
            except Exception:
                continue
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_axis_off()
        if title and fs:
            fig.text(0.01, 1 - 0.15/(h_in + 0.3), title, fontsize=9, va='center')
        _save(fig, out, dpi=100, colors=256)


def plot_wave_summary(apt, lines, path, title=''):
    """Overview of the wavelength solutions of one setup.

    Three panels: the residuals of the matched lines of all reliable
    apertures against wavelength; the rms of each aperture's solution
    (samples); and log10 p_false of each aperture, with the 1e-3 threshold.

    Parameters
    ----------
    apt : astropy.table.Table
        One row per aperture (the ``APERTURES`` table of
        ``qa_wave_setup<k>.fits``, or the same columns from the log):
        index, reliable, p_false, rms_pix.
    lines : astropy.table.Table or None
        The matched lines (``LINES``): index, wave, resid_pix.  None if
        not known.
    path : str
        Output PNG.
    title : str, optional
        Title.  Default none.
    """
    plt = _pyplot()
    npan = 3 if lines is not None and len(lines) else 2
    fig, axs = plt.subplots(npan, 1, figsize=(9, 2.3*npan + 0.4), squeeze=False)
    axs = axs[:, 0]
    idx = np.asarray(apt['index'], int)
    rel = np.asarray(apt['reliable'], bool)
    k = 0
    if npan == 3:
        ax = axs[0]
        lidx = np.asarray(lines['index'], int)
        relset = set(idx[rel].tolist())
        use = np.array([i in relset for i in lidx], bool)
        if use.any():
            sc = ax.scatter(np.asarray(lines['wave'])[use], np.asarray(lines['resid_pix'])[use],
                            c=lidx[use], s=4, cmap='viridis', lw=0)
            cb = fig.colorbar(sc, ax=ax, pad=0.01)
            cb.set_label('aperture', fontsize=8)
            lim = robust_limits(np.asarray(lines['resid_pix'])[use], 1, 99)
            if lim:
                ax.set_ylim(*lim)
        ax.axhline(0, color=C_MUTED, lw=0.8)
        ax.set_xlabel('wavelength (A)')
        ax.set_ylabel('residual (samples)')
        ax.set_title('matched arc lines of the reliable solutions', fontsize=9)
        k = 1
    ax = axs[k]
    rms = np.asarray(apt['rms_pix'], float)
    ax.plot(idx[rel], rms[rel], 'o', ms=3, color=C_ACCENT, label='reliable')
    ax.plot(idx[~rel], rms[~rel], 'x', ms=4, color=C_BAD, label='not reliable')
    lim = robust_limits(rms[np.isfinite(rms) & (rms < 1e5)], 0, 100)
    if lim:
        ax.set_ylim(max(0, lim[0]), lim[1])
    ax.set_ylabel('rms (samples)')
    ax.legend(fontsize=7, loc='upper right')
    ax = axs[k+1]
    pf = np.clip(np.asarray(apt['p_false'], float), 1e-300, 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        lp = np.log10(pf)
    lp = np.where(np.isfinite(lp), np.maximum(lp, -30), 0.0)
    ax.plot(idx[rel], lp[rel], 'o', ms=3, color=C_ACCENT)
    ax.plot(idx[~rel], lp[~rel], 'x', ms=4, color=C_BAD)
    ax.axhline(-3, color=C_MODEL, lw=0.8, ls='--')
    ax.set_ylabel('log10 p_false')
    ax.set_xlabel('aperture index')
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    _save(fig, path)


def plot_aperture_wave(row, s, flux, lines, path, wave=None):
    """The arc spectrum of one aperture and the residuals of its solution.

    Parameters
    ----------
    row : dict-like
        The aperture's row of the ``APERTURES`` table (id, reliable,
        p_false, nmatch, nlines, rms_pix).
    s, flux : numpy.ndarray or None
        Sample positions and flux of the extracted arc spectrum, or None.
    lines : astropy.table.Table or None
        This aperture's matched lines: x, wave, resid_pix.
    path : str
        Output PNG.
    wave : numpy.ndarray, optional
        Wavelengths of the arc samples `s`, to plot the arc spectrum
        against wavelength.  Default None (against s; the lines are then
        marked at their positions s).
    """
    plt = _pyplot()
    has_lines = lines is not None and len(lines) > 0
    npan = (s is not None) + has_lines
    if npan == 0:
        npan = 1
    fig, axs = plt.subplots(npan, 1, figsize=(9, 2.6*npan + 0.3), squeeze=False)
    axs = axs[:, 0]
    k = 0
    if s is not None:
        ax = axs[0]
        good = np.isfinite(s) & np.isfinite(flux)
        xx = wave[good] if wave is not None else s[good]
        xd, yd, _ = decimate(xx, flux[good], 3000)
        ax.plot(xd, yd, color=C_DATA, lw=0.6)
        lim = robust_limits(flux[good], 0.5, 99.9)
        if lim:
            ax.set_ylim(lim[0], lim[1])
        if has_lines:
            lx = np.asarray(lines['wave'] if wave is not None else lines['x'], float)
            for v in lx:
                ax.axvline(v, color=C_ACCENT, lw=0.5, alpha=0.5)
        ax.set_xlabel('wavelength (A)' if wave is not None else 'sample s')
        ax.set_ylabel('arc counts')
        k = 1
    if has_lines:
        ax = axs[k]
        ax.plot(np.asarray(lines['wave']), np.asarray(lines['resid_pix']), 'o', ms=3,
                color=C_ACCENT)
        ax.axhline(0, color=C_MUTED, lw=0.8)
        ax.set_xlabel('wavelength (A)')
        ax.set_ylabel('residual (samples)')
    status = 'reliable' if row['reliable'] else 'NOT reliable'
    axs[0].set_title('aperture {}: {} lines matched of {}, rms {:.3f} samples, p_false {:.2g} '
                     '({})'.format(row['id'], int(row['nmatch']), int(row['nlines']),
                                   float(row['rms_pix']), float(row['p_false']), status),
                     fontsize=9, color=C_DATA if row['reliable'] else C_MODEL)
    fig.tight_layout()
    _save(fig, path)


def _spectrum_panel(ax, sp, color=C_DATA, nmax=2000, fontsize=7, label=None):
    """Plot one spectrum (already decimated or not) in a small panel.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel.
    sp : dict
        ``x`` (wavelength or sample), ``flux``, optionally ``err`` and
        ``sky``.
    color : str, optional
        Line color.  Default dark gray.
    nmax : int, optional
        Largest number of points plotted.  Default 2000.
    fontsize : int, optional
        Label font size.  Default 7.
    label : str, optional
        Text at the top left of the panel.  Default none.
    """
    x, f = np.asarray(sp['x'], float), np.asarray(sp['flux'], float)
    good = np.isfinite(x) & np.isfinite(f)
    if good.sum() < 2:
        ax.text(0.5, 0.5, 'no data', transform=ax.transAxes, ha='center', va='center',
                fontsize=fontsize, color=C_MUTED)
    else:
        xd, yd, _ = decimate(x[good], f[good], nmax)
        ax.plot(xd, yd, color=color, lw=0.5)
        if sp.get('err') is not None:
            e = np.asarray(sp['err'], float)
            ge = good & np.isfinite(e) & (e < 1e20)
            if ge.sum() > 1:
                xe, ye, _ = decimate(x[ge], e[ge], nmax, mode='mean')
                ax.plot(xe, ye, color=C_MUTED, lw=0.5)
        lim = robust_limits(f[good])
        if lim:
            ax.set_ylim(min(lim[0], 0.0) if lim[0] > -0.1*lim[1] else lim[0], lim[1])
        ax.set_xlim(np.nanmin(x[good]), np.nanmax(x[good]))
    from matplotlib.ticker import MaxNLocator
    # few ticks: drawing the axes is most of the cost of a small panel
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.tick_params(labelsize=fontsize - 1, length=2, pad=1)
    if label:
        ax.text(0.01, 0.97, label, transform=ax.transAxes, ha='left', va='top',
                fontsize=fontsize, bbox=dict(facecolor='white', alpha=0.7, lw=0, pad=1))


def plot_spectrum_grid(spectra, path, ncol=4, title='', nmax=1200):
    """A grid of small spectrum panels.

    Parameters
    ----------
    spectra : list of dict
        Each with ``x``, ``flux``, optionally ``err``, ``label`` (panel text)
        and ``color``.
    path : str
        Output PNG.
    ncol : int, optional
        Panels per row.  Default 4.
    title : str, optional
        Title.  Default none.
    nmax : int, optional
        Largest number of points per panel.  Default 1200.
    """
    plt = _pyplot()
    n = max(len(spectra), 1)
    nrow = int(np.ceil(n/float(ncol)))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.0*ncol, 1.7*nrow + 0.4), squeeze=False)
    for i, ax in enumerate(axs.ravel()):
        if i >= len(spectra):
            ax.set_axis_off()
            continue
        sp = spectra[i]
        _spectrum_panel(ax, sp, color=sp.get('color', C_DATA), nmax=nmax, label=sp.get('label'))
    if title:
        fig.suptitle(title, fontsize=10, y=1 - 0.05/(1.7*nrow + 0.4))
    # fixed margins (tight_layout costs as much as drawing a big grid)
    h = 1.7*nrow + 0.4
    fig.subplots_adjust(left=0.035, right=0.995, bottom=0.25/h, top=1 - 0.4/h, wspace=0.16,
                        hspace=0.28)
    _save(fig, path, dpi=72)


def plot_aperture_spectra(spectra, path, title='', nmax=2500):
    """One aperture's spectrum in every frame and stack, one panel each.

    Parameters
    ----------
    spectra : list of dict
        Each with ``x``, ``flux``, optionally ``err``, ``sky`` and
        ``label``; ``xlabel`` of the first is used for the axis.
    path : str
        Output PNG.
    title : str, optional
        Title.  Default none.
    nmax : int, optional
        Largest number of points per panel.  Default 2500.
    """
    plt = _pyplot()
    n = max(len(spectra), 1)
    fig, axs = plt.subplots(n, 1, figsize=(10, 1.6*n + 0.6), squeeze=False, sharex=True)
    axs = axs[:, 0]
    for ax, sp in zip(axs, spectra):
        _spectrum_panel(ax, sp, nmax=nmax, fontsize=8, label=sp.get('label'))
        if sp.get('sky') is not None:
            x, k = np.asarray(sp['x'], float), np.asarray(sp['sky'], float)
            g = np.isfinite(x) & np.isfinite(k)
            if g.sum() > 1:
                xd, yd, _ = decimate(x[g], k[g], nmax)
                ax2 = ax.twinx()
                ax2.plot(xd, yd, color=C_ACCENT, lw=0.4, alpha=0.5)
                ax2.set_yticks([])
    if spectra:
        axs[-1].set_xlabel(spectra[0].get('xlabel', 'wavelength (A)'))
    h = 1.6*n + 0.6
    if title:
        fig.suptitle(title, fontsize=10, y=1 - 0.05/h)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.45/h, top=1 - 0.35/h, hspace=0.08)
    _save(fig, path)


def plot_doppler(fits_, path, title='', nmax=2500):
    """Doppler fits of one aperture: normalized spectrum, model and residuals.

    Parameters
    ----------
    fits_ : list of dict
        One per fitted frame or stack: ``wave``, ``flux``, ``model``,
        ``mask`` (True where not fitted) and ``label`` (e.g. the velocity
        and parameters).
    path : str
        Output PNG.
    title : str, optional
        Title.  Default none.
    nmax : int, optional
        Largest number of points per panel.  Default 2500.
    """
    plt = _pyplot()
    n = max(len(fits_), 1)
    fig = plt.figure(figsize=(10, 2.4*n + 0.5))
    gs = fig.add_gridspec(2*n, 1, height_ratios=[3, 1]*n, hspace=0.05)
    for k, m in enumerate(fits_):
        ax = fig.add_subplot(gs[2*k])
        axr = fig.add_subplot(gs[2*k + 1], sharex=ax)
        w = np.asarray(m['wave'], float)
        f = np.asarray(m['flux'], float)
        md = np.asarray(m['model'], float)
        use = ~np.asarray(m['mask'], bool) & np.isfinite(f) & np.isfinite(md)
        if use.sum() < 2:
            continue
        wd, fd, (mdd,) = decimate(w[use], f[use], nmax, mode='mean', extra=[md[use]])
        ax.plot(wd, fd, color=C_DATA, lw=0.6)
        ax.plot(wd, mdd, color=C_MODEL, lw=0.7)
        lim = robust_limits(f[use], 0.5, 99.5)
        if lim:
            ax.set_ylim(*lim)
        r = fd - mdd
        axr.plot(wd, r, color=C_DATA, lw=0.5)
        axr.axhline(0, color=C_MODEL, lw=0.6)
        lim = robust_limits(r, 1, 99)
        if lim:
            axr.set_ylim(*lim)
        ax.text(0.01, 0.95, m.get('label', ''), transform=ax.transAxes, ha='left', va='top',
                fontsize=8, bbox=dict(facecolor='white', alpha=0.7, lw=0, pad=1))
        ax.tick_params(labelbottom=False, labelsize=7)
        axr.tick_params(labelsize=7)
        ax.set_ylabel('normalized', fontsize=8)
        axr.set_ylabel('resid.', fontsize=8)
        if k == n - 1:
            axr.set_xlabel('wavelength (A)')
    h = 2.4*n + 0.5
    if title:
        fig.suptitle(title, fontsize=10, y=1 - 0.1/h, va='top')
    fig.subplots_adjust(left=0.08, right=0.98, top=1 - 0.4/h, bottom=0.6/h)
    _save(fig, path)


def _safe_fwhm(lsf, s, aperture):
    """FWHM of an LSF at each position, NaN where it cannot be measured.

    Parameters
    ----------
    lsf : prismatic.wavecal.GaussHermiteLSF
        The model.
    s : array_like
        Positions along the spectrum, samples.
    aperture : int
        Aperture index.

    Returns
    -------
    numpy.ndarray
        FWHM in samples (NaN where the profile has no clear half maximum,
        e.g. a fit that went astray at the end of an order).
    """
    out = []
    for si in np.atleast_1d(s):
        try:
            out.append(float(np.atleast_1d(lsf.fwhm(float(si), aperture=aperture))[0]))
        except Exception:
            out.append(np.nan)
    return np.array(out)


def plot_lsf(lsf, path, title=''):
    """The line-spread function of one setup.

    Two panels: the FWHM along the spectrum for the first, middle and last
    aperture; and the profile at the middle of the middle aperture, with
    the Gaussian of the same FWHM for comparison.

    Parameters
    ----------
    lsf : prismatic.wavecal.GaussHermiteLSF
        The model.
    path : str
        Output PNG.
    title : str, optional
        Title.  Default none.
    """
    plt = _pyplot()
    from ..wavecal.lsf import gh_profile
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    s = np.linspace(0, lsf.npix - 1, 25)
    naps = sorted(set([0, (lsf.naper - 1)//2, lsf.naper - 1]))
    for a, c in zip(naps, (C_ACCENT, C_DATA, C_MODEL)):
        axs[0].plot(s, _safe_fwhm(lsf, s, a), color=c, lw=1.2,
                    label='aperture index {:d}'.format(a))
    axs[0].set_xlabel('sample s')
    axs[0].set_ylabel('FWHM (samples)')
    axs[0].legend(fontsize=7)
    am = naps[len(naps)//2]
    sig, h = lsf.params(lsf.npix/2.0, am)
    sig = float(np.atleast_1d(sig)[0])
    h = {n: float(np.atleast_1d(v)[0]) for n, v in h.items()}
    x = np.linspace(-5*sig, 5*sig, 401)
    y = gh_profile(x, sig, h, pixel=False)
    fw = float(_safe_fwhm(lsf, [lsf.npix/2.0], am)[0])
    if np.all(np.isfinite(y)) and np.nanmax(y) > 0:
        axs[1].plot(x, y/np.nanmax(y), color=C_DATA, lw=1.2, label='LSF')
    if np.isfinite(fw) and fw > 0:
        g = np.exp(-0.5*(x/(fw/2.3548))**2)
        axs[1].plot(x, g, color=C_MUTED, lw=1.0, ls='--', label='Gaussian, same FWHM')
    axs[1].set_xlabel('offset (samples)')
    axs[1].set_ylabel('relative')
    axs[1].legend(fontsize=7)
    axs[1].set_title('profile at the center of aperture {:d}'.format(am), fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    _save(fig, path)
