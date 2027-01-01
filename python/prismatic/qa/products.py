"""Small extra products written for the QA report.

:meth:`prismatic.pipeline.Reduction.write` writes the science products
(apertures, spectra, LSF, Doppler tables, the decision log).  Three things
the by-eye check needs are not among them, because they live only in
memory during :func:`prismatic.reduce`:

- the master flat and master arc images, to draw the apertures on;
- the arc lines behind each wavelength solution (matched positions,
  laboratory wavelengths, residuals) and the extracted arc spectra;
- Doppler's normalized spectra and best-fitting models.

:func:`write_qa_products` writes them next to the other products, all
with names starting ``qa_``:

``qa_images_setup<k>.fits``
    ``FLAT`` and ``ARC``: the master flat and arc, block-averaged so that
    the longer side is at most `maxsize` pixels (header ``BINY``,
    ``BINX``), as tile-compressed float images (lossy quantization, fine
    for display; a few MB per setup at most).
``qa_wave_setup<k>.fits``
    ``APERTURES``: one row per aperture (index, id, solved, reliable,
    p_false, matched and detected lines, rms, method, wavelength range);
    ``LINES``: one row per matched arc line (aperture index, position s,
    laboratory wavelength, fitted wavelength, residual in A and in
    samples); ``ARCS`` and ``ARCS_S``: the extracted arc spectra (flux)
    and their sample positions, one row per aperture, padded with NaN.
``qa_doppler_<frame>.fits``
    One table per fitted spectrum (``MODEL<id>``): wavelength, normalized
    flux and error, model and mask, as Doppler fitted it.

For a mosaic each detector's files go to its ``chip<id>/`` directory,
like the other products.
"""

import os
import numpy as np

__all__ = ['write_qa_products', 'bin_image']


def bin_image(image, maxsize=2048):
    """Block-average an image so that its longer side is at most `maxsize`.

    Parameters
    ----------
    image : numpy.ndarray
        2-D image.
    maxsize : int, optional
        Largest size of the binned image, in pixels.  Default 2048.

    Returns
    -------
    binned : numpy.ndarray
        float32 image; NaN pixels are left out of the block means.
    factor : int
        Binning factor (the same along both axes; 1 if not binned).
    """
    im = np.asarray(image, float)
    b = max(1, int(np.ceil(max(im.shape)/float(maxsize))))
    if b == 1:
        return im.astype(np.float32), 1
    ny, nx = (im.shape[0]//b)*b, (im.shape[1]//b)*b
    blocks = im[:ny, :nx].reshape(ny//b, b, nx//b, b)
    with np.errstate(invalid='ignore'):
        good = np.isfinite(blocks)
        tot = np.where(good, blocks, 0.0).sum(axis=(1, 3))
        n = good.sum(axis=(1, 3))
        out = np.where(n > 0, tot/np.maximum(n, 1), np.nan)
    return out.astype(np.float32), b


def _image_hdu(image, name, maxsize):
    """A tile-compressed, binned image HDU for display.

    Parameters
    ----------
    image : numpy.ndarray
        The full image.
    name : str
        Extension name.
    maxsize : int
        Largest side of the binned image, pixels.

    Returns
    -------
    astropy.io.fits.CompImageHDU
        The binned image with ``BINY``, ``BINX``, ``FULLNY`` and ``FULLNX``
        in its header.
    """
    from astropy.io import fits
    binned, b = bin_image(image, maxsize)
    h = fits.CompImageHDU(binned, name=name, compression_type='RICE_1', quantize_level=16)
    h.header['BINY'] = (b, 'binning factor along y')
    h.header['BINX'] = (b, 'binning factor along x')
    h.header['FULLNY'] = (int(np.shape(image)[0]), 'unbinned size along y')
    h.header['FULLNX'] = (int(np.shape(image)[1]), 'unbinned size along x')
    return h


def _padded(arrays, fill=np.nan):
    """Stack 1-D arrays of different lengths into one 2-D float32 array.

    Parameters
    ----------
    arrays : list of array_like or None
        The rows; None gives a row of `fill`.
    fill : float, optional
        Padding value.  Default NaN.

    Returns
    -------
    numpy.ndarray
        Shape ``(len(arrays), longest)``.
    """
    n = max([len(a) for a in arrays if a is not None] + [1])
    out = np.full((len(arrays), n), fill, np.float32)
    for i, a in enumerate(arrays):
        if a is not None:
            out[i, :len(a)] = np.asarray(a, float)
    return out


def _wave_hdus(s):
    """The wavelength-solution HDUs of one setup.

    Parameters
    ----------
    s : dict
        A setup of a :class:`~prismatic.pipeline.Reduction`, with
        ``apertures`` and optionally ``solutions`` and ``arc_spectra``.

    Returns
    -------
    list of astropy.io.fits HDU
        ``APERTURES`` and ``LINES`` tables, plus ``ARCS`` and ``ARCS_S``
        images when there are arc spectra.  Empty if the setup has no
        apertures.
    """
    from astropy.io import fits
    from astropy.table import Table
    aps = s.get('apertures')
    if aps is None or len(aps) == 0:
        return []
    sols = s.get('solutions') or {}
    rows, lines = [], {'index': [], 'x': [], 'wave': [], 'fit': [], 'resid': [], 'resid_pix': []}
    for j, ap in enumerate(aps):
        sol = sols.get(j)
        row = {'index': j, 'id': str(ap.id), 'solved': sol is not None, 'reliable': False,
               'p_false': np.nan, 'nmatch': 0, 'nlines': 0, 'rms_pix': np.nan, 'method': '',
               'wmin': np.nan, 'wmax': np.nan, 'order': int(ap.meta.get('order', -1))}
        if sol is not None:
            w = np.asarray(sol(np.array([0.0, float(ap.length)])), float)
            row.update(reliable=bool(sol.meta.get('reliable')),
                       p_false=float(sol.meta.get('p_false', np.nan)), nmatch=int(sol.nmatch),
                       nlines=int(sol.nlines), rms_pix=float(sol.rms_pix),
                       method=str(sol.meta.get('method', '')), wmin=float(w.min()),
                       wmax=float(w.max()))
            disp = np.abs(np.asarray(sol.dispersion(sol.x), float))
            lines['index'].extend([j]*sol.nmatch)
            lines['x'].extend(sol.x.tolist())
            lines['wave'].extend(sol.wave.tolist())
            lines['fit'].extend(np.asarray(sol(sol.x), float).tolist())
            lines['resid'].extend(sol.resid.tolist())
            lines['resid_pix'].extend((sol.resid/np.maximum(disp, 1e-30)).tolist())
        rows.append(row)
    tb = Table(rows=rows, names=list(rows[0].keys()))
    hdus = [fits.table_to_hdu(tb), fits.table_to_hdu(Table(
        {k: np.asarray(v, int if k == 'index' else float) for k, v in lines.items()}))]
    hdus[0].name, hdus[1].name = 'APERTURES', 'LINES'
    aex = s.get('arc_spectra')
    if aex is not None and len(aex) == len(aps):
        hdus.append(fits.ImageHDU(_padded([sp.flux for sp in aex]), name='ARCS'))
        hdus.append(fits.ImageHDU(_padded([sp.s for sp in aex]), name='ARCS_S'))
    return hdus


def _model_hdus(models):
    """One table HDU per Doppler model.

    Parameters
    ----------
    models : dict
        Spectrum id -> dict of arrays from
        :func:`prismatic.analysis.doppler._model_arrays`.

    Returns
    -------
    list of astropy.io.fits.BinTableHDU
        Named ``MODEL<id>``, columns wave, flux, err, model and mask.
    """
    from astropy.io import fits
    from astropy.table import Table
    out = []
    for sid, m in models.items():
        h = fits.table_to_hdu(Table({k: np.asarray(m[k]) for k in
                                     ('wave', 'flux', 'err', 'model', 'mask')}))
        h.name = 'MODEL' + str(sid)
        h.header['APID'] = str(sid)
        out.append(h)
    return out


def write_qa_products(R, outdir, overwrite=True, maxsize=2048):
    """Write the extra files the QA report needs (see the module docstring).

    Parameters
    ----------
    R : prismatic.pipeline.Reduction
        The reduction, still in memory (master images and solutions are
        not in the written products).
    outdir : str
        The product directory (the one :meth:`Reduction.write` wrote to).
    overwrite : bool, optional
        Overwrite existing files.  Default True.
    maxsize : int, optional
        Longest side, in pixels, of the binned master images.  Default 2048.

    Returns
    -------
    list of str
        The files written.
    """
    from astropy.io import fits
    from ..pipeline.reduce import _frame_base
    os.makedirs(outdir, exist_ok=True)
    written = []
    if getattr(R, 'parts', None):
        for det, p in R.parts.items():
            written += write_qa_products(p, os.path.join(outdir, 'chip{}'.format(det)),
                                         overwrite=overwrite, maxsize=maxsize)
        return written
    for k, s in enumerate(R.setups):
        hl = [fits.PrimaryHDU()]
        for key, name in (('master_flat', 'FLAT'), ('master_arc', 'ARC')):
            if s.get(key) is not None:
                hl.append(_image_hdu(s[key], name, maxsize))
        if len(hl) > 1:
            path = os.path.join(outdir, 'qa_images_setup{:d}.fits'.format(k+1))
            fits.HDUList(hl).writeto(path, overwrite=overwrite)
            written.append(path)
        wh = _wave_hdus(s)
        if wh:
            path = os.path.join(outdir, 'qa_wave_setup{:d}.fits'.format(k+1))
            fits.HDUList([fits.PrimaryHDU()] + wh).writeto(path, overwrite=overwrite)
            written.append(path)
    for name, models in (getattr(R, 'doppler_models', None) or {}).items():
        if not models:
            continue
        path = os.path.join(outdir, 'qa_doppler_' + _frame_base(name) + '.fits')
        fits.HDUList([fits.PrimaryHDU()] + _model_hdus(models)).writeto(path, overwrite=overwrite)
        written.append(path)
    return written
