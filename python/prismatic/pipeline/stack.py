"""Stack the exposures of one field before the Doppler step.

Faint targets are often observed in several exposures of the same field
(the same fiber plugging or slit mask).  A single exposure may be too noisy
for a radial velocity, while the stack is not.  Frames of one setup are
grouped into fields without headers: their spectra must have the same
apertures and the same pattern of per-fiber brightness (which follows the
targets).  Every group of two or more frames is combined per aperture.

The frames of a setup share one wavelength solution, so the spectra are
combined on their common sampling.  The combination is an
inverse-variance-weighted mean with outliers (cosmic rays, residual sky)
rejected against the per-sample median.  Frames whose barycentric
corrections differ by more than `max_dbc` km/s are not stacked (the lines
would be smeared).
"""

import numpy as np

from ..extract.linear import Spectrum

__all__ = ['group_exposures', 'stack_spectra', 'stack_science']


def _levels(sps):
    """Median flux of every spectrum (NaN where there is no good sample).

    Parameters
    ----------
    sps : list of Spectrum
        The spectra of one frame.

    Returns
    -------
    ndarray
        One value per spectrum.
    """
    out = []
    for sp in sps:
        ok = np.isfinite(sp.flux) & (np.asarray(sp.ivar) > 0)
        out.append(np.median(sp.flux[ok]) if ok.sum() > 10 else np.nan)
    return np.array(out, float)


def group_exposures(frames_spectra, minr=0.8):
    """Group frames that observed the same field with the same fibers.

    Two frames are the same field if they have the same aperture ids,
    both or neither hold only sky (every spectrum marked
    ``meta['sky_fiber']``: a slit frame where no object was found must not
    be stacked with one where the star was extracted), and the Spearman
    correlation of their per-aperture median fluxes exceeds `minr`.  Which
    fibers were used as sky may differ between fiber exposures.

    Parameters
    ----------
    frames_spectra : dict
        Frame name -> list of Spectrum (one per aperture).
    minr : float, optional
        Smallest rank correlation of the brightness patterns.  Default 0.8.

    Returns
    -------
    list of list of str
        The groups of frame names, in input order; single frames are left
        out.
    """
    from scipy.stats import spearmanr
    names = list(frames_spectra)
    ids = {n: (tuple(str(sp.id) for sp in frames_spectra[n]),
               all(sp.meta.get('sky_fiber', False) for sp in frames_spectra[n]))
           for n in names}
    lev = {n: _levels(frames_spectra[n]) for n in names}
    groups = []
    for n in names:
        for g in groups:
            m = g[0]
            if ids[n] != ids[m]:
                continue
            ok = np.isfinite(lev[n]) & np.isfinite(lev[m])
            if ok.sum() < 5:
                continue
            if spearmanr(lev[n][ok], lev[m][ok])[0] > minr:
                g.append(n)
                break
        else:
            groups.append([n])
    return [g for g in groups if len(g) > 1]


def stack_spectra(spectra, nsig=5.0):
    """Combine the spectra of one aperture from several exposures.

    Parameters
    ----------
    spectra : list of Spectrum
        The same aperture in each exposure (same sampling ``s``).
    nsig : float, optional
        Samples more than `nsig` sigmas from the per-sample median of the
        exposures are rejected (with three or more exposures).  Default 5.

    Returns
    -------
    Spectrum
        The inverse-variance-weighted mean; ``meta['nexp']`` is the number
        of exposures and ``meta['nrejected']`` the number of samples
        rejected.

    Raises
    ------
    ValueError
        If the spectra do not share their sampling.
    """
    sp0 = spectra[0]
    for sp in spectra[1:]:
        if sp.s.shape != sp0.s.shape or not np.allclose(sp.s, sp0.s):
            raise ValueError('spectra of aperture {} do not share their sampling'.format(sp0.id))
    F = np.array([np.where(np.isfinite(sp.flux), sp.flux, 0.0) for sp in spectra])
    IV = np.array([np.where(np.isfinite(sp.flux), np.nan_to_num(sp.ivar), 0.0) for sp in spectra])
    IV = np.where(np.array([(np.asarray(sp.mask) & 1) > 0 for sp in spectra]), 0.0, IV)
    nrej = 0
    if len(spectra) >= 3:
        # reject outliers against the median of the exposures, each judged
        # by its own error and the median's (about 1.25 times the error of
        # the mean)
        import warnings
        Fm = np.where(IV > 0, F, np.nan)
        with warnings.catch_warnings():
            # samples with no good exposure give NaN, as intended
            warnings.simplefilter('ignore', RuntimeWarning)
            med = np.nanmedian(Fm, axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            sig = np.sqrt(1/np.where(IV > 0, IV, np.nan) + 1.57/np.nansum(IV, axis=0))
            bad = np.abs(Fm - med)/sig > nsig
        bad &= IV > 0
        nrej = int(bad.sum())
        IV = np.where(bad, 0.0, IV)
    w = IV.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        flux = np.where(w > 0, (F*IV).sum(axis=0)/w, np.nan)
    mask = np.where(w > 0, 0, 1).astype(np.asarray(sp0.mask).dtype)
    cov = np.mean([sp.coverage for sp in spectra], axis=0)
    skies = [sp.sky for sp in spectra if sp.sky is not None]
    sky = np.mean(skies, axis=0) if len(skies) == len(spectra) else None
    meta = dict(sp0.meta, nexp=len(spectra), nrejected=nrej)
    return Spectrum(sp0.id, sp0.s, flux, w, mask, cov, sky=sky, wave=sp0.wave,
                    width=sp0.width, meta=meta)


def stack_science(frames_spectra, headers=None, max_dbc=2.0, log=None, tag=''):
    """Group the science frames of a setup into fields and stack each field.

    Parameters
    ----------
    frames_spectra : dict
        Frame name -> list of Spectrum (calibrated spectra of one setup).
    headers : dict, optional
        Frame name -> FITS header, for the barycentric corrections.
        Default None (not checked).
    max_dbc : float, optional
        Largest spread of the barycentric corrections in a group, km/s.
        Default 2.0.
    log : DecisionLog, optional
        The log.
    tag : str, optional
        Setup name.

    Returns
    -------
    dict
        Stack name (``'stack_<first>+<n-1>'``) -> dict with ``'frames'``
        (names), ``'spectra'`` (list of Spectrum) and ``'header'`` (the
        header of the middle frame, for the barycentric correction).
    """
    from ..analysis.doppler import barycentric_correction
    out = {}
    for g in group_exposures(frames_spectra):
        hdrs = [headers.get(n) for n in g] if headers else [None]*len(g)
        bcs = []
        for h in hdrs:
            try:
                bcs.append(barycentric_correction(h) if h is not None else None)
            except Exception:
                bcs.append(None)
        good = [b for b in bcs if b is not None]
        if len(good) >= 2 and np.ptp(good) > max_dbc:
            if log is not None:
                log.warn('stack', tag, 'frames {} not stacked: barycentric corrections differ by '
                         '{:.1f} km/s'.format(g, float(np.ptp(good))))
            continue
        per = list(zip(*[frames_spectra[n] for n in g]))
        try:
            sps = [stack_spectra(list(p)) for p in per]
        except ValueError as e:
            if log is not None:
                log.warn('stack', tag, 'frames {} not stacked: {}'.format(g, e))
            continue
        name = 'stack_{}+{:d}'.format(g[0].rsplit('.fits', 1)[0], len(g) - 1)
        out[name] = {'frames': list(g), 'spectra': sps, 'header': hdrs[len(g)//2]}
        if log is not None:
            log.add('stack', name, list(g),
                    evidence={'nexp': len(g), 'bc_spread_kms': float(np.ptp(good)) if len(good) >= 2 else None,
                              'nrejected': int(sum(sp.meta['nrejected'] for sp in sps))})
    return out
