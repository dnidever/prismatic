"""`reduce`: from a directory of raw frames to extracted, wavelength-calibrated spectra.

    result = prismatic.reduce('night/', linelist=wavelengths)
    print(result.summary())
    result.write('products/')

The steps, each recorded in the decision log:

1. Read every frame. Find the overscan from the pixels and subtract it.
2. Classify the frames (bias, dark, flat, arc, science, standard) from
   pixel features. The headers are only a cross-check.
3. Detector basics: master bias, read noise from bias pairs, dark rate,
   and gain from flat pairs (photon transfer). Header values are used only
   when the data cannot give them.
4. Group the frames by setup, using where their light falls.
5. For each setup:
   - combine the flats and find the apertures (fibres or slits);
   - combine the arcs, measure slit tilts, and extract arc spectra;
   - solve the wavelengths blind, if a line list is given. The first
     reliable aperture gives priors for the rest.
6. Extract the science and standard frames. Fibres use the joint
   extraction. Slits use an object found in each slit, extracted
   optimally with the sky fitted inside the slit.
"""

import os
import json
import numpy as np

from ..io import read_frames, Frame
from ..detector import (find_overscan, subtract_overscan, read_noise, measure_gain,
                        combine)
from ..classify import classify_frames, group_setups
from ..tracing import find_apertures
from ..extract import extract
from ..aperture import Aperture, ApertureSet, GaussianProfile
from .log import DecisionLog

__all__ = ['reduce', 'Reduction']


class Reduction:
    """Everything `reduce` found and made.

    Attributes
    ----------
    frames : list of Frame
    types, confidence : per-frame type and confidence
    log : DecisionLog
    detector : dict (read noise, gain, dark rate, sections, origin).
       All positions (apertures, spectra) are relative to the data section;
       origin = (y0, x0) of that section in the raw frame.
    setups : list of dict (apertures, master flat/arc, arc spectra, solutions)
    spectra : dict frame name -> Extraction
    """

    def __init__(self):
        self.frames = []
        self.types = []
        self.confidence = []
        self.log = DecisionLog()
        self.detector = {}
        self.setups = []
        self.spectra = {}

    def frame_table(self):
        from astropy.table import Table
        return Table({'name': [f.name for f in self.frames],
                      'type': self.types,
                      'confidence': self.confidence,
                      'header_type': [str(f.header_type) for f in self.frames],
                      'exptime': [np.nan if f.exptime is None else f.exptime
                                  for f in self.frames]})

    def summary(self):
        out = ['Prismatic reduction: {:d} frames'.format(len(self.frames))]
        counts = {}
        for t in self.types:
            counts[t] = counts.get(t, 0) + 1
        out.append('  types: ' + ', '.join('{:s} {:d}'.format(k, v) for k, v in sorted(counts.items())))
        d = self.detector
        if d:
            out.append('  detector: read noise {:.2f} ADU, gain {} e/ADU'.format(
                d.get('readnoise', np.nan), 'n/a' if d.get('gain') is None else '{:.3f}'.format(d['gain'])))
        for k, s in enumerate(self.setups):
            aps = s.get('apertures')
            na = 0 if aps is None else len(aps)
            sols = s.get('solutions', {})
            nrel = sum(1 for v in sols.values() if v is not None and v.meta.get('reliable'))
            out.append('  setup {:d}: {:s}, {:d} apertures, wavelengths {:d}/{:d} reliable, '
                       '{:d} science frames'.format(k+1, s.get('kind', '?'), na, nrel, len(sols),
                                                    len(s.get('science', [])) + len(s.get('standard', []))))
        warns = [e for e in self.log if e['decision'] == 'warning']
        if warns:
            out.append('  warnings: {:d}'.format(len(warns)))
            for e in warns[:10]:
                out.append('    {:s} {:s}: {:s}'.format(e['step'], str(e['subject']), e.get('note', '')))
        return '\n'.join(out)

    def write(self, outdir, overwrite=True):
        """Write the decision log, the frame table, apertures and spectra."""
        os.makedirs(outdir, exist_ok=True)
        self.log.write(os.path.join(outdir, 'decisions.json'))
        self.frame_table().write(os.path.join(outdir, 'frames.ecsv'), overwrite=overwrite)
        for k, s in enumerate(self.setups):
            aps = s.get('apertures')
            if aps is not None:
                aps.write(os.path.join(outdir, 'apertures_setup{:d}.fits'.format(k+1)),
                          overwrite=overwrite)
        for name, ex in self.spectra.items():
            base = os.path.splitext(os.path.basename(name))[0]
            if base.endswith('.fits'):
                base = base[:-5]
            ex.write(os.path.join(outdir, 'spec_' + base + '.fits'), overwrite=overwrite)


def _err(im, rn, gain):
    return np.sqrt(rn**2 + np.maximum(im, 0)/gain)


def reduce(source, linelist=None, overrides=None, outdir=None, solve_wavelength=True,
           max_overscan_frames=12, verbose=False):
    """Reduce a directory (or list) of raw frames with no configuration.

    Parameters
    ----------
    source : str or list
       Directory, glob pattern, or list of FITS files.
    linelist : array or str, optional
       Lamp line wavelengths (or a file with one wavelength per line, first
       column).  Without one, wavelengths are not solved (logged).
    overrides : dict, optional
       Frame name -> type, and/or {'gain': g, 'readnoise': r, 'kind': 'fiber'|'slit'}.
    outdir : str, optional
       Write products there.

    Returns
    -------
    Reduction
    """
    R = Reduction()
    log = R.log
    overrides = dict(overrides or {})
    frames = read_frames(source)
    if not frames:
        raise ValueError('no FITS images found in {}'.format(source))
    R.frames = frames
    names = [f.name for f in frames]
    log.add('ingest', 'frames', len(frames), evidence={'names': names})
    shapes = [f.shape for f in frames]

    # --- 1. overscan -------------------------------------------------------
    p99 = [np.percentile(f.data[::4, ::4], 99) for f in frames]
    bright = frames[int(np.argmax(p99))]
    others = [frames[i].data for i in np.argsort([-(f.exptime or 0) for f in frames])[:max_overscan_frames]]
    if all(f.exptime is None for f in frames):
        others = [f.data for f in frames[:max(max_overscan_frames, 30)]]
    sec = find_overscan(bright.data, others=[o for o in others if o.shape == bright.shape])
    log.add('detector', 'overscan', [list(map(list, [(ax, sl.start, sl.stop)])) for ax, sl in sec['overscan']],
            evidence={'data': [[sec['data'][0].start, sec['data'][0].stop],
                               [sec['data'][1].start, sec['data'][1].stop]],
                      'level': sec['level'], 'noise': sec['noise'], 'reference': bright.name})
    ims = []
    for f in frames:
        ims.append(subtract_overscan(f.data, sec) if f.shape == bright.shape else f.data.copy())
        f.release()
    rn0 = sec['noise'] if sec['noise'] else None

    # --- 2. classification ---------------------------------------------------
    ftypes = {k: v for k, v in overrides.items() if k in names}
    types, conf, feats, axis = classify_frames(
        ims, exptimes=[f.exptime for f in frames], header_types=[f.header_type for f in frames],
        names=names, rn=rn0, log=log, overrides=ftypes)
    R.types, R.confidence = types, conf
    idx = {t: [i for i, x in enumerate(types) if x == t] for t in
           ('bias', 'dark', 'flat', 'arc', 'science', 'standard')}

    # --- 3. detector basics ----------------------------------------------------
    # pixel coordinates of all products are relative to the data section
    det = {'sections': sec, 'axis': axis,
           'origin': (int(sec['data'][0].start or 0), int(sec['data'][1].start or 0))}
    if idx['bias']:
        mbias = combine([ims[i] for i in idx['bias']], method='median')
        log.add('detector', 'bias', 'master of {:d}'.format(len(idx['bias'])),
                evidence={'level': float(np.median(mbias))})
    else:
        mbias = np.zeros_like(ims[0])
        log.add('detector', 'bias', 'none (overscan only)', source='default')
    if 'readnoise' in overrides:
        rn = float(overrides['readnoise'])
        log.add('detector', 'readnoise', rn, source='override')
    elif len(idx['bias']) >= 2:
        rn = read_noise(ims[idx['bias'][0]], ims[idx['bias'][1]])
        log.add('detector', 'readnoise', rn, confidence=0.9, evidence={'from': 'bias pair'})
    elif rn0:
        rn = rn0
        log.add('detector', 'readnoise', rn, confidence=0.7, evidence={'from': 'overscan scatter'})
    else:
        rn = 5.0
        log.add('detector', 'readnoise', rn, source='default')
    ims = [im - mbias if im.shape == mbias.shape else im for im in ims]
    dark_rate = None
    if idx['dark']:
        dt = [frames[i].exptime for i in idx['dark']]
        if all(t for t in dt):
            dark_rate = combine([ims[i]/frames[i].exptime for i in idx['dark']], method='median')
            log.add('detector', 'dark', 'rate from {:d} darks'.format(len(dt)),
                    evidence={'median_rate': float(np.median(dark_rate))})
            for i, f in enumerate(frames):
                if types[i] not in ('bias', 'dark') and f.exptime and ims[i].shape == dark_rate.shape:
                    ims[i] = ims[i] - dark_rate*f.exptime
        else:
            log.add('detector', 'dark', 'not subtracted (no exposure times)', source='default')
    gain = None
    if 'gain' in overrides:
        gain = float(overrides['gain'])
        log.add('detector', 'gain', gain, source='override')
    elif len(idx['flat']) >= 2:
        g, npix = measure_gain(ims[idx['flat'][0]], ims[idx['flat'][1]], rn=rn)
        if g is not None:
            gain = g
            log.add('detector', 'gain', g, confidence=0.8,
                    evidence={'from': 'flat pair photon transfer', 'pixels': npix})
    if gain is None:
        hg = next((f.header.get(k) for f in frames for k in ('GAIN', 'EGAIN', 'CCDGAIN')
                   if f.header.get(k) is not None), None)
        try:
            gain = float(hg)
            log.add('detector', 'gain', gain, source='header')
        except (TypeError, ValueError):
            gain = 1.0
            log.add('detector', 'gain', gain, source='default',
                    note='no flat pair and no header gain; errors are approximate')
    det.update({'readnoise': rn, 'gain': gain, 'dark_rate': dark_rate})
    R.detector = det

    # --- 4. setups -----------------------------------------------------------------
    setups = group_setups(types, feats, [im.shape for im in ims], log=log, names=names)

    ref = None
    if linelist is not None and solve_wavelength:
        from ..wavecal import ReferenceIndex
        wl = np.loadtxt(linelist, usecols=0) if isinstance(linelist, str) else np.asarray(linelist, float)
        ref = ReferenceIndex(wl, nnear=12)
        log.add('wavecal', 'linelist', '{:d} lines'.format(len(wl)),
                evidence={'range': [float(wl.min()), float(wl.max())]})
    elif solve_wavelength:
        log.add('wavecal', 'linelist', 'none given: wavelengths not solved', source='default')

    # --- 5. per setup ----------------------------------------------------------------
    for k, s in enumerate(setups):
        tag = 'setup{:d}'.format(k+1)
        if not s['flat']:
            log.warn('apertures', tag, 'no flat: cannot find apertures')
            R.setups.append(s)
            continue
        flat = combine([ims[i] for i in s['flat']], method='mean', scale=True)
        ferr = _err(flat, rn, gain)/np.sqrt(len(s['flat']))
        kind = overrides.get('kind', 'auto')
        aps = find_apertures(flat, err=ferr, kind=kind, axis=axis)
        s['kind'] = aps.meta.get('kind', kind)
        aps.meta['origin'] = list(det['origin'])
        s['apertures'] = aps
        s['master_flat'] = flat
        log.add('apertures', tag, '{:d} {:s}s'.format(len(aps), s['kind']),
                evidence={k2: v for k2, v in aps.meta.items() if np.isscalar(v)})
        if len(aps) == 0:
            log.warn('apertures', tag, 'no apertures found in the flat')
            R.setups.append(s)
            continue
        # throughput from the flat (relative, per aperture)
        fex = extract(flat, aps, err=ferr, method='boxcar')
        thr = np.array([np.nanmedian(sp.flux/sp.width) for sp in fex])
        s['flat_spectra'] = fex
        s['throughput'] = thr/np.nanmedian(thr)
        # arcs
        if s['arc']:
            arc = combine([ims[i] for i in s['arc']], method='median' if len(s['arc']) > 2 else 'mean')
            aerr = _err(arc, rn, gain)/np.sqrt(len(s['arc']))
            s['master_arc'] = arc
            if s['kind'] == 'slit':
                _measure_tilts(arc, aerr, aps, log, tag)
            aex = extract(arc, aps, err=aerr, method='boxcar')
            s['arc_spectra'] = aex
            if ref is not None:
                s['solutions'] = _solve_all(aex, aps, ref, log, tag)
        else:
            log.warn('wavecal', tag, 'no arc frames')
        # science and standards
        for i in s['science'] + s['standard']:
            im = ims[i]
            err = _err(im, rn, gain)
            try:
                if s['kind'] == 'slit':
                    ex = _extract_slits(im, err, aps, log, names[i])
                else:
                    ex = extract(im, aps, err=err, method='joint')
                R.spectra[names[i]] = ex
                log.add('extract', names[i], ex.method,
                        evidence={'napertures': len(ex), 'rejected_pixels': int(ex.rejected.sum())})
            except Exception as e:      # keep going: one bad frame must not stop the night
                log.warn('extract', names[i], 'extraction failed: {}'.format(e))
        R.setups.append(s)
    if outdir is not None:
        R.write(outdir)
    if verbose:
        print(R.summary())
    return R


def _measure_tilts(arc, aerr, aps, log, tag):
    from ..wavecal import measure_tilt
    for j, ap in enumerate(aps):
        try:
            res = measure_tilt(arc, ap, err=aerr)
            ap.tilt = res['tilt']
            log.add('tilt', '{:s}/ap{:d}'.format(tag, j), 'measured',
                    evidence={'nlines': len(res['lines']), 'rms_s': res['rms'],
                              'theta_mid': float(res['tilt'](ap.length/2))})
        except Exception as e:
            log.warn('tilt', '{:s}/ap{:d}'.format(tag, j), 'tilt not measured: {}'.format(e))
    aps._cache = {}          # footprints change with the tilt


def _solve_all(aex, aps, ref, log, tag):
    """Solve the apertures' wavelengths.

    The aperture with the most arc lines is solved blind.  The others are
    first transferred from the solved ones by cross-correlating their arc
    spectra (a small search, so fewer lines suffice), and solved blind only
    if that fails.
    """
    from ..wavecal import find_lines, solve_blind, transfer_solution
    lines = []
    for sp in aex:
        ok = np.isfinite(sp.flux)
        t = find_lines(np.where(ok, sp.flux, 0.0), err=np.where(ok, sp.err, np.inf), x=sp.s)
        lines.append(t)
    order = list(np.argsort([-len(t) for t in lines]))
    sols = {}
    solved = []                       # (index, solution) of reliable apertures
    for j in order:
        t = lines[j]
        ap = aps[j]
        subj = '{:s}/ap{:d}'.format(tag, j)
        if len(t) < 5:
            log.warn('wavecal', subj, 'only {:d} arc lines'.format(len(t)))
            sols[j] = None
            continue
        sol, method = None, None
        for r, rsol in solved[:3]:
            cand = transfer_solution(aex[r].s, aex[r].flux, rsol.function, aex[j].s, aex[j].flux,
                                     t['x'], ref, (0.0, ap.length), x_err=t['x_err'])
            if cand is not None and cand.meta.get('reliable') and \
                    (sol is None or cand.meta['logp'] < sol.meta['logp']):
                sol, method = cand, 'transfer from ap{:d}'.format(r)
        if sol is None:
            sol = solve_blind(t['x'], ref, flux=t['flux'], x_err=t['x_err'], domain=(0.0, ap.length))
            method = 'blind'
        sols[j] = sol
        if sol is None:
            log.warn('wavecal', subj, 'no solution')
            continue
        rel = bool(sol.meta.get('reliable'))
        w0, w1 = float(sol(0.0)), float(sol(ap.length))
        log.add('wavecal', subj, [w0, w1], confidence=1 - sol.meta.get('p_false', 1.0),
                evidence={'method': method, 'nmatch': sol.nmatch, 'nlines': sol.nlines,
                          'rms_pix': sol.rms_pix, 'p_false': sol.meta.get('p_false')})
        if rel:
            ap.wavelength = sol.function
            solved.append((j, sol))
        else:
            log.warn('wavecal', subj, 'solution not reliable (p_false {:.2g})'.format(
                sol.meta.get('p_false', 1.0)))
    return sols


def _extract_slits(im, err, aps, log, name):
    """Find the object in each slit and extract it optimally with sky."""
    objs = []
    for j, ap in enumerate(aps):
        prof = _slit_profile(im, ap)
        if prof is None:
            continue
        u, p, e = prof
        sky = np.median(p)
        q = p - sky
        sig = 1.4826*np.median(np.abs(q - np.median(q)))
        k = int(np.argmax(q))
        if sig <= 0 or q[k] < 5*sig:
            log.add('objects', '{:s}/ap{:d}'.format(name, j), 'none', evidence={'peak_snr': float(q[k]/max(sig, 1e-9))})
            continue
        # Gaussian centre and width from the moments near the peak
        w = (np.abs(u - u[k]) < 6) & (q > 0)
        c = float(np.sum(u[w]*q[w])/np.sum(q[w]))
        sg = float(np.sqrt(max(np.sum((u[w] - c)**2*q[w])/np.sum(q[w]) - 1/12, 0.3)))
        sg = min(max(sg, 0.6), 0.25*(ap.upper(0.0) - ap.lower(0.0)))
        o = Aperture(ap.centerline, profile=GaussianProfile(sg, center=c), lower=ap.lower,
                     upper=ap.upper, tilt=ap.tilt, wavelength=ap.wavelength, id=ap.id, kind='object')
        objs.append(o)
        log.add('objects', '{:s}/ap{:d}'.format(name, j), {'u': c, 'sigma': sg},
                evidence={'peak_snr': float(q[k]/sig)})
    if not objs:
        return extract(im, aps, err=err, method='boxcar')
    return extract(im, objs, err=err, method='optimal', sky=True)


def _slit_profile(im, ap, du=1.0):
    """Median profile across a slit (in u), from the pixels inside it."""
    fp = ap.footprint(im.shape)
    if len(fp) == 0:
        return None
    lo, hi = ap.extent(fp.s)
    inside = (fp.u > lo + 1) & (fp.u < hi - 1) & (fp.s > 0) & (fp.s < ap.length)
    if inside.sum() < 50:
        return None
    u = fp.u[inside]
    v = im[fp.iy[inside], fp.ix[inside]]
    bins = np.arange(np.floor(u.min()), np.ceil(u.max()) + du, du)
    k = np.digitize(u, bins) - 1
    uc, pc, ec = [], [], []
    for b in range(bins.size - 1):
        sel = k == b
        if sel.sum() < 10:
            continue
        uc.append(0.5*(bins[b] + bins[b+1]))
        pc.append(np.median(v[sel]))
        ec.append(1.2533*np.std(v[sel])/np.sqrt(sel.sum()))
    if len(uc) < 5:
        return None
    return np.array(uc), np.array(pc), np.array(ec)
