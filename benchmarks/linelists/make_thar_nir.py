"""Build near-infrared ThAr line lists: lamp-measured argon plus the strongest Redman+2014 thorium.

Run from the FIRE night's folder of the benchmark data
(``<data root>/fire_ut131223``), which holds the raw subset (``sub/raw``),
the FIREHOSE archive (``firehose/ThAr_guess_v6.idl``,
``fire_thar_firehose.txt``) and, one level up, ``linelists/pypeit`` and
``linelists/redman2014``.  The 600-line result is kept here as
``thar_nir_arth600.txt``.

Argon comes from lines measured in real lamps: PypeIt's Keck MOSFIRE and
Gemini GNIRS lists (vacuum, BSD-3), kept whole: argon dominates a ThAr lamp in
the infrared.  (The NIST ASD table we used before holds only 160 Ar I lines
here, 76 of them without intensities.)  Thorium comes from the
Redman et al. (2014) FTS atlas (linelists/redman2014/table6.tsv), and only its
NTH strongest lines in 7500-26000 A are kept.

The two intensity scales are unrelated, so they are tied together with the FIRE
arc (ut131223): lines detected in the arc are matched to each species at the
true wavelengths (FIREHOSE archive, as in firediag1.py), and thorium strengths
are scaled by the median (detected flux / list strength) ratio of thorium over
that of argon.  Output: air wavelengths (A), strength, species, as the other
lists; writes thar_nir_arth<NTH>.txt for NTH in 150, 300, 600,
and prints how many FIREHOSE lines each list recovers.
"""
import numpy as np
from scipy.io import readsav
from scipy.ndimage import median_filter
from prismatic.io import read_frames
from prismatic.aperture import ApertureSet
from prismatic.extract import extract
from prismatic.wavecal import find_lines


def vac_to_air(w):
    """Vacuum to air wavelengths (A), inverting the formula used in firediag1.py."""
    def a2v(a):
        s2 = (1e4/a)**2
        return a*(1 + 0.0000834254 + 0.02406147/(130 - s2) + 0.00015998/(38.9 - s2))
    a = np.array(w, float)
    for _ in range(5):                      # fixed-point iteration converges to < 1e-6 A
        a = a - (a2v(a) - w)
    return a


# --- argon: lines measured in real lamps (PypeIt's MOSFIRE and GNIRS lists, vacuum, BSD-3)
from astropy.table import Table


def pypeit_list(name):
    """Wavelength (A, vacuum) and amplitude of a PypeIt arc-line list."""
    tb = Table.read('../linelists/pypeit/' + name, format='ascii.fixed_width', comment='#')
    return np.asarray(tb['wave'], float), np.asarray(tb['amplitude'], float)


mw, ma = pypeit_list('Ar_IR_MOSFIRE_lines.dat')
gw, ga = pypeit_list('Ar_IR_GNIRS_lines.dat')
# tie GNIRS amplitudes to MOSFIRE's with the lines both have
jj = np.array([np.argmin(np.abs(mw - w)) for w in gw])
common = np.abs(mw[jj] - gw) < 0.5
gscale = np.median(ma[jj[common]]/ga[common]) if common.sum() >= 3 else 1.0
new = ~common
arw = np.concatenate([mw, gw[new]]); ars = np.concatenate([ma, ga[new]*gscale])
keep = (arw > 7500) & (arw < 26000) & (ars > 0)
arw, ars = arw[keep], ars[keep]
arsp = np.full(arw.size, 'ArI')
print('argon lines: %d (MOSFIRE %d + GNIRS-only %d, %d shared, GNIRS scale %.3g)' % (
    arw.size, mw.size, new.sum(), common.sum(), gscale))

# --- thorium from Redman+2014 ------------------------------------------------
th = []
for ln in open('../linelists/redman2014/table6.tsv'):
    p = ln.rstrip('\n').split('\t')
    try:
        w, s = 1e8/float(p[1]), float(p[6])
    except (ValueError, IndexError, ZeroDivisionError):
        continue
    if 7500 < w < 26000 and s > 0:
        th.append((w, s))
th = np.array(th)
print('thorium lines in range:', len(th))

# --- tie the intensity scales with the FIRE arc ---------------------------
d = readsav('firehose/ThAr_guess_v6.idl')
L = d['sv_lines']; asp = np.asarray(d['sv_aspec'], float)
names = ['fire_%04d.fits' % k for k in (101, 102, 103, 104, 105)]
fr = {f.name: f for f in read_frames('sub/raw') if f.name in names}
dark = fr['fire_0105.fits'].data.astype(float)/fr['fire_0105.fits'].exptime
arc = np.sum([fr[n].data.astype(float) - dark*fr[n].exptime for n in names[:4]], axis=0)
aps = ApertureSet.read('sub/bench_out/apertures_setup1.fits')
ex = extract(arc, aps, err=np.sqrt(np.clip(arc, 0, None)/1.46 + 4*14**2), method='boxcar')


def norm(v):
    """High-passed, clipped, square-rooted spectrum (for the archive offset)."""
    v = np.nan_to_num(np.asarray(v, float))
    v = np.clip(v - median_filter(v, 51, mode='nearest'), 0, None)
    return np.sqrt(v)/max(np.sqrt(v).std(), 1e-9)


det_w, det_f = [], []
for j in range(min(len(aps), asp.shape[0])):
    nl = int(L['nlin'][j])
    if nl < 4:
        continue
    sp = ex[j]
    q = np.arange(sp.flux.size)
    px = np.asarray(L['pix'][j])[:nl].astype(float); wv = np.asarray(L['wv'][j])[:nl].astype(float)
    poly = np.polyfit(px, wv, min(3, nl - 1))
    ff = norm(sp.flux)[::-1]
    c = np.correlate(np.pad(norm(asp[j]), ff.size), ff, mode='valid')
    off = int(np.argmax(c)) - ff.size
    lam = np.polyval(poly, off + ff.size - 1 - q)
    ok = np.isfinite(sp.flux)
    t = find_lines(np.where(ok, sp.flux, 0), err=np.where(ok, sp.err, np.inf), x=q.astype(float))
    det_w.extend(np.interp(np.asarray(t['x']), q, lam)); det_f.extend(np.asarray(t['flux']))
det_w = np.array(det_w); det_f = np.array(det_f)
print('detected arc lines with true wavelengths:', det_w.size)


def ratios(w, s, tol=0.4):
    """flux/strength for detected lines within tol (A) of exactly one list line."""
    o = np.argsort(w); w, s = w[o], s[o]
    j = np.clip(np.searchsorted(w, det_w), 1, w.size - 1)
    k = np.where(np.abs(w[j] - det_w) < np.abs(w[j-1] - det_w), j, j - 1)
    dd = np.abs(w[k] - det_w)
    return det_f[dd < tol]/s[k[dd < tol]]


rar = ratios(arw, ars); rth = ratios(th[:, 0], th[:, 1])
scale = np.median(rth)/np.median(rar)
print('matched: Ar %d, Th %d; Th strength scale relative to Ar: %.3g' % (rar.size, rth.size, scale))

# --- write the lists and check them against FIREHOSE ---------------------------
fh = np.loadtxt('fire_thar_firehose.txt', ndmin=2)[:, 0]          # vacuum
ths = th[np.argsort(th[:, 1])[::-1]]
for nth in (150, 300, 600):
    sel = ths[:nth]
    w = np.concatenate([arw, sel[:, 0]]); s = np.concatenate([ars, sel[:, 1]*scale])
    sp = np.concatenate([arsp, np.full(nth, 'ThI')])
    o = np.argsort(w); w, s, sp = w[o], s[o], sp[o]
    s = s/s.max()
    dfh = np.array([np.min(np.abs(w - x)) for x in fh])
    with open('thar_nir_arth%d.txt' % nth, 'w') as fh_out:
        fh_out.write('# air wavelength (A), relative strength (max 1), species; Ar I lines measured in MOSFIRE and GNIRS lamps (PypeIt, BSD-3) '
                     '+ the %d strongest Redman+2014 Th lines (Th scaled to Ar with the FIRE ut131223 arc)\n' % nth)
        for ww, ss, pp in zip(vac_to_air(w), s, sp):
            fh_out.write('%11.4f %9.5f %s\n' % (ww, ss, pp))
    print('thar_nir_arth%d: %d lines (Ar %d, Th %d); FIREHOSE lines within 0.3 A: %d, 1 A: %d of %d' % (
        nth, w.size, arw.size, nth, (dfh < 0.3).sum(), (dfh < 1).sum(), fh.size), flush=True)
