"""Logo concepts for Prismatic, third sheet: python concepts3.py OUT.png"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle, FancyBboxPatch
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_logo_prism import wl_rgb, INK, FONT  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else 'concepts3.png'
rng = np.random.default_rng(3)
S3 = np.sqrt(3)


def rainbow(f):
    return wl_rgb(400 + 290*np.clip(f, 0, 1))


def word(ax, x, y, size=30, text='Prismatic', weight='demibold', color=INK, **kw):
    return ax.text(x, y, text, fontsize=size, color=color, family=FONT, weight=weight, va='center',
                   ha='left', **kw)


def grad_line(ax, x, y, lw, f0=0.0, f1=1.0, z=2):
    pts = np.c_[x, y]
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    n = len(segs)
    ax.add_collection(LineCollection(segs, colors=[rainbow(f0 + (f1 - f0)*k/(n - 1)) for k in range(n)],
                                     lw=lw, capstyle='round', joinstyle='round', zorder=z))


# ---------------------------------------------------------------------------
def c_chromatic(ax):
    """Wordmark only: the letters are dispersed, like a slightly
    chromatic image (violet and red ghosts either side)."""
    for dx, c in [(-0.016, rainbow(0.02)), (-0.008, rainbow(0.4)), (0.008, rainbow(0.7)),
                  (0.016, rainbow(0.98))]:
        word(ax, 0.05 + dx, 0.5, 48, color=c)
    word(ax, 0.05, 0.5, 48, color=INK)
    ax.set_xlim(-0.05, 3.0)
    ax.set_ylim(0.0, 1.0)


def c_lambda(ax):
    """Lambda (wavelength) as the mark: the long stroke is white light, the
    short stroke leaves it dispersed."""
    # long leg: top-left to bottom-right
    ax.plot([-0.30, 0.32], [0.95, 0.0], color=INK, lw=11, solid_capstyle='round', zorder=3)
    # short leg: from the middle of the long leg down-left, as a fan
    mid = np.array([-0.30 + 0.62*0.48, 0.95 - 0.95*0.48])
    m = 40
    for k in range(m):
        f = k/(m - 1)
        end = np.array([-0.36 + 0.16*f, 0.0])
        ax.plot([mid[0], end[0]], [mid[1], end[1]], color=rainbow(f), lw=2.4, zorder=2,
                solid_capstyle='butt')
    word(ax, 0.58, 0.45, 32)
    ax.set_xlim(-0.6, 2.75)
    ax.set_ylim(-0.25, 1.15)


def c_echelle(ax):
    """An echellogram tile: curved orders, each a slice of the spectrum, with
    a few bright lines."""
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=0.18', fc='#121a26', ec='none'))
    norders = 11
    for k in range(norders):
        y = 0.12 + 0.76*k/(norders - 1)
        x = np.linspace(0.12, 0.88, 120)
        yy = y + 0.05*((x - 0.5)/0.4)**2 - 0.03 + 0.04*(x - 0.5)
        f0 = 1 - (k + 1)/norders
        f1 = 1 - k/norders + 0.06
        grad_line(ax, x, yy, 3.2, f0, f1)
        for xl in rng.uniform(0.18, 0.82, 2):
            i = int((xl - 0.12)/0.76*119)
            ax.add_patch(Circle((x[i], yy[i]), 0.016, fc='white', ec='none', zorder=4))
    word(ax, 1.2, 0.5, 30)
    ax.set_xlim(-0.08, 3.1)
    ax.set_ylim(-0.2, 1.2)


def c_fibers(ax):
    """A fiber bundle: hexagonally packed fibers, each glowing in its color."""
    R = 3
    d = 0.115
    for q in range(-R, R + 1):
        for r in range(-R, R + 1):
            s = -q - r
            if max(abs(q), abs(r), abs(s)) > R:
                continue
            x = d*(q + r/2)
            y = 0.5 + d*r*S3/2
            f = (x/(d*R) + 1)/2
            ax.add_patch(Circle((x, y), 0.048, fc=rainbow(f), ec='none'))
            ax.add_patch(Circle((x, y), 0.048, fc='none', ec=INK, lw=1.4))
    word(ax, 0.55, 0.5, 30)
    ax.set_xlim(-0.55, 2.7)
    ax.set_ylim(-0.1, 1.1)


def c_cutout(ax):
    """Negative space: a disc of spectrum with a prism cut out of it."""
    disc = Circle((0, 0.5), 0.48, fc='none', ec='none')
    ax.add_patch(disc)
    m = 80
    for k in range(m):
        r = Rectangle((-0.5 + k/m, 0), 1/m + 0.003, 1.0, fc=rainbow(k/(m - 1)), ec='none')
        ax.add_patch(r)
        r.set_clip_path(disc)
    ax.add_patch(Polygon([(-0.24, 0.32), (0.24, 0.32), (0.0, 0.735)], closed=True, fc='white', ec='none',
                         joinstyle='round'))
    word(ax, 0.65, 0.5, 30)
    ax.set_xlim(-0.6, 2.7)
    ax.set_ylim(-0.1, 1.1)


def c_oneline(ax):
    """One continuous line: flat light, a prism, then a spectrum."""
    x1 = np.linspace(-0.9, -0.3, 20)
    y1 = np.full_like(x1, 0.30)
    tri = np.array([[-0.3, 0.30], [0.0, 0.82], [0.3, 0.30]])
    x3 = np.linspace(0.3, 1.5, 400)
    y3 = 0.30 + 0.02*np.sin(8*x3)
    for xl, a in [(0.48, 0.25), (0.62, 0.45), (0.75, 0.18), (0.92, 0.38), (1.1, 0.22), (1.28, 0.3)]:
        y3 = y3 + a*np.exp(-0.5*((x3 - xl)/0.014)**2)
    ax.plot(np.r_[x1, tri[:, 0]], np.r_[y1, tri[:, 1]], color=INK, lw=3.2, solid_capstyle='round',
            solid_joinstyle='round')
    grad_line(ax, x3, y3, 3.2)
    word(ax, -0.85, -0.18, 28)
    ax.set_xlim(-1.0, 1.75)
    ax.set_ylim(-0.45, 1.0)


def c_night(ax):
    """App icon: a night-sky tile; a star's light lands as a spectrum."""
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0,rounding_size=0.2', fc='#0f1724', ec='none'))
    for _ in range(18):
        x, y = rng.uniform(0.08, 0.92), rng.uniform(0.45, 0.92)
        ax.add_patch(Circle((x, y), rng.uniform(0.004, 0.01), fc='white', ec='none', alpha=0.7))
    sx, sy = 0.28, 0.72
    for a in (0, 90):
        r = np.deg2rad(a)
        ax.plot([sx - 0.09*np.cos(r), sx + 0.09*np.cos(r)], [sy - 0.09*np.sin(r), sy + 0.09*np.sin(r)],
                color='white', lw=1.6)
    ax.add_patch(Circle((sx, sy), 0.03, fc='white', ec='none'))
    # spectrum band at the bottom with dark absorption lines
    m = 80
    for k in range(m):
        ax.add_patch(Rectangle((0.12 + 0.76*k/m, 0.16), 0.76/m + 0.003, 0.14, fc=rainbow(k/(m - 1)), ec='none'))
    for xl in (0.25, 0.37, 0.52, 0.6, 0.74):
        ax.add_patch(Rectangle((xl, 0.16), 0.008, 0.14, fc='#0f1724', ec='none'))
    ax.plot([sx, 0.5], [sy, 0.33], color='white', lw=1.0, alpha=0.6, ls=(0, (2, 2)))
    word(ax, 1.2, 0.5, 30)
    ax.set_xlim(-0.08, 3.1)
    ax.set_ylim(-0.2, 1.2)


def c_pixel_p(ax):
    """A pixel P: the letter built from detector pixels, colored by wavelength."""
    glyph = ['11110',
             '10001',
             '10001',
             '11110',
             '10000',
             '10000',
             '10000']
    s = 0.13
    for r, row in enumerate(glyph):
        for c, ch in enumerate(row):
            x, y = c*s, (6 - r)*s
            if ch == '1':
                f = (r*5 + c)/34
                ax.add_patch(Rectangle((x, y), s*0.88, s*0.88, fc=rainbow(1 - f), ec='none'))
            else:
                ax.add_patch(Rectangle((x, y), s*0.88, s*0.88, fc='#edf1f6', ec='none'))
    word(ax, 0.85, 0.45, 30)
    ax.set_xlim(-0.15, 3.0)
    ax.set_ylim(-0.2, 1.15)


concepts = [('Q  dispersed wordmark (type only)', c_chromatic), ('R  lambda: light in, spectrum out', c_lambda),
            ('S  echellogram tile', c_echelle), ('T  fiber bundle', c_fibers),
            ('U  prism cut out of a spectral disc', c_cutout), ('V  one line: light, prism, spectrum', c_oneline),
            ('W  night-sky app tile', c_night), ('X  pixel P', c_pixel_p)]
fig, axs = plt.subplots(4, 2, figsize=(11, 11.5))
fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.02, hspace=0.25, wspace=0.05)
for ax, (lab, fn) in zip(axs.ravel(), concepts):
    ax.set_aspect('equal')
    fn(ax)
    ax.axis('off')
    ax.set_title(lab, loc='left', fontsize=11, color='#666666', family=FONT)
fig.savefig(OUT, dpi=110, facecolor='white')
print('wrote', OUT)
