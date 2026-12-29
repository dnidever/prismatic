"""Logo concepts for Prismatic, second sheet: python concepts2.py OUT.png"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle, FancyArrowPatch
from matplotlib.collections import PolyCollection, LineCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_logo_prism import wl_rgb, INK, FONT  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else 'concepts2.png'
rng = np.random.default_rng(11)
S3 = np.sqrt(3)


def rainbow(f):
    return wl_rgb(400 + 290*np.clip(f, 0, 1))


def shade(c, k):
    c = np.array(c)
    return tuple(np.clip(c*k if k < 1 else c + (1 - c)*(k - 1), 0, 1))


def word(ax, x, y, size=30, text='Prismatic', weight='demibold', color=INK, **kw):
    ax.text(x, y, text, fontsize=size, color=color, family=FONT, weight=weight, va='center',
            ha='left', **kw)


def tri_clip(ax, artist, A, B, C):
    p = Polygon([A, B, C], closed=True, fc='none', ec='none')
    ax.add_patch(p)
    artist.set_clip_path(p)


# ---------------------------------------------------------------------------
def c_lowpoly(ax):
    """A faceted gem: the triangle split into facets, colored by wavelength."""
    n = 6
    polys, cols = [], []
    for i in range(n):
        for j in range(n - i):
            def P(a, b):
                return (a + b/2)/n - 0.5, b*S3/2/n
            t1 = [P(j, i), P(j + 1, i), P(j, i + 1)]
            polys.append(t1)
            cols.append(t1)
            if j < n - i - 1:
                t2 = [P(j + 1, i), P(j + 1, i + 1), P(j, i + 1)]
                polys.append(t2)
                cols.append(t2)
    fc = []
    for p in polys:
        cx = np.mean([q[0] for q in p]) + 0.5
        cy = np.mean([q[1] for q in p])
        fc.append(shade(rainbow(cx), 0.80 + 0.35*rng.random() + 0.2*cy))
    ax.add_collection(PolyCollection(polys, facecolors=fc, edgecolors='white', linewidths=1.2))
    word(ax, 0.68, 0.38, 30)
    ax.set_xlim(-0.65, 2.45)
    ax.set_ylim(-0.4, 1.2)


def c_iso_prism(ax):
    """A solid triangular prism; its end face is a spectrum."""
    # end face (front), offset back face
    A, B, C = np.array([-0.45, 0.0]), np.array([0.45, 0.0]), np.array([0.0, 0.78])
    d = np.array([0.55, 0.22])
    # side faces
    ax.add_patch(Polygon([B, B + d, C + d, C], closed=True, fc='#c9d3df', ec=INK, lw=2.2, joinstyle='round'))
    ax.add_patch(Polygon([A, B, B + d, A + d], closed=True, fc='#9fb0c3', ec=INK, lw=2.2, joinstyle='round'))
    # front face: vertical spectral stripes
    m = 60
    for k in range(m):
        x0 = -0.45 + 0.9*k/m
        ax.add_patch(Rectangle((x0, 0), 0.9/m + 0.002, 0.8, fc=rainbow(k/(m - 1)), ec='none', zorder=2))
    front = Polygon([A, B, C], closed=True, fc='none', ec=INK, lw=2.2, joinstyle='round', zorder=3)
    ax.add_patch(front)
    for p in ax.patches[-m - 1:-1]:
        p.set_clip_path(front)
    word(ax, 1.25, 0.42, 30)
    ax.set_xlim(-0.6, 2.95)
    ax.set_ylim(-0.4, 1.3)


def c_peak(ax):
    """An emission line is the prism: a line profile filled with the spectrum."""
    x = np.linspace(-1, 1, 400)
    y = 0.95*np.exp(-0.5*(x/0.28)**2)*(1 + 0.12*(x/0.28)*((x/0.28)**2 - 3)/np.sqrt(6))
    verts = list(zip(x*0.6, y)) + [(0.6, 0), (-0.6, 0)]
    clip = Polygon(verts, closed=True, fc='none', ec='none')
    ax.add_patch(clip)
    m = 80
    for k in range(m):
        r = Rectangle((-0.6 + 1.2*k/m, 0), 1.2/m + 0.003, 1.0, fc=rainbow(k/(m - 1)), ec='none')
        ax.add_patch(r)
        r.set_clip_path(clip)
    ax.plot(x*0.6, y, color=INK, lw=2.6)
    ax.plot([-0.75, 0.75], [0, 0], color=INK, lw=2.6, solid_capstyle='round')
    word(ax, 0.95, 0.42, 30)
    ax.set_xlim(-0.85, 2.75)
    ax.set_ylim(-0.4, 1.3)


def c_star(ax):
    """A star whose light is caught and dispersed: one spike becomes a spectrum."""
    cx, cy = 0.0, 0.5
    for ang, L in [(90, 0.48), (270, 0.48), (180, 0.48)]:
        a = np.deg2rad(ang)
        ax.add_patch(Polygon([(cx + 0.04*np.cos(a + np.pi/2), cy + 0.04*np.sin(a + np.pi/2)),
                              (cx + L*np.cos(a), cy + L*np.sin(a)),
                              (cx + 0.04*np.cos(a - np.pi/2), cy + 0.04*np.sin(a - np.pi/2))],
                             closed=True, fc=INK, ec='none'))
    # dispersed spike to the right: a widening rainbow wedge
    m = 50
    for k in range(m):
        f = k/(m - 1)
        y0 = cy + 0.035 - 0.07*f
        y1 = cy + 0.11 - 0.22*f
        ax.add_patch(Polygon([(cx, y0), (cx + 1.0, y1 + 0.0022), (cx + 1.0, y1 - 0.0022 - 0.22/m)],
                             closed=True, fc=rainbow(1 - f), ec=rainbow(1 - f), lw=0.3))
    ax.add_patch(Circle((cx, cy), 0.07, fc='white', ec=INK, lw=2.4, zorder=3))
    word(ax, 1.15, 0.5, 30)
    ax.set_xlim(-0.6, 3.0)
    ax.set_ylim(-0.15, 1.15)


def c_barcode_tri(ax):
    """Negative space: a triangle drawn only by arc lines."""
    pos = np.sort(np.r_[np.linspace(-0.48, 0.48, 23) + rng.normal(0, 0.008, 23)])
    wid = rng.choice([0.012, 0.02, 0.028], size=pos.size)
    h = 0.866
    for x, w in zip(pos, wid):
        top = h*(1 - abs(x)/0.5)
        ax.add_patch(Rectangle((x - w/2, 0), w, max(top, 0.02), fc=rainbow(x + 0.5), ec='none'))
    word(ax, 0.68, 0.38, 30)
    ax.set_xlim(-0.65, 2.45)
    ax.set_ylim(-0.4, 1.2)


def c_auto(ax):
    """Automatic: a spectral cycle arrow around a small prism."""
    th = np.linspace(np.deg2rad(110), np.deg2rad(110 + 300), 200)
    r = 0.5
    pts = np.c_[r*np.cos(th), 0.5 + r*np.sin(th)]
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, colors=[rainbow(k/(len(segs) - 1)) for k in range(len(segs))], lw=9,
                        capstyle='round')
    ax.add_collection(lc)
    a = th[-1]
    tip = np.array([r*np.cos(a), 0.5 + r*np.sin(a)])
    tang = np.array([-np.sin(a), np.cos(a)])
    nrm = np.array([np.cos(a), np.sin(a)])
    ax.add_patch(Polygon([tip + 0.12*tang, tip - 0.1*nrm, tip + 0.1*nrm], closed=True,
                         fc=rainbow(1.0), ec='none'))
    ax.add_patch(Polygon([(-0.2, 0.36), (0.2, 0.36), (0.0, 0.70)], closed=True, fc='#eef3f9', ec=INK,
                         lw=2.6, joinstyle='round'))
    word(ax, 0.75, 0.5, 30)
    ax.set_xlim(-0.65, 2.7)
    ax.set_ylim(-0.15, 1.15)


def c_ribbon(ax):
    """A ribbon of light folds through a triangle and comes out as a spectrum."""
    # incoming gray ribbon
    ax.add_patch(Polygon([(-0.9, 0.30), (-0.25, 0.30), (-0.05, 0.62), (-0.7, 0.62)], closed=True,
                         fc='#d7dee7', ec=INK, lw=1.8))
    # fold: triangle
    ax.add_patch(Polygon([(-0.25, 0.30), (0.25, 0.30), (0.0, 0.73)], closed=True, fc='#eef3f9', ec=INK,
                         lw=2.4, joinstyle='round', zorder=3))
    # outgoing spectrum ribbon (fanning out)
    m = 50
    for k in range(m):
        f = k/(m - 1)
        ya = 0.62 - 0.32*f
        yb = 0.62 - 0.32*(f + 1/m)
        ax.add_patch(Polygon([(0.05, ya), (0.95, 0.80 - 0.62*f), (0.95, 0.80 - 0.62*(f + 1/m)), (0.05, yb)],
                             closed=True, fc=rainbow(1 - f), ec=rainbow(1 - f), lw=0.3))
    word(ax, 1.08, 0.48, 30)
    ax.set_xlim(-1.0, 2.95)
    ax.set_ylim(-0.1, 1.05)


def c_ring(ax):
    """A badge: the triangle's outline runs through the spectrum; a star at its heart."""
    A, B, C = np.array([-0.5, 0.0]), np.array([0.5, 0.0]), np.array([0.0, 0.866])
    path = []
    for P, Q in [(A, C), (C, B), (B, A)]:
        for t in np.linspace(0, 1, 120, endpoint=False):
            path.append(P + t*(Q - P))
    path.append(A)
    path = np.array(path)
    segs = np.stack([path[:-1], path[1:]], axis=1)
    lc = LineCollection(segs, colors=[rainbow(k/(len(segs) - 1)) for k in range(len(segs))], lw=8,
                        capstyle='round', joinstyle='round')
    ax.add_collection(lc)
    cx, cy = 0.0, 0.30
    for ang in (0, 90):
        a = np.deg2rad(ang)
        ax.plot([cx - 0.12*np.cos(a), cx + 0.12*np.cos(a)], [cy - 0.12*np.sin(a), cy + 0.12*np.sin(a)],
                color=INK, lw=2.2, solid_capstyle='round')
    ax.add_patch(Circle((cx, cy), 0.035, fc=INK, ec='none'))
    word(ax, 0.72, 0.38, 30, text='prismatic', weight='medium')
    ax.set_xlim(-0.65, 2.45)
    ax.set_ylim(-0.4, 1.2)


concepts = [('I  faceted gem', c_lowpoly), ('J  solid prism, spectrum face', c_iso_prism),
            ('K  an emission line is the prism', c_peak), ('L  a star\'s spike dispersed', c_star),
            ('M  triangle drawn by arc lines', c_barcode_tri), ('N  automatic: spectral cycle', c_auto),
            ('O  ribbon of light folds through', c_ribbon), ('P  spectral triangle badge', c_ring)]
fig, axs = plt.subplots(4, 2, figsize=(11, 11.5))
fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.02, hspace=0.25, wspace=0.05)
for ax, (lab, fn) in zip(axs.ravel(), concepts):
    ax.set_aspect('equal')
    fn(ax)
    ax.axis('off')
    ax.set_title(lab, loc='left', fontsize=11, color='#666666', family=FONT)
fig.savefig(OUT, dpi=110, facecolor='white')
print('wrote', OUT)
