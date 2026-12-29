"""Logo concepts for Prismatic, fourth sheet: python concepts4.py OUT.png"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle, Wedge, FancyBboxPatch, Arc
from matplotlib.collections import LineCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_logo_prism import wl_rgb, INK, FONT  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else 'concepts4.png'
rng = np.random.default_rng(5)
S3 = np.sqrt(3)
AMBER, VIOLET, TEAL, BLUEPRINT = '#f2a33a', '#6a3fd1', '#1fa5a0', '#1d4e89'


def rainbow(f):
    return wl_rgb(400 + 290*np.clip(f, 0, 1))


def duo(f, c0=VIOLET, c1=AMBER):
    a = np.array(matplotlib.colors.to_rgb(c0))
    b = np.array(matplotlib.colors.to_rgb(c1))
    return tuple(a + (b - a)*np.clip(f, 0, 1))


def word(ax, x, y, size=30, text='Prismatic', weight='demibold', color=INK, **kw):
    return ax.text(x, y, text, fontsize=size, color=color, family=FONT, weight=weight, va='center',
                   ha='left', **kw)


def ring_text(ax, text, cx, cy, r, start, end, size, color, top=True):
    n = len(text)
    angs = np.linspace(start, end, n)
    for ch, a in zip(text, angs):
        x, y = cx + r*np.cos(np.deg2rad(a)), cy + r*np.sin(np.deg2rad(a))
        rot = a - 90 if top else a + 90
        ax.text(x, y, ch, fontsize=size, color=color, family=FONT, weight='bold', ha='center', va='center',
                rotation=rot)


# ---------------------------------------------------------------------------
def c_patch(ax):
    """An observatory mission patch."""
    cx, cy = 0.0, 0.5
    ax.add_patch(Circle((cx, cy), 0.5, fc=INK, ec='none'))
    ax.add_patch(Circle((cx, cy), 0.345, fc='#0b1220', ec='white', lw=1.2))
    ring_text(ax, 'PRISMATIC', cx, cy, 0.42, 150, 30, 11, 'white', top=True)
    ring_text(ax, 'NO SETUP', cx, cy, 0.42, 215, 325, 8, AMBER, top=False)
    for _ in range(14):
        a, r = rng.uniform(0, 2*np.pi), rng.uniform(0, 0.3)
        ax.add_patch(Circle((cx + r*np.cos(a), cy + r*np.sin(a)), rng.uniform(0.003, 0.008), fc='white', alpha=0.7))
    A, B, C = (cx - 0.15, cy - 0.12), (cx + 0.15, cy - 0.12), (cx, cy + 0.14)
    ax.plot([cx - 0.33, cx - 0.075], [cy - 0.06, cy + 0.01], color='white', lw=1.8)
    for k in range(30):
        f = k/29
        ax.plot([cx + 0.075, cx + 0.33], [cy + 0.01, cy + 0.04 - 0.16*f], color=rainbow(1 - f), lw=1.4)
    ax.add_patch(Polygon([A, B, C], closed=True, fc='#24324a', ec='white', lw=1.8, joinstyle='round', zorder=4))
    word(ax, 0.68, 0.5, 30)
    ax.set_xlim(-0.6, 2.7)
    ax.set_ylim(-0.1, 1.1)


def c_blueprint(ax):
    """A spectrograph ray trace: slit, collimator, grating, camera, detector."""
    c = BLUEPRINT
    ax.add_patch(FancyBboxPatch((-0.05, 0.0), 1.5, 1.0, boxstyle='round,pad=0,rounding_size=0.08', fc='#eef4fb', ec=c, lw=1.5))
    # slit
    ax.plot([0.08, 0.08], [0.42, 0.58], color=c, lw=3)
    # collimator lens
    ax.add_patch(Arc((0.30, 0.5), 0.10, 0.5, theta1=-90, theta2=90, color=c, lw=1.6))
    ax.add_patch(Arc((0.40, 0.5), 0.10, 0.5, theta1=90, theta2=270, color=c, lw=1.6))
    for dy in (-0.04, 0.0, 0.04):
        ax.plot([0.08, 0.35], [0.5, 0.5 + dy*4], color=c, lw=0.9)
        ax.plot([0.35, 0.65], [0.5 + dy*4, 0.5 + dy*4], color=c, lw=0.9)
    # grating
    ax.plot([0.65, 0.72], [0.28, 0.72], color=c, lw=3)
    # dispersed beams to camera / detector, colored
    for k in range(7):
        f = k/6
        y1 = 0.72 - 0.44*f
        ax.plot([0.69, 1.05], [0.5, y1], color=rainbow(1 - f), lw=1.6)
        ax.plot([1.05, 1.30], [y1, 0.5 + 0.14*(0.5 - f)*2], color=rainbow(1 - f), lw=1.6)
    ax.add_patch(Arc((1.05, 0.5), 0.10, 0.56, theta1=-90, theta2=90, color=c, lw=1.6))
    ax.plot([1.30, 1.30], [0.3, 0.7], color=c, lw=3.5)
    word(ax, 1.6, 0.5, 28)
    ax.set_xlim(-0.1, 3.5)
    ax.set_ylim(-0.25, 1.25)


def c_grating(ax):
    """A grating: one beam in, several orders out."""
    # grating as a ruled bar
    ax.add_patch(Rectangle((-0.06, 0.05), 0.12, 0.9, fc='#dde4ee', ec=INK, lw=2))
    for y in np.linspace(0.1, 0.9, 17):
        ax.plot([-0.06, 0.06], [y, y], color=INK, lw=0.8)
    ax.plot([-0.75, -0.06], [0.2, 0.5], color=INK, lw=3, solid_capstyle='round')
    # zeroth order (white/gray) and +-1 orders as fans
    ax.plot([-0.06, -0.6], [0.5, 0.85], color='#9aa6b8', lw=2.4, solid_capstyle='round')
    for sgn, base in ((1, 18), (-1, -30)):
        for k in range(30):
            f = k/29
            a = np.deg2rad(base + sgn*0 + 18*f*(1 if sgn > 0 else -1))
            ax.plot([0.06, 0.06 + 0.75*np.cos(a)], [0.5, 0.5 + 0.75*np.sin(a)], color=rainbow(f), lw=1.3)
    word(ax, 0.95, 0.5, 30)
    ax.set_xlim(-0.85, 2.85)
    ax.set_ylim(-0.1, 1.1)


def c_opart(ax):
    """Refraction: parallel lines bend as they cross the prism."""
    A, B, C = np.array([-0.45, 0.05]), np.array([0.45, 0.05]), np.array([0.0, 0.83])
    n = 11
    for k in range(n):
        y = 0.08 + 0.75*k/(n - 1)
        f = k/(n - 1)
        x = np.linspace(-0.75, 0.75, 400)
        # inside the triangle the line drops (refraction), outside it is straight
        inside = (y - A[1]) <= (0.78*(1 - np.abs(x)/0.45))
        yy = np.where(inside & (np.abs(x) < 0.45), y - 0.07*(1 - np.abs(x)/0.45)*(1 - f*0.3), y)
        yy = yy - np.where(x > 0.45, 0.07*0, 0)
        ax.plot(x, yy, color=duo(f, VIOLET, AMBER), lw=3.0, solid_capstyle='round')
    ax.add_patch(Polygon([A, B, C], closed=True, fc='none', ec=INK, lw=2.6, joinstyle='round'))
    word(ax, 0.9, 0.45, 30)
    ax.set_xlim(-0.85, 2.85)
    ax.set_ylim(-0.15, 1.05)


def c_kaleido(ax):
    """A rosette of six prisms in spectral colors (a kaleidoscope)."""
    cx, cy, r = 0.0, 0.5, 0.48
    for k in range(6):
        a0, a1 = np.deg2rad(60*k + 90), np.deg2rad(60*(k + 1) + 90)
        p0 = (cx + r*np.cos(a0), cy + r*np.sin(a0))
        p1 = (cx + r*np.cos(a1), cy + r*np.sin(a1))
        ax.add_patch(Polygon([(cx, cy), p0, p1], closed=True, fc=rainbow(k/5), ec='white', lw=3,
                             joinstyle='miter'))
    ax.add_patch(Polygon([(cx - 0.12, cy - 0.07), (cx + 0.12, cy - 0.07), (cx, cy + 0.14)], closed=True,
                         fc='white', ec='none'))
    word(ax, 0.65, 0.5, 30)
    ax.set_xlim(-0.6, 2.7)
    ax.set_ylim(-0.1, 1.1)


def c_minimal(ax):
    """Restraint: a dark prism, one thin sliver of color."""
    A, B, C = (-0.42, 0.06), (0.42, 0.06), (0.0, 0.79)
    ax.add_patch(Polygon([A, B, C], closed=True, fc=INK, ec='none'))
    # sliver from the right face
    p = (0.21, 0.425)
    for k in range(40):
        f = k/39
        ax.plot([p[0], 0.72], [p[1], 0.48 - 0.18*f], color=duo(f, AMBER, VIOLET), lw=1.4, zorder=0)
    ax.plot([-0.75, -0.21], [0.36, 0.425], color='#b8c1cd', lw=2.2, zorder=0)
    word(ax, 0.88, 0.42, 30, weight='medium')
    ax.set_xlim(-0.85, 2.75)
    ax.set_ylim(-0.15, 1.05)


def c_lower_p(ax):
    """A lowercase p whose counter is a prism."""
    ax.add_patch(Rectangle((-0.30, -0.05), 0.14, 0.75, fc=INK, ec='none'))
    bowl = Circle((0.02, 0.50), 0.25, fc=INK, ec='none')
    ax.add_patch(bowl)
    A, B, C = (-0.10, 0.39), (0.14, 0.39), (0.02, 0.60)
    ax.add_patch(Polygon([A, B, C], closed=True, fc='white', ec='none'))
    for k in range(30):
        f = k/29
        ax.plot([0.08, 0.5], [0.49, 0.56 - 0.16*f], color=rainbow(1 - f), lw=1.3, zorder=0)
    word(ax, 0.62, 0.45, 30, text='rismatic')
    ax.set_xlim(-0.45, 2.75)
    ax.set_ylim(-0.2, 1.0)


def c_layers(ax):
    """Stacked translucent prisms: raw, calibrated, extracted."""
    cols = [duo(0.0, TEAL, VIOLET), duo(0.5, TEAL, VIOLET), duo(1.0, TEAL, VIOLET)]
    for k, c in enumerate(cols):
        dx, dy = 0.10*k, 0.08*k
        ax.add_patch(Polygon([(-0.42 + dx, 0.05 + dy), (0.32 + dx, 0.05 + dy), (-0.05 + dx, 0.69 + dy)],
                             closed=True, fc=c, ec='white', lw=2.2, alpha=0.88))
    word(ax, 0.62, 0.45, 30)
    ax.set_xlim(-0.6, 2.7)
    ax.set_ylim(-0.15, 1.05)


concepts = [('Y  observatory patch', c_patch), ('Z  spectrograph ray trace (blueprint)', c_blueprint),
            ('AA  grating: one beam in, orders out', c_grating), ('BB  op-art refraction', c_opart),
            ('CC  kaleidoscope rosette', c_kaleido), ('DD  restraint: dark prism, one sliver', c_minimal),
            ('EE  lowercase p with a prism counter', c_lower_p), ('FF  stacked prisms (two-color)', c_layers)]
fig, axs = plt.subplots(4, 2, figsize=(11, 11.5))
fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.02, hspace=0.25, wspace=0.05)
for ax, (lab, fn) in zip(axs.ravel(), concepts):
    ax.set_aspect('equal')
    fn(ax)
    ax.axis('off')
    ax.set_title(lab, loc='left', fontsize=11, color='#666666', family=FONT)
fig.savefig(OUT, dpi=110, facecolor='white')
print('wrote', OUT)
