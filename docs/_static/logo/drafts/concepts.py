"""Logo concepts for Prismatic (a contact sheet): python concepts.py OUT.png"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon, Rectangle, FancyBboxPatch, Circle
from matplotlib.path import Path
from matplotlib.patches import PathPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_logo_prism import wl_rgb, INK, FONT  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else 'concepts.png'
rng = np.random.default_rng(7)


def rainbow(f):
    return wl_rgb(400 + 290*np.clip(f, 0, 1))


def word(ax, x, y, size=30, color=INK, **kw):
    ax.text(x, y, 'Prismatic', fontsize=size, color=color, family=FONT, weight='demibold',
            va='center', ha='left', **kw)


# ---------------------------------------------------------------- concepts
def c_pixel_prism(ax):
    """Detector pixels: a prism built from pixels; the light leaves as a row
    of colored pixels (the extracted spectrum)."""
    n = 9
    s = 0.11
    for r in range(n):
        for c in range(n - r):
            x = c*s + r*s/2
            y = r*s*0.866
            g = 0.80 + 0.12*rng.random()
            ax.add_patch(Rectangle((x, y), s*0.9, s*0.78, fc=(g*0.93, g*0.96, g), ec='none'))
    # beam in
    ax.plot([-0.55, 0.30], [0.12, 0.40], color=INK, lw=3, solid_capstyle='round')
    # spectrum out: a row of pixels getting more saturated
    x0, y0 = 0.80, 0.40
    for k in range(14):
        f = k/13
        ax.add_patch(Rectangle((x0 + 0.02 + k*0.105, y0 - 0.05 - 0.035*k), 0.09, 0.09,
                               fc=rainbow(1 - f), ec='none'))
    word(ax, 0.05, -0.55, 26)
    ax.set_xlim(-0.65, 2.45)
    ax.set_ylim(-0.85, 1.05)


def c_trace_unroll(ax):
    """A curved 2D trace with tilted arc lines straightens into a 1D spectrum."""
    t = np.linspace(0, 1, 300)
    xc = 0.15 + 1.1*t
    yc = 0.55 + 0.25*np.sin(np.pi*t*0.9) - 0.15*t
    w = 0.12
    # band
    ax.fill_between(xc, yc - w, yc + w, color='#eef2f7', lw=0)
    ax.plot(xc, yc - w, color=INK, lw=1.6)
    ax.plot(xc, yc + w, color=INK, lw=1.6)
    lines = [0.08, 0.17, 0.25, 0.37, 0.44, 0.58, 0.66, 0.79, 0.9]
    for f in lines:
        i = int(f*299)
        dx = 0.035
        ax.plot([xc[i] - dx, xc[i] + dx], [yc[i] - w*0.9, yc[i] + w*0.9], color=rainbow(f), lw=3.2,
                solid_capstyle='butt')
    # 1D spectrum to the right
    x = np.linspace(1.35, 2.55, 600)
    y = np.zeros_like(x) + 0.30
    for f, a in zip(lines, [0.5, 0.9, 0.35, 0.7, 1.0, 0.45, 0.8, 0.6, 0.4]):
        xl = 1.35 + 1.2*f
        y += 0.5*a*np.exp(-0.5*((x - xl)/0.012)**2)
    for k in range(len(x) - 1):
        ax.plot(x[k:k + 2], y[k:k + 2], color=rainbow((x[k] - 1.35)/1.2), lw=2.4, solid_capstyle='round')
    ax.annotate('', xy=(1.33, 0.48), xytext=(1.20, 0.48),
                arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.5))
    word(ax, 0.35, -0.25, 26)
    ax.set_xlim(0.0, 2.7)
    ax.set_ylim(-0.6, 1.1)


def c_fiber_prism(ax):
    """A prism filled with spectral traces, as on a fiber detector."""
    h = 0.866
    n = 13
    for k in range(n):
        y = 0.03 + k*(h - 0.06)/n + 0.02
        half = 0.5*(1 - y/h)
        xs = np.linspace(-half + 0.03, half - 0.03, 200)
        for j in range(len(xs) - 1):
            f = (xs[j] + 0.5)
            ax.plot(xs[j:j + 2], [y + 0.012*np.sin(6*xs[j] + k)]*2, color=rainbow(f), lw=3.0,
                    solid_capstyle='butt', alpha=0.95)
        # a few dark lines (absorption) at shared positions
        for xl in (-0.22, -0.05, 0.12, 0.28):
            if abs(xl) < half - 0.04:
                ax.plot([xl, xl], [y - 0.017, y + 0.017], color='white', lw=1.2)
    ax.add_patch(Polygon([(-0.5, 0), (0.5, 0), (0, h)], closed=True, fc='none', ec=INK, lw=3,
                         joinstyle='round'))
    word(ax, 0.68, 0.38, 30)
    ax.set_xlim(-0.65, 2.45)
    ax.set_ylim(-0.45, 1.25)


def c_a_prism(ax):
    """Wordmark: the A is a prism, and its spectrum underlines the word."""
    ax.set_xlim(-0.1, 2.8)
    ax.set_ylim(-0.2, 1.05)
    ax.set_aspect('equal')
    fig = ax.figure
    t1 = ax.text(0.0, 0.5, 'Prism', fontsize=40, color=INK, family=FONT, weight='demibold',
                 va='baseline', ha='left')
    fig.canvas.draw()
    inv = ax.transData.inverted()
    bb = inv.transform(t1.get_window_extent())
    x1, yb, ytop = bb[1, 0], 0.5, bb[1, 1]
    capH = 0.72*(ytop - yb)*1.25
    wd = capH*1.05
    A = (x1 + 0.03, yb)
    B = (x1 + 0.03 + wd, yb)
    C = (x1 + 0.03 + wd/2, yb + capH)
    t2 = ax.text(B[0] + 0.02, 0.5, 'tic', fontsize=40, color=INK, family=FONT, weight='demibold',
                 va='baseline', ha='left')
    fig.canvas.draw()
    bb2 = inv.transform(t2.get_window_extent())
    # spectrum from the right face, a thin fan running under "tic"
    # white light runs under "Prism" into the base of the prism; the
    # spectrum fans out under "tic"
    yl = yb - 0.07
    ax.plot([bb[0, 0] + 0.02, A[0] + 0.12*wd], [yl, yl], color=INK, lw=2.4, solid_capstyle='round', zorder=1)
    xs = B[0] - 0.12*wd
    xe = bb2[1, 0]
    for k in range(80):
        f = k/79
        ax.plot([xs, xe], [yl, yl - 0.02 - 0.14*f], color=rainbow(1 - f), lw=1.2, zorder=0)
    ax.add_patch(Polygon([A, B, C], closed=True, fc='#eef3f9', ec=INK, lw=3.6, joinstyle='miter', zorder=2))


def c_quad(ax):
    """The blind solver: an arc-line barcode with a four-line 'constellation'."""
    xs = np.array([0.05, 0.16, 0.22, 0.41, 0.47, 0.55, 0.70, 0.78, 0.83, 0.97])
    amp = np.array([0.6, 0.9, 0.5, 1.0, 0.45, 0.8, 0.7, 0.55, 0.95, 0.5])
    for x, a in zip(xs, amp):
        ax.add_patch(Rectangle((x*1.4, 0.15), 0.035, 0.75*a, fc=rainbow(x), ec='none'))
    quad = [1, 3, 5, 8]
    pts = [(xs[i]*1.4 + 0.0175, 0.15 + 0.75*amp[i] + 0.08) for i in quad]
    for p, q in zip(pts[:-1], pts[1:]):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=1.4)
    for p in pts:
        ax.add_patch(Circle(p, 0.035, fc='white', ec=INK, lw=1.8, zorder=3))
    ax.plot([0.0, 1.45], [0.15, 0.15], color=INK, lw=2)
    word(ax, 1.62, 0.52, 30)
    ax.set_xlim(-0.1, 3.4)
    ax.set_ylim(-0.25, 1.35)


def c_p_monogram(ax):
    """App icon: a dark tile, the letter P drawn as a dispersed beam."""
    ax.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle='round,pad=0,rounding_size=0.2',
                                fc=INK, ec='none'))
    # stem: white beam
    ax.plot([0.34, 0.34], [0.18, 0.80], color='white', lw=9, solid_capstyle='round')
    # bowl: spectrum colors along the arc
    th = np.linspace(np.pi/2, -np.pi/2, 120)
    cx, cy, r = 0.48, 0.62, 0.18
    xs = cx + r*np.cos(th)
    ys = cy + r*np.sin(th)
    xs = np.r_[0.34, xs, 0.34]
    ys = np.r_[cy + r, ys, cy - r]
    for k in range(len(xs) - 1):
        ax.plot(xs[k:k + 2], ys[k:k + 2], color=rainbow(k/(len(xs) - 2)), lw=9, solid_capstyle='round')
    word(ax, 1.18, 0.5, 30)
    ax.set_xlim(-0.08, 3.1)
    ax.set_ylim(-0.25, 1.25)


def c_drop(ax):
    """A spectrum line plot that leaves the prism: the output is data."""
    h = 0.866*0.9
    A, B, C = (-0.45, 0.0), (0.45, 0.0), (0.0, h)
    ax.add_patch(Polygon([A, B, C], closed=True, fc='#eef3f9', ec=INK, lw=3, joinstyle='round'))
    pin = (A[0] + 0.5*(C[0] - A[0]), A[1] + 0.5*(C[1] - A[1]))
    ax.plot([pin[0] - 0.55, pin[0]], [pin[1] - 0.12, pin[1]], color=INK, lw=3, solid_capstyle='round')
    pout = (B[0] + 0.5*(C[0] - B[0]), B[1] + 0.5*(C[1] - B[1]))
    x = np.linspace(0, 1, 500)
    y = 0.08*np.sin(3*x)
    for xl, a in [(0.15, 0.35), (0.3, 0.6), (0.42, 0.25), (0.55, 0.5), (0.7, 0.32), (0.86, 0.45)]:
        y = y + a*np.exp(-0.5*((x - xl)/0.012)**2)
    X = pout[0] + 0.05 + 1.45*x
    Y = pout[1] - 0.25 + 0.8*y - 0.15*x
    for k in range(len(x) - 1):
        ax.plot(X[k:k + 2], Y[k:k + 2], color=rainbow(x[k]), lw=2.6, solid_capstyle='round')
    ax.plot([pout[0], X[0]], [pout[1], Y[0]], color=rainbow(0), lw=2.6)
    word(ax, -0.4, -0.5, 26)
    ax.set_xlim(-1.05, 2.1)
    ax.set_ylim(-0.85, 1.05)


def c_slit(ax):
    """Minimal mark: a slit of light dispersed into a rainbow band with arc lines."""
    ax.add_patch(Rectangle((0.0, 0.18), 0.05, 0.7, fc=INK, ec='none'))
    n = 200
    for k in range(n):
        f = k/(n - 1)
        x = 0.12 + 1.2*f
        ax.add_patch(Rectangle((x, 0.18 + 0.05*np.sin(f*np.pi)), 1.2/n + 0.002, 0.7, fc=rainbow(f), ec='none'))
    for f in (0.12, 0.26, 0.33, 0.51, 0.63, 0.77, 0.91):
        x = 0.12 + 1.2*f
        ax.add_patch(Rectangle((x, 0.18 + 0.05*np.sin(f*np.pi) - 0.0), 0.012, 0.7, fc='white', ec='none', alpha=0.95))
    word(ax, 1.48, 0.55, 30)
    ax.set_xlim(-0.1, 3.4)
    ax.set_ylim(-0.25, 1.35)


concepts = [('A  pixel prism', c_pixel_prism), ('B  2D trace unrolls to a spectrum', c_trace_unroll),
            ('C  prism made of fiber traces', c_fiber_prism), ('D  the A is a prism', c_a_prism),
            ('E  arc lines + solver "constellation"', c_quad), ('F  P monogram (app icon)', c_p_monogram),
            ('G  the output is data', c_drop), ('H  dispersed slit with arc lines', c_slit)]
fig, axs = plt.subplots(4, 2, figsize=(11, 11.5))
fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.02, hspace=0.25, wspace=0.05)
for ax, (lab, fn) in zip(axs.ravel(), concepts):
    fn(ax)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(lab, loc='left', fontsize=11, color='#666666', family=FONT)
fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.02, hspace=0.25, wspace=0.05)
fig.savefig(OUT, dpi=110, facecolor='white')
print('wrote', OUT)
