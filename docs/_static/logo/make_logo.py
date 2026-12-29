"""Draw the Prismatic logo: a prism splitting a white beam into a spectrum.

    python make_logo.py          -> prismatic_logo.{svg,png}, prismatic_icon.{svg,png},
                                    prismatic_logo_lines.{svg,png} (emission-line variant)
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
INK = '#1f2a3a'
for f in ['/System/Library/Fonts/Avenir Next.ttc', '/System/Library/Fonts/Avenir.ttc']:
    if os.path.exists(f):
        try:
            font_manager.fontManager.addfont(f)
        except Exception:
            pass
FONT = 'Avenir Next' if any('Avenir Next' in f.name for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'


def wl_rgb(w):
    """Approximate colour of a wavelength in nm (380-700), slightly deepened."""
    if w < 440:
        r, g, b = -(w - 440)/60, 0.0, 1.0
    elif w < 490:
        r, g, b = 0.0, (w - 440)/50, 1.0
    elif w < 510:
        r, g, b = 0.0, 1.0, -(w - 510)/20
    elif w < 580:
        r, g, b = (w - 510)/70, 1.0, 0.0
    elif w < 645:
        r, g, b = 1.0, -(w - 645)/65, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    f = 0.55 + 0.45*(w - 380)/40 if w < 420 else (0.55 + 0.45*(700 - w)/50 if w > 650 else 1.0)
    return tuple(np.clip(np.array([r, g, b])*f, 0, 1)**0.85)


def draw_mark(ax, x0=0.0, y0=0.0, s=1.0, lines=False):
    """Prism, beam and spectrum; the prism's base centre at (x0, y0), side s."""
    h = s*np.sqrt(3)/2
    A = np.array([x0 - s/2, y0])          # bottom left
    B = np.array([x0 + s/2, y0])          # bottom right
    C = np.array([x0, y0 + h])            # apex
    # incoming beam hits the left face at 55% height, leaves the right face
    t_in, t_out = 0.50, 0.42
    pin = A + t_in*(C - A)
    pout = B + t_out*(C - B)
    src = pin + np.array([-0.85*s, -0.30*s])
    ax.plot([src[0], pin[0]], [src[1], pin[1]], color=INK, lw=3.4*s, solid_capstyle='round', zorder=3)
    # inside the glass: a faint white fan
    ax.add_patch(Polygon([pin, pout + np.array([0, 0.05*s]), pout - np.array([0, 0.05*s])],
                         closed=True, fc='white', ec='none', alpha=0.9, zorder=4))
    # outgoing spectrum: a fan of thin wedges, red bent least (top), violet most
    L = 1.30*s
    a_top, a_bot = np.deg2rad(-2.0), np.deg2rad(-31.0)
    wls = np.linspace(395, 690, 160)
    if not lines:
        for k in range(len(wls) - 1):
            fa = (wls[k] - 395)/(690 - 395)
            fb = (wls[k + 1] - 395)/(690 - 395)
            aa = a_bot + (a_top - a_bot)*fa
            ab = a_bot + (a_top - a_bot)*fb
            p1 = pout + L*np.array([np.cos(aa), np.sin(aa)])
            p2 = pout + L*np.array([np.cos(ab), np.sin(ab)])
            c = wl_rgb(0.5*(wls[k] + wls[k + 1]))
            ax.add_patch(Polygon([pout, p1, p2], closed=True, fc=c, ec=c, lw=0.4, zorder=1))
    else:
        # an emission-line spectrum: discrete bright rays (a lamp)
        lw_nm = [404.7, 435.8, 471.3, 492.2, 501.6, 546.1, 576.9, 587.6, 615.0, 640.2, 667.8, 692.9]
        for w in lw_nm:
            f = (w - 395)/(690 - 395)
            a = a_bot + (a_top - a_bot)*np.clip(f, 0, 1)
            p1 = pout + L*np.array([np.cos(a), np.sin(a)])
            ax.plot([pout[0], p1[0]], [pout[1], p1[1]], color=wl_rgb(min(w, 690)), lw=2.6*s,
                    solid_capstyle='butt', zorder=1)
    # the prism: glass with a soft vertical gradient and a crisp edge
    tri = Polygon([A, B, C], closed=True, fc='none', ec='none', zorder=5)
    ax.add_patch(tri)
    grad = np.linspace(0, 1, 256)[:, None]
    cmap = LinearSegmentedColormap.from_list('glass', ['#dfe8f3', '#f8fbff'])
    im = ax.imshow(grad, extent=[A[0], B[0], y0, y0 + h], origin='lower', cmap=cmap,
                   alpha=0.88, zorder=5, aspect='auto')
    im.set_clip_path(tri)
    # internal beam on top of the glass
    ax.add_patch(Polygon([pin, pout + np.array([0, 0.045*s]), pout - np.array([0, 0.045*s])],
                         closed=True, fc='white', ec='none', alpha=0.95, zorder=6))
    # highlight along the left face
    hl = A + 0.08*(C - A) + np.array([0.06*s, 0.0]), C - 0.12*(C - A) + np.array([0.02*s, -0.02*s])
    ax.plot([hl[0][0], hl[1][0]], [hl[0][1], hl[1][1]], color='white', lw=2.0*s, alpha=0.9, zorder=7)
    ax.add_patch(Polygon([A, B, C], closed=True, fc='none', ec=INK, lw=3.0*s, joinstyle='round', zorder=8))
    return src, pout, L


def logo(fname, lines=False, wordmark=True, tagline=False):
    if wordmark:
        fig = plt.figure(figsize=(7.2, 2.4))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(-1.15, 5.05)
        ax.set_ylim(-0.55, 1.52)
        draw_mark(ax, 0.0, 0.0, 1.0, lines=lines)
        ax.text(2.02, 0.40 if tagline else 0.30, 'Prismatic', fontsize=54, color=INK, family=FONT,
                weight='demibold', va='center', ha='left')
        if tagline:
            ax.text(2.06, -0.16, 'spectra reduced, no setup required', fontsize=13.5, color='#5b6677',
                    family=FONT, va='center', ha='left')
    else:
        fig = plt.figure(figsize=(2.4, 2.4))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(-1.22, 1.66)
        ax.set_ylim(-1.08, 1.80)
        draw_mark(ax, 0.0, 0.0, 1.0, lines=lines)
    ax.set_aspect('equal')
    ax.axis('off')
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(HERE, fname + '.' + ext), dpi=300, transparent=True)
    plt.close(fig)


if __name__ == '__main__':
    logo('prismatic_logo')
    logo('prismatic_logo_tagline', tagline=True)
    logo('prismatic_logo_lines', lines=True)
    logo('prismatic_icon', wordmark=False)
    print('font:', FONT)
