"""Draw the Prismatic logo: a kaleidoscope rosette of six spectral prisms.

Run ``python make_logo.py`` to write these files to this folder, each as
SVG and PNG:

prismatic_logo
    Rosette and wordmark, dark text, for light backgrounds.
prismatic_logo_dark
    Rosette and wordmark, white text, for dark backgrounds.
prismatic_logo_tagline
    Rosette and wordmark with the tagline "spectra reduced, no setup required".
prismatic_icon
    The rosette alone, square, on a transparent background.
prismatic_icon_tile
    The rosette on a dark rounded tile (an app icon).

Earlier drafts and the concept sheets are in ``drafts/``.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
INK = '#1f2a3a'
# Six hues around the spectrum, clockwise from the top: violet, blue, green,
# yellow, orange, red.  They are chosen to be bright and distinct, not to
# follow a physical wavelength scale.
HUES = ['#7b3fd6', '#1f6fe5', '#19b35a', '#f2c81c', '#f47a1f', '#d8243a']
GAP = 0.055            # white gap between the facets, in units of the radius

for _f in ['/System/Library/Fonts/Avenir Next.ttc', '/System/Library/Fonts/Avenir.ttc']:
    if os.path.exists(_f):
        try:
            font_manager.fontManager.addfont(_f)
        except Exception:
            pass
FONT = 'Avenir Next' if any('Avenir Next' in f.name for f in font_manager.fontManager.ttflist) \
    else 'DejaVu Sans'


def rosette(ax, cx=0.0, cy=0.0, r=1.0, gap=GAP, center=True, bg='white'):
    """Draw the rosette: six triangular facets in a hexagon.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw in (should have an equal aspect ratio).
    cx, cy : float, optional
        Center of the hexagon in data coordinates.  Default (0, 0).
    r : float, optional
        Radius of the hexagon (center to corner).  Default 1.
    gap : float, optional
        Width of the gaps between the facets, as a fraction of `r`.
    center : bool, optional
        If True (default), cut a small prism-shaped opening at the center.
    bg : str, optional
        Color of the central opening; it should match the background.

    Returns
    -------
    None
    """
    c = np.array([cx, cy])
    for k in range(6):
        a0 = np.deg2rad(90 - 60*k)
        a1 = np.deg2rad(90 - 60*(k + 1))
        p0 = c + r*np.array([np.cos(a0), np.sin(a0)])
        p1 = c + r*np.array([np.cos(a1), np.sin(a1)])
        # shrink each facet toward its own centroid so the gaps are even
        cen = (c + p0 + p1)/3
        pts = [cen + (q - cen)*(1 - 2.6*gap) for q in (c, p0, p1)]
        ax.add_patch(Polygon(pts, closed=True, fc=HUES[k], ec='none', joinstyle='miter'))
    if center:
        s = 0.44*r
        h = s*np.sqrt(3)
        tri = [(cx - s/2, cy - h/6), (cx + s/2, cy - h/6), (cx, cy + h/3)]
        ax.add_patch(Polygon(tri, closed=True, fc=bg, ec='none'))


def logo(fname, text_color=INK, tagline=False, bg='white'):
    """Write the rosette with the wordmark.

    Parameters
    ----------
    fname : str
        Output file name without extension; SVG and PNG are written.
    text_color : str, optional
        Color of the wordmark.  Default dark ink.
    tagline : bool, optional
        If True, add the tagline under the wordmark.  Default False.
    bg : str, optional
        Background the logo is meant for (used for the rosette's central
        opening; the file itself is transparent).

    Returns
    -------
    None
    """
    fig = plt.figure(figsize=(6.6, 2.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.18, 5.42)
    ax.set_ylim(-1.0, 1.0)
    rosette(ax, 0.0, 0.0, 0.88, bg=bg)
    ax.text(1.12, 0.18 if tagline else 0.0, 'Prismatic', fontsize=54, color=text_color,
            family=FONT, weight='demibold', va='center', ha='left')
    if tagline:
        ax.text(1.17, -0.55, 'spectra reduced, no setup required', fontsize=14,
                color='#6b7686' if text_color == INK else '#c3cad4', family=FONT,
                va='center', ha='left')
    ax.set_aspect('equal')
    ax.axis('off')
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(HERE, fname + '.' + ext), dpi=300, transparent=True)
    plt.close(fig)


def icon(fname, tile=False):
    """Write the rosette alone as a square icon.

    Parameters
    ----------
    fname : str
        Output file name without extension; SVG and PNG are written.
    tile : bool, optional
        If True, put the rosette on a dark rounded tile (an app icon);
        otherwise the background is transparent.  Default False.

    Returns
    -------
    None
    """
    fig = plt.figure(figsize=(2.0, 2.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    if tile:
        ax.add_patch(FancyBboxPatch((-1.0, -1.0), 2.0, 2.0,
                                    boxstyle='round,pad=0,rounding_size=0.42', fc=INK, ec='none'))
        rosette(ax, 0.0, 0.0, 0.70, bg=INK)
    else:
        rosette(ax, 0.0, 0.0, 1.0)
    ax.set_aspect('equal')
    ax.axis('off')
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(HERE, fname + '.' + ext), dpi=256, transparent=True)
    plt.close(fig)


if __name__ == '__main__':
    logo('prismatic_logo')
    logo('prismatic_logo_dark', text_color='white', bg=INK)
    logo('prismatic_logo_tagline', tagline=True)
    icon('prismatic_icon')
    icon('prismatic_icon_tile', tile=True)
    print('font:', FONT)
