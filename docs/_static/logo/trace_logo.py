"""Trace the raster Prismatic spring logo into clean SVG vector files.

The source image (``source.webp``) is a flat-color design: eight nested
color rings (red-orange outermost, with flame-like tendrils, down to a navy
pool), a white star and absorption spectrum inside the pool, and a navy
"Prismatic" wordmark below.  Each ring is traced as a *cumulative* region
(that color plus everything inside it), and the regions are stacked from
the outside in, so neighboring rings overlap instead of leaving hairline
gaps between them.

Outputs, written next to this script, each as SVG and as a PNG with a
transparent background:

``prismatic_logo``
    The full logo, graphic plus navy wordmark (for light backgrounds).
``prismatic_logo_dark``
    The same with a white wordmark (for dark backgrounds).
``prismatic_icon``
    The graphic alone, without the wordmark (icons and the favicon).
``prismatic_banner``, ``prismatic_banner_dark``
    The wordmark to the right of the graphic, with a navy or white
    wordmark (README and docs front page; a new name, so caches show it at once).

The earlier hexagon logo is kept in ``drafts/hexagon/``.

Run as ``python trace_logo.py`` (needs numpy, scipy, scikit-image, Pillow).

"""
import os

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import measure

HERE = os.path.dirname(os.path.abspath(__file__))

#: The nine flat colors of the design (measured by k-means on the source).
#: Rings are listed from the outside in; the index is the ring's rank.
RINGS = ['#f64602', '#fe9702', '#fce404', '#3cc827', '#03ac3c',
         '#02cdee', '#016bcf', '#021153']
WHITE = '#ffffff'
NAVY = RINGS[-1]

#: Rows (pixels) that separate the graphic from the wordmark.
SPLIT_ROW = 1094


def hex_rgb(h):
    """Convert ``'#rrggbb'`` to an (r, g, b) integer array."""
    return np.array([int(h[i:i+2], 16) for i in (1, 3, 5)])


def label_pixels(img):
    """Assign each pixel to the nearest design color.

    Parameters
    ----------
    img : ndarray, shape (ny, nx, 3)
        The RGB source image.

    Returns
    -------
    rank : ndarray of int, shape (ny, nx)
        Ring rank 0-7 (outside in) for ring colors, -1 for white.
    """
    pal = np.array([hex_rgb(c) for c in RINGS] + [hex_rgb(WHITE)], float)
    d = ((img[:, :, None, :].astype(float) - pal[None, None]) ** 2).sum(-1)
    lab = d.argmin(-1)
    # a 3x3 majority filter removes the single-pixel blends at color edges
    lab = ndimage.generic_filter(lab, lambda v: np.bincount(v.astype(int)).argmax(), size=3)
    return np.where(lab == len(RINGS), -1, lab)


def smooth_curves(contours, tol=0.35):
    """Simplify contours and build closed, smooth Bezier curves.

    Parameters
    ----------
    contours : list of ndarray, each shape (n, 2)
        Closed (row, col) contours from ``skimage.measure.find_contours``.
    tol : float
        Polygon simplification tolerance, pixels.

    Returns
    -------
    list of list of tuple
        One list per contour of cubic segments ``(p1, c1, c2, p2)``, each an
        (x, y) array, in source-image pixels.
    """
    curves = []
    for c in contours:
        c = measure.approximate_polygon(c, tol)[:-1]
        if len(c) < 3:
            continue
        p = c[:, ::-1]           # (row, col) -> (x, y)
        n = len(p)
        # Unit tangent at each vertex (direction from the previous vertex to
        # the next); zero at sharp corners, so corners stay crisp.
        tan = np.zeros_like(p)
        for i in range(n):
            a = p[i] - p[i-1]
            b = p[(i+1) % n] - p[i]
            la, lb = np.hypot(*a), np.hypot(*b)
            if la == 0 or lb == 0 or np.dot(a, b) / (la * lb) < np.cos(np.radians(55)):
                continue
            d = p[(i+1) % n] - p[i-1]
            tan[i] = d / np.hypot(*d)
        segs = []
        for i in range(n):
            j = (i + 1) % n
            L = np.hypot(*(p[j] - p[i])) / 3.0
            # handles scaled by this segment's own length: no overshoot
            # where a long edge meets a short one
            segs.append((p[i], p[i] + tan[i] * L, p[j] - tan[j] * L, p[j]))
        curves.append(segs)
    return curves


def svg_path(curves):
    """Write Bezier curves (from `smooth_curves`) as an SVG path ``d`` string.

    Parameters
    ----------
    curves : list of list of tuple
        Closed cubic curves.

    Returns
    -------
    str
        The ``d`` string (use with ``fill-rule="evenodd"`` so enclosed
        holes stay open).
    """
    out = []
    for segs in curves:
        d = ['M{:.2f},{:.2f}'.format(*segs[0][0])]
        for _, c1, c2, p2 in segs:
            d.append('C{:.2f},{:.2f} {:.2f},{:.2f} {:.2f},{:.2f}'.format(*c1, *c2, *p2))
        out.append(' '.join(d) + 'Z')
    return ' '.join(out)


def trace(mask, sigma=0.9, min_len=12):
    """Trace the outline of a binary mask with sub-pixel accuracy.

    The mask is blurred slightly and contoured at the 0.5 level, which
    gives smooth, anti-aliased edges instead of a pixel staircase.

    Parameters
    ----------
    mask : ndarray of bool
    sigma : float
        Gaussian blur, pixels, before contouring.
    min_len : int
        Contours with fewer points than this (specks) are dropped.

    Returns
    -------
    list of list of tuple
        Closed Bezier curves (see `smooth_curves`).
    """
    f = ndimage.gaussian_filter(np.pad(mask, 2).astype(float), sigma)
    cs = [c - 2 for c in measure.find_contours(f, 0.5) if len(c) >= min_len]
    return smooth_curves(cs)


def transform(curves, scale, dx, dy):
    """Scale and shift Bezier curves: ``p -> p * scale + (dx, dy)``.

    Parameters
    ----------
    curves : list of list of tuple
        Closed cubic curves (see `smooth_curves`).
    scale : float
        Scale factor.
    dx, dy : float
        Shift after scaling, source-image pixels.

    Returns
    -------
    list of list of tuple
        The moved curves.
    """
    off = np.array([dx, dy])
    return [[tuple(np.asarray(p) * scale + off for p in seg) for seg in segs] for segs in curves]


def rasterize(layers, box, width, oversample=4):
    """Draw filled layers into an anti-aliased RGBA image.

    Parameters
    ----------
    layers : list of (str, list)
        ``(color, curves)`` pairs, drawn in order; each layer is filled
        with the even-odd rule, like the SVG.
    box : tuple of float
        ``(x0, y0, w, h)`` region of the source image to draw.
    width : int
        Output width, pixels (the height follows the box's aspect ratio).
    oversample : int
        Supersampling factor for anti-aliasing.

    Returns
    -------
    PIL.Image.Image
        RGBA image with a transparent background.
    """
    from PIL import ImageChops, ImageDraw
    x0, y0, w, h = box
    s = width * oversample / w
    W, H = int(round(w * s)), int(round(h * s))
    out = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    t = np.linspace(0, 1, 9)[:, None]
    for col, curves in layers:
        mask = Image.new('1', (W, H), 0)
        for segs in curves:
            pts = []
            for p1, c1, c2, p2 in segs:     # flatten each cubic segment
                b = ((1-t)**3)*p1 + 3*((1-t)**2)*t*c1 + 3*(1-t)*t*t*c2 + t**3*p2
                pts.extend(((b - [x0, y0]) * s)[:-1].tolist())
            one = Image.new('1', (W, H), 0)
            ImageDraw.Draw(one).polygon([tuple(p) for p in pts], fill=1)
            mask = ImageChops.logical_xor(mask, one)    # even-odd fill
        out.paste(Image.new('RGBA', (W, H), col), (0, 0), mask.convert('L'))
    return out.resize((W // oversample, H // oversample), Image.LANCZOS)


def build():
    """Trace the source image and write the two SVG files."""
    img = np.asarray(Image.open(os.path.join(HERE, 'source.webp')).convert('RGB'))
    ny, nx = img.shape[:2]
    rank = label_pixels(img)
    graphic = np.zeros((ny, nx), bool)
    graphic[:SPLIT_ROW] = True

    # White inside the pool (star, spectrum) counts as navy for the rings,
    # and is drawn on top afterward.
    pool = ndimage.binary_fill_holes((rank == len(RINGS) - 1) & graphic)
    detail = pool & (rank == -1)
    rank_g = np.where(detail, len(RINGS) - 1, rank)
    rank_g[~graphic] = -1

    layers = [(col, trace(rank_g >= k)) for k, col in enumerate(RINGS)]
    layers.append((WHITE, trace(detail, sigma=0.6, min_len=6)))
    text = trace((rank == len(RINGS) - 1) & ~graphic)

    def box(m, pad):
        """Bounding box (x0, y0, w, h) of a mask, with a margin."""
        ys, xs = np.where(m)
        return (xs.min() - pad, ys.min() - pad,
                xs.max() - xs.min() + 2*pad, ys.max() - ys.min() + 2*pad)

    def write(name, lays, vb, width):
        """Write one variant as ``name.svg`` and ``name.png``."""
        body = '\n'.join('<path fill="{}" fill-rule="evenodd" d="{}"/>'.format(c, svg_path(cv))
                          for c, cv in lays)
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="{:.0f} {:.0f} {:.0f} {:.0f}">'
               '<title>Prismatic</title>\n{}\n</svg>\n').format(*vb, body)
        with open(os.path.join(HERE, name + '.svg'), 'w') as fh:
            fh.write(svg)
        rasterize(lays, vb, width).save(os.path.join(HERE, name + '.png'))

    full = box(rank >= 0, 30)
    write('prismatic_logo', layers + [(NAVY, text)], full, 960)
    write('prismatic_logo_dark', layers + [(WHITE, text)], full, 960)

    # Banner: the wordmark to the right of the graphic, its letters 40% of
    # the graphic's height and centered on it (like the earlier hexagon logo).
    gx0, gy0, gw, gh = box(rank_g >= 0, 0)
    tm = (rank == len(RINGS) - 1) & ~graphic
    tx0, ty0, tw, th = box(tm, 0)
    sc = 0.40 * gh / th
    dx = gx0 + gw + 0.12 * gh - tx0 * sc
    dy = gy0 + gh / 2 - (ty0 + th / 2) * sc
    wide = transform(text, sc, dx, dy)
    bbox = (gx0 - 20, gy0 - 20, (tx0 + tw) * sc + dx - gx0 + 40, gh + 40)
    write('prismatic_banner', layers + [(NAVY, wide)], bbox, 1980)
    write('prismatic_banner_dark', layers + [(WHITE, wide)], bbox, 1980)
    # the icon gets a square box, centered on the graphic, for favicons
    x0, y0, w, h = box(rank_g >= 0, 20)
    s = max(w, h)
    write('prismatic_icon', layers, (x0 - (s - w)/2, y0 - (s - h)/2, s, s), 512)


if __name__ == '__main__':
    build()
