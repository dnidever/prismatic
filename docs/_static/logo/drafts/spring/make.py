"""Cartoon-style Grand Prismatic Spring logo sketches (vivid, smooth, flat)."""
import math

# vivid palette, center -> outside
DEEP = '#0a2cff'
BLUE = '#0b7bff'
CYAN = '#00c9ff'
TEAL = '#00e6b8'
LIME = '#9ef01a'
YEL = '#ffe600'
ORA = '#ff9500'
RED = '#ff4d00'
RUST = '#e0300b'


def smooth(pts):
    """Closed Catmull-Rom curve through pts as an SVG path (cubic Beziers)."""
    n = len(pts)
    d = 'M{:.1f},{:.1f}'.format(*pts[0])
    for i in range(n):
        p0, p1, p2, p3 = pts[i-1], pts[i], pts[(i+1) % n], pts[(i+2) % n]
        c1 = (p1[0] + (p2[0]-p0[0])/6, p1[1] + (p2[1]-p0[1])/6)
        c2 = (p2[0] - (p3[0]-p1[0])/6, p2[1] - (p3[1]-p1[1])/6)
        d += ' C{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f}'.format(*c1, *c2, *p2)
    return d + ' Z'


# a soft, slightly lopsided pool outline (unit scale), like the photo's
BASE = [(1.00, 0.02), (0.86, 0.50), (0.45, 0.80), (-0.08, 0.84), (-0.60, 0.70),
        (-0.95, 0.30), (-0.98, -0.18), (-0.70, -0.62), (-0.18, -0.80), (0.40, -0.74), (0.82, -0.42)]


def shape(cx, cy, s, sq=0.78, dx=0.0, dy=0.0):
    return smooth([(cx + s*(x + dx), cy + s*sq*(y + dy)) for x, y in BASE])


def lobes(cx, cy, R, sq=0.78, angles=(), lens=(), width=14.0, col=RED):
    """Smooth, fat runoff lobes with rounded tips, drawn behind the pool."""
    out = []
    for a, L in zip(angles, lens):
        t0 = math.radians(a)
        w = math.radians(width)
        def at(t, r, rs=1.0):
            return (cx + R*r*math.cos(t), cy + R*sq*r*rs*math.sin(t))
        pts = [at(t0 - w, 0.9), at(t0 - 0.75*w, 1 + 0.45*L, 1.15), at(t0 - 0.35*w, 1 + 0.95*L, 1.2),
               at(t0, 1 + 1.05*L, 1.22), at(t0 + 0.35*w, 1 + 0.95*L, 1.2), at(t0 + 0.75*w, 1 + 0.45*L, 1.15),
               at(t0 + w, 0.9)]
        out.append('<path d="{}" fill="{}"/>'.format(smooth(pts), col))
    return '\n'.join(out)


def rays(cx, cy, R, sq=0.78, angles=None, lens=None, width=0.38, col=ORA, col2=RED):
    """Smooth, fat, rounded runoff lobes around the pool."""
    out = []
    for a, L in zip(angles, lens):
        t = math.radians(a)
        w = math.radians(width*180/math.pi*0.55)
        b1 = (cx + R*math.cos(t - w), cy + R*sq*math.sin(t - w))
        b2 = (cx + R*math.cos(t + w), cy + R*sq*math.sin(t + w))
        tip = (cx + R*(1 + L)*math.cos(t), cy + R*sq*(1 + L*1.25)*math.sin(t))
        # control points make a teardrop with a rounded tip
        k = 0.55
        c1 = (b1[0] + (tip[0]-b1[0])*k - R*0.10*math.sin(t), b1[1] + (tip[1]-b1[1])*k + R*0.10*math.cos(t))
        c2 = (b2[0] + (tip[0]-b2[0])*k + R*0.10*math.sin(t), b2[1] + (tip[1]-b2[1])*k - R*0.10*math.cos(t))
        d = 'M{:.1f},{:.1f} Q{:.1f},{:.1f} {:.1f},{:.1f} Q{:.1f},{:.1f} {:.1f},{:.1f} Z'.format(*b1, *c1, *tip, *c2, *b2)
        out.append('<path d="{}" fill="{}"/>'.format(d, col))
        # inner streak, a darker stripe down the middle of the lobe
        m1 = (cx + R*0.95*math.cos(t), cy + R*sq*0.95*math.sin(t))
        m2 = (cx + R*(1 + L*0.8)*math.cos(t), cy + R*sq*(1 + L*1.0)*math.sin(t))
        out.append('<path d="M{:.1f},{:.1f} L{:.1f},{:.1f}" stroke="{}" stroke-width="{:.1f}" stroke-linecap="round" fill="none"/>'.format(*m1, *m2, col2, R*0.07))
    return '\n'.join(out)


def spring(cx, cy, R, steam=True, runoff=True, gloss=True):
    out = []
    if runoff:
        # the mat spreads a little farther below, with a soft scalloped edge
        pts = []
        n = 36
        for i in range(n):
            th = 2*math.pi*i/n
            low = max(math.sin(th), 0.0)
            r = 1.22 + 0.10*low + (0.07*low if i % 2 == 0 else -0.02*low)
            pts.append((cx + R*r*math.cos(th), cy + R*0.78*r*math.sin(th) + R*0.05))
        out.append('<path d="{}" fill="{}"/>'.format(smooth(pts), RED))
    bands = [(1.20, RED, 0.06), (1.08, ORA, 0.04), (0.93, YEL, 0.02),
             (0.88, LIME, 0.015), (0.82, TEAL, 0.0), (0.72, CYAN, -0.02), (0.56, BLUE, -0.04), (0.36, DEEP, -0.06)]
    for s, c, dy in bands:
        # the inner bands sit a little higher: the pool reads as a bowl seen from above
        out.append('<path d="{}" fill="{}"/>'.format(shape(cx, cy, R*s, dy=dy), c))
    if gloss:
        # a glossy highlight on the water (cartoon shine)
        out.append('<path d="M{:.1f},{:.1f} Q{:.1f},{:.1f} {:.1f},{:.1f}" stroke="#ffffff" stroke-opacity="0.85" stroke-width="{:.1f}" stroke-linecap="round" fill="none"/>'.format(
            cx - R*0.42, cy - R*0.10, cx - R*0.36, cy - R*0.40, cx - R*0.05, cy - R*0.47, R*0.07))
        out.append('<circle cx="{:.1f}" cy="{:.1f}" r="{:.1f}" fill="#ffffff" fill-opacity="0.85"/>'.format(cx + R*0.13, cy - R*0.48, R*0.035))
    if steam:
        # one smooth, tapered wisp of steam rising off the water
        x, y, s = cx + R*0.30, cy - R*0.18, R
        d = ('M{:.1f},{:.1f} C{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f} '
             'C{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f} '
             'C{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f} Z').format(
            x - 0.12*s, y,
            x - 0.30*s, y - 0.25*s, x + 0.15*s, y - 0.35*s, x + 0.02*s, y - 0.62*s,
            x + 0.28*s, y - 0.42*s, x + 0.05*s, y - 0.22*s, x + 0.16*s, y - 0.02*s,
            x + 0.06*s, y + 0.04*s, x - 0.04*s, y + 0.03*s, x - 0.12*s, y)
        out.append('<path d="{}" fill="#ffffff" fill-opacity="0.8"/>'.format(d))
    return '\n'.join(out)


def svg(body, w, h, title):
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" width="{}" height="{}">'
            '<title>{}</title>{}</svg>').format(w, h, w, h, title, body)


if __name__ == '__main__':
    import sys
    out = sys.argv[1]
    def icon(bg, steam):
        return ('<rect x="10" y="10" width="300" height="300" rx="66" fill="{}"/>'.format(bg)
                + spring(160, 168, 100, steam=steam, runoff=False))
    open(out + '/1_mark.svg', 'w').write(svg(spring(200, 170, 130, steam=False, runoff=False), 400, 340, 'mark'))
    open(out + '/2_icon_dark.svg', 'w').write(svg(icon('#101736', False), 320, 320, 'icon dark'))
    open(out + '/3_icon_steam.svg', 'w').write(svg(icon('#101736', True), 320, 320, 'icon steam'))
    lock = spring(95, 95, 62, steam=False, runoff=False) + (
        '<text x="200" y="118" font-family="Avenir Next, Helvetica Neue, Arial" font-weight="700" '
        'font-size="68" fill="#141a33">Prismatic</text>')
    open(out + '/4_lockup.svg', 'w').write(svg(lock, 560, 190, 'lockup'))
    lockd = ('<rect width="560" height="190" rx="24" fill="#101736"/>' + spring(95, 95, 62, steam=False, runoff=False)
             + '<text x="200" y="118" font-family="Avenir Next, Helvetica Neue, Arial" font-weight="700" '
               'font-size="68" fill="#ffffff">Prismatic</text>')
    open(out + '/5_lockup_dark.svg', 'w').write(svg(lockd, 560, 190, 'lockup dark'))
