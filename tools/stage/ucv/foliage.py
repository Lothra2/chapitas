"""Step: the foliage atlas of the UCV stage -> work/tex/u_follaje_base.webp (RGBA, alpha tested) + work/follaje.json.

Everything is drawn here (PIL + numpy).  The cells of the trees are sprays: a twig that enters at the middle of the bottom edge, so the
builder can grow them out of real branches (arboles.py).
    ramo_saman          fine bipinnate leaves of a saman
    ramo_mango          whorls of long hanging leaves
    flor                a bare twig loaded with trumpet flowers, almost white: the vertex colour makes it an araguaney or an apamate
    ramo_seto           small leaves of a clipped hedge
    ixora               twig of glossy leaves with one ball of small red flowers
    monte               tuft of weeds
    hojarasca, petalos  fallen leaves and fallen petals seen from above (petals almost white, as `flor`)
    palma               one frond of a royal palm, base at the bottom of the cell
    mata_a              a clump of long arching leaves (planters)
    borde               loose shoots of a clipped hedge

    python3 foliage.py            writes the atlas and previews/follaje_sheet.jpg
"""
import cfg
from cfg import *
import math
import numpy as np, cv2
from PIL import Image, ImageDraw
from scipy import ndimage

SS = 2
W, H = 1024, 1024
CELLS = dict(
    ramo_saman=(0, 0, 384, 384), ramo_mango=(384, 0, 768, 384),
    flor=(0, 384, 384, 768), ramo_seto=(384, 384, 576, 576), ixora=(576, 384, 768, 576), monte=(384, 576, 576, 768), hojarasca=(576, 576, 768, 768),
    palma=(768, 0, 1024, 1024),
    mata_a=(0, 768, 256, 1024), petalos=(256, 768, 512, 1024), borde=(512, 768, 768, 1024),
)
# real size of what a cell shows (metres): the builders scale their cards from it
SIZE = dict(ramo_saman=(1.6, 1.6), ramo_mango=(1.4, 1.4), flor=(1.3, 1.3), ramo_seto=(0.36, 0.36), ixora=(0.42, 0.42), monte=(0.55, 0.55),
            hojarasca=(1.3, 1.3), petalos=(1.5, 1.5), palma=(1.0, 4.0), mata_a=(0.8, 0.8), borde=(1.0, 1.0))


def leaf_poly(base, ang, length, width, n=7, bend=0.0, tip=1.08):
    L, R = [], []
    for i in range(n + 1):
        t = i / n
        a = ang + bend * t
        cx = base[0] + math.cos(ang + bend * t * 0.5) * length * t
        cy = base[1] + math.sin(ang + bend * t * 0.5) * length * t
        hw = width * (math.sin(math.pi * min(1.0, t * tip)) ** 0.75) * (1 - 0.35 * t)
        nx, ny = -math.sin(a), math.cos(a)
        L.append((cx + nx * hw, cy + ny * hw)); R.append((cx - nx * hw, cy - ny * hw))
    return L + R[::-1]


def make():
    im = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    rng = np.random.default_rng(2004)
    st = {}

    def cell(name):
        x0, y0, x1, y1 = [v * SS for v in CELLS[name]]
        c = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
        st["im"], st["d"], st["o"] = c, ImageDraw.Draw(c), (x0, y0)
        return x1 - x0, y1 - y0

    def done():
        im.paste(st["im"], st["o"])

    def tone(base, v=1.0, jit=6.0):
        g = np.asarray(base, float) * v + rng.normal(0, jit, 3)
        return tuple(int(np.clip(c, 0, 255)) for c in g) + (255,)

    def leaf(base, ang, length, width, col, bend=0.0, rib=0.76, tip=1.08, n=7):
        d = st["d"]
        p = leaf_poly(base, ang, length, width, n=n, bend=bend, tip=tip)
        d.polygon(p, fill=col)
        if rib:
            k = len(p) // 2
            mid = [((p[i][0] + p[-1 - i][0]) / 2, (p[i][1] + p[-1 - i][1]) / 2) for i in range(k)]
            c2 = tuple(int(min(255, c * rib)) for c in col[:3]) + (255,)
            d.line(mid, fill=c2, width=max(1, int(SS * 0.8)))
            # one half of the blade a little lighter: the leaf is folded along the rib
            hl = [p[i] for i in range(k)] + mid[::-1]
            d.polygon(hl, fill=tuple(int(min(255, c * 1.13 + 4)) for c in col[:3]) + (255,))
            d.line(mid, fill=c2, width=max(1, int(SS * 0.8)))

    def twig(p, a, L, n, k, shake=0.06):
        """Points of a twig that starts at p with angle a (image angles, -pi/2 = up) and bends k in all."""
        P = [p]
        for i in range(n):
            a += k / n + rng.normal(0, shake)
            p = (p[0] + math.cos(a) * L / n, p[1] + math.sin(a) * L / n)
            P.append(p)
        return P, a

    def inside(P, w, h, m=0.03):
        return [(min(max(x, m * w), (1 - m) * w), min(max(y, m * h), h - 1)) for x, y in P]

    # ------------------------------------------------------------------ saman: flat sprays of fine leaflets, air between the twigs
    SAM, SAM_D, SAM_N = (104, 138, 52), (62, 92, 34), (150, 160, 66)
    w, h = cell("ramo_saman")
    d = st["d"]

    def pinna(p0, ang, Lp, lw, col):
        """A rachis with its two rows of leaflets."""
        m = max(4, int(Lp / (lw * 1.12)))
        for k in range(m):
            t = (k + 0.7) / m
            x, y = p0[0] + math.cos(ang) * Lp * t, p0[1] + math.sin(ang) * Lp * t
            for sg in (-1, 1):
                if rng.random() < 0.06:
                    continue
                d.polygon(leaf_poly((x, y), ang + sg * rng.uniform(0.95, 1.25), lw * rng.uniform(1.5, 1.9) * (0.7 + 0.5 * t), lw * 0.50, n=4, tip=1.0), fill=tone(col, rng.uniform(0.78, 1.22), 4))

    P, a = twig((w / 2, h - 2), -math.pi / 2 + 0.03, h * 0.80, 12, 0.14, 0.05)
    d.line(P, fill=(92, 78, 56, 255), width=int(2.8 * SS))
    for i in range(2, 13):
        ang = math.atan2(P[min(i + 1, 12)][1] - P[i - 1][1], P[min(i + 1, 12)][0] - P[i - 1][0])
        for sg in (-1, 1):
            L = w * (0.30 * math.sin(math.pi * min(1.0, 0.18 + 0.78 * i / 12)) + 0.07) * rng.uniform(0.74, 1.10)
            Q, qa = twig(P[i], ang + sg * rng.uniform(0.62, 1.05), L, 6, -sg * rng.uniform(0.0, 0.5), 0.06)
            Q = inside(Q, w, h)
            d.line(Q, fill=(96, 90, 52, 255), width=max(1, int(1.2 * SS)))
            for k in range(1, 7):                                          # pairs of pinnae along the leaf
                qq = math.atan2(Q[k][1] - Q[k - 1][1], Q[k][0] - Q[k - 1][0])
                q = rng.random()
                col = SAM_N if q < 0.14 else (SAM_D if q < 0.42 else SAM)
                Lp = 0.082 * w * (0.7 + 0.5 * k / 6) * rng.uniform(0.85, 1.15)
                for s2 in (-1, 1):
                    pinna(Q[k], qq + s2 * rng.uniform(0.85, 1.15), Lp, 0.0122 * w, col)
            pinna(Q[-1], qa, 0.075 * w, 0.0122 * w, SAM)
    pinna(P[-1], a, 0.10 * h, 0.0122 * w, SAM)
    done()

    # ------------------------------------------------------------------ mango: whorls of long leaves along a short twig
    MANGO, MANGO_D, BRONZE = (62, 96, 42), (34, 62, 28), (118, 100, 50)
    w, h = cell("ramo_mango")
    d = st["d"]
    P, a = twig((w / 2, h - 2), -math.pi / 2, h * 0.70, 10, 0.18, 0.05)
    tips = [(P[-1], 1.0)]
    for i in range(2, 10):
        sg = 1 if i % 2 else -1
        Q, _ = twig(P[i], -math.pi / 2 + sg * rng.uniform(0.6, 1.15), w * rng.uniform(0.20, 0.36), 5, -sg * 0.5)
        Q = inside(Q, w, h, 0.10)
        d.line(Q, fill=(86, 76, 52, 255), width=int(1.7 * SS))
        tips.append((Q[-1], rng.uniform(0.8, 1.05)))
        if i % 3 == 0:
            tips.append((Q[2], 0.8))
    d.line(P, fill=(84, 72, 50, 255), width=int(2.6 * SS))
    for (x, y), sc in sorted(tips, key=lambda t: t[0][1]):
        n = int(rng.integers(10, 15)); a0 = rng.uniform(0, 6.28)
        new = rng.random() < 0.10
        for k in range(n):
            a = a0 + 2 * math.pi * k / n + rng.normal(0, 0.14)
            Lf = 0.170 * w * sc * rng.uniform(0.80, 1.12) * (1 + 0.25 * math.sin(a))          # those that point down hang longer
            col = tone(BRONZE if new and rng.random() < 0.6 else (MANGO_D if rng.random() < 0.36 else MANGO), rng.uniform(0.75, 1.28), 5)
            ex, ey = x + math.cos(a) * Lf, y + math.sin(a) * Lf
            if not (4 < ex < w - 4 and 4 < ey < h - 2):
                Lf *= 0.6
            leaf((x, y), a, Lf, rng.uniform(0.019, 0.025) * w, col, 0.35 * math.cos(a) + rng.uniform(-0.2, 0.2), rib=0.78)
    done()

    # ------------------------------------------------------------------ a leafless twig in full bloom
    w, h = cell("flor")
    d = st["d"]
    P, a = twig((w / 2, h - 2), -math.pi / 2, h * 0.74, 10, -0.20, 0.07)
    tips = [(P[-1], 1.0), (P[7], 0.8)]
    for i in range(2, 10):
        sg = 1 if i % 2 else -1
        Q, _ = twig(P[i], -math.pi / 2 + sg * rng.uniform(0.5, 1.1), w * rng.uniform(0.18, 0.36), 5, -sg * 0.4, 0.09)
        Q = inside(Q, w, h, 0.10)
        d.line(Q, fill=(124, 108, 92, 255), width=int(1.8 * SS))
        tips.append((Q[-1], rng.uniform(0.8, 1.1)))
        if rng.random() < 0.7:
            tips.append((Q[3], rng.uniform(0.6, 0.85)))
        if rng.random() < 0.5:
            R, _ = twig(Q[3], -math.pi / 2 - sg * 0.3, w * 0.12, 3, 0.0)
            R = inside(R, w, h, 0.09)
            d.line(R, fill=(124, 108, 92, 255), width=int(1.3 * SS))
            tips.append((R[-1], 0.75))
    d.line(P, fill=(116, 100, 84, 255), width=int(2.8 * SS))
    for (x, y), sc in tips:                                                # a ball of trumpets: dark throats inside, ruffled lobes outside
        R = 0.072 * w * sc
        for k in range(int(30 * sc)):
            a = rng.uniform(0, 6.28); r = R * math.sqrt(rng.uniform(0, 1))
            cx, cy = x + math.cos(a) * r, y + math.sin(a) * r * 0.92
            v = 0.74 + 0.30 * (1 - (cy - (y - R)) / (2 * R)) + rng.uniform(-0.10, 0.08)              # lit from above
            c0 = np.clip(np.array([252, 250, 244]) * v, 0, 255)
            rr = 0.0225 * w * rng.uniform(0.8, 1.2)
            for m in range(5):
                b = a + 2 * math.pi * m / 5 + rng.normal(0, 0.2)
                q = (cx + math.cos(b) * rr * 0.62, cy + math.sin(b) * rr * 0.62)
                rl = rr * 0.56
                d.ellipse([q[0] - rl, q[1] - rl, q[0] + rl, q[1] + rl], fill=tuple(int(np.clip(x_ * rng.uniform(0.93, 1.05), 0, 255)) for x_ in c0) + (255,))
            rl = rr * 0.30
            d.ellipse([cx - rl, cy - rl, cx + rl, cy + rl], fill=tuple(int(x_ * 0.72) for x_ in c0) + (255,))
    done()

    # ------------------------------------------------------------------ hedge: a dense sprig of small leaves
    w, h = cell("ramo_seto")
    d = st["d"]
    for j, (a0, L0) in enumerate(((-math.pi / 2, 0.86), (-math.pi / 2 - 0.50, 0.68), (-math.pi / 2 + 0.50, 0.70), (-math.pi / 2 - 0.95, 0.42), (-math.pi / 2 + 0.95, 0.40))):
        P, a = twig((w / 2, h - 2), a0, h * L0, 9, rng.uniform(-0.2, 0.2), 0.05)
        P = inside(P, w, h, 0.07)
        d.line(P, fill=(96, 88, 50, 255), width=int(1.6 * SS))
        for i in range(1, 10):
            for sg in (-1, 1):
                q = i / 9
                col = (124, 156, 58) if q > 0.72 else ((74, 112, 42) if rng.random() < 0.7 else (50, 82, 32))
                leaf(P[i], a0 + sg * rng.uniform(0.5, 1.2), 0.155 * w * rng.uniform(0.75, 1.15) * (1.05 - 0.35 * q), 0.046 * w * (1.05 - 0.3 * q), tone(col, rng.uniform(0.78, 1.22), 5), sg * rng.uniform(-0.2, 0.3), rib=0.82, n=6)
        leaf(P[-1], a, 0.12 * w, 0.036 * w, tone((140, 170, 66), 1.0), n=6)
    done()

    # ------------------------------------------------------------------ ixora: glossy leaves and a ball of small flowers
    w, h = cell("ixora")
    d = st["d"]
    for j, (a0, L0, fl) in enumerate(((-math.pi / 2 - 0.75, 0.52, 0), (-math.pi / 2 + 0.66, 0.58, 1), (-math.pi / 2 - 0.12, 0.76, 1), (-math.pi / 2 + 1.05, 0.36, 0), (-math.pi / 2 - 1.05, 0.38, 1))):
        P, a = twig((w / 2, h - 2), a0, h * L0, 7, rng.uniform(-0.2, 0.2), 0.05)
        P = inside(P, w, h, 0.09)
        d.line(P, fill=(84, 78, 44, 255), width=int(1.8 * SS))
        for i in range(1, 8):
            for sg in (-1, 1):
                leaf(P[i], a0 + sg * rng.uniform(0.6, 1.25), 0.20 * w * rng.uniform(0.8, 1.15), 0.052 * w, tone((52, 98, 40) if rng.random() < 0.7 else (84, 124, 48), rng.uniform(0.72, 1.22), 5), sg * rng.uniform(-0.2, 0.3), rib=0.8, n=6)
        if fl:
            x, y = P[-1]
            for k in range(46):
                b = rng.uniform(0, 6.28); r = 0.115 * w * math.sqrt(rng.uniform(0, 1))
                px, py = float(np.clip(x + math.cos(b) * r, 0.03 * w, 0.97 * w)), float(np.clip(y + math.sin(b) * r * 0.85, 0.03 * h, 0.97 * h))
                v = 0.72 + 0.36 * (1 - (py - (y - 0.115 * w)) / (0.23 * w))
                rl = 0.017 * w
                d.ellipse([px - rl, py - rl, px + rl, py + rl], fill=(int(np.clip(226 * v, 0, 255)), int(np.clip(rng.uniform(58, 96) * v, 0, 255)), int(np.clip(rng.uniform(30, 50) * v, 0, 255)), 255))
    done()

    # ------------------------------------------------------------------ weeds
    w, h = cell("monte")
    d = st["d"]
    for i in range(74):
        x = w * float(np.clip(0.5 + rng.normal(0, 0.11), 0.24, 0.76)); a = -math.pi / 2 + (x / w - 0.5) * 1.9 + rng.normal(0, 0.16)
        q = leaf_poly((x, h - 2), a, h * rng.uniform(0.40, 0.90) * (1 - 0.9 * abs(x / w - 0.5)), 0.011 * w, n=6, bend=rng.uniform(-0.4, 0.4), tip=1.0)
        d.polygon(q, fill=tone((112, 134, 50) if rng.random() < 0.7 else (164, 148, 84), rng.uniform(0.65, 1.2)))
    done()

    # ------------------------------------------------------------------ fallen leaves, fallen petals
    w, h = cell("hojarasca")
    d = st["d"]
    for i in range(250):
        x = w * float(np.clip(0.5 + rng.normal(0, 0.18), 0.05, 0.95)); y = h * float(np.clip(0.5 + rng.normal(0, 0.18), 0.05, 0.95))
        col = ((150, 108, 48), (124, 84, 40), (96, 68, 40), (150, 138, 62), (96, 104, 48))[int(rng.integers(0, 5))]
        d.polygon(leaf_poly((x, y), rng.uniform(0, 6.28), 0.046 * w * rng.uniform(0.6, 1.25), 0.013 * w * rng.uniform(0.8, 1.3), n=5, bend=rng.uniform(-0.6, 0.6), tip=1.0), fill=tone(col, rng.uniform(0.65, 1.25)))
    done()
    w, h = cell("petalos")
    d = st["d"]
    for i in range(520):
        x = w * float(np.clip(0.5 + rng.normal(0, 0.19), 0.03, 0.97)); y = h * float(np.clip(0.5 + rng.normal(0, 0.19), 0.03, 0.97))
        v = rng.uniform(0.72, 1.0); rr = 0.0115 * w * rng.uniform(0.7, 1.3); b0 = rng.uniform(0, 6.28)
        for m in range(3):
            b = b0 + m * 1.1
            q = (x + math.cos(b) * rr * 0.7, y + math.sin(b) * rr * 0.7)
            d.ellipse([q[0] - rr * 0.6, q[1] - rr * 0.6, q[0] + rr * 0.6, q[1] + rr * 0.6], fill=(int(250 * v), int(248 * v), int(240 * v), 255))
    done()
    # ------------------------------------------------------------------ royal palm frond (base at the bottom, tip at the top)
    w, h = cell("palma")
    d = st["d"]
    PAL = (86, 132, 50); PAL_D = (56, 98, 36)
    x0 = w / 2
    y_base, y_tip = h - 6 * SS, 0.035 * h
    Lr = y_base - y_tip
    nl = 78
    for layer in (0, 1):
        for k in range(nl):
            t = (k + 0.5) / nl
            y = y_base - Lr * (0.06 + 0.94 * t)
            # leaflets: long in the middle of the frond, short at both ends; they point up and outward
            Ll = (0.47 * w) * (0.42 + 0.58 * math.sin(math.pi * min(1.0, 0.12 + t * 0.94)) ** 0.8) * (1.0 - 0.45 * t ** 3)
            for sgn in (-1, 1):
                if (k + (sgn > 0)) % 2 != layer:
                    continue
                a = -math.pi / 2 + sgn * (1.02 - 0.50 * t) + rng.normal(0, 0.05)
                col = tone(PAL_D if layer == 0 else PAL, rng.uniform(0.82, 1.2), 5)
                leaf((x0, y), a, Ll * rng.uniform(0.88, 1.05), 0.019 * w * (1.0 - 0.35 * t), col, bend=sgn * rng.uniform(0.05, 0.3), rib=0.8, tip=1.0, n=6)
    d.line([(x0, y_base), (x0, y_tip)], fill=(92, 112, 50, 255), width=int(3.2 * SS))
    d.line([(x0, y_base), (x0, y_base - Lr * 0.45)], fill=(104, 118, 58, 255), width=int(5.0 * SS))
    done()
    # ------------------------------------------------------------------ clump of long arching leaves
    w, h = cell("mata_a")
    bx, by = w / 2, h - 5 * SS
    n = 21
    for i in rng.permutation(n):
        f = (i + 0.5) / n
        ang = -math.pi * (0.16 + 0.68 * f)
        Lf = rng.uniform(0.62, 0.92) * h * (0.55 + 0.45 * math.sin(math.pi * f))
        leaf((bx + (f - 0.5) * 0.14 * w, by), ang, Lf, rng.uniform(0.032, 0.046) * w, tone((64, 116, 44), rng.uniform(0.7, 1.2)), (f - 0.5) * 1.3, rib=0.8)
    done()
    # ------------------------------------------------------------------ loose shoots of a hedge (base along the bottom)
    w, h = cell("borde")
    d = st["d"]
    for i in range(46):
        bx = rng.uniform(0.05, 0.95) * w
        hh = rng.uniform(0.18, 0.62) * h * (1.0 if rng.random() < 0.3 else 0.55)
        top = (bx + rng.normal(0, 0.03 * w), h - 3 * SS - hh)
        d.line([(bx, h - 2 * SS), top], fill=(58, 70, 34, 255), width=int(1.6 * SS))
        nlv = int(hh / (0.035 * h)) + 3
        for k in range(nlv):
            t = (k + 0.5) / nlv
            px = bx + (top[0] - bx) * t; py = (h - 2 * SS) + (top[1] - (h - 2 * SS)) * t
            a = -math.pi / 2 + (1 if k % 2 else -1) * rng.uniform(0.6, 1.2)
            leaf((px, py), a, rng.uniform(0.05, 0.075) * w, rng.uniform(0.016, 0.022) * w, tone((36, 84, 30), rng.uniform(0.75, 1.3)), rng.uniform(-0.3, 0.3), tip=1.0, n=5)
    # a dense strip at the very bottom so the card joins the solid hedge under it
    for i in range(160):
        px = rng.uniform(0.03, 0.97) * w; py = h - rng.uniform(0.0, 0.11) * h
        leaf((px, py), rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.07) * w, rng.uniform(0.016, 0.022) * w, tone((32, 76, 28), rng.uniform(0.7, 1.25)), 0.0, tip=1.0, n=5)
    done()

    a = np.asarray(im, np.float32) / 255.0
    # soft shading so that a cluster is not a flat cut-out
    n1 = cv2.resize(np.random.default_rng(5).random((H // 20 + 2, W // 20 + 2)).astype(np.float32), (W * SS, H * SS), interpolation=cv2.INTER_CUBIC)
    a[..., :3] *= (0.80 + 0.36 * n1)[..., None]
    a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    al = a[..., 3]
    rgbp = a[..., :3] / np.maximum(al, 1e-3)[..., None]                    # un-premultiply what the area filter mixed with nothing
    idx = ndimage.distance_transform_edt(al < 0.35, return_distances=False, return_indices=True)
    rgb = np.clip(rgbp[idx[0], idx[1]], 0, 1)
    u8 = (np.dstack([rgb, np.clip(al, 0, 1)]) * 255 + 0.5).astype(np.uint8)
    dst = os.path.join(WORK, "tex", "u_follaje_base.webp"); tmp = dst + ".tmp.webp"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    Image.fromarray(u8, "RGBA").save(tmp, "WEBP", quality=86, method=6, exact=True)
    os.replace(tmp, dst)
    cells = {k: dict(uv=[round(v[0] / W, 5), round(1 - v[3] / H, 5), round(v[2] / W, 5), round(1 - v[1] / H, 5)], size=list(SIZE[k])) for k, v in CELLS.items()}
    cov = {k: round(float((al[v[1]:v[3], v[0]:v[2]] > 0.4).mean()), 3) for k, v in CELLS.items()}
    lin = srgb_eotf(u8[..., :3].astype(np.float32) / 255.0)
    alb = {k: [round(float(x), 3) for x in lin[v[1]:v[3], v[0]:v[2]][al[v[1]:v[3], v[0]:v[2]] > 0.4].mean(0)] for k, v in CELLS.items()}
    save_json(os.path.join(WORK, "follaje.json"), dict(size=[W, H], cells=cells, coverage=cov, albedo=alb))
    bg = np.full((H, W, 3), (0.62, 0.70, 0.82), np.float32)
    f = u8.astype(np.float32) / 255
    m = (f[..., 3:] > 0.4).astype(np.float32)
    pv = f[..., :3] * m + bg * (1 - m)
    cv2.imwrite(os.path.join(PREV, "follaje_sheet.jpg"), (pv[:, :, ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("u_follaje atlas %dx%d, %d bytes; coverage %s; albedo %s" % (W, H, os.path.getsize(dst), cov, alb))


if __name__ == "__main__":
    make()
