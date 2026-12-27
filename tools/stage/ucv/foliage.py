"""Step: the foliage atlas of the UCV stage -> work/tex/u_follaje_base.webp (RGBA, alpha tested) + work/follaje.json.

Everything is drawn here (PIL + numpy):
    mango_a / mango_b   twig ends of a mango: whorls of long hanging leaves (b has a flush of bronze new leaves)
    saman_a / saman_b   the fine bipinnate leaves of a saman
    palma               one frond of a royal palm, base at the bottom of the cell
    mata_a              a clump of long arching leaves (planters)
    mata_b              a low shrub with clusters of small red flowers (planters, the island of the pump jacks)
    borde               loose shoots of a clipped hedge (the fringe that breaks its straight top)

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
    mango_a=(0, 0, 384, 384), mango_b=(384, 0, 768, 384),
    saman_a=(0, 384, 384, 768), saman_b=(384, 384, 768, 768),
    palma=(768, 0, 1024, 1024),
    mata_a=(0, 768, 256, 1024), mata_b=(256, 768, 512, 1024), borde=(512, 768, 768, 1024),
)
# real size of what a cell shows (metres): the builders scale their cards from it
SIZE = dict(mango_a=(1.5, 1.5), mango_b=(1.5, 1.5), saman_a=(1.9, 1.9), saman_b=(1.9, 1.9), palma=(1.0, 4.0), mata_a=(0.8, 0.8), mata_b=(0.8, 0.8), borde=(1.0, 1.0))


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

    # ------------------------------------------------------------------ mango: whorls of long leaves at the twig ends
    MANGO = (44, 86, 34); MANGO_D = (26, 56, 24); BRONZE = (122, 80, 50); NEW = (104, 126, 50)
    for name, flush in (("mango_a", 0.0), ("mango_b", 0.26)):
        w, h = cell(name)
        m = 0.085 * w
        tips = []
        for i in range(400):                                              # twig ends spread over an irregular blob
            a = rng.uniform(0, 2 * math.pi); r = math.sqrt(rng.uniform(0, 1)) * (0.80 + 0.2 * math.sin(3 * a + (2.0 if flush else 0.3)))
            x = w / 2 + math.cos(a) * r * (w / 2 - m) * 0.82; y = h / 2 + math.sin(a) * r * (h / 2 - m) * 0.82
            if all((x - tx) ** 2 + (y - ty) ** 2 > (0.088 * w) ** 2 for tx, ty in tips):
                tips.append((x, y))
        # dark leaves deep in the crown first
        for i in range(330):
            x, y = rng.uniform(m, w - m), rng.uniform(m, h - m)
            if ((x - w / 2) / (w / 2 - m)) ** 2 + ((y - h / 2) / (h / 2 - m)) ** 2 > 0.80:
                continue
            leaf((x, y), rng.uniform(0, 2 * math.pi), rng.uniform(0.11, 0.16) * w, rng.uniform(0.020, 0.027) * w, tone(MANGO_D, rng.uniform(0.7, 1.0)), rng.uniform(-0.5, 0.5))
        order = sorted(tips, key=lambda t: t[1])                          # upper whorls first, the lower ones overlap them
        for (x, y) in order:
            is_new = rng.random() < flush
            n = int(rng.integers(9, 14))
            a0 = rng.uniform(0, 2 * math.pi)
            ls = []
            for k in range(n):
                a = a0 + 2 * math.pi * k / n + rng.normal(0, 0.12)
                droop = 0.35 * math.cos(a - math.pi / 2)                  # leaves that point down hang longer
                Lf = rng.uniform(0.12, 0.165) * w * (1.0 + droop * 0.5)
                ls.append((math.sin(a), a, Lf))
            for _, a, Lf in sorted(ls):
                if is_new:
                    col = tone(BRONZE if rng.random() < 0.7 else NEW, rng.uniform(0.85, 1.15))
                else:
                    col = tone(MANGO, rng.uniform(0.78, 1.25))
                leaf((x, y), a, Lf, rng.uniform(0.019, 0.026) * w, col, rng.uniform(-0.35, 0.35) + 0.25 * math.cos(a))
            st["d"].ellipse([x - 2 * SS, y - 2 * SS, x + 2 * SS, y + 2 * SS], fill=(70, 78, 40, 255))
        done()
    # ------------------------------------------------------------------ saman: feathery bipinnate leaves
    SAM = (72, 118, 40); SAM_D = (40, 74, 28)
    for name, seed in (("saman_a", 1), ("saman_b", 2)):
        w, h = cell(name)
        d = st["d"]
        m = 0.07 * w
        r2 = np.random.default_rng(100 + seed)

        def pinna(p0, ang, Lp, col, lw):
            n = max(5, int(Lp / (lw * 0.95)))
            for k in range(n):
                t = (k + 0.6) / n
                cx = p0[0] + math.cos(ang) * Lp * t; cy = p0[1] + math.sin(ang) * Lp * t
                ww = lw * (0.55 + 0.75 * t)                                # the leaflets grow toward the tip of the pinna
                for sgn in (-1, 1):
                    a2 = ang + sgn * 1.15
                    q = leaf_poly((cx, cy), a2, ww * 1.65, ww * 0.52, n=4, tip=1.0)
                    c = tuple(int(np.clip(v * r2.uniform(0.9, 1.12), 0, 255)) for v in col[:3]) + (255,)
                    d.polygon(q, fill=c)
            d.line([p0, (p0[0] + math.cos(ang) * Lp, p0[1] + math.sin(ang) * Lp)], fill=(66, 84, 38, 255), width=max(1, SS))

        def compound(p0, ang, Lr, col):
            npair = int(r2.integers(3, 6))
            lw = 0.0105 * w
            for k in range(npair):
                t = (k + 1) / npair
                c0 = (p0[0] + math.cos(ang) * Lr * t, p0[1] + math.sin(ang) * Lr * t)
                Lp = Lr * (0.42 + 0.3 * t) * r2.uniform(0.85, 1.1)
                for sgn in (-1, 1):
                    pinna(c0, ang + sgn * r2.uniform(0.75, 1.0), Lp, col, lw)
            d.line([p0, (p0[0] + math.cos(ang) * Lr, p0[1] + math.sin(ang) * Lr)], fill=(70, 70, 40, 255), width=max(2, int(1.5 * SS)))

        cx0, cy0 = w / 2, h / 2
        for layer, (col0, cnt, vv) in enumerate(((SAM_D, 110, (0.65, 0.95)), (SAM, 84, (0.8, 1.25)))):
            for i in range(cnt):
                a = r2.uniform(0, 2 * math.pi); r = math.sqrt(r2.uniform(0, 1)) * (0.84 + 0.16 * math.sin(4 * a + seed))
                x = cx0 + math.cos(a) * r * (w / 2 - m) * 0.74; y = cy0 + math.sin(a) * r * (h / 2 - m) * 0.74
                ang = r2.uniform(0, 2 * math.pi)
                Lr = r2.uniform(0.10, 0.15) * w
                # keep the whole leaf inside the cell
                ex, ey = x + math.cos(ang) * Lr * 1.5, y + math.sin(ang) * Lr * 1.5
                if not (m < ex < w - m and m < ey < h - m):
                    continue
                compound((x, y), ang, Lr, tone(col0, r2.uniform(*vv), 5))
        done()
    # ------------------------------------------------------------------ royal palm frond (base at the bottom, tip at the top)
    w, h = cell("palma")
    d = st["d"]
    PAL = (58, 108, 36); PAL_D = (38, 78, 28)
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
    # ------------------------------------------------------------------ low shrub with heads of small red flowers
    w, h = cell("mata_b")
    d = st["d"]
    bx, by = w / 2, h - 5 * SS
    tips = []
    for i in range(11):
        f = (i + 0.5) / 11
        ang = -math.pi * (0.14 + 0.72 * f) + rng.normal(0, 0.05)
        Lb = rng.uniform(0.5, 0.84) * h * (0.72 + 0.28 * math.sin(math.pi * f))
        tip = (bx + math.cos(ang) * Lb * 0.56, by + math.sin(ang) * Lb)
        d.line([(bx, by), tip], fill=(60, 72, 34, 255), width=int(2.5 * SS))
        tips.append(tip)
        for k in range(13):
            t = rng.uniform(0.2, 1.0)
            px = bx + (tip[0] - bx) * t + rng.normal(0, 0.035 * w); py = by + (tip[1] - by) * t + rng.normal(0, 0.03 * h)
            px = float(np.clip(px, 0.09 * w, 0.91 * w)); py = float(np.clip(py, 0.09 * h, 0.95 * h))
            leaf((px, py), rng.uniform(0, 2 * math.pi), rng.uniform(0.085, 0.12) * w, rng.uniform(0.026, 0.034) * w, tone((40, 88, 36), rng.uniform(0.75, 1.25)), rng.uniform(-0.3, 0.3), tip=1.0)
    for tip in tips:
        if rng.random() < 0.75:
            for k in range(16):
                px = float(np.clip(tip[0] + rng.normal(0, 0.03 * w), 0.06 * w, 0.94 * w)); py = float(np.clip(tip[1] + rng.normal(0, 0.024 * h), 0.06 * h, 0.94 * h))
                r = rng.uniform(0.011, 0.016) * w
                d.ellipse([px - r, py - r, px + r, py + r], fill=(int(rng.uniform(196, 236)), int(rng.uniform(30, 62)), int(rng.uniform(22, 44)), 255))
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
