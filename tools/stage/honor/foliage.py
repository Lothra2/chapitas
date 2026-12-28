"""Step: the foliage atlas of the Cancha de Honor stage -> work/tex/h_follaje_base.webp (RGBA, alpha tested) + work/follaje.json.

Everything is drawn here (PIL + numpy).  The cells of the trees are sprays: a twig that enters at the middle of the bottom edge, so the
builder can grow them out of real branches (arboles.py).
    pluma_a, pluma_b   feathery leaves of the old trees around the court (small leaflets on side twigs), b younger and yellower
    hoja_a             broad leaves in bunches (almond tree)
    seco               a twig that lost most of its leaves
    areca              one frond of an areca palm
    monte              tuft of long weeds
    hojarasca          fallen leaves seen from above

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
CELLS = dict(pluma_a=(0, 0, 400, 400), pluma_b=(400, 0, 800, 400), hoja_a=(0, 400, 400, 800), seco=(400, 400, 800, 800),
             areca=(800, 0, 1024, 800), monte=(0, 800, 300, 1024), hojarasca=(300, 800, 700, 1024))
SIZE = dict(pluma_a=(1.7, 1.7), pluma_b=(1.7, 1.7), hoja_a=(1.6, 1.6), seco=(1.7, 1.7), areca=(0.75, 2.4), monte=(0.7, 0.52), hojarasca=(1.6, 0.9))


def hoja(base, ang, L, w, n=5, bend=0.0, tip=1.0):
    A, B = [], []
    for i in range(n + 1):
        t = i / n
        a = ang + bend * t
        cx = base[0] + math.cos(ang + bend * t * 0.5) * L * t; cy = base[1] + math.sin(ang + bend * t * 0.5) * L * t
        hw = w * (math.sin(math.pi * min(1.0, 0.06 + t * tip * 0.94)) ** 0.75) * (1 - 0.30 * t)
        nx, ny = -math.sin(a), math.cos(a)
        A.append((cx + nx * hw, cy + ny * hw)); B.append((cx - nx * hw, cy - ny * hw))
    return A + B[::-1]


def make():
    im = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    rng = np.random.default_rng(1951)

    def tono(c, v=1.0, j=7.0):
        return tuple(int(np.clip(x, 0, 255)) for x in np.asarray(c, float) * v + rng.normal(0, j, 3)) + (255,)

    def celda(name):
        x0, y0, x1, y1 = [v * SS for v in CELLS[name]]
        c = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
        return c, ImageDraw.Draw(c), (x0, y0), x1 - x0, y1 - y0

    def curva(p, a, L, n, k, tiembla=0.06):
        """Points of a twig that starts at p with angle a (image angles, -pi/2 = up) and bends k in all."""
        P = [p]
        for i in range(n):
            a += k / n + rng.normal(0, tiembla)
            p = (p[0] + math.cos(a) * L / n, p[1] + math.sin(a) * L / n)
            P.append(p)
        return P, a

    def pluma(d, w, base, joven, ralo=0.16):
        """A side twig with its two rows of leaflets; some of them already fell."""
        VERDE, VERDE_D, ORO, NARANJA = (98, 126, 42), (50, 76, 28), (158, 146, 48), (176, 112, 38)
        P, a = base
        n = len(P) - 1
        largo = sum(math.dist(P[i], P[i + 1]) for i in range(n))
        d.line(P, fill=(78, 66, 44, 255), width=max(1, int(1.3 * SS)))
        m = max(5, int(largo / (0.0205 * w)))
        for k in range(m):
            t = (k + 0.5) / m * n
            i = min(n - 1, int(t)); f = t - i
            x = P[i][0] + (P[i + 1][0] - P[i][0]) * f; y = P[i][1] + (P[i + 1][1] - P[i][1]) * f
            ang = math.atan2(P[i + 1][1] - P[i][1], P[i + 1][0] - P[i][0])
            tam = 0.054 * w * (0.65 + 0.55 * math.sin(math.pi * min(1, (k + 1.5) / m)))
            for s in (-1, 1):
                if rng.random() < ralo:
                    continue
                q = rng.random()
                col = (NARANJA if q < 0.30 * joven else ORO) if q < joven else (VERDE if rng.random() < 0.70 else VERDE_D)
                d.polygon(hoja((x, y), ang + s * rng.uniform(0.7, 1.2), tam * rng.uniform(0.75, 1.15), 0.0115 * w * rng.uniform(0.85, 1.2), n=4), fill=tono(col, rng.uniform(0.70, 1.30)))

    # sprays: a crooked main twig, side twigs of uneven length, air between them
    for name, joven, k0 in (("pluma_a", 0.12, 0.16), ("pluma_b", 0.62, -0.14)):
        c, d, o, w, h = celda(name)
        P, a = curva((w / 2, h - 2), -math.pi / 2 + rng.normal(0, 0.03), h * 0.80, 12, k0, 0.07)
        d.line(P, fill=(84, 68, 48, 255), width=int(2.8 * SS))
        for i in range(2, 13):
            ang = math.atan2(P[min(i + 1, 12)][1] - P[i - 1][1], P[min(i + 1, 12)][0] - P[i - 1][0])
            for s in ((-1, 1) if i % 3 else ((1,) if i % 2 else (-1,))):
                L = w * (0.36 * math.sin(math.pi * min(1.0, 0.16 + 0.80 * i / 12)) + 0.07) * rng.uniform(0.62, 1.12)
                b = curva(P[i], ang + s * rng.uniform(0.55, 1.1), L, 6, -s * rng.uniform(0.0, 0.6) + 0.10, 0.09)
                b = ([(min(max(x, 0.03 * w), 0.97 * w), max(y, 0.03 * h)) for x, y in b[0]], b[1])
                pluma(d, w, b, joven)
                if L > 0.27 * w and rng.random() < 0.7:                       # a second order twig in the gap
                    pluma(d, w, curva(b[0][3], b[1] + s * 0.8, L * 0.40, 4, 0.0), joven)
        pluma(d, w, curva(P[11], a, 0.13 * h, 4, 0.0), joven)
        im.paste(c, o)

    # ------------------------------------------------------------------ broad leaves in bunches
    c, d, o, w, h = celda("hoja_a")
    P, a = curva((w / 2, h - 2), -math.pi / 2, h * 0.78, 10, 0.25)
    puntas = []
    for i in range(2, 11):
        s = 1 if i % 2 else -1
        ang = -math.pi / 2 + s * rng.uniform(0.6, 1.1)
        b, _ = curva(P[i], ang, w * rng.uniform(0.20, 0.36), 5, -s * 0.4)
        d.line(b, fill=(84, 72, 50, 255), width=int(1.6 * SS))
        puntas += [b[-1], b[3]]
    puntas.append(P[-1])
    for (x, y) in puntas:
        n = int(rng.integers(8, 13)); a0 = rng.uniform(0, 6.28)
        for k in range(n):
            a = a0 + 2 * math.pi * k / n + rng.normal(0, 0.15)
            col = (52, 88, 34) if rng.random() < 0.86 else ((150, 92, 34) if rng.random() < 0.6 else (134, 40, 26))
            L = 0.115 * w * rng.uniform(0.8, 1.2) * (1 + 0.15 * math.sin(a))
            cc = tono(col, rng.uniform(0.65, 1.3))
            q = hoja((x, y), a, L, 0.026 * w, n=6, bend=rng.uniform(-0.25, 0.25))
            q = [(min(max(px, 3), w - 3), min(max(py, 3), h - 1)) for px, py in q]
            d.polygon(q, fill=cc)
            d.line([(x, y), (x + math.cos(a) * L * 0.9, y + math.sin(a) * L * 0.9)], fill=tuple(int(v * 0.72) for v in cc[:3]) + (255,), width=SS)
    d.line(P, fill=(84, 72, 50, 255), width=int(2.6 * SS))
    im.paste(c, o)

    # ------------------------------------------------------------------ almost bare twig
    c, d, o, w, h = celda("seco")

    def ramita(p, a, L, r, nivel):
        P, a1 = curva(p, a, L, 7, rng.uniform(-0.5, 0.5), 0.12)
        P = [(min(max(x, 4), w - 4), min(max(y, 4), h - 1)) for x, y in P]
        d.line(P, fill=(88, 74, 58, 255), width=max(1, int(r * SS)), joint="curve")
        if nivel == 0:
            for q in P[2:]:
                if rng.random() < 0.40:
                    col = ((168, 120, 40), (140, 96, 34), (112, 122, 44), (96, 60, 30))[int(rng.integers(0, 4))]
                    d.polygon(hoja(q, rng.uniform(0, 6.28), 0.062 * w * rng.uniform(0.7, 1.2), 0.014 * w, n=5), fill=tono(col, rng.uniform(0.8, 1.2)))
            return
        for k in range(2, 7):
            s = 1 if k % 2 else -1
            ramita(P[k], a + (a1 - a) * k / 7 + s * rng.uniform(0.45, 0.95), L * rng.uniform(0.42, 0.62) * (1.1 - 0.07 * k), r * 0.58, nivel - 1)
        ramita(P[-1], a1, L * 0.42, r * 0.6, nivel - 1)
    ramita((w / 2, h - 2), -math.pi / 2, h * 0.58, 3.4, 2)
    im.paste(c, o)

    # ------------------------------------------------------------------ areca frond, base at the bottom
    c, d, o, w, h = celda("areca")
    P, a = curva((w / 2, h - 2), -math.pi / 2, h * 0.92, 24, 0.0, 0.006)
    for i in range(3, 25):
        t = i / 24
        for s in (-1, 1):
            L = w * 0.50 * (0.55 + 0.45 * math.sin(math.pi * min(1, 0.1 + t * 0.95)))
            d.polygon(hoja(P[i], -math.pi / 2 + s * (1.05 - 0.5 * t) + rng.normal(0, 0.05), L * rng.uniform(0.9, 1.08), 0.030 * w, n=5, bend=s * rng.uniform(0.15, 0.45)),
                      fill=tono((86, 124, 44) if rng.random() < 0.8 else (140, 134, 50), rng.uniform(0.7, 1.25)))
    d.line(P, fill=(150, 140, 60, 255), width=int(2.8 * SS))
    im.paste(c, o)

    # ------------------------------------------------------------------ weeds
    c, d, o, w, h = celda("monte")
    for i in range(70):
        x = w * (0.5 + rng.normal(0, 0.15)); a = -math.pi / 2 + (x / w - 0.5) * 1.7 + rng.normal(0, 0.18)
        L = h * rng.uniform(0.45, 0.92)
        q = hoja((x, h - 2), a, L, 0.010 * w, n=6, bend=rng.uniform(-0.5, 0.5))
        d.polygon([(min(max(px, 2), w - 2), min(max(py, 2), h - 1)) for px, py in q], fill=tono((104, 116, 44) if rng.random() < 0.6 else (150, 130, 74), rng.uniform(0.65, 1.2)))
    im.paste(c, o)

    # ------------------------------------------------------------------ fallen leaves
    c, d, o, w, h = celda("hojarasca")
    for i in range(210):
        x = w * float(np.clip(0.5 + rng.normal(0, 0.17), 0.05, 0.95)); y = h * float(np.clip(0.5 + rng.normal(0, 0.17), 0.09, 0.91))
        col = ((150, 100, 40), (120, 74, 34), (92, 62, 36), (134, 124, 50), (70, 84, 36))[int(rng.integers(0, 5))]
        d.polygon(hoja((x, y), rng.uniform(0, 6.28), 0.042 * w * rng.uniform(0.6, 1.25), 0.011 * w * rng.uniform(0.8, 1.3), n=5, bend=rng.uniform(-0.6, 0.6)), fill=tono(col, rng.uniform(0.6, 1.25)))
    im.paste(c, o)

    a = np.asarray(im, np.float32) / 255.0
    n1 = cv2.resize(np.random.default_rng(5).random((H // 20 + 2, W // 20 + 2)).astype(np.float32), (W * SS, H * SS), interpolation=cv2.INTER_CUBIC)
    a[..., :3] *= (0.80 + 0.36 * n1)[..., None]
    a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    al = np.clip(a[..., 3] * 1.25, 0, 1)
    rgbp = a[..., :3] / np.maximum(a[..., 3], 1e-3)[..., None]
    idx = ndimage.distance_transform_edt(al < 0.35, return_distances=False, return_indices=True)
    u8 = (np.dstack([np.clip(rgbp[idx[0], idx[1]], 0, 1), al]) * 255 + 0.5).astype(np.uint8)
    dst = os.path.join(WORK, "tex", "h_follaje_base.webp"); tmp = dst + ".tmp.webp"
    Image.fromarray(u8, "RGBA").save(tmp, "WEBP", quality=86, method=6, exact=True)
    os.replace(tmp, dst)
    cells = {k: dict(uv=[round(v[0] / W, 5), round(1 - v[3] / H, 5), round(v[2] / W, 5), round(1 - v[1] / H, 5)], size=list(SIZE[k])) for k, v in CELLS.items()}
    cov = {k: round(float((al[v[1]:v[3], v[0]:v[2]] > 0.4).mean()), 3) for k, v in CELLS.items()}
    save_json(os.path.join(WORK, "follaje.json"), dict(size=[W, H], cells=cells, coverage=cov))
    f = u8.astype(np.float32) / 255
    m = (f[..., 3:] > 0.4).astype(np.float32)
    pv = f[..., :3] * m + np.array((0.62, 0.70, 0.82), np.float32) * (1 - m)
    cv2.imwrite(os.path.join(PREV, "follaje_sheet.jpg"), (pv[:, :, ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("h_follaje atlas", os.path.getsize(dst), "bytes; coverage", cov)


if __name__ == "__main__":
    make()
