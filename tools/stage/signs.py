"""Step: hand painted signs, posters and murals -> work/tex/rotulos_base.webp (RGBA atlas) + work/rotulos.json (uv rects).

Everything is drawn here (PIL + numpy), all names are invented.  The lettering imitates the work of a street sign
painter: slightly uneven letters, a drop shadow, brush-rough edges, paint that has faded and chipped with the years.

    python3 signs.py            writes the atlas and previews/rotulos_sheet.jpg
"""
import os, sys, math, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from common import *

SS = 2                                           # supersampling
FD = "/usr/share/fonts/"
FONTS = dict(
    black=FD + "opentype/inter/Inter-Black.otf",
    blacki=FD + "opentype/inter/Inter-BlackItalic.otf",
    xbi=FD + "opentype/inter/Inter-ExtraBoldItalic.otf",
    bold=FD + "opentype/inter/Inter-Bold.otf",
    serif=FD + "truetype/crosextra/Caladea-BoldItalic.ttf",
    cond=FD + "truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
)
# sign painter enamel colours (linear-ish intent, written as sRGB 0..255)
C = dict(rojo=(196, 38, 30), azul=(24, 62, 140), amarillo=(244, 196, 34), blanco=(238, 234, 222), negro=(28, 26, 26), verde=(30, 120, 70),
         naranja=(232, 120, 30), turq=(40, 160, 160), rosa=(226, 90, 130), crema=(236, 222, 186), marron=(96, 60, 36), cielo=(120, 190, 226),
         lila=(128, 92, 168), gris=(120, 120, 118))


def fbm(shape, scale, seed, octaves=4):
    rng = np.random.default_rng(seed)
    h, w = shape
    out = np.zeros(shape, np.float32); amp = 1.0; tot = 0.0
    for o in range(octaves):
        s = max(2, int(scale / (2 ** o)))
        g = rng.random((h // s + 3, w // s + 3)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC); tot += amp; amp *= 0.5
    return np.clip(out / tot, 0, 1)


class Sign:
    """An RGBA canvas (float, straight alpha) drawn at SS x resolution."""

    def __init__(self, name, w_m, h_m, ppm, seed=0):
        self.name, self.w_m, self.h_m = name, w_m, h_m
        self.w, self.h = int(round(w_m * ppm)), int(round(h_m * ppm))
        self.W, self.H = self.w * SS, self.h * SS
        self.rgb = np.zeros((self.H, self.W, 3), np.float32)
        self.a = np.zeros((self.H, self.W), np.float32)
        self.rng = np.random.default_rng(seed + 17)
        self.seed = seed

    # ---- compositing
    def over(self, mask, col):
        col = np.asarray(col, np.float32) / 255.0
        m = np.clip(mask, 0, 1)[..., None]
        a0 = self.a[..., None]
        out_a = m + a0 * (1 - m)
        self.rgb = np.where(out_a > 1e-6, (col * m + self.rgb * a0 * (1 - m)) / np.maximum(out_a, 1e-6), self.rgb)
        self.a = out_a[..., 0]

    def rough(self, mask, amp=1.6, grit=0.22, seed=0):
        """Brush edge: wobble the outline a little and break it up with grain."""
        h, w = mask.shape
        n1 = fbm((h, w), 26 * SS, self.seed * 7 + seed + 1) - 0.5; n2 = fbm((h, w), 26 * SS, self.seed * 7 + seed + 2) - 0.5
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        m = cv2.remap(mask.astype(np.float32), xx + n1 * amp * 4 * SS, yy + n2 * amp * 4 * SS, cv2.INTER_LINEAR)
        g = fbm((h, w), 3 * SS, self.seed * 7 + seed + 3, 2) - 0.5
        m = cv2.GaussianBlur(m, (0, 0), 0.8 * SS)
        return np.clip((m + g * grit - 0.5) * 3.2 + 0.5, 0, 1)

    def fill(self, col, rect=None, edge=0.012, seed=0):
        """Painted panel / band (rect in metres x0, y0, x1, y1 from the top left; default everything) with uneven edges."""
        m = np.zeros((self.H, self.W), np.float32)
        k = self.W / self.w_m
        if rect is None:
            rect = (0, 0, self.w_m, self.h_m)
        e = edge * k
        x0, y0, x1, y1 = [v * k for v in rect]
        m[int(max(0, y0 + e)):int(min(self.H, y1 - e)), int(max(0, x0 + e)):int(min(self.W, x1 - e))] = 1.0
        self.over(self.rough(m, amp=0.9, grit=0.12, seed=seed + 40), col)

    def poly(self, pts, col, rough=True, seed=0):
        k = self.W / self.w_m
        im = Image.new("L", (self.W, self.H), 0)
        ImageDraw.Draw(im).polygon([(x * k, y * k) for x, y in pts], fill=255)
        m = np.asarray(im, np.float32) / 255.0
        self.over(self.rough(m, amp=0.6, grit=0.10, seed=seed + 60) if rough else m, col)

    def ellipse(self, c, r, col, seed=0, ring=None):
        k = self.W / self.w_m
        rx, ry = (r, r) if np.isscalar(r) else r
        im = Image.new("L", (self.W, self.H), 0)
        d = ImageDraw.Draw(im)
        d.ellipse([(c[0] - rx) * k, (c[1] - ry) * k, (c[0] + rx) * k, (c[1] + ry) * k], fill=255)
        if ring:
            d.ellipse([(c[0] - rx + ring) * k, (c[1] - ry + ring) * k, (c[0] + rx - ring) * k, (c[1] + ry - ring) * k], fill=0)
        self.over(self.rough(np.asarray(im, np.float32) / 255.0, amp=0.5, grit=0.10, seed=seed + 80), col)

    def text(self, s, rect, font="blacki", col="amarillo", shadow=None, outline=None, jitter=1.0, align="c", track=0.0, seed=0, fit_h=1.0):
        """Lettering inside rect (metres: x0, y0, x1, y1), as large as fits; each letter slightly off like hand work."""
        k = self.W / self.w_m
        x0, y0, x1, y1 = [v * k for v in rect]
        bw, bh = x1 - x0, y1 - y0
        rng = np.random.default_rng(self.seed * 131 + seed + len(s))
        size = int(bh * 1.15 * fit_h)
        while True:
            f = ImageFont.truetype(FONTS[font], size)
            adv = [f.getlength(ch) + track * size for ch in s]
            asc, desc = f.getmetrics()
            bb = f.getbbox("EHÁ" if s.upper() == s else "Ehpá")
            th = bb[3] - bb[1]
            if (sum(adv) <= bw * 0.98 and th <= bh * fit_h) or size < 8:
                break
            size = int(size * 0.95)
        tw = sum(adv)
        cx = x0 + (bw - tw) / 2 if align == "c" else (x0 if align == "l" else x1 - tw)
        cy = y0 + (bh - th) / 2 - bb[1]
        mask = Image.new("L", (self.W, self.H), 0)
        for ch, a_ in zip(s, adv):
            if ch != " ":
                dy = rng.normal(0, 0.012 * size) * jitter
                rot = rng.normal(0, 1.1) * jitter
                sc = 1.0 + rng.normal(0, 0.02) * jitter
                fs = ImageFont.truetype(FONTS[font], max(6, int(size * sc)))
                pad = int(size * 0.4)
                g = Image.new("L", (int(a_ + 2 * pad + size * 0.3), int(size * 1.6 + 2 * pad)), 0)
                ImageDraw.Draw(g).text((pad, pad), ch, font=fs, fill=255)
                if abs(rot) > 0.05:
                    g = g.rotate(rot, resample=Image.BICUBIC, center=(pad + a_ / 2, pad + size * 0.7))
                mask.paste(g, (int(cx - pad), int(cy + dy - pad)), g) if False else mask.paste(ImageChopsLighter(mask, g, (int(cx - pad), int(cy + dy - pad))))
            cx += a_
        m = np.asarray(mask, np.float32) / 255.0
        if shadow:
            off = int(max(2, size * 0.055))
            ms = np.roll(np.roll(m, off, 0), off, 1)
            self.over(self.rough(ms, seed=seed + 5), C[shadow] if isinstance(shadow, str) else shadow)
        if outline:
            r = int(max(2, size * 0.045))
            mo = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            self.over(self.rough(mo, seed=seed + 6), C[outline] if isinstance(outline, str) else outline)
        self.over(self.rough(m, seed=seed + 7), C[col] if isinstance(col, str) else col)

    # ---- ageing
    def weather(self, fade=0.16, chips=0.035, dirt=0.12, hold=0.94, seed=0):
        h, w = self.a.shape
        n = fbm((h, w), 60 * SS, self.seed * 3 + seed + 201)
        self.a *= hold * (1 - fade * n)
        if chips > 0:
            # paint flakes off in patches (where the plaster was damp), not evenly
            c = fbm((h, w), 6 * SS, self.seed * 3 + seed + 202, 3)
            big = fbm((h, w), 70 * SS, self.seed * 3 + seed + 203, 3)
            q = float(np.quantile(c[::4, ::4], chips))
            t = q - 0.22 * np.clip((big - 0.42) * 3.0, -0.2, 1.0)
            self.a *= np.clip((c - t) * 40 + 0.5, 0, 1) * 0.92 + 0.08
        d = fbm((h, w), 40 * SS, self.seed * 3 + seed + 204)
        v = (np.linspace(0, 1, h, dtype=np.float32)[:, None] ** 2) * 0.5          # grime gathers toward the bottom
        self.rgb *= (1 - dirt * (0.6 * d + 0.4 * v))[..., None]
        # sun bleaching: a little toward a pale warm grey
        self.rgb = self.rgb * 0.93 + 0.07 * np.array([0.82, 0.78, 0.7], np.float32)

    def result(self):
        rgb = cv2.resize(self.rgb, (self.w, self.h), interpolation=cv2.INTER_AREA)
        a = cv2.resize(self.a, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return np.dstack([rgb, a])


def ImageChopsLighter(base, glyph, pos):
    from PIL import ImageChops
    layer = Image.new("L", base.size, 0)
    layer.paste(glyph, pos)
    return ImageChops.lighter(base, layer)


# ----------------------------------------------------------------------------------------------------------------------
# the signs
# ----------------------------------------------------------------------------------------------------------------------
def chapa(s, c, r, col, mark, seed=0):
    """A painted bottle cap seen from above: serrated edge (21 teeth), flat disc, a simple invented mark."""
    n = 21
    pts = []
    for i in range(n * 2):
        a = math.pi * i / n
        rr = r * (1.0 if i % 2 == 0 else 0.9)
        pts.append((c[0] + rr * math.cos(a), c[1] + rr * math.sin(a)))
    s.poly(pts, C["negro"], seed=seed)
    pts = [(c[0] + (p[0] - c[0]) * 0.93, c[1] + (p[1] - c[1]) * 0.93) for p in pts]
    s.poly(pts, C[col], seed=seed + 1)
    s.ellipse(c, r * 0.72, C["blanco"], seed=seed + 2, ring=r * 0.045)
    if mark == "star":
        p = [(c[0] + r * (0.5 if i % 2 == 0 else 0.2) * math.sin(math.pi * i / 5), c[1] - r * (0.5 if i % 2 == 0 else 0.2) * math.cos(math.pi * i / 5)) for i in range(10)]
        s.poly(p, C["blanco"], seed=seed + 3)
    elif mark == "sun":
        s.ellipse(c, r * 0.3, C["amarillo"], seed=seed + 3)
        for i in range(8):
            a = math.pi * i / 4
            p0 = (c[0] + r * 0.38 * math.cos(a), c[1] + r * 0.38 * math.sin(a)); p1 = (c[0] + r * 0.6 * math.cos(a), c[1] + r * 0.6 * math.sin(a))
            nx, ny = -math.sin(a) * r * 0.05, math.cos(a) * r * 0.05
            s.poly([(p0[0] - nx, p0[1] - ny), (p0[0] + nx, p0[1] + ny), (p1[0] + nx * 0.4, p1[1] + ny * 0.4), (p1[0] - nx * 0.4, p1[1] - ny * 0.4)], C["amarillo"], seed=seed + 4 + i)
    elif mark == "wave":
        for j in range(3):
            y = c[1] + (j - 1) * r * 0.26
            p = [(c[0] - r * 0.5 + r * i / 10, y + r * 0.07 * math.sin(i * 1.3)) for i in range(11)]
            p += [(q[0], q[1] + r * 0.1) for q in reversed(p)]
            s.poly(p, C["blanco"], seed=seed + 5 + j)
    else:
        s.text(mark, (c[0] - r * 0.5, c[1] - r * 0.42, c[0] + r * 0.5, c[1] + r * 0.42), font="black", col="blanco", jitter=0.5, seed=seed + 9)


def macaw(s, o, sc, seed=0):
    """Naive painted guacamaya (macaw) perched, facing left. o = position of the perch under the feet, sc = height in metres."""
    P = lambda x, y: (o[0] + x * sc, o[1] - y * sc)
    # tail feathers
    s.poly([P(0.02, 0.18), P(0.16, 0.2), P(0.30, -0.42), P(0.2, -0.46)], C["azul"], seed=seed + 1)
    s.poly([P(-0.02, 0.2), P(0.1, 0.2), P(0.19, -0.5), P(0.12, -0.5)], C["rojo"], seed=seed + 2)
    # body
    s.ellipse(P(0.0, 0.42), (0.17 * sc, 0.28 * sc), C["rojo"], seed=seed + 3)
    # wing: yellow, then blue tips
    s.poly([P(-0.02, 0.62), P(0.18, 0.56), P(0.24, 0.2), P(0.1, 0.1), P(0.0, 0.3)], C["amarillo"], seed=seed + 4)
    s.poly([P(0.06, 0.42), P(0.2, 0.42), P(0.25, 0.14), P(0.12, 0.06)], C["azul"], seed=seed + 5)
    s.poly([P(0.03, 0.5), P(0.19, 0.5), P(0.2, 0.42), P(0.05, 0.42)], C["verde"], seed=seed + 6)
    # head
    s.ellipse(P(-0.06, 0.74), 0.13 * sc, C["rojo"], seed=seed + 7)
    s.ellipse(P(-0.1, 0.73), (0.075 * sc, 0.085 * sc), C["blanco"], seed=seed + 8)
    s.ellipse(P(-0.085, 0.76), 0.02 * sc, C["negro"], seed=seed + 9)
    # beak
    s.poly([P(-0.16, 0.8), P(-0.3, 0.74), P(-0.27, 0.6), P(-0.2, 0.56), P(-0.16, 0.66)], C["crema"], seed=seed + 10)
    s.poly([P(-0.17, 0.66), P(-0.22, 0.56), P(-0.15, 0.55), P(-0.12, 0.63)], C["negro"], seed=seed + 11)
    # feet + perch
    s.poly([P(-0.3, 0.02), P(0.36, 0.02), P(0.36, -0.03), P(-0.3, -0.03)], C["marron"], seed=seed + 12)
    s.poly([P(-0.06, 0.16), P(-0.01, 0.16), P(-0.01, 0.0), P(-0.06, 0.0)], C["negro"], seed=seed + 13)
    s.poly([P(0.03, 0.16), P(0.08, 0.16), P(0.08, 0.0), P(0.03, 0.0)], C["negro"], seed=seed + 14)


def make_signs():
    S = {}
    # ---- bodega: blue band, yellow letters, red drop shadow
    s = Sign("bodega", 5.2, 0.44, 300, 1)
    s.fill(C["azul"])
    s.text("BODEGA LA ESQUINA DE GOLEO", (0.12, 0.06, 5.08, 0.38), font="blacki", col="amarillo", shadow="rojo", seed=1)
    s.weather(fade=0.2, chips=0.05); S[s.name] = s
    s = Sign("bodega_sub", 2.5, 0.2, 300, 2)
    s.text("HIELO · REFRESCOS · CHUCHERÍAS", (0.02, 0.02, 2.48, 0.18), font="xbi", col="rojo", jitter=0.8, seed=2)
    s.weather(fade=0.25, chips=0.06, hold=0.9); S[s.name] = s
    # ---- herreria: tall wall sign, white panel
    s = Sign("herreria", 1.05, 1.2, 300, 3)
    s.fill(C["blanco"])
    s.fill(C["negro"], (0.05, 0.05, 1.0, 0.09), edge=0.002); s.fill(C["negro"], (0.05, 1.11, 1.0, 1.15), edge=0.002)
    s.text("HERRERÍA", (0.07, 0.14, 0.98, 0.36), font="black", col="negro", seed=3)
    s.text("EL GIAN", (0.07, 0.4, 0.98, 0.72), font="blacki", col="rojo", shadow="negro", seed=4)
    s.text("rejas · portones", (0.09, 0.78, 0.96, 0.9), font="serif", col="azul", jitter=0.7, seed=5)
    s.text("soldadura", (0.2, 0.93, 0.85, 1.07), font="serif", col="azul", jitter=0.7, seed=6)
    s.weather(fade=0.18, chips=0.06, dirt=0.2); S[s.name] = s
    # ---- abasto: red letters straight on the wall with a yellow shadow
    s = Sign("abasto", 2.4, 0.36, 300, 4)
    s.text("ABASTO EL PANA", (0.03, 0.03, 2.37, 0.33), font="blacki", col="rojo", shadow="amarillo", seed=7)
    s.weather(fade=0.22, chips=0.07, hold=0.92); S[s.name] = s
    # ---- tall ad on the strip of bare side wall that faces the batter, with an arrow toward the street
    s = Sign("abasto_pared", 1.15, 1.95, 300, 5)
    s.fill(C["amarillo"])
    s.fill(C["rojo"], (0.0, 0.0, 1.15, 0.1), edge=0.0); s.fill(C["rojo"], (0.0, 1.85, 1.15, 1.95), edge=0.0)
    s.text("ABASTO", (0.07, 0.16, 1.08, 0.46), font="black", col="rojo", shadow="negro", seed=8)
    s.text("EL PANA", (0.07, 0.5, 1.08, 0.82), font="blacki", col="azul", shadow="blanco", seed=9)
    ax, ay = 0.2, 1.0
    s.poly([(ax, ay - 0.07), (ax + 0.48, ay - 0.07), (ax + 0.48, ay - 0.16), (ax + 0.76, ay), (ax + 0.48, ay + 0.16), (ax + 0.48, ay + 0.07), (ax, ay + 0.07)], C["rojo"], seed=10)
    s.text("víveres", (0.14, 1.22, 1.01, 1.38), font="serif", col="negro", jitter=0.7, seed=11)
    s.text("charcutería", (0.1, 1.41, 1.05, 1.57), font="serif", col="negro", jitter=0.7, seed=12)
    s.text("HIELO", (0.25, 1.61, 0.9, 1.79), font="black", col="azul", jitter=0.9, seed=13)
    s.weather(fade=0.28, chips=0.07, dirt=0.22, hold=0.9); S[s.name] = s
    # ---- prohibido estacionar
    s = Sign("prohibido", 2.4, 0.3, 300, 6)
    s.text("PROHIBIDO ESTACIONAR", (0.02, 0.03, 2.38, 0.27), font="black", col="rojo", jitter=1.2, seed=12)
    s.weather(fade=0.25, chips=0.08, hold=0.9); S[s.name] = s
    s = Sign("garaje", 1.1, 0.22, 300, 7)
    s.text("GARAJE", (0.02, 0.02, 1.08, 0.2), font="black", col="negro", jitter=1.2, seed=13)
    s.weather(fade=0.3, chips=0.08, hold=0.88); S[s.name] = s
    # ---- small boards
    s = Sign("hielo", 0.78, 0.46, 300, 8)
    s.fill(C["blanco"])
    s.text("SE VENDE", (0.06, 0.05, 0.72, 0.2), font="black", col="azul", seed=14)
    s.text("HIELO", (0.06, 0.2, 0.72, 0.42), font="blacki", col="turq", shadow="azul", seed=15)
    s.weather(fade=0.12, chips=0.03, dirt=0.18); S[s.name] = s
    s = Sign("teticas", 0.7, 0.4, 300, 9)
    s.fill(C["crema"])
    s.text("HAY", (0.06, 0.04, 0.64, 0.17), font="black", col="negro", seed=16)
    s.text("TETICAS", (0.05, 0.17, 0.65, 0.36), font="blacki", col="rosa", shadow="negro", seed=17)
    s.weather(fade=0.1, chips=0.02, dirt=0.2); S[s.name] = s
    s = Sign("llamadas", 0.56, 0.36, 300, 10)
    s.fill(C["amarillo"])
    s.text("LLAMADAS", (0.04, 0.04, 0.52, 0.16), font="black", col="negro", seed=18)
    s.text("a celulares", (0.05, 0.17, 0.51, 0.32), font="serif", col="rojo", jitter=0.7, seed=19)
    s.weather(fade=0.1, chips=0.02, dirt=0.15); S[s.name] = s
    # ---- posters (paper, pasted)
    def poster(name, seed, paper, lines):
        s = Sign(name, 0.44, 0.62, 400, seed)
        s.fill(C[paper], edge=0.004)
        for (txt, y0, y1, font, col) in lines:
            s.text(txt, (0.03, y0, 0.41, y1), font=font, col=col, jitter=0.25, seed=seed * 3 + int(y0 * 100))
        s.weather(fade=0.06, chips=0.015, dirt=0.25, hold=0.98)
        S[name] = s
    poster("afiche_torneo", 11, "amarillo", [("GRAN TORNEO", 0.03, 0.11, "black", "rojo"), ("DE CHAPITAS", 0.115, 0.2, "black", "negro"), ("DOMINGO 4 PM", 0.24, 0.3, "bold", "azul"),
                                             ("Callejón Las Minas", 0.31, 0.37, "serif", "negro"), ("PREMIO:", 0.41, 0.47, "black", "rojo"), ("UNA GAVERA", 0.475, 0.56, "blacki", "rojo")])
    poster("afiche_bingo", 12, "rosa", [("BINGO", 0.04, 0.17, "black", "blanco"), ("BAILABLE", 0.18, 0.27, "blacki", "amarillo"), ("SÁBADO 7 PM", 0.31, 0.37, "bold", "negro"),
                                        ("Casa de la Sra. Carmen", 0.39, 0.44, "serif", "negro"), ("trae tu silla", 0.48, 0.56, "serif", "blanco")])
    poster("afiche_clases", 13, "blanco", [("CLASES DE", 0.04, 0.11, "bold", "negro"), ("CUATRO", 0.12, 0.24, "black", "verde"), ("Y MARACAS", 0.25, 0.33, "black", "naranja"),
                                           ("pregunte por", 0.38, 0.43, "serif", "negro"), ("EL PROFE NIETO", 0.44, 0.51, "bold", "azul"), ("al lado de la bodega", 0.53, 0.58, "serif", "negro")])
    # ---- house numbers
    for i, (num, colr, bg) in enumerate((("12", "negro", "blanco"), ("14-B", "blanco", "azul"), ("27", "negro", "crema"), ("31", "blanco", "rojo"), ("9", "negro", "amarillo"), ("45", "blanco", "verde"))):
        s = Sign("num_%d" % i, 0.24, 0.15, 300, 20 + i)
        s.fill(C[bg], edge=0.004)
        s.text(num, (0.03, 0.025, 0.21, 0.125), font="black", col=colr, jitter=0.6, seed=30 + i)
        s.weather(fade=0.1, chips=0.02, dirt=0.2); S[s.name] = s
    # ---- mural on the look-out wall (only the top 0.45 m of that wall shows above the crest of the road)
    s = Sign("mural_mirador", 6.0, 0.44, 256, 40)
    s.fill(C["turq"])
    s.fill(C["amarillo"], (0.0, 0.0, 6.0, 0.05), edge=0.0); s.fill(C["rojo"], (0.0, 0.39, 6.0, 0.44), edge=0.0)
    for i, (x, colr, mk) in enumerate(((0.32, "rojo", "star"), (0.74, "azul", "sun"), (5.26, "verde", "wave"), (5.68, "naranja", "star"))):
        chapa(s, (x, 0.22), 0.155, colr, mk, seed=50 + i * 20)
    s.text("EL QUE PIERDA PAGA LAS FRÍAS", (1.05, 0.09, 4.95, 0.35), font="blacki", col="blanco", shadow="azul", seed=41)
    s.weather(fade=0.22, chips=0.05, dirt=0.25); S[s.name] = s
    # ---- tall mural on a brick side wall: the sun over the mountain, a guacamaya and the name of the barrio
    s = Sign("mural_guacamaya", 1.24, 2.05, 300, 60)
    k = s.W / s.w_m
    sky = np.linspace(0, 1, s.H, dtype=np.float32)[:, None, None]
    top = np.array(C["cielo"], np.float32) / 255; bot = np.array(C["amarillo"], np.float32) / 255
    g = np.clip((sky - 0.05) * 2.4, 0, 1)
    s.rgb[:] = top * (1 - g) + bot * g
    m = np.zeros((s.H, s.W), np.float32); m[int(0.015 * k):int(2.035 * k), int(0.015 * k):int(1.225 * k)] = 1
    s.a = s.rough(m, amp=1.0, grit=0.12, seed=1)
    sx, sy, sr = 0.9, 0.34, 0.19
    s.ellipse((sx, sy), sr, C["naranja"], seed=2)
    for i in range(12):
        a = 2 * math.pi * i / 12
        p0 = (sx + sr * 1.2 * math.cos(a), sy + sr * 1.2 * math.sin(a)); p1 = (sx + sr * 1.75 * math.cos(a), sy + sr * 1.75 * math.sin(a))
        nx, ny = -math.sin(a) * 0.022, math.cos(a) * 0.022
        s.poly([(p0[0] - nx, p0[1] - ny), (p0[0] + nx, p0[1] + ny), (p1[0], p1[1])], C["naranja"], seed=3 + i)
    s.poly([(0.0, 1.0), (0.18, 0.86), (0.36, 0.93), (0.58, 0.72), (0.8, 0.85), (1.02, 0.7), (1.24, 0.84), (1.24, 1.4), (0.0, 1.4)], C["lila"], seed=20)
    s.poly([(0.0, 1.22), (0.3, 1.1), (0.62, 1.16), (0.95, 1.05), (1.24, 1.12), (1.24, 1.75), (0.0, 1.75)], C["verde"], seed=21)
    rng = np.random.default_rng(5)
    cols = ["rojo", "naranja", "rosa", "blanco", "azul", "crema", "turq", "amarillo"]
    for i in range(22):
        x = rng.uniform(0.62, 1.12); y = 1.14 + rng.uniform(0.0, 0.36)
        w = rng.uniform(0.07, 0.11); h = rng.uniform(0.06, 0.1)
        s.poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], C[cols[int(rng.integers(len(cols)))]], seed=100 + i)
        s.poly([(x + w * 0.3, y + h * 0.3), (x + w * 0.6, y + h * 0.3), (x + w * 0.6, y + h * 0.7), (x + w * 0.3, y + h * 0.7)], C["negro"], seed=200 + i)
    macaw(s, (0.4, 1.56), 1.18, seed=300)
    s.fill(C["azul"], (0.015, 1.7, 1.225, 2.035), edge=0.0)
    s.text("LAS MINAS", (0.07, 1.76, 1.17, 1.98), font="black", col="amarillo", shadow="rojo", seed=42)
    s.weather(fade=0.2, chips=0.06, dirt=0.2, hold=0.93); S[s.name] = s
    # ---- hanging shop board (both faces use it)
    s = Sign("herreria_tabla", 0.84, 0.5, 300, 70)
    s.fill(C["blanco"], edge=0.0)
    s.fill(C["negro"], (0.0, 0.0, 0.84, 0.035), edge=0.0); s.fill(C["negro"], (0.0, 0.465, 0.84, 0.5), edge=0.0)
    s.fill(C["negro"], (0.0, 0.0, 0.03, 0.5), edge=0.0); s.fill(C["negro"], (0.81, 0.0, 0.84, 0.5), edge=0.0)
    s.text("HERRERÍA", (0.07, 0.07, 0.77, 0.22), font="black", col="negro", seed=71)
    s.text("EL GIAN", (0.07, 0.23, 0.77, 0.44), font="blacki", col="rojo", shadow="negro", seed=72)
    s.weather(fade=0.05, chips=0.0, dirt=0.2, hold=1.0)
    s.a[:] = 1.0
    S[s.name] = s
    return S


# ----------------------------------------------------------------------------------------------------------------------
# plants: alpha-tested sprite sheet (work/tex/follaje_base.webp)
# ----------------------------------------------------------------------------------------------------------------------
FOL = dict(size=(1024, 512), cells=dict(trinitaria=(0, 0, 400, 512), mata_larga=(400, 0, 656, 512), mata_flor=(656, 0, 912, 512), colgante=(912, 0, 1024, 512)))


def leaf_poly(base, ang, length, width, n=7, bend=0.0):
    pts_l, pts_r = [], []
    for i in range(n + 1):
        t = i / n
        a = ang + bend * t
        cx = base[0] + math.cos(ang + bend * t * 0.5) * length * t
        cy = base[1] + math.sin(ang + bend * t * 0.5) * length * t
        hw = width * (math.sin(math.pi * min(1.0, t * 1.08)) ** 0.75) * (1 - 0.35 * t)
        nx, ny = -math.sin(a), math.cos(a)
        pts_l.append((cx + nx * hw, cy + ny * hw)); pts_r.append((cx - nx * hw, cy - ny * hw))
    return pts_l + pts_r[::-1]


def make_foliage():
    W, H = FOL["size"]
    im = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    rng = np.random.default_rng(77)
    S_ = SS
    state = {}

    def cell(name):
        x0, y0, x1, y1 = [v * S_ for v in FOL["cells"][name]]
        c = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
        state["im"], state["d"], state["o"] = c, ImageDraw.Draw(c), (x0, y0)
        return 0, 0, x1 - x0, y1 - y0

    def done():
        im.paste(state["im"], state["o"])

    def green(v=1.0, y=0.0):
        g = np.array([52, 104, 40]) * v + np.array([40, 30, 0]) * y + rng.normal(0, 7, 3)
        return tuple(int(np.clip(c, 0, 255)) for c in g) + (255,)

    def leaf(base, ang, length, width, col, bend=0.0, rib=True):
        d = state["d"]
        p = leaf_poly(base, ang, length, width, bend=bend)
        d.polygon(p, fill=col)
        if rib:
            n = len(p) // 2
            mid = [((p[i][0] + p[-1 - i][0]) / 2, (p[i][1] + p[-1 - i][1]) / 2) for i in range(n)]
            d.line(mid, fill=tuple(int(c * 0.74) for c in col[:3]) + (255,), width=max(1, int(S_ * 0.9)))

    # ---- trinitaria (bougainvillea): leaves, then bracts in bunches
    x0, y0, x1, y1 = cell("trinitaria")
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = (x1 - x0) * 0.46, (y1 - y0) * 0.46
    def in_blob():
        while True:
            a = rng.uniform(0, 2 * math.pi); r = math.sqrt(rng.uniform(0, 1))
            rr = r * (0.82 + 0.18 * math.sin(a * 3 + 1.0) + 0.1 * math.sin(a * 7))
            x = cx + math.cos(a) * rx * rr; y = cy + math.sin(a) * ry * rr
            if x0 + 26 * S_ < x < x1 - 26 * S_ and y0 + 26 * S_ < y < y1 - 26 * S_:
                return x, y
    for i in range(420):
        x, y = in_blob()
        leaf((x, y), rng.uniform(0, 2 * math.pi), rng.uniform(17, 26) * S_, rng.uniform(6, 9) * S_, green(rng.uniform(0.55, 1.05), rng.uniform(0, 0.5)), rng.uniform(-0.5, 0.5))
    for i in range(150):
        x, y = in_blob()
        hue = rng.uniform(0, 1)
        base = np.array([214, 30, 120]) * (1 - hue) + np.array([238, 70, 150]) * hue
        for b in range(int(rng.integers(3, 7))):
            bx, by = x + rng.normal(0, 9 * S_), y + rng.normal(0, 9 * S_)
            a0 = rng.uniform(0, 2 * math.pi)
            col = tuple(int(np.clip(c * rng.uniform(0.8, 1.1), 0, 255)) for c in base) + (255,)
            for k in range(3):
                leaf((bx, by), a0 + k * 2.094, rng.uniform(8, 12) * S_, rng.uniform(5, 6.5) * S_, col, rib=False)
            state["d"].ellipse([bx - 1.5 * S_, by - 1.5 * S_, bx + 1.5 * S_, by + 1.5 * S_], fill=(250, 240, 200, 255))
    done()
    # ---- long arching leaves from a pot (base at the bottom centre of the cell)
    x0, y0, x1, y1 = cell("mata_larga")
    bx, by = (x0 + x1) / 2, y1 - 6 * S_
    n = 17
    for i in rng.permutation(n):
        f = (i + 0.5) / n
        ang = -math.pi * (0.2 + 0.6 * f)
        bend = (f - 0.5) * 1.1
        L = rng.uniform(0.6, 0.9) * (y1 - y0) * (0.5 + 0.5 * math.sin(math.pi * f))
        leaf((bx + (f - 0.5) * 22 * S_, by), ang, L, rng.uniform(9, 13) * S_, green(rng.uniform(0.7, 1.15), rng.uniform(0.1, 0.6)), bend)
    done()
    # ---- small bush with round leaves and red flowers
    x0, y0, x1, y1 = cell("mata_flor")
    bx, by = (x0 + x1) / 2, y1 - 6 * S_
    d = state["d"]
    tips = []
    for i in range(9):
        f = (i + 0.5) / 9
        ang = -math.pi * (0.2 + 0.6 * f) + rng.normal(0, 0.06)
        L = rng.uniform(0.5, 0.86) * (y1 - y0) * (0.7 + 0.3 * math.sin(math.pi * f))
        tip = (bx + math.cos(ang) * L * 0.55, by + math.sin(ang) * L)
        d.line([(bx, by), tip], fill=(60, 80, 34, 255), width=int(3 * S_))
        tips.append(tip)
        for k in range(9):
            t = rng.uniform(0.25, 1.0)
            px, py = bx + (tip[0] - bx) * t + rng.normal(0, 10 * S_), by + (tip[1] - by) * t + rng.normal(0, 8 * S_)
            px = float(np.clip(px, x0 + 20 * S_, x1 - 20 * S_)); py = float(np.clip(py, y0 + 20 * S_, y1 - 10 * S_))
            r = rng.uniform(11, 17) * S_
            col = green(rng.uniform(0.75, 1.2), rng.uniform(0, 0.3))
            d.ellipse([px - r, py - r * 0.85, px + r, py + r * 0.85], fill=col)
            d.line([(px - r * 0.7, py), (px + r * 0.7, py)], fill=tuple(int(c * 0.75) for c in col[:3]) + (255,), width=max(1, S_))
    for tip in tips:
        if rng.random() < 0.8:
            for k in range(7):
                px, py = tip[0] + rng.normal(0, 7 * S_), tip[1] + rng.normal(0, 6 * S_)
                px = float(np.clip(px, x0 + 12 * S_, x1 - 12 * S_)); py = float(np.clip(py, y0 + 12 * S_, y1 - 10 * S_))
                r = rng.uniform(5, 7.5) * S_
                d.ellipse([px - r, py - r, px + r, py + r], fill=(int(rng.uniform(190, 235)), int(rng.uniform(25, 50)), int(rng.uniform(30, 50)), 255))
    done()
    # ---- hanging strand of trinitaria
    x0, y0, x1, y1 = cell("colgante")
    d = state["d"]
    cxs = (x0 + x1) / 2
    pts = [(cxs + math.sin(t * 5.0) * 14 * S_ * t, y0 + 4 * S_ + t * (y1 - y0 - 30 * S_)) for t in np.linspace(0, 1, 30)]
    d.line(pts, fill=(70, 60, 34, 255), width=int(2.5 * S_))
    for i, (px, py) in enumerate(pts[1:]):
        for k in range(3):
            a = rng.uniform(0, 2 * math.pi)
            leaf((px, py), a, rng.uniform(15, 22) * S_ * (1 - 0.3 * i / 30), rng.uniform(5.5, 8) * S_, green(rng.uniform(0.6, 1.05), rng.uniform(0, 0.5)), rng.uniform(-0.4, 0.4))
        if rng.random() < 0.75:
            col = (int(rng.uniform(205, 240)), int(rng.uniform(28, 70)), int(rng.uniform(110, 150)), 255)
            a0 = rng.uniform(0, 2 * math.pi)
            ox, oy = px + rng.normal(0, 9 * S_), py + rng.normal(0, 6 * S_)
            ox = float(np.clip(ox, x0 + 16 * S_, x1 - 16 * S_))
            for k in range(3):
                leaf((ox, oy), a0 + k * 2.094, rng.uniform(8, 11) * S_, rng.uniform(5, 6.5) * S_, col, rib=False)
    done()
    a = np.asarray(im, np.float32) / 255.0
    # soft shading so the cards do not look like flat cut-outs: darker toward the inside / bottom of each plant
    n1 = fbm(a.shape[:2], 22 * S_, 91)
    a[..., :3] *= (0.72 + 0.5 * n1)[..., None]
    a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    al = a[..., 3]
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(al < 0.5, return_distances=False, return_indices=True)
    rgb = np.clip(a[..., :3][idx[0], idx[1]], 0, 1)
    u8 = (np.dstack([rgb, np.clip(al, 0, 1)]) * 255 + 0.5).astype(np.uint8)
    dst = os.path.join(WORK, "tex", "follaje_base.webp"); tmp = dst + ".tmp.webp"
    Image.fromarray(u8, "RGBA").save(tmp, "WEBP", quality=88, method=6, exact=True)
    os.replace(tmp, dst)
    cells = {k: [round(v[0] / W, 5), round(1 - v[3] / H, 5), round(v[2] / W, 5), round(1 - v[1] / H, 5)] for k, v in FOL["cells"].items()}
    save_json(os.path.join(WORK, "follaje.json"), dict(size=[W, H], cells=cells))
    bg = np.full((H, W, 3), (0.55, 0.45, 0.38), np.float32)
    f = u8.astype(np.float32) / 255
    pv = f[..., :3] * (f[..., 3:] > 0.45) + bg * (1 - (f[..., 3:] > 0.45))
    cv2.imwrite(os.path.join(PREV, "follaje_sheet.jpg"), (pv[:, :, ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("follaje atlas %dx%d, %d bytes" % (W, H, os.path.getsize(dst)))


# ----------------------------------------------------------------------------------------------------------------------
# street dressing: oil stains, patches, a manhole cover, cracks, the wet gutter (work/tex/decals_{base,nrm,orm}.webp)
# ----------------------------------------------------------------------------------------------------------------------
DEC = dict(size=(1024, 1024), cells=dict(
    aceite_1=((0, 0, 384, 384), (1.3, 1.3)), aceite_2=((384, 0, 640, 256), (0.85, 0.85)), aceite_3=((640, 0, 896, 256), (0.95, 0.95)),
    agua=((896, 0, 1024, 384), (0.62, 1.86)), alcantarilla=((0, 384, 384, 768), (1.05, 1.05)), parche=((384, 256, 896, 640), (2.2, 1.65)),
    tapa=((896, 384, 1024, 576), (0.3, 0.45)), parche_2=((384, 640, 896, 768), (2.6, 0.65)), zanja=((0, 768, 1024, 864), (5.9, 0.553)),
    grieta=((0, 864, 768, 1024), (4.5, 0.94)), cemento=((768, 864, 1024, 1024), (0.9, 0.56))))


def _organic(h, w, seed, rx=0.42, ry=0.42, cx=0.5, cy=0.5, wob=0.25, edge=0.08, square=False, scale=0.35):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx / w - cx) / rx; v = (yy / h - cy) / ry
    r = np.maximum(np.abs(u), np.abs(v)) if square else np.sqrt(u * u + v * v)
    n = fbm((h, w), max(8, max(h, w) * scale), seed, 4) - 0.5
    return np.clip((1.0 - r + n * wob * 2.2) / edge, 0, 1)


def make_decals():
    from texkit import normal_from_height, save_webp, renorm
    W, H = DEC["size"]
    Q = 2
    rgb = np.zeros((H * Q, W * Q, 3), np.float32); al = np.zeros((H * Q, W * Q), np.float32)
    ro = np.full((H * Q, W * Q), 0.9, np.float32); me = np.zeros((H * Q, W * Q), np.float32); hg = np.zeros((H * Q, W * Q), np.float32)
    rng = np.random.default_rng(321)

    def cell(name):
        x0, y0, x1, y1 = [v * Q for v in DEC["cells"][name][0]]
        return (slice(y0, y1), slice(x0, x1)), y1 - y0, x1 - x0

    def put(sl, a, col, rough=None, metal=None, height=None):
        """Layer `col` (3,) or (h, w, 3) with coverage a over what the cell already holds."""
        a = np.clip(a, 0, 1)
        col = np.asarray(col, np.float32)
        a0 = al[sl]
        out = a + a0 * (1 - a)
        c = col if col.ndim == 3 else col[None, None, :]
        rgb[sl] = np.where(out[..., None] > 1e-6, (c * a[..., None] + rgb[sl] * (a0 * (1 - a))[..., None]) / np.maximum(out, 1e-6)[..., None], rgb[sl])
        al[sl] = out
        w = a / np.maximum(out, 1e-6)
        if rough is not None:
            ro[sl] = ro[sl] * (1 - w) + rough * w
        if metal is not None:
            me[sl] = me[sl] * (1 - w) + metal * w
        if height is not None:
            hg[sl] = hg[sl] * (1 - w) + height * w

    def drops(h, w, n, seed, rmin, rmax, cx=0.5, cy=0.5, sx=0.3, sy=0.3):
        r_ = np.random.default_rng(seed)
        im = Image.new("L", (w, h), 0); d = ImageDraw.Draw(im)
        for i in range(n):
            x = (cx + r_.normal(0, sx)) * w; y = (cy + r_.normal(0, sy)) * h
            r = r_.uniform(rmin, rmax) * Q
            if 6 < x < w - 6 and 6 < y < h - 6:
                d.ellipse([x - r, y - r * r_.uniform(0.8, 1.2), x + r, y + r], fill=255)
        return cv2.GaussianBlur(np.asarray(im, np.float32) / 255.0, (0, 0), 0.9 * Q)

    oil_c = np.array([0.006, 0.0055, 0.005], np.float32); oil_h = np.array([0.030, 0.022, 0.015], np.float32)
    # ---- oil stains
    for name, seed, lobes in (("aceite_1", 1, ((0.5, 0.5, 0.3, 0.26), (0.62, 0.38, 0.17, 0.15), (0.36, 0.64, 0.15, 0.17))),
                              ("aceite_2", 2, ((0.48, 0.42, 0.2, 0.26), (0.55, 0.7, 0.1, 0.12)))):
        sl, h, w = cell(name)
        halo = np.zeros((h, w), np.float32); core = np.zeros((h, w), np.float32)
        for k, (cx, cy, rx, ry) in enumerate(lobes):
            halo = np.maximum(halo, _organic(h, w, seed * 10 + k, rx * 1.45, ry * 1.45, cx, cy, 0.3, 0.5))
            core = np.maximum(core, _organic(h, w, seed * 10 + k + 5, rx, ry, cx, cy, 0.3, 0.22))
        dr = drops(h, w, 46, seed * 7, 1.5, 6.0, sx=0.24, sy=0.24)
        put(sl, halo * 0.34, oil_h, rough=0.5)
        put(sl, np.maximum(core * 0.86, dr * 0.72), oil_c, rough=0.2)
    sl, h, w = cell("aceite_3")
    dr = drops(h, w, 70, 31, 1.5, 9.0, sx=0.2, sy=0.2) + drops(h, w, 5, 32, 10, 18, sx=0.1, sy=0.1)
    put(sl, cv2.GaussianBlur(np.clip(dr, 0, 1), (0, 0), 6 * Q) * 0.3, oil_h, rough=0.5)
    put(sl, np.clip(dr, 0, 1) * 0.8, oil_c, rough=0.2)
    # ---- the wet gutter: a dark glossy streak that fades at both ends
    sl, h, w = cell("agua")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n = fbm((h, w), 60 * Q, 41, 3) - 0.5
    cxl = 0.5 + n * 0.5
    prof = np.clip(1 - np.abs(xx / w - cxl) / (0.3 + 0.12 * fbm((h, w), 40 * Q, 42, 2)), 0, 1)
    ends = np.clip(np.minimum(yy, h - 1 - yy) / (0.12 * h), 0, 1)
    wet = np.clip(prof * 2.2, 0, 1) * ends
    put(sl, wet * 0.5, np.array([0.02, 0.02, 0.021], np.float32), rough=0.1)
    # ---- manhole: concrete collar, iron frame and a studded cover
    sl, h, w = cell("alcantarilla")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ppm = w / 1.05
    X = (xx - w / 2) / ppm; Y = (yy - h / 2) / ppm; R = np.sqrt(X * X + Y * Y)
    collar = _organic(h, w, 51, 0.455, 0.455, wob=0.05, edge=0.05, square=True, scale=0.2)
    conc = (np.array([0.27, 0.255, 0.228], np.float32)[None, None] * (0.72 + 0.56 * fbm((h, w), 30 * Q, 52, 4))[..., None])
    conc = conc * (1 - 0.35 * np.clip((np.maximum(np.abs(X), np.abs(Y)) - 0.36) / 0.12, 0, 1))[..., None]          # grime toward the asphalt
    put(sl, collar, conc, rough=0.92, metal=0.0, height=0.0)
    crk = Image.new("L", (w, h), 0); dcr = ImageDraw.Draw(crk)
    for a0 in (0.6, 2.3, 3.9, 5.4):
        p = [(w / 2 + math.cos(a0) * 0.34 * ppm, h / 2 + math.sin(a0) * 0.34 * ppm)]
        for i in range(7):
            a0 += rng.normal(0, 0.25); p.append((p[-1][0] + math.cos(a0) * 0.03 * ppm, p[-1][1] + math.sin(a0) * 0.03 * ppm))
        dcr.line(p, fill=255, width=Q)
    crm = cv2.GaussianBlur(np.asarray(crk, np.float32) / 255.0, (0, 0), 0.5 * Q) * collar
    put(sl, crm * 0.85, np.array([0.03, 0.028, 0.026], np.float32), height=-1.5)
    iron = np.array([0.062, 0.056, 0.052], np.float32)[None, None] * (0.7 + 0.6 * fbm((h, w), 18 * Q, 53, 4))[..., None]
    rust = fbm((h, w), 40 * Q, 54, 3)[..., None]
    iron = iron * (1 - 0.3 * rust) + np.array([0.10, 0.058, 0.034], np.float32) * 0.3 * rust
    ring = np.clip((0.345 - R) * ppm / (1.2 * Q) + 0.5, 0, 1)
    put(sl, ring, iron * 0.8, rough=0.72, metal=0.4, height=0.6)
    gap = np.clip(1 - np.abs(R - 0.312) * ppm / (1.3 * Q), 0, 1)
    cover = np.clip((0.306 - R) * ppm / (1.0 * Q) + 0.5, 0, 1)
    per = 0.034
    st = ((np.mod(X + 100, per) / per - 0.5) ** 2 + (np.mod(Y + 100, per) / per - 0.5) ** 2) < 0.11
    st2 = ((np.mod(X + per / 2 + 100, per) / per - 0.5) ** 2 + (np.mod(Y + per / 2 + 100, per) / per - 0.5) ** 2) < 0.11
    studs = cv2.GaussianBlur(((st | st2) & (R < 0.275) & (R > 0.085)).astype(np.float32), (0, 0), 0.7 * Q)
    ang = np.arctan2(Y, X)
    star = cv2.GaussianBlur(((R < 0.07) & (np.cos(ang * 8) > 0.2) | (R < 0.022)).astype(np.float32), (0, 0), 0.7 * Q)
    rim = np.clip(1 - np.abs(R - 0.29) * ppm / (2.0 * Q), 0, 1)
    relief = np.clip(studs + star + rim, 0, 1)
    put(sl, cover, iron * (0.72 + 0.5 * relief[..., None]), rough=0.68 - 0.12 * relief, metal=0.45, height=0.6)
    hg[sl] += relief * cover * 2.2
    put(sl, gap * 0.95, np.array([0.012, 0.011, 0.01], np.float32), rough=0.8, metal=0.0, height=-2.0)
    for sx in (-1, 1):
        slot = ((np.abs(X - sx * 0.215) < 0.022) & (np.abs(Y) < 0.009)).astype(np.float32)
        put(sl, cv2.GaussianBlur(slot, (0, 0), 0.6 * Q), np.array([0.008, 0.008, 0.008], np.float32), rough=0.9, metal=0.0, height=-2.0)
    # ---- water meter lid for the sidewalks
    sl, h, w = cell("tapa")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ppm = w / 0.3
    X = (xx - w / 2) / ppm; Y = (yy - h / 2) / ppm
    frame = ((np.abs(X) < 0.135) & (np.abs(Y) < 0.205)).astype(np.float32)
    lid = ((np.abs(X) < 0.118) & (np.abs(Y) < 0.188)).astype(np.float32)
    irn = np.array([0.062, 0.056, 0.052], np.float32)[None, None] * (0.7 + 0.6 * fbm((h, w), 14 * Q, 61, 4))[..., None]
    rs = fbm((h, w), 22 * Q, 62, 3)[..., None]
    irn = irn * (1 - 0.35 * rs) + np.array([0.11, 0.06, 0.034], np.float32) * 0.35 * rs
    put(sl, cv2.GaussianBlur(frame, (0, 0), 0.8 * Q), irn * 0.75, rough=0.72, metal=0.4, height=0.3)
    dia = (np.abs(np.mod((X + Y) * 60, 2.0) - 1.0) < 0.22) | (np.abs(np.mod((X - Y) * 60, 2.0) - 1.0) < 0.22)
    rel = cv2.GaussianBlur((dia & (lid > 0)).astype(np.float32), (0, 0), 0.6 * Q)
    put(sl, cv2.GaussianBlur(lid, (0, 0), 0.6 * Q), irn * (0.75 + 0.45 * rel[..., None]), rough=0.68 - 0.12 * rel, metal=0.45, height=0.5)
    hg[sl] += rel * lid * 1.6
    edge = cv2.GaussianBlur(((frame > 0) & (lid < 1)).astype(np.float32), (0, 0), 0.5 * Q)
    slot = ((np.abs(X) < 0.03) & (np.abs(Y + 0.15) < 0.008)).astype(np.float32)
    put(sl, cv2.GaussianBlur(slot, (0, 0), 0.5 * Q), np.array([0.008, 0.008, 0.008], np.float32), rough=0.9, metal=0.0, height=-1.5)
    # ---- asphalt patch with a tar-sealed edge
    def asphalt_patch(name, seed, col, tar=True, rx=0.47, ry=0.46):
        sl, h, w = cell(name)
        body = _organic(h, w, seed, rx, ry, wob=0.05, edge=0.035, square=True, scale=0.1)
        agg = fbm((h, w), 2.5 * Q, seed + 1, 2); big = fbm((h, w), 50 * Q, seed + 2, 3)
        c = np.asarray(col, np.float32)[None, None] * (0.62 + 0.6 * agg + 0.5 * (big - 0.5))[..., None]
        wear = 1 - 0.55 * np.clip(fbm((h, w), 34 * Q, seed + 7, 4) * 3.0 - 1.35, 0, 1)                             # the old road shows through
        put(sl, body * 0.9 * wear, c, rough=0.95, metal=0.0, height=0.5)
        hg[sl] += (agg - 0.5) * body * 1.2
        if tar:
            e = cv2.GaussianBlur(body, (0, 0), 2.2 * Q)
            line = np.clip(1 - np.abs(e - 0.5) / 0.3, 0, 1) * np.clip(fbm((h, w), 26 * Q, seed + 3, 2) * 2.2 - 0.35, 0, 1)
            put(sl, line * 0.8, np.array([0.014, 0.014, 0.015], np.float32), rough=0.32, height=0.9)
        return sl, h, w, body
    asphalt_patch("parche", 71, (0.098, 0.096, 0.097))
    sl, h, w, body = asphalt_patch("parche_2", 75, (0.26, 0.25, 0.228), tar=False, rx=0.485, ry=0.44)
    crk = Image.new("L", (w, h), 0); dcr = ImageDraw.Draw(crk)
    for k in range(3):
        x = w * (0.2 + 0.3 * k + rng.uniform(-0.05, 0.05)); p = [(x, 0)]
        while p[-1][1] < h:
            p.append((p[-1][0] + rng.normal(0, 5 * Q), p[-1][1] + rng.uniform(6, 14) * Q))
        dcr.line(p, fill=255, width=Q)
    put(sl, cv2.GaussianBlur(np.asarray(crk, np.float32) / 255.0, (0, 0), 0.5 * Q) * body * 0.85, np.array([0.04, 0.038, 0.035], np.float32), height=-1.5)
    # ---- trench across the street: a strip of newer, darker asphalt between two tar lines
    sl, h, w = cell("zanja")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n = fbm((h, w), 46 * Q, 81, 3) - 0.5
    v = (yy / h - 0.5) / (0.36 + 0.1 * n)
    body = np.clip((1 - np.abs(v)) / 0.07, 0, 1) * np.clip(np.minimum(xx, w - 1 - xx) / (10.0 * Q), 0, 1)
    agg = fbm((h, w), 2.5 * Q, 82, 2); big = fbm((h, w), 70 * Q, 83, 3)
    c = np.array([0.10, 0.098, 0.099], np.float32)[None, None] * (0.6 + 0.6 * agg + 0.5 * (big - 0.5))[..., None]
    put(sl, body * 0.86, c, rough=0.95, metal=0.0, height=-0.4)
    hg[sl] += (agg - 0.5) * body * 1.2
    line = np.clip(1 - np.abs(np.abs(v) - 0.97) / 0.09, 0, 1) * np.clip(fbm((h, w), 30 * Q, 84, 2) * 2.4 - 0.5, 0, 1) * np.clip(np.minimum(xx, w - 1 - xx) / (10.0 * Q), 0, 1)
    put(sl, line * 0.9, np.array([0.008, 0.008, 0.009], np.float32), rough=0.28, height=0.5)
    # ---- a long crack with branches
    sl, h, w = cell("grieta")
    crk = Image.new("L", (w, h), 0); dcr = ImageDraw.Draw(crk)
    def walk(p0, a0, n, step, wid, branch=0.0):
        p = [p0]; a = a0
        for i in range(n):
            a += rng.normal(0, 0.3); a = a0 + (a - a0) * 0.85
            q = (p[-1][0] + math.cos(a) * step * Q, p[-1][1] + math.sin(a) * step * Q)
            if not (4 * Q < q[0] < w - 4 * Q and 4 * Q < q[1] < h - 4 * Q):
                break
            p.append(q)
            if branch and rng.random() < branch:
                walk(q, a + rng.choice([-1, 1]) * rng.uniform(0.6, 1.2), int(rng.integers(3, 9)), step * 0.8, max(1, wid - 1))
        if len(p) > 1:
            dcr.line(p, fill=255, width=wid)
    walk((8 * Q, h * 0.55), 0.0, 90, 9, 2 * Q, branch=0.16)
    cm = np.asarray(crk, np.float32) / 255.0
    put(sl, cv2.GaussianBlur(cm, (0, 0), 5 * Q) * 0.9, np.array([0.03, 0.028, 0.026], np.float32), rough=0.9)
    put(sl, np.clip(cv2.GaussianBlur(cm, (0, 0), 0.6 * Q) * 1.6, 0, 1) * 0.92, np.array([0.008, 0.008, 0.008], np.float32), rough=0.9, height=-2.5)
    # ---- a splash of cement left by some building work
    sl, h, w = cell("cemento")
    blob = _organic(h, w, 91, 0.3, 0.3, wob=0.4, edge=0.25) 
    dr = drops(h, w, 60, 92, 1.0, 5.0, sx=0.26, sy=0.26)
    cc = np.array([0.46, 0.45, 0.42], np.float32)[None, None] * (0.75 + 0.5 * fbm((h, w), 10 * Q, 93, 3))[..., None]
    put(sl, np.clip(np.maximum(blob * 0.8, dr * 0.7), 0, 1), cc, rough=0.9, metal=0.0, height=0.8)
    # ---- write
    def down(a):
        return cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    A = down(al); RGB = down(rgb * al[..., None]) / np.maximum(A, 1e-4)[..., None]
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(A < 0.02, return_distances=False, return_indices=True)
    RGB = RGB[idx[0], idx[1]]
    u8 = (np.dstack([srgb_oetf(np.clip(RGB, 0, 1)), np.clip(A, 0, 1)]) * 255 + 0.5).astype(np.uint8)
    dst = os.path.join(WORK, "tex", "decals_base.webp"); tmp = dst + ".tmp.webp"
    Image.fromarray(u8, "RGBA").save(tmp, "WEBP", quality=90, method=6, exact=True)
    os.replace(tmp, dst)
    Hd = down(hg)
    nrm = normal_from_height(Hd * 1.6, wrap=False)
    save_webp(os.path.join(WORK, "tex", "decals_nrm.webp"), renorm(nrm), 90)
    Ro = down(ro)[idx[0], idx[1]]; Me = down(me)[idx[0], idx[1]]
    orm = np.stack([np.ones_like(Ro), np.clip(Ro, 0.04, 1), np.clip(Me, 0, 1)], -1)
    save_webp(os.path.join(WORK, "tex", "decals_orm.webp"), cv2.resize(orm, (512, 512), interpolation=cv2.INTER_AREA), 85)
    cells = {k: dict(uv=[round(v[0][0] / W, 5), round(1 - v[0][3] / H, 5), round(v[0][2] / W, 5), round(1 - v[0][1] / H, 5)], size=list(v[1])) for k, v in DEC["cells"].items()}
    save_json(os.path.join(WORK, "decals.json"), dict(size=[W, H], cells=cells))
    bg = np.full((H, W, 3), 0.36, np.float32) * (0.8 + 0.4 * fbm((H, W), 3, 5, 2))[..., None]
    f = u8.astype(np.float32) / 255
    pv = f[..., :3] * f[..., 3:] + bg * (1 - f[..., 3:])
    sheet = np.concatenate([pv, nrm[..., :3], np.repeat(cv2.resize(orm[..., 1], (W, H))[..., None], 3, 2)], 1)
    cv2.imwrite(os.path.join(PREV, "decals_sheet.jpg"), (cv2.resize(sheet, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)[:, :, ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("decals atlas %dx%d, base %d bytes" % (W, H, os.path.getsize(dst)))


def pack(S, W=2048, gut=6):
    items = sorted(S.values(), key=lambda s: -s.h)
    x = y = gut; row = 0
    pos = {}
    for s in items:
        if x + s.w + gut > W:
            x = gut; y += row + gut; row = 0
        pos[s.name] = (x, y); x += s.w + gut; row = max(row, s.h)
    H = y + row + gut
    H = int(math.ceil(H / 256.0) * 256)
    return pos, H


def main():
    S = make_signs()
    W = 2048
    pos, H = pack(S, W)
    atlas = np.zeros((H, W, 4), np.float32)
    rects = {}
    for name, s in S.items():
        r = s.result(); x, y = pos[name]
        atlas[y:y + s.h, x:x + s.w] = r
        rects[name] = dict(uv=[round(x / W, 5), round(1 - (y + s.h) / H, 5), round((x + s.w) / W, 5), round(1 - y / H, 5)], size=[s.w_m, s.h_m])
    # colour bleed into the transparent texels (no dark fringes when filtered / mip mapped)
    a = atlas[..., 3]
    rgb = atlas[..., :3].copy()
    known = a > 0.02
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    rgb = rgb[idx[0], idx[1]]
    out = np.dstack([np.clip(rgb, 0, 1), np.clip(a, 0, 1)])
    u8 = (out * 255 + 0.5).astype(np.uint8)
    dst = os.path.join(WORK, "tex", "rotulos_base.webp"); tmp = dst + ".tmp.webp"
    Image.fromarray(u8, "RGBA").save(tmp, "WEBP", quality=88, method=6, exact=True)
    os.replace(tmp, dst)
    save_json(os.path.join(WORK, "rotulos.json"), dict(size=[W, H], rects=rects))
    # preview on a wall-coloured background
    bg = np.full((H, W, 3), (0.62, 0.52, 0.42), np.float32)
    pv = out[..., :3] * out[..., 3:] + bg * (1 - out[..., 3:])
    cv2.imwrite(os.path.join(PREV, "rotulos_sheet.jpg"), (pv[:, :, ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("rotulos atlas %dx%d, %d signs, %d bytes" % (W, H, len(S), os.path.getsize(dst)))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "signs":
        main()
    if len(sys.argv) < 2 or sys.argv[1] == "plants":
        make_foliage()
    if len(sys.argv) < 2 or sys.argv[1] == "road":
        make_decals()
