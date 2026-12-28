"""Everything with letters: number plates, stickers of the cars, the hot dog cart, signs, the two billboards of the viaduct.
All names are invented.  Writes work/tex/placas_base.webp, work/tex/letras_base.webp (RGBA) and work/letras.json (uv rects, metres).

    python3 rotulos.py"""
import cfg
from cfg import *
import math, json
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FD = "/usr/share/fonts/"
F = dict(neg=FD + "opentype/inter/InterDisplay-Black.otf", negi=FD + "opentype/inter/InterDisplay-BlackItalic.otf", bold=FD + "opentype/inter/InterDisplay-Bold.otf", mono=FD + "truetype/jetbrains-mono/JetBrainsMono-ExtraBold.ttf",
         seri=FD + "truetype/crosextra/Caladea-BoldItalic.ttf", carl=FD + "truetype/crosextra/Carlito-Bold.ttf", carli=FD + "truetype/crosextra/Carlito-BoldItalic.ttf", cond=FD + "truetype/liberation/LiberationSansNarrow-Bold.ttf")
if not os.path.exists(F["cond"]):
    F["cond"] = F["carl"]
if not os.path.exists(F["negi"]):
    F["negi"] = FD + "opentype/inter/InterDisplay-BoldItalic.otf"
SS = 3


class Hoja:
    def __init__(self, w, h, fondo=None):
        self.w, self.h = int(w), int(h); self.im = Image.new("RGBA", (self.w * SS, self.h * SS), (0, 0, 0, 0) if fondo is None else tuple(fondo) + (255,)); self.d = ImageDraw.Draw(self.im)

    def caja(self, x0, y0, x1, y1, col, r=0, borde=None, g=0):
        self.d.rounded_rectangle([v * SS for v in (x0, y0, x1, y1)], r * SS, fill=None if col is None else tuple(col) + (255,), outline=None if borde is None else tuple(borde) + (255,), width=int(g * SS))

    def texto(self, t, x0, y0, x1, y1, f="neg", col=(255, 255, 255), al="c", borde=None, g=0, alto=1.0, estira=True):
        bw, bh = (x1 - x0) * SS, (y1 - y0) * SS; s = 400; fo = ImageFont.truetype(F[f], s); b = fo.getbbox(t, stroke_width=0); tw, th = b[2] - b[0], b[3] - b[1]
        k = min(bw / tw, bh * alto / th); s = max(6, int(400 * k)); fo = ImageFont.truetype(F[f], s); b = fo.getbbox(t); tw, th = b[2] - b[0], b[3] - b[1]
        cv = Image.new("RGBA", (tw + 60, th + 60), (0, 0, 0, 0)); d = ImageDraw.Draw(cv)
        d.text((30 - b[0], 30 - b[1]), t, font=fo, fill=tuple(col) + (255,), stroke_width=int(g * SS), stroke_fill=None if borde is None else tuple(borde) + (255,))
        if estira and tw < bw * .98:                                   # wide lettering fills its strip
            cv = cv.resize((int(cv.width * min(1.35, bw / tw)), cv.height), Image.LANCZOS); tw = int(tw * min(1.35, bw / tw))
        px = x0 * SS + ((bw - cv.width) / 2 if al == "c" else -30 if al == "l" else bw - cv.width + 30); py = y0 * SS + (bh - cv.height) / 2
        self.im.alpha_composite(cv, (max(0, int(px)), max(0, int(py)))) if px >= 0 and py >= 0 else self.im.paste(cv, (int(px), int(py)), cv)

    def poli(self, p, col):
        self.d.polygon([(x * SS, y * SS) for x, y in p], fill=tuple(col) + (255,))

    def circ(self, x, y, r, col=None, borde=None, g=0):
        self.d.ellipse([(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill=None if col is None else tuple(col) + (255,), outline=None if borde is None else tuple(borde) + (255,), width=int(g * SS))

    def lista(self):
        return self.im.resize((self.w, self.h), Image.LANCZOS)


PLACAS = ["TOM 07A", "PAR 32K", "GUI 05B", "CHP 44E", "MAL 81G", "RUM 19D", "VIE 23R", "BAJ 60T", "SON 88V", "CUA 15M", "FAR 71S", "GOZ 33L", "TRM 62N", "PAN 09C", "UVA 47J", "MAN 56F", "CAL 28H", "NEO 20P", "BOM 14W", "TRO 39X"]


def placas():
    """Number plates, 5 x 4 cells of 200 x 100 px in a 1024 x 512 atlas (flota.placa reads the same grid)."""
    A = Image.new("RGB", (1024, 512), (226, 227, 222)); rs = np.random.RandomState(8)
    for i, t in enumerate(PLACAS):
        fondo = [(228, 229, 224), (226, 227, 222), (236, 214, 120), (222, 223, 216), (230, 226, 208)][(i * 3 + i // 5) % 5]; h = Hoja(200, 100, fondo); h.caja(3, 3, 197, 97, None, 8, (28, 34, 66), 2.4)
        h.texto("VENEZUELA", 52, 8, 148, 23, "bold", (28, 34, 66)); h.texto(t, 11, 27, 189, 78, "mono", (24, 28, 52), alto=1.0); h.texto(("DISTRITO CAPITAL", "MIRANDA", "DISTRITO CAPITAL", "ARAGUA")[i % 4], 46, 81, 154, 93, "bold", (28, 34, 66))
        for x in (18, 182):
            h.circ(x, 15, 3.2, (120, 120, 118)); h.circ(x, 15, 1.6, (60, 60, 60))
        q = np.asarray(h.lista().convert("RGB"), np.float32); mg = cv2.resize(rs.rand(7, 12).astype(np.float32), (200, 100), interpolation=cv2.INTER_CUBIC); y = np.linspace(0, 1, 100)[:, None]; suc = rs.uniform(.05, .45)      # each with its own dirt, more at the bottom
        q *= (1 - suc * np.clip(.25 + .9 * y ** 2 - .8 * mg, 0, 1))[..., None] * np.array([1, .985, .95]); A.paste(Image.fromarray(np.clip(q, 0, 255).astype(np.uint8)), ((i % 5) * 200, (i // 5) * 100))
    A.save(os.path.join(WORK, "tex", "placas_base.webp"), quality=88, method=6)


B = (240, 240, 238); N = (14, 14, 16); R = (206, 26, 30); AZ = (24, 74, 178); AM = (246, 196, 20); VE = (26, 122, 58); NA = (232, 98, 18); MO = (108, 40, 178); RO = (232, 40, 120)


def _c(w, h, fn, fondo=None):
    q = Hoja(w, h, fondo); fn(q, w, h); return q.lista()


def piezas():
    """name -> (image, width in metres, height in metres)"""
    o = {}
    def tira(t, col, f="negi", borde=None, g=0, w=312, h=52):
        return _c(w, h, lambda q, W, H: q.texto(t, 4, 4, W - 4, H - 4, f, col, borde=borde, g=g))
    # ---- stickers of the cars
    o["cal_bombazo"] = (tira("BOMBAZO 12", B), .62, .103)
    o["cal_maleta"] = (tira("MALETA SHOW", AM), .62, .103)
    o["cal_puro"] = (tira("PURO BAJO", R, "neg", B, 3), .55, .092)
    o["cal_suena"] = (tira("SUENA DURO", B, "carli"), .55, .092)
    o["cal_turbo"] = (tira("TURBO CHICHA", NA), .60, .10)
    o["cal_viernes"] = (tira("VIERNES CLUB", B, "seri"), .60, .10)
    def visera(t, c1, c2):
        return _c(420, 60, lambda q, W, H: (q.caja(0, 0, W, H, c1), q.texto(t, 34, 11, W - 34, H - 11, "negi", c2)))
    o["vis_suena"] = (visera("SUENA DURO", N, AM), 1.0, .142); o["vis_viernes"] = (visera("VIERNES CLUB", AZ, B), 1.0, .142)
    def redonda(t1, t2, c1, c2):
        def f(q, W, H):
            q.circ(W / 2, H / 2, W / 2 - 2, c1); q.circ(W / 2, H / 2, W / 2 - 9, None, c2, 4); q.texto(t1, 22, H * .26, W - 22, H * .52, "neg", c2); q.texto(t2, 34, H * .56, W - 34, H * .72, "bold", c2)
        return _c(150, 150, f)
    o["red_corneta"] = (redonda("LA CORNETA", "MAYOR", R, B), .16, .16); o["red_chispa"] = (redonda("CHISPA", "RACING", N, AM), .16, .16)
    def llama(q, W, H):
        rs = np.random.RandomState(4)
        for col, k in ((R, 1.0), (NA, .78), (AM, .5)):
            p = [(0, H)]; x = 0
            while x < W:
                a = H * (1 - k * (.35 + .6 * rs.rand()) * (1 - x / W) ** .5); p += [(x + 18, a), (x + 34, H - 8 * k)]; x += 34
            q.poli(p + [(W, H)], col)
    o["llamas"] = (_c(420, 110, llama), 1.1, .29)
    def franja(q, W, H):
        q.caja(0, 0, W, H * .52, B); q.caja(0, H * .66, W, H * .84, B)
    o["franja"] = (_c(64, 96, franja), .30, .45)
    # ---- hot dog cart
    def perros(q, W, H):
        q.caja(0, 0, W, H, (196, 22, 26)); q.caja(6, 6, W - 6, H - 6, None, 4, AM, 4); q.texto("PERROS CALIENTES", 22, 14, W - 22, H * .56, "neg", AM, borde=(90, 0, 0), g=2); q.texto("EL PANA DE LA PARROQUIA", 40, H * .62, W - 40, H - 16, "bold", B)
    o["perros"] = (_c(512, 120, perros), 1.55, .363)
    def menu(q, W, H):
        q.caja(0, 0, W, H, (24, 30, 26)); q.caja(4, 4, W - 4, H - 4, None, 2, (120, 84, 44), 5)
        for i, (a, b) in enumerate((("NORMAL", "800"), ("CON TODO", "1200"), ("DOBLE", "1800"), ("MALTA", "600"), ("PAPITAS", "400"))):
            y = 44 + i * 30; q.texto(a, 16, y, W * .64, y + 20, "carl", B, "l", estira=False); q.texto(b, W * .66, y, W - 16, y + 20, "carl", AM, "r", estira=False)
        q.texto("PERROS", 24, 12, W - 24, 36, "neg", R)
    o["menu"] = (_c(200, 204, menu), .46, .47)
    # ---- the street
    def est(q, W, H):
        q.caja(0, 0, W, H, AZ, 8); q.caja(5, 5, W - 5, H - 5, None, 6, B, 4); q.texto("E", W * .26, 16, W * .74, H * .58, "neg", B); q.texto("ESTACIONAMIENTO", 14, H * .64, W - 14, H * .76, "bold", B); q.texto("DE LOS ESTADIOS", 14, H * .80, W - 14, H * .91, "bold", B)
    o["estac"] = (_c(190, 230, est), .75, .908)
    def calle(q, W, H):
        q.caja(0, 0, W, H, (18, 84, 52), 6); q.caja(4, 4, W - 4, H - 4, None, 4, B, 3); q.texto("CALLE LOS ESTADIOS", 18, 12, W - 18, H - 12, "bold", B)
    o["calle"] = (_c(420, 74, calle), 1.10, .194)
    def vig(q, W, H):
        q.caja(0, 0, W, H, (236, 234, 224), 3); q.texto("VIGILANCIA", 12, 10, W - 12, H - 10, "bold", (24, 40, 90))
    o["vigila"] = (_c(230, 52, vig), .80, .181)
    def nopar(q, W, H):
        q.texto("NO ESTACIONE", 6, 4, W - 6, H * .48, "carl", (150, 24, 24)); q.texto("FRENTE A LA REJA", 6, H * .54, W - 6, H - 4, "carl", (150, 24, 24))
    o["noest"] = (_c(360, 110, nopar), 1.9, .58)
    # ---- billboards on the viaduct (invented: a car sound shop and a chicha)
    def valla1(q, W, H):
        for i in range(int(H)):
            t = i / H; q.d.line([(0, i * SS), (W * SS, i * SS)], fill=(int(30 + 70 * t), int(8 + 14 * t), int(80 + 90 * t), 255), width=SS + 1)
        for r, c in ((150, (20, 18, 24)), (128, (52, 50, 60)), (112, (18, 16, 22)), (44, (240, 60, 130)), (30, (255, 150, 200))):
            q.circ(W * .27, H * .58, r * H / 420, c)
        q.texto("LA MALETA", W * .50, H * .10, W * .96, H * .36, "negi", AM); q.texto("QUE SUENA", W * .50, H * .38, W * .96, H * .58, "negi", B); q.texto("SONIDO PARA TU CARRO", W * .50, H * .68, W * .96, H * .78, "bold", B); q.texto("BOMBAZO", W * .50, H * .82, W * .80, H * .95, "neg", (255, 120, 180))
    o["valla1"] = (_c(456, 267, valla1), 9.0, 5.27)
    def valla2(q, W, H):
        for i in range(int(H)):
            t = i / H; q.d.line([(0, i * SS), (W * SS, i * SS)], fill=(int(250 - 30 * t), int(196 - 90 * t), int(60 - 30 * t), 255), width=SS + 1)
        q.poli([(W * .70, H * .20), (W * .92, H * .20), (W * .88, H * .94), (W * .74, H * .94)], (246, 240, 226)); q.poli([(W * .705, H * .24), (W * .915, H * .24), (W * .907, H * .42), (W * .713, H * .42)], (214, 176, 120)); q.poli([(W * .83, H * .04), (W * .855, H * .05), (W * .82, H * .30), (W * .80, H * .30)], R)
        q.texto("CHICHA", W * .05, H * .14, W * .62, H * .50, "neg", (120, 34, 10)); q.texto("LA COLA", W * .05, H * .54, W * .62, H * .78, "seri", (255, 252, 240)); q.texto("BIEN FRIA", W * .05, H * .82, W * .44, H * .94, "bold", (120, 34, 10))
    o["valla2"] = (_c(456, 267, valla2), 9.0, 5.27)
    # ---- on the walls: hand painted
    def pinta(t, col, w=360, h=77):
        im = np.asarray(_c(w, h, lambda q, W, H: q.texto(t, 6, 8, W - 6, H - 8, "carl", col)), np.float32); rs = np.random.RandomState(len(t)); g = cv2.resize(rs.rand(h // 5 + 1, w // 5 + 1).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        im[..., 3] *= np.clip(1.25 - .75 * g, 0, 1); return Image.fromarray(im.astype(np.uint8))
    o["pinta1"] = (pinta("AQUI SE JUEGA CHAPITA", (24, 46, 120)), 2.9, .62); o["pinta2"] = (pinta("VIVA LA UCV", (150, 26, 30)), 2.2, .47)
    return o


def main():
    os.makedirs(os.path.join(WORK, "tex"), exist_ok=True)
    placas(); o = piezas(); A = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0)); J = {}; x = y = 4; fila = 0
    filas = []                                                    # shelves: y, next x, height
    for k, (im, w, h) in sorted(o.items(), key=lambda q: -q[1][0].height):
        f = next((f for f in filas if f[1] + im.width + 4 <= 1024 and im.height <= f[2]), None)
        if f is None:
            f = [y, 4, im.height]; filas.append(f); y += im.height + 6
            if y > 1024:
                raise SystemExit("letras: atlas full at " + k)
        x, yy = f[1], f[0]; f[1] += im.width + 6
        A.paste(im, (x, yy)); J[k] = dict(uv=[x / 1024, 1 - (yy + im.height) / 1024, (x + im.width) / 1024, 1 - yy / 1024], w=w, h=h)
    a = np.asarray(A, np.float32); al = a[..., 3:] / 255                         # bleed the colour under the transparent texels
    c = a[..., :3] * al; m = al.copy()
    for s in (1, 2, 4, 8):
        c2 = cv2.GaussianBlur(c, (0, 0), s); m2 = cv2.GaussianBlur(m, (0, 0), s)[..., None]; q = m < .01; c = np.where(q, c2, c); m = np.where(q, m2, m)
    rgb = np.where(al > .01, a[..., :3], c / np.maximum(m, 1e-3))
    Image.fromarray(np.concatenate([np.clip(rgb, 0, 255), a[..., 3:]], 2).astype(np.uint8), "RGBA").save(os.path.join(WORK, "tex", "letras_base.webp"), quality=88, method=6, exact=True)
    json.dump(J, open(os.path.join(WORK, "letras.json"), "w"))
    f = Image.new("RGB", (1024, 1024), (90, 94, 100)); f.paste(A, (0, 0), A); f.save(os.path.join(PREV, "letras.png"))
    print("atlas used up to", y + fila, "| letras %d KB, placas %d KB" % tuple(os.path.getsize(os.path.join(WORK, "tex", n)) // 1024 for n in ("letras_base.webp", "placas_base.webp")))


if __name__ == "__main__":
    main()
