"""Step: signs, notice boards, flyers, the metal letters, the banner, stains -> work/tex/u_rotulos_base.webp (RGBA atlas)
+ work/rotulos.json (uv rects and sizes in metres).

Everything is drawn here with the sign painter kit of tools/stage/signs.py; every name is generic or invented.

    python3 rotulos.py          writes the atlas and previews/rotulos_sheet.jpg
"""
import cfg
from cfg import *
import math
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import signs as SG
from signs import Sign, C, fbm

SS = SG.SS
FD = "/usr/share/fonts/"
SG.FONTS.update(
    mono=FD + "truetype/jetbrains-mono/JetBrainsMono-Bold.ttf",
    monor=FD + "truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
    tw=FD + "truetype/liberation/LiberationMono-Bold.ttf",
    disp=FD + "opentype/inter/InterDisplay-Black.otf",
    dispb=FD + "opentype/inter/InterDisplay-Bold.otf",
    dispx=FD + "opentype/inter/InterDisplay-ExtraBold.otf",
    semi=FD + "opentype/inter/Inter-SemiBold.otf",
    carl=FD + "truetype/crosextra/Carlito-Bold.ttf",
    seri=FD + "truetype/crosextra/Caladea-BoldItalic.ttf",
)
C.update(papel=(238, 236, 226), amar_p=(240, 222, 110), rosa_p=(236, 170, 180), verde_p=(170, 214, 160), azul_p=(160, 200, 232), nar_p=(240, 170, 96),
         azul_inst=(22, 48, 96), tinta=(30, 34, 60), marcador=(26, 60, 150), bronce=(58, 50, 42), tela=(232, 228, 214), corcho=(150, 108, 66))

def ctext(s, txt, rect, font="dispb", col="negro", align="c", alpha=1.0, track=0.0, fit_h=1.0, mask_only=False):
    """Crisp (printed / cast) lettering inside rect (metres x0, y0, x1, y1): as large as fits."""
    k = s.W / s.w_m
    x0, y0, x1, y1 = [v * k for v in rect]
    bw, bh = x1 - x0, y1 - y0
    size = int(bh * 1.25 * fit_h)
    while True:
        f = ImageFont.truetype(SG.FONTS[font], size)
        adv = [f.getlength(ch) + track * size for ch in txt]
        bb = f.getbbox("EHÁ" if txt.upper() == txt else "Ehpá")
        th = bb[3] - bb[1]
        if (sum(adv) <= bw and th <= bh * fit_h) or size < 6:
            break
        size = int(size * 0.96)
    tw = sum(adv)
    cx = x0 + (bw - tw) / 2 if align == "c" else (x0 if align == "l" else x1 - tw)
    cy = y0 + (bh - th) / 2 - bb[1]
    im = Image.new("L", (s.W, s.H), 0)
    d = ImageDraw.Draw(im)
    for ch, a_ in zip(txt, adv):
        d.text((cx, cy), ch, font=f, fill=255)
        cx += a_
    m = np.asarray(im, np.float32) / 255.0
    if mask_only:
        return m
    s.over(m * alpha, C[col] if isinstance(col, str) else col)
    return m


def box(s, rect, col, alpha=1.0):
    k = s.W / s.w_m
    x0, y0, x1, y1 = [int(round(v * k)) for v in rect]
    m = np.zeros((s.H, s.W), np.float32); m[max(0, y0):y1, max(0, x0):x1] = alpha
    s.over(m, C[col] if isinstance(col, str) else col)


def paper(s, seed):
    """Paper look for a finished flyer: soft creases, yellowing, a little dirt; alpha stays solid."""
    h, w = s.a.shape
    n = fbm((h, w), 50 * SS, seed + 301)
    fold = np.abs(np.sin(np.linspace(0, math.pi * 2, h, dtype=np.float32)))[:, None] * 0.03
    s.rgb *= (0.90 + 0.12 * n + fold)[..., None]
    s.rgb = s.rgb * 0.95 + 0.05 * np.array([0.80, 0.72, 0.52], np.float32)


def flyer(name, w, h, col, lines, seed, tabs=False, ppm=430, edge=True):
    """One sheet of paper. lines = [(text, y0, y1, font, colour[, hand])] with y as fractions of the height."""
    s = Sign(name, w, h, ppm, seed)
    s.rgb[:] = np.array(C[col], np.float32) / 255.0
    s.a[:] = 1.0
    for ln in lines:
        txt, y0, y1, font, c = ln[:5]
        hand = ln[5] if len(ln) > 5 else 0.0
        r = (w * 0.07, h * y0, w * 0.93, h * y1)
        if hand and (y1 - y0) * h > 0.05:
            s.text(txt, r, font=font, col=c, jitter=hand, seed=seed * 3 + int(y0 * 100))
        else:                                            # small lines stay crisp or nobody can read them
            ctext(s, txt, r, font=font, col=c)
    if tabs:                                             # tear-off strips at the bottom, some already gone
        k = s.W / s.w_m
        n = 8
        y0 = int(h * 0.84 * k)
        rng = np.random.default_rng(seed)
        for i in range(n):
            xa, xb = int(i * s.W / n), int((i + 1) * s.W / n)
            s.rgb[y0:, xa:xa + SS] *= 0.55
            if rng.random() < 0.38:
                s.a[y0 + int(rng.integers(0, 6)) * SS:, xa:xb] = 0.0
            else:
                for j in range(3):
                    yy = y0 + int((0.25 + 0.2 * j) * (s.H - y0))
                    s.rgb[yy:yy + SS, xa + 3 * SS:xb - 3 * SS] *= 0.45
        s.rgb[y0:y0 + SS] *= 0.6
    paper(s, seed)
    return s


def paste(dst, src, cx, cy, ang=0.0, shadow=True):
    """Composite the canvas of sign `src` on `dst`, centred at (cx, cy) metres and rotated by ang degrees."""
    k = dst.W / dst.w_m
    ks = src.W / src.w_m
    sc = k / ks
    M = cv2.getRotationMatrix2D((src.W / 2, src.H / 2), ang, sc)
    M[0, 2] += cx * k - src.W / 2; M[1, 2] += cy * k - src.H / 2
    rgb = cv2.warpAffine(src.rgb, M, (dst.W, dst.H), flags=cv2.INTER_AREA if sc < 0.8 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(src.a, M, (dst.W, dst.H), flags=cv2.INTER_LINEAR, borderValue=0)
    if shadow:
        off = int(0.006 * k)
        sh = cv2.GaussianBlur(np.roll(np.roll(a, off, 0), off, 1), (0, 0), 0.004 * k) * 0.45
        dst.over(sh, (20, 16, 12))
    a3 = a[..., None]
    out_a = a3 + dst.a[..., None] * (1 - a3)
    dst.rgb = np.where(out_a > 1e-6, (rgb * a3 + dst.rgb * dst.a[..., None] * (1 - a3)) / np.maximum(out_a, 1e-6), dst.rgb)
    dst.a = out_a[..., 0]


def pin(s, x, y, col):
    s.ellipse((x + 0.003, y + 0.003), 0.008, (30, 24, 20), seed=1)
    s.ellipse((x, y), 0.0075, C[col], seed=2)
    s.ellipse((x - 0.002, y - 0.002), 0.0025, (255, 255, 255), seed=3)


def aviso(seed, w=0.21, h=0.297):
    """A typed official notice nobody reads: heading and grey lines."""
    s = Sign("aviso%d" % seed, w, h, 430, seed)
    s.rgb[:] = np.array(C["papel"], np.float32) / 255.0; s.a[:] = 1.0
    ctext(s, "AVISO" if seed % 2 else "CIRCULAR", (w * 0.2, h * 0.07, w * 0.8, h * 0.15), font="tw", col="negro")
    rng = np.random.default_rng(seed)
    y = 0.2
    while y < 0.86:
        x1 = w * (0.9 if rng.random() > 0.2 else rng.uniform(0.4, 0.8))
        box(s, (w * 0.1, h * y, x1, h * y + 0.0022), (70, 70, 80), 0.75)
        y += 0.033 if rng.random() > 0.15 else 0.07
    s.ellipse((w * 0.72, h * 0.9), (0.028, 0.012), (60, 70, 150), seed=4, ring=0.002)     # a stamp
    paper(s, seed)
    return s


# ----------------------------------------------------------------------------------------------------------------------
def make():
    S = {}
    F = {}
    # ---------------------------------------------------------------- flyers
    F["tesis"] = flyer("afiche_tesis", 0.21, 0.297, "amar_p", [("SE HACEN", 0.06, 0.2, "disp", "negro"), ("TESIS", 0.21, 0.47, "disp", "rojo"),
                                                              ("rápido y sin preguntas", 0.52, 0.6, "mono", "negro"), ("cualquier carrera", 0.63, 0.7, "monor", "negro"),
                                                              ("(menos medicina)", 0.72, 0.78, "monor", "negro")], 11, tabs=True)
    F["calculo"] = flyer("afiche_calculo", 0.21, 0.297, "papel", [("CLASES DE", 0.06, 0.16, "dispb", "negro"), ("CÁLCULO III", 0.18, 0.36, "disp", "azul"),
                                                                 ("pasas o pasas", 0.42, 0.52, "seri", "rojo", 0.5), ("pregunta por el Gian", 0.57, 0.65, "mono", "negro"),
                                                                 ("también Física II", 0.68, 0.75, "monor", "negro")], 12, tabs=True)
    F["casco"] = flyer("afiche_casco", 0.24, 0.17, "rosa_p", [("VENDO CASCO", 0.08, 0.38, "disp", "negro"), ("CASI SIN GOLPES", 0.42, 0.70, "disp", "azul"),
                                                             ("ya me gradué", 0.77, 0.92, "seri", "rojo", 0.5)], 13)
    F["fiesta"] = flyer("afiche_fiesta", 0.30, 0.42, "azul_inst", [("FIESTA", 0.05, 0.25, "disp", "amarillo"), ("EN LA PARROQUIA", 0.27, 0.37, "dispb", "blanco"),
                                                                  ("VIERNES", 0.44, 0.58, "disp", "blanco"), ("9 PM", 0.59, 0.78, "disp", "amarillo"),
                                                                  ("trae tu hielo", 0.84, 0.93, "seri", "blanco", 0.5)], 14)
    F["copias"] = flyer("afiche_copias", 0.26, 0.16, "verde_p", [("FOTOCOPIAS", 0.08, 0.4, "disp", "negro"), ("Bs 50", 0.42, 0.8, "disp", "rojo"),
                                                                ("planta baja · no hay vuelto", 0.83, 0.94, "mono", "negro")], 15)
    F["asamblea"] = flyer("afiche_asamblea", 0.21, 0.297, "papel", [("ASAMBLEA", 0.07, 0.24, "disp", "rojo"), ("10 AM", 0.27, 0.5, "disp", "negro"),
                                                                   ("¡urgente!", 0.56, 0.68, "seri", "rojo", 0.6), ("(otra vez)", 0.72, 0.8, "monor", "negro"),
                                                                   ("Aula 12", 0.84, 0.93, "mono", "negro")], 16)
    s = flyer("afiche_torneo", 0.30, 0.42, "amar_p", [("GRAN TORNEO", 0.04, 0.16, "disp", "rojo"), ("DE CHAPITAS", 0.17, 0.29, "disp", "negro"),
                                                     ("VIERNES 4 PM", 0.62, 0.71, "dispb", "azul"), ("detrás de Petróleo", 0.73, 0.8, "mono", "negro"),
                                                     ("premio: una gavera", 0.84, 0.94, "seri", "rojo", 0.5)], 17)
    SG.chapa(s, (0.15, 0.42 * 0.455), 0.058, "rojo", "wave", seed=5)
    F["torneo"] = s
    F["busca"] = flyer("afiche_busca", 0.21, 0.297, "papel", [("SE BUSCA", 0.06, 0.2, "disp", "negro"), ("PANA", 0.22, 0.44, "disp", "rojo"), ("QUE BATEE", 0.46, 0.62, "disp", "negro"),
                                                             ("(zurdo mejor)", 0.68, 0.77, "seri", "azul", 0.5), ("pago con empanadas", 0.82, 0.9, "mono", "negro")], 18)
    F["alquila"] = flyer("afiche_alquila", 0.21, 0.297, "azul_p", [("SE ALQUILA", 0.06, 0.2, "disp", "negro"), ("HABITACIÓN", 0.22, 0.36, "disp", "azul"),
                                                                  ("solo estudiantes", 0.44, 0.53, "mono", "negro"), ("cerca del Metro", 0.57, 0.65, "monor", "negro"),
                                                                  ("no fiestas (casi)", 0.68, 0.76, "monor", "negro")], 19, tabs=True)
    F["calc"] = flyer("afiche_calc", 0.21, 0.20, "papel", [("PERDÍ MI", 0.07, 0.25, "dispb", "negro"), ("CALCULADORA", 0.27, 0.5, "disp", "rojo"),
                                                          ("recompensa:", 0.58, 0.72, "mono", "negro"), ("una malta", 0.74, 0.92, "seri", "azul", 0.5)], 20)
    F["apuntes"] = flyer("afiche_apuntes", 0.24, 0.17, "nar_p", [("CAMBIO APUNTES", 0.08, 0.38, "disp", "negro"), ("POR EMPANADAS", 0.42, 0.72, "disp", "azul"),
                                                                ("de Termo I · letra legible", 0.78, 0.93, "mono", "negro")], 21)
    F["termo"] = flyer("afiche_termo", 0.21, 0.15, "verde_p", [("GUÍA DE TERMO", 0.1, 0.45, "disp", "negro"), ("resuelta · en fotocopias", 0.55, 0.8, "mono", "negro")], 22)
    F["aviso1"] = aviso(1); F["aviso2"] = aviso(2); F["aviso3"] = aviso(3)
    # the ones that are also pasted on walls and columns
    for k in ("tesis", "fiesta", "torneo", "busca", "calculo", "asamblea"):
        S[F[k].name] = F[k]

    # ---------------------------------------------------------------- notice boards (cork, the flyers overlap)
    def board(name, w, h, items, seed):
        s = Sign(name, w, h, 430, seed)
        cork = np.array(C["corcho"], np.float32) / 255.0
        n1 = fbm((s.H, s.W), 5 * SS, seed + 1, 3); n2 = fbm((s.H, s.W), 60 * SS, seed + 2)
        s.rgb[:] = cork * (0.72 + 0.4 * n1[..., None]) * (0.9 + 0.2 * n2[..., None])
        s.a[:] = 1.0
        rng = np.random.default_rng(seed)
        for (key, cx, cy, ang) in items:
            f = F[key]
            paste(s, f, cx, cy, ang)
            pc = ("rojo", "azul", "amarillo", "verde", "blanco")[int(rng.integers(5))]
            # the pin sits at the top centre of the (rotated) sheet
            a = math.radians(ang)
            px = cx + (f.h_m / 2 - 0.012) * math.sin(a) * -1 * -1 * 0 + (f.h_m / 2 - 0.012) * math.sin(-a)
            py = cy - (f.h_m / 2 - 0.012) * math.cos(a)
            pin(s, px, py, pc)
        d = fbm((s.H, s.W), 80 * SS, seed + 5)
        s.rgb *= (0.92 + 0.1 * d)[..., None]
        S[name] = s

    board("cartelera_a", 1.38, 0.88, [("aviso1", 0.14, 0.2, 2), ("fiesta", 0.36, 0.26, -3), ("tesis", 0.62, 0.19, 4), ("asamblea", 0.86, 0.2, -2), ("calculo", 1.12, 0.21, 3),
                                      ("aviso2", 0.13, 0.66, -4), ("casco", 0.4, 0.68, 2), ("copias", 0.7, 0.55, -5), ("apuntes", 0.72, 0.76, 3), ("alquila", 1.0, 0.64, -2),
                                      ("calc", 1.24, 0.66, 5)], 31)
    board("cartelera_b", 1.33, 0.88, [("torneo", 0.2, 0.26, 3), ("busca", 0.48, 0.2, -4), ("aviso3", 0.72, 0.2, 2), ("alquila", 0.96, 0.21, -3), ("fiesta", 1.15, 0.6, 4),
                                      ("termo", 0.2, 0.62, -3), ("calc", 0.2, 0.78, 2), ("copias", 0.5, 0.58, 4), ("casco", 0.52, 0.77, -3), ("tesis", 0.82, 0.66, 3), ("aviso1", 1.18, 0.19, -2)], 32)

    # ---------------------------------------------------------------- door signs: dark blue enamel band, white letters by hand
    for name, txt, w in (("puerta_centro", "CENTRO DE ESTUDIANTES", 1.5), ("puerta_biblioteca", "BIBLIOTECA", 1.15), ("puerta_crudos", "LAB. DE CRUDOS", 1.2),
                         ("puerta_perforacion", "LAB. DE PERFORACIÓN", 1.5)):
        s = Sign(name, w, 0.21, 300, len(name))
        s.fill(C["azul_inst"], edge=0.004)
        s.fill(C["blanco"], (0.012, 0.012, w - 0.012, 0.018), edge=0.0); s.fill(C["blanco"], (0.012, 0.192, w - 0.012, 0.198), edge=0.0)
        s.text(txt, (0.06, 0.045, w - 0.06, 0.165), font="black", col="blanco", jitter=0.45, seed=3)
        s.weather(fade=0.14, chips=0.03, dirt=0.15, hold=0.97); S[name] = s
    # ---------------------------------------------------------------- the prohibition by the plate (and what somebody wrote under it)
    s = Sign("prohibido", 2.5, 0.78, 300, 40)
    s.text("PROHIBIDO JUGAR", (0.05, 0.03, 2.45, 0.27), font="black", col="rojo", jitter=0.8, seed=1)
    s.text("CHAPITAS", (0.35, 0.29, 2.15, 0.56), font="black", col="rojo", jitter=0.8, seed=2)
    s.text("LA DIRECCIÓN", (0.85, 0.585, 1.65, 0.655), font="bold", col="negro", jitter=0.5, seed=3)
    s.weather(fade=0.2, chips=0.06, dirt=0.15, hold=0.93)
    s.text("menos los viernes", (1.3, 0.665, 2.4, 0.765), font="seri", col="marcador", jitter=1.6, seed=4)
    S[s.name] = s
    s = Sign("promo", 0.62, 0.5, 300, 42)
    s.text("PROMO", (0.02, 0.02, 0.6, 0.22), font="blacki", col="azul", jitter=1.4, seed=6)
    s.text("2003", (0.06, 0.24, 0.56, 0.48), font="blacki", col="amarillo", shadow="azul", jitter=1.4, seed=7)
    s.weather(fade=0.3, chips=0.1, hold=0.85); S[s.name] = s
    s = Sign("corazon", 0.3, 0.24, 300, 43)
    pts = []
    for i in range(40):
        t = 2 * math.pi * i / 40
        pts.append((0.15 + 0.0068 * 16 * math.sin(t) ** 3, 0.11 - 0.0068 * (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))))
    s.poly(pts, C["marcador"], seed=1)
    s.poly([(0.15 + (x - 0.15) * 0.8, 0.108 + (y - 0.108) * 0.8) for x, y in pts], (0, 0, 0), rough=False)
    s.a[(s.rgb.sum(-1) < 0.01)] = 0.0
    s.text("J + M", (0.085, 0.07, 0.215, 0.13), font="seri", col="marcador", jitter=1.5, seed=2)
    s.weather(fade=0.25, chips=0.05, hold=0.8); S[s.name] = s

    # ---------------------------------------------------------------- the letters of the white building at the end of the street (with their own shadow)
    s = Sign("letras", 7.0, 1.72, 170, 50)
    k = s.W / s.w_m
    m = ctext(s, "ESCUELA DE INGENIERÍA", (0.05, 0.07, 6.80, 0.56), font="dispx", align="l", track=0.030, fit_h=0.98, mask_only=True)
    m = np.maximum(m, ctext(s, "DE PETRÓLEO", (0.05, 0.64, 6.80, 1.58), font="dispx", align="l", track=0.030, fit_h=0.98, mask_only=True))
    ox, oy = int(0.092 * k), int(0.084 * k)                                # sun from the left, 13 degrees off the wall: 3 cm of relief -> 9 cm of shadow
    sh = np.zeros_like(m); sh[oy:, ox:] = m[:-oy, :-ox]
    for t in np.linspace(0.15, 0.85, 5):                                   # the shadow is swept from the letter to its far end
        a_, b_ = int(oy * t), int(ox * t)
        sh[a_:, b_:] = np.maximum(sh[a_:, b_:], m[:-a_, :-b_])
    sh = cv2.GaussianBlur(sh, (0, 0), 0.9 * SS)
    s.over(sh * 0.62, (16, 15, 14))
    # rust tears under some letters
    rng = np.random.default_rng(5)
    drip = np.zeros_like(m)
    cols = np.where(m.sum(0) > 0)[0]
    for _ in range(26):
        x = int(rng.choice(cols)); ys = np.where(m[:, x] > 0.5)[0]
        if len(ys) == 0:
            continue
        y0 = int(ys.max()); L = int(rng.uniform(0.08, 0.4) * k)
        yy = np.arange(y0, min(s.H, y0 + L))
        drip[yy, max(0, x - 1):x + 2] = np.maximum(drip[yy, max(0, x - 1):x + 2], (1 - (yy - y0) / L)[:, None] * rng.uniform(0.25, 0.6))
    drip = cv2.GaussianBlur(drip, (0, 0), 1.6 * SS, sigmaY=3 * SS)
    s.over(drip * 0.45, (74, 56, 40))
    s.over(m, (18, 44, 104))
    e = 2 * SS
    lit = np.clip(m - np.roll(np.roll(m, e, 0), e, 1), 0, 1)               # edges that look at the sun (left and top)
    dark = np.clip(m - np.roll(np.roll(m, -e, 0), -e, 1), 0, 1)
    s.rgb = s.rgb * (1 - 0.55 * dark[..., None])
    s.over(lit * 0.55, (120, 150, 200))
    g = fbm((s.H, s.W), 14 * SS, 77, 3)
    s.rgb = np.where(m[..., None] > 0.5, s.rgb * (0.8 + 0.4 * g[..., None]), s.rgb)
    S[s.name] = s

    # ---------------------------------------------------------------- what is painted on the drums (pipotes.py)
    def estarcido(s, txt, rect, col, alpha=0.95):
        """Stencil letters: every letter keeps the bridge that held its template together."""
        m = ctext(s, txt, rect, font="disp", mask_only=True)
        cols = np.where(m.sum(0) > 0)[0]
        runs = np.split(cols, np.where(np.diff(cols) > 1)[0] + 1)
        for r in runs:
            if len(r) > 0.4 * (rect[3] - rect[1]) * s.W / s.w_m:
                c = int(r.mean()); g = max(1, int(0.0035 * s.W / s.w_m))
                m[:, c - g:c + g] = 0.0
        s.over(m * alpha, C[col] if isinstance(col, str) else col)

    s = Sign("pip_doble", 0.60, 0.40, 520, 101)
    s.text("DOBLE", (0.02, 0.03, 0.58, 0.31), font="black", col="blanco", jitter=1.3, seed=12)
    k = s.W / s.w_m
    rng = np.random.default_rng(9)
    m = s.a.copy()
    goteo = np.zeros_like(m)
    for _ in range(9):                                                      # the paint ran before it dried
        x = int(rng.uniform(0.05, 0.55) * k); ys = np.where(m[:, x] > 0.5)[0]
        if len(ys):
            L = int(rng.uniform(0.02, 0.075) * k); y0 = int(ys.max()) - 2; hw = max(1, int(0.0022 * k))
            goteo[y0:min(s.H, y0 + L), x - hw:x + hw] = 1.0
    s.over(cv2.GaussianBlur(goteo, (0, 0), 0.8 * SS), C["blanco"])
    s.weather(fade=0.08, chips=0.05, dirt=0.18, hold=0.96); S[s.name] = s
    for name, big, small, col in (("pip_liviano", "LIVIANO", "35° API", "negro"), ("pip_mediano", "MEDIANO", "26° API", "blanco"), ("pip_pesado", "PESADO", "15° API", "azul_inst"),
                                  ("pip_crudo", "CRUDO", "LAB. DE CRUDOS", "azul_inst"), ("pip_fumar", "NO FUMAR", "NI EN BROMA", "negro")):
        s = Sign(name, 0.50, 0.215, 520, len(big) + 100)
        estarcido(s, big, (0.02, 0.012, 0.48, 0.145), col)
        ctext(s, small, (0.06, 0.158, 0.44, 0.205), font="dispb", col=col, alpha=0.9)
        s.weather(fade=0.16, chips=0.08, dirt=0.1, hold=0.92); S[s.name] = s
    s = Sign("pip_basura", 0.56, 0.36, 480, 104)
    s.text("LA BASURA", (0.02, 0.03, 0.54, 0.18), font="black", col="blanco", jitter=0.9, seed=14)
    s.text("EN SU LUGAR", (0.05, 0.215, 0.51, 0.325), font="black", col="amarillo", jitter=0.9, seed=15)
    s.weather(fade=0.14, chips=0.07, dirt=0.15, hold=0.94); S[s.name] = s

    # ---------------------------------------------------------------- the board wired to the beam of the yellow pump jack (jack.py)
    s = Sign("jonron", 2.30, 0.46, 300, 105)
    s.fill(C["blanco"], edge=0.006)
    s.text("JONRÓN", (0.06, 0.035, 2.24, 0.425), font="black", col="rojo", jitter=1.1, seed=16)
    s.weather(fade=0.10, chips=0.04, dirt=0.16, hold=0.95); S[s.name] = s

    # ---------------------------------------------------------------- kiosk
    s = Sign("barril", 3.4, 0.46, 220, 60)
    s.text("CAFETÍN EL BARRIL", (0.05, 0.04, 3.35, 0.42), font="blacki", col="blanco", shadow="azul_inst", seed=1)
    s.weather(fade=0.12, chips=0.03, hold=0.96); S[s.name] = s
    s = Sign("barril_sub", 2.6, 0.19, 220, 61)
    s.text("EMPANADAS · CAFÉ · MALTA", (0.03, 0.02, 2.57, 0.17), font="xbi", col="amarillo", jitter=0.7, seed=2)
    s.weather(fade=0.15, chips=0.04, hold=0.94); S[s.name] = s
    s = Sign("menu", 0.62, 0.84, 300, 62)
    s.fill(C["blanco"], edge=0.004)
    s.fill(C["azul_inst"], (0.0, 0.0, 0.62, 0.13), edge=0.0)
    s.text("HOY HAY", (0.06, 0.02, 0.56, 0.11), font="black", col="amarillo", jitter=0.5, seed=1)
    for i, (a_, b_) in enumerate((("EMPANADA", "800"), ("CAFÉ", "300"), ("MALTA", "600"), ("JUGO", "500"), ("TEQUEÑO", "400"))):
        y = 0.16 + 0.105 * i
        s.text(a_, (0.04, y, 0.38, y + 0.085), font="black", col="negro", jitter=0.5, align="l", seed=10 + i)
        s.text(b_, (0.42, y, 0.58, y + 0.085), font="black", col="rojo", jitter=0.5, align="r", seed=20 + i)
    s.text("NO SE FÍA", (0.06, 0.7, 0.56, 0.81), font="blacki", col="rojo", shadow="negro", jitter=0.8, seed=30)
    s.weather(fade=0.06, chips=0.01, dirt=0.2, hold=1.0); s.a[:] = 1.0; S[s.name] = s

    # ---------------------------------------------------------------- the banner over the plaza (cloth: alpha tested, with wind slits)
    s = Sign("pancarta", 7.6, 1.0, 150, 70)
    s.rgb[:] = np.array(C["tela"], np.float32) / 255.0; s.a[:] = 1.0
    s.fill(C["azul"], (0.0, 0.0, 7.6, 0.07), edge=0.0); s.fill(C["azul"], (0.0, 0.93, 7.6, 1.0), edge=0.0)
    s.text("GRAN TORNEO DE CHAPITAS", (0.95, 0.12, 6.65, 0.66), font="blacki", col="rojo", shadow="azul", seed=1)
    s.text("VIERNES 4 PM  ·  DETRÁS DE PETRÓLEO  ·  TRAE TU PALO", (1.2, 0.71, 6.4, 0.87), font="xbi", col="azul", jitter=0.6, seed=2)
    SG.chapa(s, (0.5, 0.5), 0.33, "rojo", "wave", seed=5); SG.chapa(s, (7.1, 0.5), 0.33, "azul", "sun", seed=9)
    n = fbm((s.H, s.W), 50 * SS, 71)
    wr = np.sin(np.linspace(0, 38, s.W, dtype=np.float32))[None, :] * 0.035 + 1.0      # folds of the cloth
    s.rgb *= ((0.9 + 0.14 * n) * wr)[..., None]
    s.a[:] = 1.0
    k = s.W / s.w_m
    for cx in (1.9, 3.8, 5.7):                                               # half-moon slits that let the wind through
        im = Image.new("L", (s.W, s.H), 0)
        d = ImageDraw.Draw(im)
        d.arc([(cx - 0.16) * k, 0.3 * k, (cx + 0.16) * k, 0.62 * k], 200, 340, fill=255, width=int(0.016 * k))
        s.a[np.asarray(im) > 128] = 0.0
    S[s.name] = s

    # ---------------------------------------------------------------- small things
    s = Sign("reloj", 1.0, 1.0, 128, 81)
    s.ellipse((0.5, 0.5), 0.49, (236, 232, 220), seed=1)
    s.ellipse((0.5, 0.5), 0.49, (40, 40, 44), seed=2, ring=0.035)
    for i in range(12):
        a = 2 * math.pi * i / 12
        p0 = (0.5 + 0.36 * math.sin(a), 0.5 - 0.36 * math.cos(a)); p1 = (0.5 + 0.43 * math.sin(a), 0.5 - 0.43 * math.cos(a))
        nx, ny = math.cos(a) * 0.016, math.sin(a) * 0.016
        s.poly([(p0[0] - nx, p0[1] - ny), (p0[0] + nx, p0[1] + ny), (p1[0] + nx, p1[1] + ny), (p1[0] - nx, p1[1] - ny)], (40, 40, 44), rough=False)
    for ang, L, wd in ((2 * math.pi * (4 + 2 / 60) / 12, 0.24, 0.022), (2 * math.pi * 2 / 60, 0.36, 0.014)):      # two minutes past four
        dx, dy = math.sin(ang), -math.cos(ang)
        s.poly([(0.5 - dy * wd - dx * 0.05, 0.5 + dx * wd - dy * 0.05), (0.5 + dy * wd - dx * 0.05, 0.5 - dx * wd - dy * 0.05),
                (0.5 + dy * wd * 0.5 + dx * L, 0.5 - dx * wd * 0.5 + dy * L), (0.5 - dy * wd * 0.5 + dx * L, 0.5 + dx * wd * 0.5 + dy * L)], (30, 30, 34), rough=False)
    S[s.name] = s

    # ---------------------------------------------------------------- stains: rain tears under sills and drains, damp at the foot of walls
    def stain(name, w, h, seed, kind):
        s = Sign(name, w, h, 110, seed)
        hh, ww = s.a.shape
        yy = np.linspace(0, 1, hh, dtype=np.float32)[:, None]; xx = np.linspace(-1, 1, ww, dtype=np.float32)[None, :]
        n = fbm((hh, ww), 30 * SS, seed + 1); col = fbm((1, ww), 5 * SS, seed + 2, 3)[0][None, :]
        if kind == "tear":
            core = np.exp(-(xx / 0.45) ** 2) * (1 - yy) ** 0.8
            streaks = np.clip((col - 0.38) * 3.0, 0, 1)
            a = core * (0.35 + 0.65 * streaks) * (0.6 + 0.6 * n)
            rgbc = (42, 38, 32)
        elif kind == "damp":
            a = np.clip((yy - 0.25) * 1.6, 0, 1) ** 1.2 * (0.45 + 0.9 * n) * np.clip(1.15 - np.abs(xx) ** 4, 0, 1)
            rgbc = (40, 46, 34)
        else:                                                   # soot / drip line below a slab edge
            a = (1 - yy) ** 1.6 * (0.3 + 0.7 * np.clip((col - 0.3) * 2.4, 0, 1)) * (0.6 + 0.6 * n) * np.clip(1.1 - np.abs(xx) ** 6, 0, 1)
            rgbc = (36, 34, 30)
        s.rgb[:] = np.array(rgbc, np.float32) / 255.0
        s.a = np.clip(a, 0, 1) * 0.62
        S[name] = s

    stain("chorro_a", 0.7, 2.0, 91, "tear"); stain("chorro_b", 0.5, 1.5, 92, "tear"); stain("chorro_c", 1.0, 2.6, 93, "tear")
    stain("humedad", 2.4, 0.6, 94, "damp"); stain("goteo", 3.6, 0.55, 95, "drip")
    return S


def main():
    S = make()
    W = 2048
    pos, H = SG.pack(S, W)
    atlas = np.zeros((H, W, 4), np.float32)
    rects = {}
    for name, s in S.items():
        r = s.result(); x, y = pos[name]
        atlas[y:y + s.h, x:x + s.w] = r
        rects[name] = dict(uv=[round(x / W, 5), round(1 - (y + s.h) / H, 5), round((x + s.w) / W, 5), round(1 - y / H, 5)], size=[s.w_m, s.h_m])
    a = atlas[..., 3]
    rgb = atlas[..., :3].copy()
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(~(a > 0.02), return_distances=False, return_indices=True)
    rgb = rgb[idx[0], idx[1]]
    out = np.dstack([np.clip(rgb, 0, 1), np.clip(a, 0, 1)])
    u8 = (out * 255 + 0.5).astype(np.uint8)
    dst = os.path.join(WORK, "tex", "u_rotulos_base.webp"); tmp = dst + ".tmp.webp"
    Image.fromarray(u8, "RGBA").save(tmp, "WEBP", quality=86, method=6, exact=True)
    os.replace(tmp, dst)
    save_json(os.path.join(WORK, "rotulos.json"), dict(size=[W, H], rects=rects))
    bg = np.full((H, W, 3), (0.62, 0.60, 0.55), np.float32)
    pv = out[..., :3] * out[..., 3:] + bg * (1 - out[..., 3:])
    cv2.imwrite(os.path.join(PREV, "rotulos_sheet.jpg"), (pv[:, :, ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("rotulos atlas %dx%d, %d signs, %d bytes" % (W, H, len(S), os.path.getsize(dst)))


if __name__ == "__main__":
    main()
