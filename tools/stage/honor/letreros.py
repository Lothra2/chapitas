"""Step: signs of the Cancha de Honor stage -> work/tex/h_letreros_base.webp (RGBA atlas) + work/letreros.json (uv rects, sizes in metres).

Sponsor boards, scoreboard, painted name, banner, flyers, graffiti, the face of the boombox, stains of rain.  Everything is drawn here with
the sign painter kit of tools/stage/signs.py.  Every name is generic or invented for the game: no real team, party, brand or emblem.

    python3 letreros.py         writes the atlas and previews/letreros_sheet.jpg
"""
import cfg
from cfg import *
import math
import numpy as np, cv2
from PIL import Image
import signs as SG
from signs import Sign, C, fbm
R_ = prestado("rotulos")                  # helpers of the UCV signs: crisp lettering, paper, stamps
from rotulos import ctext, box, flyer

SS = SG.SS
C.update(tela=(226, 224, 212), tiza=(224, 224, 214), azul_v=(38, 82, 150), vino=(122, 34, 32), nieve=(236, 236, 228), hielo=(190, 222, 236),
         mostaza=(222, 166, 40), noche=(22, 26, 40), cafe=(88, 56, 34), aluminio=(150, 156, 160), morado=(92, 58, 132))


def col_(c):
    return np.array(C[c] if isinstance(c, str) else c, np.float32) / 255.0


def make():
    S = {}

    def put(s):
        S[s.name] = s
        return s

    # ------------------------------------------------------------ the name of the place on the low wall of the roofed stand
    s = Sign("nombre", 7.2, 0.66, 120, 1)
    s.text("CANCHA DE HONOR", (0.05, 0.05, 7.15, 0.62), font="black", col=(26, 74, 148), jitter=0.35, track=0.03, seed=3)
    s.weather(fade=0.30, chips=0.13, dirt=0.10, hold=0.94)
    put(s)

    # ------------------------------------------------------------ sponsor boards of the fence: sheet metal, enamel, some rust
    def valla(name, seed, fondo):
        s = Sign(name, 1.9, 0.9, 170, seed)
        s.rgb[:] = col_(fondo); s.a[:] = 1.0
        return s

    def gasta(s, seed, oxido=1.0):
        h, w = s.a.shape
        n = fbm((h, w), 46 * SS, seed + 7); f = fbm((h, w), 5 * SS, seed + 8, 3)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); yy /= h; xx /= w
        borde = np.minimum(np.minimum(xx, 1 - xx) * w / h, np.minimum(yy, 1 - yy))
        r = np.clip((0.075 - borde + 0.10 * (n - 0.5) + 0.05 * (f - 0.5)) * 14, 0, 1) * np.clip((f - 0.40) * 5, 0, 1) * oxido
        s.rgb = s.rgb * (1 - 0.85 * r[..., None]) + 0.85 * r[..., None] * np.array([0.30, 0.15, 0.08], np.float32)
        s.rgb *= (0.84 + 0.22 * n - 0.10 * yy)[..., None]
        s.rgb = s.rgb * 0.92 + 0.08 * np.array([0.66, 0.62, 0.55], np.float32)
        for (px, py) in ((0.03, 0.06), (0.97, 0.06), (0.03, 0.94), (0.97, 0.94)):
            s.ellipse((px * s.w_m, py * s.h_m), 0.013, (70, 60, 52), seed=int(px * 10 + py * 100))

    s = valla("v_goleo", 11, "amarillo")
    box(s, (0, 0.60, 1.9, 0.9), "rojo")
    ctext(s, "BODEGA", (0.08, 0.07, 1.1, 0.24), font="dispx", col="negro", align="l")
    s.text("LA ESQUINA DE GOLEO", (0.07, 0.25, 1.84, 0.56), font="blacki", col="rojo", jitter=0.3)
    ctext(s, "HIELO · REFRESCOS · CHAPAS", (0.10, 0.67, 1.80, 0.82), font="dispb", col="blanco")
    gasta(s, 11); put(s)

    s = valla("v_gian", 12, "azul_v")
    box(s, (0, 0, 0.60, 0.9), "noche")
    s.ellipse((0.30, 0.45), 0.20, C["aluminio"], ring=0.065, seed=2)                 # a gear, the mark of the smithy
    for k in range(9):
        a = 2 * math.pi * k / 9
        c, t = (0.30 + 0.215 * math.cos(a), 0.45 + 0.215 * math.sin(a)), (0.036, 0.030)
        ex, ey = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
        s.poly([(c[0] + i * ex[0] * t[0] + j * ey[0] * t[1], c[1] + i * ex[1] * t[0] + j * ey[1] * t[1]) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], C["aluminio"], rough=False)
    ctext(s, "HERRERÍA", (0.68, 0.10, 1.82, 0.28), font="dispx", col="hielo", align="l")
    ctext(s, "EL GIAN", (0.68, 0.32, 1.82, 0.64), font="disp", col="blanco", align="l")
    ctext(s, "REJAS · ARCOS · PORTONES", (0.68, 0.70, 1.82, 0.82), font="dispb", col="mostaza", align="l")
    gasta(s, 12); put(s)

    s = valla("v_pana", 13, "nieve")
    box(s, (0, 0, 1.9, 0.22), "verde")
    ctext(s, "ABASTO", (0.08, 0.045, 1.82, 0.18), font="dispx", col="blanco", track=0.22)
    s.text("EL PANA", (0.08, 0.25, 1.82, 0.66), font="black", col="verde", jitter=0.4)
    ctext(s, "SE FÍA HOY, MAÑANA NO", (0.12, 0.70, 1.78, 0.83), font="dispb", col="rojo")
    gasta(s, 13); put(s)

    s = valla("v_barril", 14, "cafe")
    s.ellipse((0.34, 0.45), (0.21, 0.32), (196, 140, 76), seed=5)                    # a barrel
    for y in (0.24, 0.45, 0.66):
        box(s, (0.14, y - 0.018, 0.54, y + 0.018), (54, 40, 30))
    ctext(s, "CAFETÍN", (0.66, 0.10, 1.82, 0.28), font="dispx", col="mostaza", align="l")
    ctext(s, "EL BARRIL", (0.66, 0.31, 1.82, 0.62), font="disp", col="crema", align="l")
    ctext(s, "CACHITOS Y MALTA BIEN FRÍA", (0.66, 0.70, 1.82, 0.81), font="dispb", col="crema", align="l")
    gasta(s, 14); put(s)

    s = valla("v_any", 15, (236, 220, 78))
    box(s, (0, 0.62, 1.9, 0.9), "morado")
    ctext(s, "COPIAS", (0.08, 0.07, 1.06, 0.33), font="disp", col="morado", align="l")
    s.text("ANY", (1.10, 0.05, 1.84, 0.58), font="blacki", col="rosa", jitter=0.5, outline="blanco")
    ctext(s, "GUÍAS Y EXÁMENES VIEJOS", (0.08, 0.38, 1.06, 0.50), font="dispb", col="negro", align="l")
    ctext(s, "SE PRESTAN, NO SE REGALAN", (0.10, 0.69, 1.80, 0.83), font="dispb", col="blanco")
    gasta(s, 15); put(s)

    s = valla("v_lolo", 16, "naranja")
    s.ellipse((1.55, 0.42), (0.24, 0.27), (120, 78, 44), seed=6)                      # a sapodilla cut in half
    s.ellipse((1.55, 0.42), (0.19, 0.22), (206, 142, 84), seed=7)
    for dx in (-0.05, 0.05):
        s.ellipse((1.55 + dx, 0.42), (0.018, 0.045), (30, 22, 18), seed=8)
    ctext(s, "BATIDOS", (0.08, 0.09, 1.24, 0.27), font="dispx", col="crema", align="l")
    ctext(s, "LOLO", (0.08, 0.29, 1.24, 0.66), font="disp", col="blanco", align="l")
    ctext(s, "NÍSPERO TODO EL AÑO", (0.08, 0.72, 1.60, 0.83), font="dispb", col="noche", align="l")
    gasta(s, 16); put(s)

    # ------------------------------------------------------------ scoreboard: painted sheet metal, the digits are lamps (cosas.py)
    s = Sign("marcador", 3.3, 2.0, 120, 21)
    s.rgb[:] = col_((26, 46, 38)); s.a[:] = 1.0
    for q in ((0.03, 0.03, 3.27, 0.06), (0.03, 1.94, 3.27, 1.97), (0.03, 0.03, 0.06, 1.97), (3.24, 0.03, 3.27, 1.97)):
        box(s, q, "tiza", 0.85)
    ctext(s, "CANCHA DE HONOR", (0.30, 0.13, 3.00, 0.36), font="dispx", col="tiza", track=0.06)
    ctext(s, "LOCAL", (0.18, 0.47, 1.18, 0.66), font="dispb", col="tiza")
    ctext(s, "VISITA", (2.12, 0.47, 3.12, 0.66), font="dispb", col="tiza")
    ctext(s, "ENTRADA", (1.30, 0.80, 2.00, 0.92), font="dispb", col="tiza")
    for q in ((0.20, 0.72, 1.16, 1.60), (2.14, 0.72, 3.10, 1.60), (1.38, 0.98, 1.92, 1.60)):
        box(s, q, (10, 12, 12))
    ctext(s, "HECHO EN LA HERRERÍA EL GIAN", (0.30, 1.72, 3.00, 1.85), font="dispb", col="mostaza", alpha=0.85)
    gasta(s, 21, 0.8); put(s)

    # ------------------------------------------------------------ banner of the south stand, bed sheet and roller
    s = Sign("pancarta", 6.4, 0.95, 120, 31)
    s.rgb[:] = col_("tela"); s.a[:] = 1.0
    s.text("SE JUEGA CON CHAPA", (0.20, 0.10, 3.98, 0.82), font="black", col=(150, 26, 24), jitter=1.1, seed=1)
    s.text("O NO SE JUEGA", (4.02, 0.14, 6.22, 0.80), font="black", col=(28, 40, 96), jitter=1.2, seed=2)
    s.rgb *= (0.80 + 0.24 * fbm(s.a.shape, 60 * SS, 3))[..., None]
    put(s)

    # ------------------------------------------------------------ small notices
    s = Sign("tacos", 0.9, 0.6, 240, 41)
    s.rgb[:] = col_("nieve"); s.a[:] = 1.0
    box(s, (0, 0, 0.9, 0.17), "rojo")
    ctext(s, "PROHIBIDO", (0.05, 0.035, 0.85, 0.14), font="disp", col="blanco")
    ctext(s, "ENTRAR CON TACOS", (0.05, 0.21, 0.85, 0.32), font="dispx", col="negro")
    ctext(s, "Y CON BOTELLAS DE VIDRIO", (0.05, 0.36, 0.85, 0.43), font="dispb", col="negro")
    ctext(s, "LAS CHAPAS SÍ", (0.05, 0.47, 0.85, 0.555), font="seri", col="rojo")
    gasta(s, 41, 0.9); put(s)

    s = Sign("luces", 0.62, 0.82, 230, 42)                                               # the grey switch box
    s.rgb[:] = col_((116, 122, 122)); s.a[:] = 1.0
    box(s, (0.03, 0.03, 0.59, 0.045), (70, 74, 74)); box(s, (0.03, 0.775, 0.59, 0.79), (70, 74, 74))
    s.poly([(0.31, 0.12), (0.43, 0.33), (0.19, 0.33)], C["amarillo"]); s.poly([(0.32, 0.17), (0.285, 0.25), (0.312, 0.25), (0.295, 0.31), (0.345, 0.225), (0.318, 0.225)], C["negro"], rough=False)
    ctext(s, "LUCES", (0.08, 0.40, 0.54, 0.51), font="disp", col="negro")
    ctext(s, "NO TOCAR", (0.08, 0.54, 0.54, 0.60), font="dispb", col="rojo")
    gasta(s, 42, 1.0); put(s)

    put(flyer("torneo", 0.50, 0.70, "amar_p", [("GRAN TORNEO", 0.05, 0.16, "disp", "rojo"), ("DE CHAPITAS", 0.17, 0.29, "disp", "negro"),
                                            ("VIERNES 6:00 PM", 0.60, 0.68, "dispx", "azul"), ("PREMIO: LA VACA", 0.71, 0.80, "dispx", "rojo"), ("TRAE TU PALO DE ESCOBA", 0.84, 0.90, "dispb", "negro")], 51, ppm=360))
    SG.chapa(S["torneo"], (0.25, 0.315), 0.085, "rojo", "star", seed=4)
    put(flyer("plancha", 0.30, 0.42, "azul_p", [("PLANCHA", 0.05, 0.20, "disp", "negro"), ("11", 0.20, 0.58, "disp", "rojo"), ("MÁS CAFETÍN", 0.62, 0.74, "dispx", "negro"), ("MENOS COLA", 0.76, 0.88, "dispx", "negro")], 52, ppm=360))
    put(flyer("comedor", 0.30, 0.42, "verde_p", [("VOTA", 0.06, 0.22, "disp", "negro"), ("PLANCHA 7", 0.24, 0.42, "disp", "azul"), ("COMEDOR ABIERTO", 0.52, 0.62, "dispx", "negro"), ("TODO EL AÑO", 0.64, 0.74, "dispx", "negro"), ("ESTE JUEVES", 0.80, 0.90, "dispb", "rojo")], 53, ppm=360))

    # ------------------------------------------------------------ graffiti: brush and spray
    def graf(name, w, h, seed, lineas):
        s = Sign(name, w, h, 120, seed)
        for t, r, col, f, j in lineas:
            s.text(t, r, font=f, col=col, jitter=j, seed=seed)
        s.weather(fade=0.34, chips=0.07, dirt=0.12, hold=0.90)
        put(s)
    graf("graf_plancha", 2.5, 0.75, 61, [("PLANCHA 11", (0.05, 0.06, 2.45, 0.70), (168, 30, 26), "blacki", 2.2)])
    graf("graf_goldo", 2.4, 0.42, 62, [("EL GOLDO ESTUVO AQUÍ", (0.04, 0.05, 2.36, 0.38), (30, 34, 44), "serif", 2.4)])
    graf("graf_caiman", 2.3, 0.62, 63, [("CAIMANEROS", (0.05, 0.05, 2.25, 0.57), (28, 104, 62), "blacki", 1.8)])
    graf("graf_gol", 1.5, 0.52, 64, [("¡GOLAZO!", (0.04, 0.05, 1.46, 0.48), (34, 78, 150), "xbi", 2.4)])
    for i, ch in enumerate("ABC"):
        s = Sign("sector_" + ch, 0.6, 0.6, 140, 70 + i)
        s.ellipse((0.3, 0.3), 0.28, C["tiza"], seed=2)
        ctext(s, ch, (0.12, 0.10, 0.48, 0.50), font="disp", col="azul_v")
        s.weather(fade=0.2, chips=0.10, dirt=0.12, hold=0.92)
        put(s)

    # ------------------------------------------------------------ a crown cap somebody painted in the centre circle
    s = Sign("chapita", 2.9, 2.9, 100, 81)
    m = np.zeros((s.H, s.W), np.float32)
    k = s.W / s.w_m
    pts = [((1.45 + (1.40 if i % 2 == 0 else 1.24) * math.cos(math.pi * i / 21)) * k, (1.45 + (1.40 if i % 2 == 0 else 1.24) * math.sin(math.pi * i / 21)) * k) for i in range(42)]
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1.0)
    for r, v in ((1.12, 0.0), (1.04, 1.0), (0.97, 0.0)):
        cv2.circle(m, (int(1.45 * k), int(1.45 * k)), int(r * k), v, -1)
    s.over(s.rough(m, amp=0.8, grit=0.25), C["tiza"])
    s.text("CH", (0.66, 0.92, 2.24, 1.98), font="blacki", col="tiza", jitter=0.5)
    s.weather(fade=0.36, chips=0.20, dirt=0.14, hold=0.86)
    put(s)

    # ------------------------------------------------------------ the boombox and the bibs
    s = Sign("radio", 0.66, 0.28, 480, 91)
    s.rgb[:] = col_((150, 154, 158)); s.a[:] = 1.0
    for cx in (0.125, 0.535):
        for r, c in ((0.112, (30, 31, 34)), (0.100, (62, 64, 68)), (0.092, (24, 25, 28)), (0.040, (84, 86, 92)), (0.032, (20, 20, 22))):
            s.ellipse((cx, 0.158), r, c, seed=int(r * 1000))
    box(s, (0.0, 0.0, 0.66, 0.034), (34, 36, 40)); box(s, (0.02, 0.010, 0.64, 0.022), (210, 206, 190))
    for i in range(22):
        box(s, (0.03 + i * 0.028, 0.010, 0.032 + i * 0.028, 0.022), (40, 40, 44))
    box(s, (0.40, 0.006, 0.404, 0.028), (220, 40, 30))
    box(s, (0.252, 0.075, 0.408, 0.185), (28, 29, 32)); box(s, (0.268, 0.095, 0.392, 0.150), (196, 186, 150))       # cassette door
    for cx in (0.302, 0.358):
        s.ellipse((cx, 0.123), 0.017, (32, 32, 34), seed=3); s.ellipse((cx, 0.123), 0.007, (214, 210, 196), seed=4)
    for i in range(6):
        box(s, (0.254 + i * 0.0262, 0.200, 0.276 + i * 0.0262, 0.222), (60, 62, 68) if i != 3 else (190, 40, 34))
    ctext(s, "TREMENDO BAJO", (0.250, 0.236, 0.410, 0.262), font="dispb", col="negro")
    put(s)
    for name, num, col, tc in (("peto_7", "7", (214, 92, 26), "nieve"), ("peto_10", "10", (188, 206, 40), "noche"), ("peto_16", "16", (214, 92, 26), "nieve")):
        s = Sign(name, 0.46, 0.60, 170, 95)
        s.rgb[:] = col_(col)
        m = np.ones((s.H, s.W), np.float32)
        k = s.W / s.w_m
        cv2.circle(m, (int(0.23 * k), int(-0.02 * k)), int(0.125 * k), 0.0, -1)                                        # neck
        for sx in (0.0, 0.46):
            cv2.ellipse(m, (int(sx * k), int(0.13 * k)), (int(0.075 * k), int(0.15 * k)), 0, 0, 360, 0.0, -1)          # armholes
        s.a[:] = m
        a = s.a.copy()
        ctext(s, num, (0.09, 0.19, 0.37, 0.47), font="disp", col=tc)
        s.a = np.minimum(s.a, a)
        s.rgb *= (0.78 + 0.30 * fbm(s.a.shape, 22 * SS, 96))[..., None]
        put(s)

    # ------------------------------------------------------------ rain tears, damp, rust, marks of the ball
    def mancha(name, w, h, seed, kind, ppm=90):
        s = Sign(name, w, h, ppm, seed)
        hh, ww = s.a.shape
        yy = np.linspace(0, 1, hh, dtype=np.float32)[:, None]; xx = np.linspace(-1, 1, ww, dtype=np.float32)[None, :]
        n = fbm((hh, ww), 30 * SS, seed + 1); col = fbm((1, ww), 5 * SS, seed + 2, 3)[0][None, :]
        if kind == "tear":
            a = np.exp(-(xx / 0.45) ** 2) * (1 - yy) ** 0.8 * (0.35 + 0.65 * np.clip((col - 0.38) * 3.0, 0, 1)) * (0.6 + 0.6 * n); c = (40, 37, 33)
        elif kind == "damp":
            a = np.clip((yy - 0.25) * 1.6, 0, 1) ** 1.2 * (0.45 + 0.9 * n) * np.clip(1.15 - np.abs(xx) ** 4, 0, 1); c = (38, 44, 34)
        elif kind == "rust":
            a = np.exp(-(xx / 0.34) ** 2) * (1 - yy) ** 0.7 * (0.3 + 0.7 * np.clip((col - 0.35) * 3.0, 0, 1)) * (0.7 + 0.5 * n); c = (118, 62, 28)
        elif kind == "ball":
            a = np.zeros((hh, ww), np.float32)
            rng = np.random.default_rng(seed)
            for i in range(16):
                cx, cy, r = rng.uniform(0.04, 0.96) * ww, rng.uniform(0.15, 0.85) * hh, rng.uniform(0.045, 0.075) * s.W / s.w_m
                m = np.zeros((hh, ww), np.float32); cv2.circle(m, (int(cx), int(cy)), int(r), float(rng.uniform(0.25, 0.7)), -1)
                a = np.maximum(a, cv2.GaussianBlur(m, (0, 0), 1.6 * SS))
            a *= 0.55 + 0.7 * n; c = (52, 44, 40)
        else:
            a = (1 - yy) ** 1.6 * (0.3 + 0.7 * np.clip((col - 0.3) * 2.4, 0, 1)) * (0.6 + 0.6 * n) * np.clip(1.1 - np.abs(xx) ** 6, 0, 1); c = (34, 32, 29)
        s.rgb[:] = np.array(c, np.float32) / 255.0
        s.a = np.clip(a, 0, 1) * 0.66
        put(s)
    mancha("chorro_a", 0.7, 2.0, 91, "tear"); mancha("chorro_b", 0.6, 1.2, 92, "tear"); mancha("chorro_c", 1.1, 2.4, 93, "tear")
    mancha("humedad", 2.4, 0.6, 94, "damp"); mancha("goteo", 3.6, 0.55, 95, "drip"); mancha("oxido", 0.34, 0.9, 96, "rust"); mancha("pelotazos", 2.4, 0.6, 97, "ball")
    return S


def main():
    S = make()
    W = 2048
    pos, H = SG.pack(S, W, gut=5)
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
    dst = os.path.join(WORK, "tex", "h_letreros_base.webp"); tmp = dst + ".tmp.webp"
    Image.fromarray(u8, "RGBA").save(tmp, "WEBP", quality=86, method=6, exact=True)
    os.replace(tmp, dst)
    save_json(os.path.join(WORK, "letreros.json"), dict(size=[W, H], rects=rects))
    bg = np.full((H, W, 3), (0.62, 0.60, 0.55), np.float32)
    pv = out[..., :3] * out[..., 3:] + bg * (1 - out[..., 3:])
    cv2.imwrite(os.path.join(PREV, "letreros_sheet.jpg"), (pv[:, :, ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("letreros atlas %dx%d, %d signs, %d bytes, fill %.2f" % (W, H, len(S), os.path.getsize(dst), sum(s.w * s.h for s in S.values()) / (W * H)))


if __name__ == "__main__":
    main()
