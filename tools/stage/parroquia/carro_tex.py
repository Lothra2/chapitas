"""Paint of the cars: one atlas with the four sheets of every model, drawn on the very surface of the car (each texel knows its
point on the body), and a second small atlas with the lamps.

    python3 carro_tex.py          writes work/tex/carro_base|nrm.webp and luces_base.webp

The colour of the body is the vertex colour: here white = bare paint.  Both flanks share the texture (mirrored)."""
import math, os
import numpy as np
from lamina import sd_poli, redondo, ss

ANCHO, ALTO = 2048, 1536
PPM = 212.0                     # texels per metre
LUZ_PPM = 330.0
ORDEN = ("chispa", "centella", "lanchon", "cabra", "burra")
_REC = None
_LUZ = None


def _tamanos():
    import coche as CO
    out = []
    for k in ORDEN:
        c = CO.modelo(k); ys = [p[1] for p in c.m["A"]]
        out += [((k, "costado"), c.Smax, c.Tw), ((k, "cabina"), c.Gmax, c.Tg), ((k, "tapa"), c.m["L"], max(p[0] for p in c.m["D"]) + .01), ((k, "techo"), max(ys) - min(ys), max(p[0] for p in c.m["A"]) + .01)]
    return out


def rects():
    """(model, sheet) -> x0, y0, w, h in texels.  Shelf packing, highest first."""
    global _REC
    if _REC is None:
        _REC = {}; x, y, fila = 8, 8, 0
        for key, w, h in sorted(_tamanos(), key=lambda q: -q[2]):
            pw, ph = int(math.ceil(w * PPM)), int(math.ceil(h * PPM))
            lugar = None
            for f in _REC.setdefault("filas", []):                      # first shelf with room
                if f[1] + pw + 8 <= ANCHO and ph <= f[2]:
                    lugar = f; break
            if lugar is None:
                lugar = [y, 8, ph]; _REC["filas"].append(lugar); y += ph + 12
            _REC[key] = (lugar[1], lugar[0], pw, ph); lugar[1] += pw + 14
        if y > ALTO:
            raise SystemExit("carro_tex: the atlas is too small (%d)" % y)
        _REC["blanco"] = (ANCHO - 40, ALTO - 40, 32, 32)
    return _REC


BLANCO = ((ANCHO - 24) / ANCHO, 1 - (ALTO - 24) / ALTO)


def uv(cu, hoja, S, P):
    x0, y0, w, h = rects()[(cu.nombre, hoja)]
    if hoja == "costado":
        a, b = cu.s_nariz(S), cu.Tw - np.interp(S[:, 1], *cu._tw)
    elif hoja == "cabina":
        a, b = cu.s_cab(S), cu.Tg - np.interp(S[:, 1], *cu._tg)
    elif hoja == "tapa":
        a, b = cu.m["L"] - P[:, 1], np.abs(P[:, 0])
    else:
        a, b = max(p[1] for p in cu.m["A"]) - P[:, 1], np.abs(P[:, 0])
    px, py = x0 + np.clip(a * PPM, .5, w - .5), y0 + np.clip(b * PPM, .5, h - .5)
    return np.stack([px / ANCHO, 1 - py / ALTO], 1)


def rects_luz():
    global _LUZ
    if _LUZ is None:
        import coche as CO
        _LUZ = {}; x, y, fila = 4, 4, 0
        for k in ORDEN:
            for cual in ("faro", "stop"):
                p = np.asarray(CO.modelo(k).m[cual]); lo, hi = p.min(0), p.max(0)
                w, h = int(math.ceil((hi[0] - lo[0] + .02) * LUZ_PPM)), int(math.ceil((hi[1] - lo[1] + .02) * LUZ_PPM))
                if x + w + 4 > 1024:
                    x, y, fila = 4, y + fila + 6, 0
                _LUZ[(k, cual)] = (x, y, w, h, lo[0] - .01, hi[1] + .01); x += w + 6; fila = max(fila, h)
        assert y + fila + 4 <= 256, (y, fila)
    return _LUZ


def uv_luz(cu, cual, S, P):
    x0, y0, w, h, s0, h1 = rects_luz()[(cu.nombre, cual)]
    s = cu.s_nariz(S) if cual == "faro" else cu.s_cola(S)
    px, py = x0 + np.clip((s - s0) * LUZ_PPM, .5, w - .5), y0 + np.clip((h1 - P[:, 2]) * LUZ_PPM, .5, h - .5)
    return np.stack([px / 1024, 1 - py / 256], 1)


# ------------------------------------------------------------------ painter
def ruido(shape, escala, semilla, octavas=4):
    import cv2
    rs = np.random.RandomState(semilla); out = np.zeros(shape, np.float32); amp, tot = 1.0, 0.0
    for o in range(octavas):
        n = (max(2, int(shape[0] / escala) + 2), max(2, int(shape[1] / escala) + 2)); g = rs.rand(*n).astype(np.float32)
        out += amp * cv2.resize(g, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC); tot += amp; amp *= .5; escala = max(1.5, escala / 2)
    return np.clip(out / tot, 0, 1)


def d_linea(px, py, pts):
    d = np.full(np.shape(px), 1e9)
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        ex, ey = bx - ax, by - ay; t = np.clip(((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey), 0, 1)
        d = np.minimum(d, np.hypot(px - ax - t * ex, py - ay - t * ey))
    return d


class Lienzo:
    """The texels of one sheet: albedo (multiplies the paint) and relief in metres."""

    def __init__(self, cu, hoja):
        import coche as CO
        self.cu, self.hoja = cu, hoja; x0, y0, w, h = rects()[(cu.nombre, hoja)]; m = cu.m; self.w, self.h = w, h
        a, b = np.meshgrid((np.arange(w) + .5) / PPM, (np.arange(h) + .5) / PPM); self.a, self.b = a, b; sh = a.shape
        if hoja in ("costado", "cabina"):
            su, tw, T = (cu._su, cu._tw, cu.Tw) if hoja == "costado" else (cu._gu, cu._tg, cu.Tg)
            S = np.stack([np.interp(a.ravel(), su[1], su[0]), np.interp(T - b.ravel(), tw[1], tw[0])], 1)
            P = cu.costado(S) if hoja == "costado" else cu.cabina(S); self.S = S
        else:
            y = (m["L"] if hoja == "tapa" else max(p[1] for p in m["A"])) - a.ravel(); x = b.ravel()
            P = np.stack([x, y, np.zeros(len(x))], 1); P[:, 2] = (cu.h_capo if hoja == "tapa" else cu.h_techo)(x, y); self.S = None
        self.P = P; self.X, self.Y, self.Z = (P[:, i].reshape(sh) for i in range(3))
        self.alb = np.ones(sh + (3,), np.float32); self.rel = np.zeros(sh, np.float32)
        self.px = 1.0 / PPM

    def f(self, fn):
        return fn(self.P, self.S).reshape(self.a.shape)

    def pinta(self, d, col, fuerza=1.0, suave=None):
        k = (np.clip(.5 - d / (suave or self.px * 1.3), 0, 1) * fuerza)[..., None]
        self.alb = self.alb * (1 - k) + np.asarray(col, np.float32) * k

    def junta(self, d, w=.0032, hondo=.0035, oscuro=.06):
        """A gap between panels: a dark line with rounded shoulders."""
        self.pinta(np.abs(d) - w, (oscuro,) * 3, .92, self.px * 1.1)
        self.alb *= (1 - .16 * np.exp(-(d / .012) ** 2))[..., None]
        self.rel -= hondo * np.exp(-(d / (w * 1.5)) ** 2)

    def alza(self, d, alto, canto=.006):
        self.rel += alto * np.clip(.5 - d / canto, 0, 1)


def pinta_modelo(nombre):
    import coche as CO
    cu = CO.modelo(nombre); m = cu.m; out = {}
    # ---------------------------------------------------------------- the flanks, nose and tail
    L = Lienzo(cu, "costado"); lado = L.X > .62 * max(p[0] for p in m["C"]); zl = np.where(lado, 0.0, 9.0)
    sn = L.a; sc = cu.Smax - L.a; ra, rr = m["ra"], m["rr"]; (y0, y1) = m["ruedas"]
    arco = L.f(cu.f_arco)
    for pl in m["puertas"]:
        L.junta(d_linea(L.Y, L.Z, pl) + zl)
    # bumpers: the line where they meet the wings
    for yw, sg in ((y0, -1), (y1, 1)):
        hb = m["moldura"][0] + .02 if not m.get("cromado") else .55
        ye = yw + sg * ra * .93
        d = np.where((L.Y - ye) * sg > 0, np.abs(L.Z - hb), np.hypot(L.Y - ye, L.Z - hb)); d = np.where((L.Y - ye) * sg > -.01, d, 9.0)
        L.junta(np.where(lado | (np.abs(L.Z - hb) < .05), d, 9.0), w=.0028)
    if nombre == "cabra":                                       # plastic flares
        L.pinta(np.where(lado, np.maximum(arco - .075, -(arco + 1)), 9.0), (.045, .045, .047))
        L.alza(np.where(lado, arco - .075, 9.0), .012, .02)
        L.pinta(L.Z - .47, (.05, .05, .052)); L.rel -= .004 * np.exp(-((L.Z - .47) / .006) ** 2)
        testa = np.where(~lado | (L.Y < y0 - ra) | (L.Y > y1 + ra), L.Z - .625, 9.0); L.pinta(testa, (.05, .05, .052))
    elif nombre == "lanchon":
        a, b = m["moldura"]; d = np.where(lado, np.abs(L.Z - (a + b) / 2) - .014, 9.0); L.pinta(d, (.92, .92, .94)); L.alza(d, .007, .008)
        L.pinta(np.where(lado, np.abs(L.Z - (a + b) / 2) - .006, 9.0), (.12, .12, .125))
        L.junta(np.abs(arco - .012) - .001, w=.002)
    else:                                                       # rubbing strip on doors and bumpers
        a, b = m["moldura"]; zm = (a + b) / 2
        entre = (L.Y > y0 + ra + .05) & (L.Y < y1 - ra - .05) & lado; tr = np.maximum(np.abs(L.Z - zm) - .021, np.where(entre, 0, 9.0) - .0)
        L.pinta(np.where(entre, np.abs(L.Z - zm) - .021, 9.0), (.035, .035, .037)); L.alza(np.where(entre, np.abs(L.Z - zm) - .021, 9.0), .007, .01)
        zb = .455 if nombre != "burra" else .50
        tope = ~lado | (L.Y < y0 - ra - .03) | (L.Y > y1 + ra + .03)
        L.pinta(np.where(tope, np.abs(L.Z - zb) - .017, 9.0), (.035, .035, .037)); L.alza(np.where(tope, np.abs(L.Z - zb) - .017, 9.0), .006, .01)
        L.pinta(L.Z - (m["piso"] + .018), (.04, .04, .042))
        L.junta(np.where(lado & (L.Y > y0 + ra) & (L.Y < y1 - ra), L.Z - m["lado"][4][2], 9.0), w=.002, hondo=.004, oscuro=.35)
    for y, h in m["manilla"]:
        d = sd_poli(L.Y, L.Z, redondo([(y - .085, h - .022), (y + .085, h - .022), (y + .085, h + .022), (y - .085, h + .022)], .018)) + zl
        L.rel -= .010 * np.clip(.5 - d / .02, 0, 1); L.alb *= (1 - .55 * np.clip(.5 - d / .03, 0, 1))[..., None]
        d = sd_poli(L.Y, L.Z, redondo([(y - .076, h - .002), (y + .07, h - .002), (y + .07, h + .018), (y - .076, h + .018)], .009)) + zl
        k = np.clip(.5 - d / .006, 0, 1)[..., None]; L.alb = L.alb * (1 - k) + k * (1.0 if nombre != "lanchon" else .95); L.rel += .014 * k[..., 0]
    # the side repeater
    d = sd_poli(L.Y, L.Z, redondo([(y1 - ra - .12, .69), (y1 - ra - .05, .69), (y1 - ra - .05, .715), (y1 - ra - .12, .715)], .01)) + zl
    L.pinta(d, (1.0, .42, .05)); L.alza(d, .005)
    # nose
    for poly in m["parrilla"]:
        d = np.where(sn < 1.2, sd_poli(sn, L.Z, poly), 9.0); L.pinta(d, (.02, .02, .021))
        raya = np.abs(((L.Z / .034) % 1) - .5); L.alb += (np.clip(.5 - d / .004, 0, 1) * np.clip((raya - .30) / .12, 0, 1) * (.55 if nombre == "lanchon" else .045))[..., None]
        L.junta(np.where(np.abs(d) < .02, d, 9.0), w=.002, hondo=.004, oscuro=.1)
    d = np.where(sn < 1.4, sd_poli(sn, L.Z, m["faro"]), 9.0); L.junta(np.where(np.abs(d) < .02, d, 9.0), w=.0035)
    d = np.where(sc < 1.4, sd_poli(sc, L.Z, m["stop"]), 9.0); L.junta(np.where(np.abs(d) < .02, d, 9.0), w=.0035)
    if m["tapa"]:
        d = L.f(cu.f_tapa("costado")); L.junta(np.where(np.abs(d) < .03, d, 9.0))
        zc = m["tapa"]["h0"] + .055; hue = np.where(sc < 1.0, sd_poli(np.where(sc < 1.0, L.X, 9), L.Z, redondo([(-.13, zc - .035), (.13, zc - .035), (.13, zc + .02), (-.13, zc + .02)], .015)), 9.0)
        if nombre != "cabra":                                   # the recess of the handle of the boot
            L.pinta(hue, (.10, .10, .10), .8); L.rel -= .008 * np.clip(.5 - hue / .012, 0, 1)
    else:                                                       # tailgate of the pick-up
        d = np.where((sc < 1.2), sd_poli(L.X, L.Z, redondo([(-.665, .60), (.665, .60), (.665, 1.2), (-.665, 1.2)], .02)), 9.0); L.junta(np.where(np.abs(d) < .03, d, 9.0))
        d = np.where((sc < 1.2), sd_poli(L.X, L.Z, redondo([(-.52, .67), (.52, .67), (.52, .87), (-.52, .87)], .03)), 9.0); L.rel -= .008 * np.clip(.5 - d / .02, 0, 1)
    pz, py = m["placa_t"][1], 0
    L.mugre = ss(.62, .18, L.Z) * .9
    out["costado"] = L
    # ---------------------------------------------------------------- bonnet, waist, boot
    T = Lienzo(cu, "tapa"); u = np.linspace(0, cu.D.m, 160); borde = cu.D(u); poly = np.concatenate([borde, (borde * [-1, 1])[::-1]])
    d = sd_poli(T.X, T.Y, poly); yb = m["B"][0][1]
    capo = np.where(T.Y > yb - .55, d + .030, 9.0); T.junta(np.where(np.abs(capo) < .03, capo, 9.0))
    if m["tapa"] and m["tapa"]["tipo"] == "maleta":
        d = np.maximum(T.X - m["tapa"]["w1"], T.Y - m["tapa"]["yb"]); T.junta(np.where(np.abs(d) < .03, d, 9.0))
    bb = np.array(cu.B(np.linspace(0, cu.B.m, 120))); cab = np.concatenate([bb, (bb * [-1, 1])[::-1]]); d = sd_poli(T.X, T.Y, cab)
    T.pinta(d - .012, (.05, .05, .05)); T.alb *= (1 - .35 * np.exp(-np.maximum(d, 0) / .03))[..., None]
    T.pinta(np.where(T.Y > yb - .6, d - .085 * ss(yb - .5, yb - .16, T.Y), 9.0), (.03, .03, .032))      # cowl under the wipers
    if nombre == "chispa":                                      # scoop drawn on the bonnet
        q = sd_poli(T.X, T.Y, redondo([(-.16, 3.08), (.16, 3.08), (.13, 3.20), (-.13, 3.20)], .03)); T.pinta(q, (.02, .02, .02)); T.rel -= .012 * np.clip(.5 - q / .02, 0, 1)
    nerv = np.where(T.Y > yb, np.abs(T.X - (.30 + .06 * (T.Y - yb))), 9.0); T.rel += .006 * np.exp(-(nerv / .02) ** 2)
    T.mugre = np.full(T.a.shape, .25, np.float32)
    out["tapa"] = T
    # ---------------------------------------------------------------- cabin
    G = Lienzo(cu, "cabina")
    fv = [G.f(cu.f_lat(i)) for i in range(len(m["vidrios"]["lat"]))] + [G.f(cu.f_par()), G.f(cu.f_lun())]
    d = np.minimum.reduce(fv); G.pinta(d - .015, (.02, .02, .021)); G.alb *= (1 - .3 * np.exp(-(np.maximum(d - .015, 0) / .012)))[..., None]
    lat = m["vidrios"]["lat"]
    if len(lat) > 1 and nombre != "lanchon":                    # black middle post
        a0, b0 = np.asarray(lat[0]), np.asarray(lat[1]); xs = (b0[:, 0].max() - .01, a0[:, 0].min() + .01); zs = (min(a0[:, 1].min(), b0[:, 1].min()), max(a0[:, 1].max(), b0[:, 1].max()))
        G.pinta(np.where(G.X > .3, np.maximum(np.maximum(xs[0] - G.Y, G.Y - xs[1]), np.maximum(zs[0] - G.Z, G.Z - zs[1])), 9.0), (.022, .022, .023))
    for pl in m["puertas"][:2]:
        y = pl[-1][0]
        if y < lat[0][:, 0].max() - .2:
            G.junta(np.where(G.X > .3, np.abs(G.Y - y), 9.0), oscuro=.02)
    can = np.where(G.X > .35, np.abs(G.b - .075), 9.0); G.junta(can, w=.003, hondo=.004, oscuro=.12)                       # gutter
    if m["tapa"] and m["tapa"]["tipo"] != "maleta":
        q = G.f(cu.f_tapa("cabina")); G.junta(np.where(np.abs(q) < .03, q, 9.0))
    G.alb *= (1 - .4 * np.exp(-np.maximum(cu.Tg - G.b - .02, 0) / .02))[..., None]
    G.mugre = np.full(G.a.shape, .12, np.float32)
    out["cabina"] = G
    # ---------------------------------------------------------------- roof
    H = Lienzo(cu, "techo"); w = max(p[0] for p in m["A"])
    H.junta(np.abs(H.X - (w - .10)), w=.004, hondo=.005, oscuro=.10)
    if nombre in ("chispa",):
        q = sd_poli(H.X, H.Y, redondo([(-.36, 1.20), (.36, 1.20), (.36, 1.66), (-.36, 1.66)], .06)); H.pinta(q, (.015, .017, .02)); H.junta(np.where(np.abs(q) < .02, q, 9.0))
    if nombre in ("cabra", "burra"):
        for x in (.12, .34):
            H.rel += .008 * np.exp(-(np.abs(H.X - x) / .02) ** 4) * ss(0, .1, np.minimum(H.Y - H.Y.min(), H.Y.max() - H.Y))
    H.mugre = np.full(H.a.shape, .3, np.float32)
    out["techo"] = H
    if nombre == "lanchon":                                     # vinyl roof
        for q in (G, H):
            g = ruido(q.a.shape, 3.0, 5); k = np.ones(q.a.shape, bool) if q is H else (q.Y < 2.95) & (np.minimum.reduce(fv) > .03) & (q.X > .0)
            q.alb = np.where(k[..., None], q.alb * np.array([.10, .085, .08], np.float32) * (.8 + .4 * g[..., None]), q.alb); q.rel += np.where(k, (g - .5) * .0016, 0)
    return cu, out


def pinta():
    import cv2
    from PIL import Image
    base = np.ones((ALTO, ANCHO, 3), np.float32); rel = np.zeros((ALTO, ANCHO), np.float32); R = rects()
    for k, nombre in enumerate(ORDEN):
        cu, hojas = pinta_modelo(nombre)
        for hoja, L in hojas.items():
            x0, y0, w, h = R[(nombre, hoja)]
            n1 = ruido((h, w), 90, 11 + k); n2 = ruido((h, w), 14, 31 + k)
            m = np.clip(L.mugre * (.35 + 1.1 * n1) * (.6 + .8 * n2), 0, 1)[..., None] * .55
            alb = L.alb * (.965 + .05 * n1[..., None])
            alb = alb * (1 - m) + (alb * .55 + np.array([.20, .165, .125]) * .32) * m                                      # street dust: the paint shows through
            rr = 5; big = cv2.copyMakeBorder(alb.astype(np.float32), rr, rr, rr, rr, cv2.BORDER_REPLICATE); r2 = cv2.copyMakeBorder(L.rel, rr, rr, rr, rr, cv2.BORDER_REPLICATE)
            ya, xa = max(0, y0 - rr), max(0, x0 - rr); yb, xb = min(ALTO, y0 + h + rr), min(ANCHO, x0 + w + rr)
            base[ya:yb, xa:xb] = big[ya - y0 + rr:yb - y0 + rr, xa - x0 + rr:xb - x0 + rr]; rel[ya:yb, xa:xb] = r2[ya - y0 + rr:yb - y0 + rr, xa - x0 + rr:xb - x0 + rr]
    rel = cv2.GaussianBlur(rel, (0, 0), .6)
    gx = cv2.Sobel(rel, cv2.CV_32F, 1, 0, ksize=3) / 8 * PPM; gy = cv2.Sobel(rel, cv2.CV_32F, 0, 1, ksize=3) / 8 * PPM
    n = np.stack([-gx, gy, np.ones_like(gx)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)                          # v points up, the image down
    from common import WORK
    d = os.path.join(WORK, "tex"); os.makedirs(d, exist_ok=True)
    s = np.clip(base, 0, 1); s = np.where(s <= .0031308, s * 12.92, 1.055 * s ** (1 / 2.4) - .055)
    Image.fromarray((s * 255 + .5).astype(np.uint8)).save(os.path.join(d, "carro_base.webp"), quality=86, method=6)
    Image.fromarray((np.clip(n * .5 + .5, 0, 1) * 255 + .5).astype(np.uint8)).save(os.path.join(d, "carro_nrm.webp"), quality=88, method=6)
    pinta_luces(d)
    for f in ("carro_base", "carro_nrm", "luces_base"):
        print(f, os.path.getsize(os.path.join(d, f + ".webp")) // 1024, "KB")


def pinta_luces(d):
    from PIL import Image
    import coche as CO
    A = np.full((256, 1024, 3), .02, np.float32)
    for (nombre, cual), (x0, y0, w, h, s0, h1) in rects_luz().items():
        poly = np.asarray(CO.modelo(nombre).m[cual]); k = 4
        a, b = np.meshgrid(s0 + (np.arange(w * k) + .5) / k / LUZ_PPM, h1 - (np.arange(h * k) + .5) / k / LUZ_PPM)
        lo, hi = poly.min(0), poly.max(0); q = np.zeros(a.shape + (3,), np.float32); u, v = (a - lo[0]) / (hi[0] - lo[0]), (b - lo[1]) / (hi[1] - lo[1])
        borde = sd_poli(a, b, poly)
        def pon(sd, c, s=.0022):
            m = np.clip(.5 - sd / s, 0, 1)[..., None]; q[:] = q * (1 - m) + np.asarray(c, np.float32) * m
        circ = lambda cx, cy, r: np.hypot(a - lo[0] - cx * (hi[0] - lo[0]), b - lo[1] - cy * (hi[1] - lo[1])) - r
        rib = lambda p: .5 + .5 * np.cos(TAU * a / p)
        cromo = (.30 + .32 * v + .18 * np.cos(9 * v + 5 * u))[..., None] * np.array([1, 1, 1.03], np.float32)
        H = hi[1] - lo[1]
        if cual == "faro":
            q[:] = cromo * .9
            if nombre in ("lanchon",):
                for cx in (.27, .76):
                    pon(circ(cx, .5, .070), (.55, .56, .58)); m = np.clip(.5 - circ(cx, .5, .064) / .003, 0, 1)[..., None]; q[:] = q * (1 - m) + m * (np.array([.62, .66, .70]) * (.55 + .45 * rib(.013))[..., None] * (.6 + .5 * v)[..., None])
            elif nombre == "cabra":
                m = np.clip(.5 - circ(.5, .5, .088) / .003, 0, 1)[..., None]; q[:] = q * (1 - m) + m * (np.array([.62, .66, .70]) * (.55 + .45 * rib(.015))[..., None] * (.6 + .5 * v)[..., None])
            else:
                pon(np.abs(borde) - .008, (.05, .05, .055))
                for cx, r in ((.30, .043), (.62, .036)):
                    pon(circ(cx, .50, r + .006), (.85, .86, .88)); pon(circ(cx, .50, r), (.10, .11, .13)); pon(circ(cx, .50, r * .74), (.42, .46, .52)); pon(circ(cx - .03, .62, r * .26), (.95, .97, 1.0))
                pon(-(u - .83) * .4, np.array([.85, .33, .04]))
        else:
            rojo = np.array([.42, .012, .012])
            if nombre in ("chispa",):                             # clear lamps with round lenses, the fashion of the time
                q[:] = cromo
                for cx, cy, r, c in ((.46, .70, .062, rojo), (.58, .30, .056, rojo), (.83, .50, .032, np.array([.75, .28, .03]))):
                    pon(circ(cx, cy, r + .007), (.88, .88, .9)); m = np.clip(.5 - circ(cx, cy, r) / .003, 0, 1)[..., None]; rr = np.clip(-circ(cx, cy, r) / r, 0, 1)
                    q[:] = q * (1 - m) + m * c * (.55 + .9 * rr + .35 * np.cos(rr * 34))[..., None]
            else:
                q[:] = rojo * (.75 + .5 * rib(.011))[..., None]
                if nombre in ("centella", "burra", "cabra"):
                    e = v if nombre != "centella" else u
                    lim = (.36, .64)
                    m = (e > lim[0]) & (e < lim[1]); q[m] = (np.array([.62, .62, .60]) * (.6 + .5 * rib(.011))[..., None])[m] if nombre != "centella" else q[m]
                    m = (e > .72) if nombre != "centella" else (v > .60); q[m] = (np.array([.72, .24, .02]) * (.7 + .5 * rib(.011))[..., None])[m]
                    if nombre == "centella":
                        m = (v < .30) & (u < .45); q[m] = (np.array([.62, .62, .60]) * (.6 + .5 * rib(.011))[..., None])[m]
                    for x in ((.36, .64, .72) if nombre != "centella" else (.60, .30)):
                        pon(np.abs((v - x) * H) - .002, (.05, .01, .01))
                if nombre == "lanchon":
                    for x in (.25, .5, .75):
                        pon(np.abs((u - x) * (hi[0] - lo[0])) - .004, (.75, .75, .78))
                    m = (u > .5) & (u < .75); q[m] = (np.array([.60, .60, .58]) * (.6 + .5 * rib(.011))[..., None])[m]
        pon(np.abs(borde + .003) - .003, (.03, .03, .032))
        q = np.clip(q, 0, 1).reshape(h, k, w, k, 3).mean((1, 3)); A[y0:y0 + h, x0:x0 + w] = q
    s = np.where(A <= .0031308, A * 12.92, 1.055 * A ** (1 / 2.4) - .055)
    Image.fromarray((np.clip(s, 0, 1) * 255 + .5).astype(np.uint8)).save(os.path.join(d, "luces_base.webp"), quality=90, method=6)


TAU = 2 * math.pi
if __name__ == "__main__":
    import cfg
    pinta()
