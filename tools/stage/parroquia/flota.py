"""The cars of the street: a car = body (armado.py) + wheels, cabin, mirrors, plates, stickers + what is in its boot.
`coche(mb, spec, det)` adds one with its rear bumper at the origin, nose towards +y, and returns where its lights and its boot are."""
import math
import numpy as np
import kit as K
from kit import rgb
import coche as CO, armado as AR, piezas as PZ

PINTURA = dict(rojo="#a3170f", plata="#a9adb2", amarillo="#d99a0b", vinotinto="#4a0d16", blanco="#dcdcd6", azul="#14357a", verde="#1f5a3a", negro="#0c0c0e", naranja="#cf4a0c",
               crema="#cbbd97", turquesa="#0f7f86", gris="#4c5157", morado="#3a1c63")
# neon: the colour of the tube and of its light
LUZ = dict(rosa=(1.0, .10, .42), azul=(.08, .26, 1.0), verde=(.10, 1.0, .24), ambar=(1.0, .42, .05), morado=(.46, .10, 1.0), rojo=(1.0, .06, .03))
RIN = dict(chispa=("aspas", (.70, .71, .73)), centella=("multi", (.60, .61, .63)), lanchon=("plato", (.78, .78, .80)), cabra=("fierro", (.55, .55, .53)), burra=("aspas", (.80, .80, .82)))
TINTE = {"chispa": .30, "centella": .5, "lanchon": 1.0, "cabra": 1.0, "burra": .45}


def coche(mb, s, det="cerca", dens=1.0):
    nom = s["modelo"]; cu = CO.modelo(nom); m = cu.m; n = dict(cerca=2, medio=1, lejos=0)[det]
    col = rgb(s["color"]) if "color" in s else rgb(PINTURA[s["pintura"]]); ab = bool(s.get("abierta")) and m["tapa"] is not None
    rs = s.get("dens", 1.0)
    old = mb.dens; mb.dens = old * dens
    bl = -s.get("cara", 1)                                  # a back door opens away from the side that is seen
    AR.pone_cuerpo(mb, nom, det, ab, col, lado=bl)
    rin = s.get("rin", RIN[nom]); est, crin = rin if isinstance(rin, tuple) else (rin, RIN[nom][1]); yv, yd = m["ruedas"]; vira = s.get("vira", 0.0)
    for sg in (-1, 1):
        for k, y in enumerate((yv, yd)):
            PZ.rueda(mb, sg * (m["via"] + .012), y, m["rr"], m["anc"], sg, est, n if sg == s.get("cara", sg) else max(0, n - 1), crin, giro=.37 * k + .8 * (sg > 0) + s.get("d", 0), metal=est != "fierro", vira=vira if k else 0.0)
        e = m["vidrios"]["lat"][0]; ye = float(max(p[0] for p in e)) - .10; hb = float(cu.h_capo(0, ye)) + .055
        xe = float(np.interp(-ye, -cu.C(np.linspace(0, cu.C.m, 200))[:, 1], cu.C(np.linspace(0, cu.C.m, 200))[:, 0])) - .055
        PZ.espejo(mb, sg * xe, ye, hb, sg, col if nom not in ("cabra",) else (.03, .03, .03), n)
    # ---- what closes the view under the car and in the wheel arches
    L = m["L"]; w = m["via"] - m["anc"] / 2 - .05
    with K.state(mb, mat="carro_negro", dens=mb.dens * .25):
        mb.box((-w, .10, m["piso"] + .02), (w, L - .16, m["piso"] + .16), faces="xXyz", col=(.012, .012, .012))
        for y in (yv, yd):
            mb.box((-w, y - m["ra"] - .02, m["piso"] + .10), (w, y + m["ra"] + .02, m["rr"] + m["ra"] + .02), faces="xX", col=(.012, .012, .012))
    if det != "lejos":
        PZ.habitaculo(mb, cu, n=n)
    # ---- exhaust, aerial, plates
    if det != "lejos":
        xe = .42 if nom != "burra" else .50; r = .042 if nom in ("chispa", "burra") else .026
        with K.state(mb, mat="carro_cromo", dens=mb.dens * .5):
            A = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]).T
            K.lathe(mb, (xe, .16, m["piso"] + .055), [(r, 0), (r, .20), (r * .86, .205), (r * .84, .10)], n=12, col=(1, 1, 1), axis=A)
    placa(mb, cu, s)
    if n:
        calcos(mb, cu, s)
    if m["alero"] and s.get("alero", True) and not ab:
        alero(mb, cu, col, ab, n)
    if m.get("repuesto"):
        repuesto(mb, cu, ab, n, col, bl)
    inf = dict(modelo=nom, cu=cu, luces=[], boca=None)
    if m.get("cajon"):
        platon(mb, cu, s, n, inf)
    elif ab:
        maletero(mb, cu, s, n, inf)
    if s.get("bajo_luz") or (ab and s.get("luz") and s.get("falda", True) and det != "lejos"):
        c = s.get("luz"); xs = m["C"][5][0] - .05
        for sg in (-1, 1):
            PZ.neon(mb, [(sg * xs, yv + m["ra"] + .10, m["piso"] - .004), (sg * xs, yd - m["ra"] - .10, m["piso"] - .004)], c, .009)
        inf["falda"] = c
    mb.dens = old
    return inf


def placa(mb, cu, s):
    """Number plate at the back (texture cell `placas`), and at the front."""
    m = cu.m; i = int(s.get("placa", 0)) % 8; u0, v1 = (i % 2) / 2, 1 - (i // 2) / 4; v0 = v1 - .25
    for atras, (x, h) in ((True, m["placa_t"]), (False, m["placa_d"])):
        S = np.array([[(cu.C.m if atras else 0.0), .5]]); t = np.linspace(.05, .95, 200)
        P = cu.costado(np.stack([np.full(200, S[0, 0]), t], 1)); k = int(np.argmin(np.abs(P[:, 2] - h))); y = float(P[k, 1]) + (-.012 if atras else .012)
        if atras and m.get("cromado"):
            y -= .0
        ex = (1, 0, 0) if atras else (-1, 0, 0)
        with K.state(mb, mat="placas", dens=mb.dens * .5):
            mb.raw([(x - ex[0] * .165, y, h - .055), (x + ex[0] * .165, y, h - .055), (x + ex[0] * .165, y, h + .055), (x - ex[0] * .165, y, h + .055)], [[0, 1, 2], [0, 2, 3]],
                   [[u0, v0], [u0 + .5, v0], [u0 + .5, v1], [u0, v1]], [[0, 0], [.33, 0], [.33, .11], [0, .11]], "new", (1, 1, 1))


_LET = None


def letra(nombre):
    global _LET
    if _LET is None:
        import json, os
        from common import WORK
        _LET = json.load(open(os.path.join(WORK, "letras.json")))
    return _LET[nombre]


def calco(mb, cu, donde, x, h, celda, sg=1, k=1.0, nx=5, nh=2, alza=.003, espejo=False):
    """A sticker that follows the body.  donde: "flanco" (centre at y = x, height h, side sg), "par" / "lun" (windscreen, rear window:
    centre at x, h = distance below the top of the glass)."""
    c = letra(celda); w, a = c["w"] * k, c["h"] * k; u0, v0, u1, v1 = c["uv"]; S = []
    fx, fh = np.linspace(-.5, .5, nx), np.linspace(-.5, .5, nh)
    if donde == "flanco":
        u = np.linspace(0, cu.C.m, 400); yu = cu.costado(np.stack([u, np.full(400, .55)], 1))[:, 1]; t = np.linspace(0, 1, 300); hoja = cu.costado
        for b in fh:
            for q in fx:
                uu = float(np.interp(-(x + q * w), -yu, u)); hs = cu.costado(np.stack([np.full(300, uu), t], 1))[:, 2]; S.append((sg * uu, float(np.interp(h + b * a, hs, t))))
        # the car looks to +y: read from the right side y grows to the right, from the left side to the left
        flip = sg < 0
    else:
        hoja = cu.cabina; M = 0.0 if donde == "par" else float(cu.B.m); t = np.linspace(0, 1, 300); u = np.linspace(0, 5, 400)
        p = cu.cabina(np.stack([np.full(300, M), t], 1)); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); top = s[-1] - cu.m["borde"] - cu.m["vidrios"][donde]["h1"] - h
        for b in fh:
            tt = float(np.interp(top - a / 2 + b * a, s, t)); xs = cu.cabina(np.stack([np.abs(M - u), np.full(400, tt)], 1))[:, 0]
            for q in fx:
                X = x + q * w; uu = abs(M - float(np.interp(abs(X), xs, u))); S.append((math.copysign(max(uu, 1e-6), X if X else 1.0), tt))
        flip = donde == "par"
    S = np.array(S); e = 2e-3; P = hoja(S); n = -np.cross(hoja(S + [e, 0]) - hoja(S - [e, 0]), hoja(S + [0, e]) - hoja(S - [0, e])); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    gx, gh = np.meshgrid(fx + .5, fh + .5); g = 1 - gx if flip != espejo else gx
    UV = np.stack([u0 + g.ravel() * (u1 - u0), v0 + gh.ravel() * (v1 - v0)], 1); T = K.grid_tris(nh, nx); P = P + n * alza
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); T = np.where((np.sum(fn * n[T[:, 0]], 1) < 0)[:, None], T[:, [0, 2, 1]], T)
    with K.state(mb, mat="letras", dens=mb.dens * .5):
        mb.raw(P, T, UV, np.stack([gx.ravel() * w, gh.ravel() * a], 1), "new", (1, 1, 1))


def calcos(mb, cu, s):
    for c in s.get("calcos", ()):
        calco(mb, cu, *c[:4], **(c[4] if len(c) > 4 else {}))


def alero(mb, cu, col, ab, n):
    """Roof spoiler of the hatch: rides on the lid."""
    m = cu.m; Mt = AR.bisagra(cu) if ab else np.eye(4); y0, h0 = m["A"][-1][1], float(cu.h_techo(0, m["A"][-1][1]))
    xs = np.linspace(-.50, .50, 9 if n > 1 else 5); pr = [(.10, .012), (-.02, .040), (-.15, .050), (-.175, .040), (-.15, .022), (-.02, .004)]
    P = np.array([[(x, y0 + a - .10 * (abs(x) / .5) ** 2 * (a < 0) * 0 + .05 * (1 - (abs(x) / .5) ** 2) * 0, h0 + b - .042 * (abs(x) / .57) ** 2.2) for x in xs] for a, b in pr + pr[:1]])
    with K.xf(mb, Mt), K.state(mb, mat="carro_detalle", dens=mb.dens * .8):
        K.patch(mb, P, hint=None, col=col, flip=True)
        for sg, i in ((-1, 0), (1, -1)):
            K.face(mb, P[:-1, i], (sg, 0, 0), col=col)
    if n:
        with K.xf(mb, Mt), K.state(mb, mat="luz_f_stop", nolm=True):
            mb.box((-.12, y0 - .178, h0 + .030), (.12, y0 - .172, h0 + .040), faces="y")


def repuesto(mb, cu, ab, n, col, bl=-1):
    """Spare wheel on the back door of the four wheel drive."""
    Mt = AR.bisagra(cu, bl) if ab else np.eye(4); m = cu.m
    with K.xf(mb, Mt @ K.trans(.10, -.10, .97) @ K.rot_z(math.pi / 2)):
        PZ.rueda(mb, 0, 0, .335, .21, -1, "fierro", max(0, n - 1), (.55, .55, .53), metal=False)


def cavidad(mb, cu):
    """Lined inside of an open boot; returns its box (half width, y0, y1, h0, h1)."""
    m = cu.m; q = m["tapa"]; tipo = q["tipo"]
    if tipo == "maleta":
        x, y0, y1, h0, h1 = min(q["w1"], .74) - .035, .11, q["yb"] + .28, .40 + (m["piso"] - .17), float(cu.h_capo(0, .4)) - .05
    elif tipo == "portalon":
        x, y0, y1, h0, h1 = .57, .13, .95, .50, .965
    else:
        x, y0, y1, h0, h1 = .565, .09, .86, .66, 1.66
    g = (.035, .035, .037)
    with K.state(mb, mat="carro_forro", dens=mb.dens * .8):
        for p, t in (([(-x, y0, h0), (x, y0, h0), (x, y1, h0), (-x, y1, h0)], (0, 0, 1)), ([(-x, y0, h0), (-x, y1, h0), (-x, y1, h1), (-x, y0, h1)], (1, 0, 0)),
                     ([(x, y0, h0), (x, y1, h0), (x, y1, h1), (x, y0, h1)], (-1, 0, 0)), ([(-x, y1, h0), (x, y1, h0), (x, y1, h1), (-x, y1, h1)], (0, -1, 0))):
            K.fquad(mb, *p, t, col=g)
        # sill between the boot and the bumper
        K.fquad(mb, (-x, y0, h0), (x, y0, h0), (x, y0 - .02, q["h0"]), (-x, y0 - .02, q["h0"]), (0, 1, 0), col=g)
    return x, y0, y1, h0, h1


ACENTO = dict(rosa="#c2185b", azul="#1546b0", verde="#1c7a35", ambar="#c9780c", morado="#5a2a9c", rojo="#a01010")


def maletero(mb, cu, s, n, inf):
    """The sound system in an open boot.  Kits: doble (two 12 inch), triple, cajon (sealed box and horns), cabra (stack behind the door)."""
    m = cu.m; x, y0, y1, h0, h1 = cavidad(mb, cu); kit = s.get("kit", "doble"); luz = s.get("luz", "azul"); nc = AR.DET[("lejos", "medio", "cerca")[n]]["cono"]
    ac = rgb(ACENTO[luz]); ex, ey = (1, 0, 0), (0, 0, 1); q = m["tapa"]; X = lambda c, r, **k: PZ.corneta(mb, c, r, ex, ey, n=nc, **k)
    gris = (.045, .045, .048)
    if q["tipo"] == "portalon":
        yb = y0 + .24
        if kit == "triple":
            PZ.caja_som(mb, -x + .01, x - .01, yb, .5, h0, 1.06, gris, ac)
            for i in (-1, 0, 1):
                X((i * .365, yb, .70), .150, cono=(.03, .03, .035) if i else ac, domo=ac if i else (.03, .03, .03))
            for i in (-1.45, -.95, .95, 1.45):
                X((i * .30, yb, .965), .062, aro=ac)
            PZ.medidor(mb, 0, yb, .965, .36, .10)
        else:
            PZ.caja_som(mb, -x + .01, x - .01, yb, .5, h0, 1.02, tuple(c * .30 for c in ac), (.55, .56, .58))
            for i in (-1, 1):
                X((i * .30, yb, .715), .178, domo=ac)
                PZ.cono_tuit(mb, i * .52, yb, .955) if n else None
                X((i * .36, yb, .955), .056)
            PZ.medidor(mb, 0, yb, .955, .34, .09)
            PZ.planta(mb, 0, yb, .715, .17, .27)
        z = 1.02 if kit != "triple" else 1.06
        PZ.neon(mb, [(-x + .02, yb - .015, z + .012), (x - .02, yb - .015, z + .012)], luz)
        PZ.neon(mb, [(-x + .012, y0 + .03, h0 + .02), (-x + .012, yb - .02, h0 + .02), (x - .012, yb - .02, h0 + .02), (x - .012, y0 + .03, h0 + .02)], luz, .009)
        inf["boca"] = (0, y0 - .06, .84); inf["luces"].append(dict(p=(0, y0 + .02, z + .10), c=luz, k=1.0))
    elif q["tipo"] == "maleta":
        yb = y0 + .20; z = h1 - .03
        PZ.caja_som(mb, -x + .01, x - .01, yb, .5, h0, z, gris if kit == "triple" else tuple(c * .28 for c in ac), ac if kit == "triple" else (.55, .56, .58))
        r = min(.165, (z - h0) / 2 - .03); zc = (h0 + z) / 2; k = 3 if x > .62 else 2
        for i in ((-1, 1) if k == 2 else (-1, 0, 1)):
            X((i * (x * (.56 if k == 2 else .64)), yb, zc), r, domo=ac)
        if k == 2:
            PZ.planta(mb, 0, yb, zc + .06, .20, .15); PZ.medidor(mb, 0, yb, zc - .10, .20, .075)
        # the lid carries lights and small speakers
        Mt = AR.bisagra(cu); yl = q["yb"] * .52; hl = float(cu.h_capo(0, yl)) - .032
        with K.xf(mb, Mt @ K.basis((0, yl, hl), (-1, 0, 0), (0, 1, 0), (0, 0, -1))):
            for i in (-1, 1):
                PZ.corneta(mb, (i * .30, 0, 0), .060, (1, 0, 0), (0, 1, 0), n=max(8, nc - 6), aro=ac)
            if n:
                PZ.neon(mb, [(-.45, -.16, .008), (.45, -.16, .008)], luz)
        PZ.neon(mb, [(-x + .02, yb - .012, z + .010), (x - .02, yb - .012, z + .010)], luz)
        PZ.neon(mb, [(-x + .012, y0 + .02, h0 + .015), (-x + .012, yb - .02, h0 + .015), (x - .012, yb - .02, h0 + .015), (x - .012, y0 + .02, h0 + .015)], luz, .009)
        inf["boca"] = (0, y0 - .03, .84); inf["luces"].append(dict(p=(0, y0 + .02, z + .12), c=luz, k=1.0))
    else:                                                       # a stack behind the side hinged door
        yb = y0 + .18
        PZ.caja_som(mb, -x + .02, x - .02, yb, .5, h0, 1.12, gris, ac)
        for i in (-1, 1):
            X((i * .275, yb, .885), .185, domo=ac)
        PZ.caja_som(mb, -x + .02, x - .02, yb + .06, .4, 1.12, 1.50, tuple(c * .3 for c in ac), (.55, .56, .58))
        for i in (-1, 1):
            X((i * .40, yb + .06, 1.31), .090); X((i * .185, yb + .06, 1.31), .090)
        PZ.medidor(mb, 0, yb + .06, 1.445, .40, .07); PZ.planta(mb, 0, yb + .06, 1.27, .13, .20)
        PZ.neon(mb, [(-x + .03, yb - .012, 1.13), (x - .03, yb - .012, 1.13)], luz)
        PZ.neon(mb, [(-x + .012, yb - .03, h0 + .02), (-x + .012, yb - .03, 1.60), (x - .012, yb - .03, 1.60), (x - .012, yb - .03, h0 + .02)], luz, .009)
        inf["boca"] = (0, y0 - .08, 1.0); inf["luces"].append(dict(p=(0, y0 - .02, 1.18), c=luz, k=1.1))


def platon(mb, cu, s, n, inf):
    """Bed of the pick-up, with the wall of speakers when it is open for business."""
    m = cu.m; c = m["cajon"]; x, y0, y1, h0 = c["x"], c["y0"], c["y1"], c["h"]; h1 = float(cu.h_capo(0, .9)); g = (.03, .03, .032)
    with K.state(mb, mat="carro_negro", dens=mb.dens * .6):
        for p, t in (([(-x, y0, h0), (x, y0, h0), (x, y1, h0), (-x, y1, h0)], (0, 0, 1)), ([(-x, y0, h0), (-x, y1, h0), (-x, y1, h1), (-x, y0, h1)], (1, 0, 0)),
                     ([(x, y0, h0), (x, y1, h0), (x, y1, h1), (x, y0, h1)], (-1, 0, 0)), ([(-x, y1, h0), (x, y1, h0), (x, y1, h1), (-x, y1, h1)], (0, -1, 0)), ([(-x, y0, h0), (x, y0, h0), (x, y0, h1), (-x, y0, h1)], (0, 1, 0))):
            K.fquad(mb, *p, t, col=g)
    if not s.get("abierta"):
        inf["boca"] = None; return
    luz = s.get("luz", "morado"); ac = rgb(ACENTO[luz]); nc = AR.DET[("lejos", "medio", "cerca")[n]]["cono"]; ex, ey = (1, 0, 0), (0, 0, 1)
    X = lambda c, r, **k: PZ.corneta(mb, c, r, ex, ey, n=nc, **k); yb = .40; w = .80; negro = (.03, .03, .032)
    # two decks of 15 inch and a crown of horns and tweeters
    PZ.caja_som(mb, -w, w, yb, .62, 1.00, 1.46, negro, ac)
    for i in (-1, 0, 1):
        X((i * .525, yb, 1.23), .195, domo=ac if i else (.6, .6, .62), aro=(.55, .56, .58))
    PZ.caja_som(mb, -w, w, yb + .07, .50, 1.46, 1.90, negro, (.55, .56, .58))
    for i in (-1, 1):
        X((i * .56, yb + .07, 1.68), .175, domo=ac); X((i * .255, yb + .07, 1.575), .082, aro=ac); X((i * .255, yb + .07, 1.775), .082, aro=ac)
    PZ.medidor(mb, 0, yb + .07, 1.76, .26, .20); PZ.planta(mb, 0, yb + .07, 1.56, .25, .13)
    PZ.caja_som(mb, -w + .06, w - .06, yb + .13, .36, 1.90, 2.06, tuple(c * .3 for c in ac), None)
    if n:
        for i in range(7):
            PZ.cono_tuit(mb, (i - 3) * .21, yb + .13, 1.98, .042)
    PZ.neon(mb, [(-w, yb - .012, 1.465), (w, yb - .012, 1.465)], luz)
    PZ.neon(mb, [(-w - .012, yb + .05, 1.02), (-w - .012, yb + .05, 1.90), (w + .012, yb + .05, 1.90), (w + .012, yb + .05, 1.02)], luz)
    inf["boca"] = (0, .10, 1.38); inf["luces"].append(dict(p=(0, .02, 1.5), c=luz, k=1.5))
