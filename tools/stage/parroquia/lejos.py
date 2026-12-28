"""Step: the distance, painted by Cycles on three shells (work/tex/lejos_{frente,atras,anillo}_base.webp + work/lejos.json).

What the batter sees over the street: the parking building of the stadiums, low and long, with its decks lit by old greenish tubes; behind it
the light towers of the baseball stadium with their glow in the haze, blocks of flats, the dark mountain; on the right the viaduct that
goes on turning, billboards of brands that do not exist.  What the pitcher sees: the street that bends under the viaduct, trees, blocks of
flats with lit windows, the lattice antenna.

Everything is modelled at its real place and rendered from the eye of the camera that looks at it, so it continues the real geometry.
Sky, mountain, haze and beams are added afterwards (the sky function is the same as the dome of sky.py).

    python3 lejos.py [frente atras anillo] [--k 0.5] [--s 64]"""
import cfg
from cfg import *
import sys, math, time
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np, cv2, bpy
from mathutils import Matrix, Vector
import bl, matlib
from meshkit import MB
from stage_build import Meta
import kit as K
from kit import M
import build as BD, flota, coche as CO
from sky import Sky

matlib.MATS["L_emi"] = dict(base=(1, 1, 1, 1), unlit=True)
TMP = os.path.join(WORK, "lejos"); os.makedirs(TMP, exist_ok=True)
B = BD.BACK
VISTAS = dict(frente=dict(c=B["center"], az=B["az"], el=B["el"], w=3072), atras=dict(c=B["centro_b"], az=B["azb"], el=B["elb"], w=2560), anillo=dict(c=B["center"], az=(-180.0, 180.0), el=B["anillo"], w=3072))
VERDOSO = (.66, 1.0, .74); FRIO = (.80, .92, 1.0); CALIDO = (1.0, .70, .38); SODIO = (1.0, .64, .32)
LUCES = []


def luz(p, color, I, r=.3, hacia=None, cono=None):
    d = dict(name="l%d" % len(LUCES), type="spot" if cono else "point", p=[p[0], p[2], -p[1]], color=color, intensity=I, radius=r)
    if cono:
        d.update(cone_deg=cono, penumbra=.5, hacia=[hacia[0], hacia[2], -hacia[1]])
    LUCES.append(d)


def emi(mb, pts, col, toward):
    mb.set(mat="L_emi", nolm=True); K.fquad(mb, *pts, toward, col=col)


# ------------------------------------------------------------------ the parking building
C0 = np.array([1.0, 103.0]); U = np.array([.365, .931]); U /= np.linalg.norm(U); W = np.array([-U[1], U[0]]); LARGO, HONDO = 146.0, 56.0
NIV = ((0.0, 1.15), (3.0, 4.65), (6.6, 8.35))                       # raw concrete bands; between them the dark slots


def estacionamiento(mb):
    P = lambda a, b, h: np.array([*(C0 + U * a + W * b), h]); rs = np.random.RandomState(9); mb.set(node="estac", nolm=True)
    caras = (("lado", lambda s, o: C0 + U * s - W * o, LARGO, -W), ("punta", lambda s, o: C0 + W * s - U * o, HONDO, -U), ("lado2", lambda s, o: C0 + U * s + W * (HONDO + o), LARGO, W))
    for nom, f, L, n in caras:
        N = np.array([n[0], n[1], 0.0]); q = lambda s, o, h: np.array([*f(s, o), h])
        for i, (h0, h1) in enumerate(NIV):
            vu = .55 if i else 0.0                                              # the bands fly out and lean a little
            s = np.linspace(0, L, 40)
            for (oa, ha), (ob, hb), c in (((vu, h0), (vu + .12, h1), (1.25, 1.22, 1.14)), ((vu + .12, h1), (vu - .15, h1), (1.35, 1.32, 1.24)), ((0, h0), (vu, h0), (.7, .69, .65))):
                G = np.array([[q(x, oa, ha) for x in s], [q(x, ob, hb) for x in s]]); t = .80 + .35 * rs.rand(40); C = np.stack([t[:, None] * np.array(c)] * 2); M(mb, "viaducto"); K.patch(mb, G, col=C, hint=(0, 0, 1) if ha == hb and h1 == ha else (N if ha != hb else (0, 0, -1)), chart=None)
        for a, b in ((1.15, 3.0), (4.65, 6.6)):                                 # yellow bars and rails of the slots
            mb.set(mat="metal_pintado")
            for x in np.arange(.2, L, .30):
                e = (np.array([W[0], W[1], 0]) if nom == "punta" else np.array([U[0], U[1], 0])) * .022; o = q(x, -.05, a); mb.quad(o - e, o + e, o + e + [0, 0, b - a], o - e + [0, 0, b - a], col=(.62, .42, .05), chart=None)
            for h in (a + .5, a + 1.1):
                mb.quad(q(0, -.04, h), q(L, -.04, h), q(L, -.04, h + .05), q(0, -.04, h + .05), col=(.50, .34, .05), chart=None)
    M(mb, "viaducto")
    for h, up in ((.02, 1), (3.0, -1), (3.35, 1), (6.6, -1), (6.95, 1)):        # decks
        mb.set(col=(.62, .61, .57)); K.fquad(mb, P(0, 0, h), P(LARGO, 0, h), P(LARGO, HONDO, h), P(0, HONDO, h), (0, 0, up), chart=None)
    for a in np.arange(3, LARGO, 8.0):                                          # columns and girders
        for b in np.arange(2, HONDO, 8.6):
            for h0, h1 in ((0, 3.0), (3.35, 6.6)):
                o = P(a, b, h0); mb.set(col=(1.0, .98, .92)); K.obox(mb, o, (*U, 0), (*W, 0), (0, 0, 1), (.45, .45, h1 - h0), faces="xXyY")
        for h in (2.55, 6.15):
            K.beam(mb, P(a + .2, 0, h), P(a + .2, HONDO, h), .4, .75, col=(.85, .83, .78))
    for h, k in ((2.86, 1.0), (6.46, 1.0)):                                     # tubes: some burnt out, some yellow with age
        for a in np.arange(7, LARGO, 8.0):
            for b in np.arange(6, HONDO, 8.6):
                r = rs.rand()
                if r < .30:
                    continue
                c = np.array(VERDOSO if r < .86 else CALIDO); p = P(a, b, h); e = np.array([W[0], W[1], 0]) * .62; g = np.array([U[0], U[1], 0]) * .06; emi(mb, [p - e - g, p + e - g, p + e + g, p - e + g], tuple(c * 2.6), (0, 0, -1)); luz(p - [0, 0, .12], tuple(c), 11.0 if a < 60 else 12.0, .2)
    # parked cars in the two storeys and on the roof
    autos = []
    for h in (.02, 3.35, 6.95):
        for a in np.arange(5, LARGO - 4, 2.75):
            for b, s in ((3.0, 1), (15.0, -1), (20.6, 1), (32.0, -1), (38.0, 1), (49.0, -1), (52.4, 1)):
                if a > 70 and b > 16 or rs.rand() < (.42 if h < 6 else .80):
                    continue
                autos.append((P(a + rs.uniform(-.15, .15), b, h), s))
    # stair tower, round ramp and the lamp posts of the roof
    M(mb, "viaducto"); K.obox(mb, P(30, 6, 0), (*U, 0), (*W, 0), (0, 0, 1), (5.0, 6.0, 11.0), col=(1.15, 1.12, 1.05)); c = P(6, HONDO + 8.0, 0)
    for h0, h1 in NIV:
        K.band(mb, c, 9.2, h0, h1, n=30, col=(1.3, 1.27, 1.19), chart=None, r1=9.35); K.disc(mb, (c[0], c[1], h0), 3, 9.2, n=30, up=False, chart=None, col=(.6, .6, .56))
    K.band(mb, c, 3.4, 0, 9.6, n=20, col=(1.6, 1.58, 1.5), chart=None); K.disc(mb, (c[0], c[1], 9.6), 0, 3.4, n=20, chart=None, col=(1.4, 1.38, 1.3))
    for a, b in ((14, 12), (14, 44), (62, 14), (62, 44), (112, 14)):
        p = P(a, b, 6.95); mb.set(mat="metal_pintado", col=(.35, .36, .35)); mb.cyl(p, p + [0, 0, 7.0], .09, .06, n=6)
        for s in (-1, 1):
            e = np.array([W[0], W[1], 0]) * s; t = p + [0, 0, 7.0]; mb.tube([t, t + e * .9 + [0, 0, .3], t + e * 1.7 + [0, 0, .32]], .04, n=4, chart=None); v = t + e * 1.75 + [0, 0, .25]; emi(mb, [v - [.22, 0, 0] - e * .3, v + [.22, 0, 0] - e * .3, v + [.22, 0, 0] + e * .3, v - [.22, 0, 0] + e * .3], (5, 3.0, 1.2), (0, 0, -1)); luz(v - [0, 0, .15], SODIO, 34.0, .2)
    return autos


# ------------------------------------------------------------------ the stadium
CAMPO = np.array([-17.0, 392.0])
TORRES = [dict(az=-8.0, d=428.0, el=7.35), dict(az=-1.4, d=462.0, el=6.55), dict(az=5.4, d=418.0, el=7.15), dict(az=-14.6, d=352.0, el=8.5), dict(az=10.6, d=470.0, el=6.3)]
FILAS, LAMPS = 8, 8


def torre_geo(t):
    c = VISTAS["frente"]["c"]; r = (t["d"] + c[2]) / math.cos(math.radians(t["az"])); x = c[0] + r * math.sin(math.radians(t["az"])); h = c[1] + r * math.tan(math.radians(t["el"])); n = CAMPO - (x, t["d"]); n /= np.linalg.norm(n); ve = np.array([c[0] - x, -c[2] - t["d"]]); ve /= np.linalg.norm(ve); g = math.atan2(ve[0] * n[1] - ve[1] * n[0], ve @ n); g = max(-.42, min(.42, g * .4)); n = np.array([ve[0] * math.cos(g) - ve[1] * math.sin(g), ve[0] * math.sin(g) + ve[1] * math.cos(g)]); return x, t["d"], h, n


def torres(mb):
    mb.set(node="torres", nolm=True)
    for t in TORRES:
        x, d, h, n = torre_geo(t); s = np.array([-n[1], n[0], 0.0]); N = np.array([n[0], n[1], 0.0]); mb.set(mat="metal_pintado", col=(.55, .56, .57)); hb = h - 4.8; a0, a1 = 2.1, .85
        esq = lambda z, i: np.array([x, d, z]) + (s * (1, 1, -1, -1)[i] + N * (1, -1, -1, 1)[i]) * (a0 + (a1 - a0) * z / hb)
        zs = [0.0]
        while zs[-1] < hb:
            zs.append(zs[-1] + 2.1 * (a0 + (a1 - a0) * min(1, zs[-1] / hb)))
        zs = np.array(zs) * hb / zs[-1]
        for i in range(4):
            K.beam(mb, esq(0, i), esq(hb, i), .22, .22)
            for a, b in zip(zs[:-1], zs[1:]):
                mb.bar(esq(a, i), esq(b, (i + 1) % 4), .10, .10); mb.bar(esq(a, (i + 1) % 4), esq(b, i), .10, .10); mb.bar(esq(b, i), esq(b, (i + 1) % 4), .10, .10)
        w, H = 7.6, 8.8; up = np.array([0, 0, 1.0]); o = np.array([x, d, h]); inc = math.radians(3); nn = N * math.cos(inc) - up * math.sin(inc); uu = up * math.cos(inc) + N * math.sin(inc)
        for j in range(FILAS + 1):
            z = -H / 2 + H * j / FILAS; K.beam(mb, o - s * w / 2 + uu * z, o + s * w / 2 + uu * z, .10, .10)
        for i in range(5):
            K.beam(mb, o + s * (-w / 2 + w * i / 4) - uu * H / 2, o + s * (-w / 2 + w * i / 4) + uu * H / 2, .12, .12)
        for j in range(FILAS):
            for i in range(LAMPS):
                c = o + s * (-w / 2 + w * (i + .5) / LAMPS) + uu * (-H / 2 + H * (j + .62) / FILAS) + nn * .35; r = .33
                mb.set(mat="metal_pintado", col=(.40, .41, .42)); K.lathe(mb, c - nn * .42, [(.10, 0), (.34, .30), (.40, .42)], n=8, chart=None, axis=np.stack([s, uu, nn], 1)); P = [c + s * r * math.cos(a) + uu * r * math.sin(a) for a in np.linspace(0, 2 * np.pi, 9)[:-1]]
                mb.set(mat="L_emi"); T = [[0, k, k + 1] for k in range(1, 7)]; f = max(0.0, float(nn @ (np.array([.1, -4.35, 1.55]) - c)) / float(np.linalg.norm(np.array([.1, -4.35, 1.55]) - c))); mb.raw(np.array(P), T, np.zeros((8, 2)), None, None, tuple(np.array(FRIO) * (.5 + 2.2 * f)))
        luz(o + nn * 1.2 - up * 1.0, FRIO, 900.0, 2.0)
    # the bowl of the stands: only its rim shows
    mb.set(mat="viaducto", col=(1.0, 1.0, 1.0)); an = np.linspace(math.radians(-70), math.radians(250), 60); R0, R1 = 92.0, 98.0
    G = np.zeros((3, 60, 3))
    for j, a in enumerate(an):
        for i, (r, h) in enumerate(((R1, 0), (R1 + 1.5, 15.5), (R0 - 12, 17.0))):
            G[i, j] = (CAMPO[0] + r * math.cos(a), CAMPO[1] + r * .92 * math.sin(a), h)
    K.patch(mb, G, chart=None)


# ------------------------------------------------------------------ blocks of flats
def edificio(mb, rs, x, d, w, f, h, giro, ojo, tono=.10, vivo=.24, k=1.0, piso=2.95, techo=True):
    """A block of flats: slab bands, balconies and windows, some of them lit.  Only the faces that look at `ojo` carry windows."""
    ca, sa = math.cos(giro), math.sin(giro); ex, ey = np.array([ca, sa, 0]), np.array([-sa, ca, 0]); o = np.array([x, d, 0.0]); base = np.array([(1.0, .95, .88), (1.0, .88, .74), (.88, .92, 1.0)][rs.randint(3)]) * tono * rs.uniform(.65, 1.25); mb.set(node="ciudad", mat="metal_pintado", nolm=True)
    K.obox(mb, o - ex * w / 2 - ey * f / 2, ex, ey, (0, 0, 1), (w, f, h), col=tuple(base)); n = int(h / piso)
    if techo:
        K.obox(mb, o - ex * w * .18 - ey * f * .2 + [0, 0, h], ex, ey, (0, 0, 1), (w * .36, f * .4, 3.2), col=tuple(base * .9))
    v = np.array([ojo[0], ojo[1], 0]) - o; v[2] = 0
    for e, g, L, D in ((ex, ey, w, f), (ey, ex, f, w)):
        s = 1 if v @ g > 0 else -1; g = g * s; m = max(2, int(round(L / 3.1))); q = L / m; estilo = rs.randint(3)
        for i in range(n):
            z = i * piso + .95
            if estilo != 1:                                                     # edge of the slab
                K.fquad(mb, *[o + g * (D / 2 + .02) + e * a_ + [0, 0, z - .95 + b_] for a_, b_ in ((-L / 2, -.18), (L / 2, -.18), (L / 2, .14), (-L / 2, .14))], g, col=tuple(base * 1.5))
            if estilo == 1 and D > 1:                                          # balconies in strips
                K.obox(mb, o + g * D / 2 - e * L / 2 * .96 + [0, 0, z - 1.05], e, g, (0, 0, 1), (L * .96, .9, 1.0), col=tuple(base * 1.25), faces="xXyYzZ")
            for j in range(m):
                ww = q * rs.uniform(.50, .62); c = o + g * (D / 2 + .03) + e * (-L / 2 + q * (j + .5)); r = rs.rand() * (.40 if (i * 7 + j // 2 * 3 + int(x)) % 5 == 0 else 1.5)
                P = [c - e * ww / 2 + [0, 0, z], c + e * ww / 2 + [0, 0, z], c + e * ww / 2 + [0, 0, z + 1.35], c - e * ww / 2 + [0, 0, z + 1.35]]
                if r < vivo:
                    t = rs.rand(); col = np.array(CALIDO if t < .58 else (.86, .95, 1.0) if t < .88 else (.35, .5, 1.0) if t < .95 else (1.0, .45, .30)) * rs.choice([.14, .30, .55, 1.0, 1.8], p=[.30, .32, .20, .12, .06]) * k
                    mb.set(mat="L_emi"); K.fquad(mb, *P, g, col=tuple(col)); mb.set(mat="metal_pintado")
                    if rs.rand() < .4:                                          # half drawn curtain
                        P2 = [p + g * .02 for p in P]; u = rs.uniform(.3, .7); mid = lambda a, b: a + (b - a) * u; K.fquad(mb, P2[0], mid(P2[0], P2[1]), mid(P2[3], P2[2]), P2[3], g, col=(.12, .10, .08))
                else:
                    K.fquad(mb, *P, g, col=(.012, .013, .016))


def ciudad_frente(mb):
    rs = np.random.RandomState(31); ojo = (0, -4)
    for az, dist, w, h in ((-31, 560, 22, 58), (-28.5, 620, 26, 72), (-25.5, 540, 20, 44), (-23, 700, 24, 84), (-20.5, 610, 30, 52), (-18, 760, 22, 70), (-16, 690, 20, 60), (-12.6, 820, 26, 62), (-10.9, 760, 18, 50), (-6.0, 900, 24, 58), (-4.6, 860, 18, 44), (-3.0, 940, 30, 52), (1.0, 880, 22, 56),
                           (2.6, 930, 26, 48), (4.0, 860, 20, 62), (7.4, 820, 24, 66), (8.9, 760, 18, 48), (12.0, 700, 22, 60), (14.0, 640, 26, 74), (16.2, 720, 20, 86), (18.4, 600, 24, 52), (20.6, 560, 22, 68), (23.0, 640, 28, 56), (25.6, 520, 20, 62), (28.2, 600, 26, 78), (30.6, 540, 22, 50)):
        a = math.radians(az); edificio(mb, rs, dist * math.sin(a), dist * math.cos(a), w, w * .7, h, rs.uniform(-.5, .5), ojo, tono=.05, vivo=.20 if abs(az) > 7 else .13, k=.8 if abs(az) > 7 else .42)


def ciudad_atras(mb, antena=True):
    rs = np.random.RandomState(47); ojo = (.7, 16.6)
    for az, dist, w, h in ((-37, 330, 24, 40), (-32.5, 390, 26, 58), (-28.6, 350, 22, 44), (-25, 460, 28, 66), (-21.5, 400, 20, 50), (-18.4, 480, 30, 74), (-14.8, 420, 24, 46), (-11.6, 520, 26, 78), (-8.6, 440, 22, 52), (-5.6, 560, 30, 70), (-2.8, 470, 20, 44), (0.2, 540, 26, 82), (3.4, 450, 24, 54),
                           (6.4, 580, 30, 76), (9.6, 470, 22, 60), (12.6, 520, 26, 48), (15.6, 430, 24, 66), (19.2, 500, 28, 56), (22.6, 420, 22, 48), (26.4, 480, 30, 72), (30.2, 390, 24, 50), (34.6, 440, 26, 64), (-13.0, 700, 34, 104), (-1.2, 760, 36, 116), (10.8, 720, 34, 98), (21.0, 700, 32, 90), (-23.4, 720, 34, 96)):
        a = math.radians(180 - az); edificio(mb, rs, .7 + dist * math.sin(a), 16.6 + dist * math.cos(a), w, w * .62, h, rs.uniform(-.45, .45), ojo, tono=.42, vivo=.17, k=.85)
    for az in np.arange(-36, 37, 6.0):                                          # what the avenues send up the walls
        a = math.radians(180 - az); r = 250.0; luz((.7 + r * math.sin(a), 16.6 + r * math.cos(a), 9.0), (1.0, .72, .44), 2300.0, 3.0)
    # lattice antenna, red and white, with its beacons (only in the window behind home: the ring has another centre and would show it twice)
    if not antena:
        return
    x, d, H = 33.0, -118.0, 46.0; mb.set(node="ciudad", mat="metal_pintado", nolm=True); esq = lambda z, i: np.array([x, d, z]) + np.array([(1, 1, -1, -1)[i], (1, -1, -1, 1)[i], 0]) * (1.7 - 1.25 * z / H)
    zs = np.linspace(0, H, 24)
    for k, (a, b) in enumerate(zip(zs[:-1], zs[1:])):
        c = (.62, .05, .03) if (k // 4) % 2 == 0 else (.8, .8, .78)
        for i in range(4):
            K.beam(mb, esq(a, i), esq(b, i), .15, .15, col=c); mb.bar(esq(a, i), esq(b, (i + 1) % 4), .07, .07, col=c); mb.bar(esq(b, i), esq(b, (i + 1) % 4), .07, .07, col=c)
    for z in (H + .4, H * .55):
        for i in ((0,) if z > H else (0, 2)):
            p = esq(min(z, H), i) if z < H else np.array([x, d, z]); emi(mb, [p + [-.3, .3, -.3], p + [.3, .3, -.3], p + [.3, .3, .3], p + [-.3, .3, .3]], (9.0, .5, .3), (0, 1, 0)); luz(p + [0, .8, 0], (1, .06, .03), 25.0)
    for z in (30.0, 36.0, 40.5):
        for i in range(4):
            K.obox(mb, esq(z, i) + [-.18, .1, 0], (1, 0, 0), (0, 1, 0), (0, 0, 1), (.36, .16, 2.2), col=(.75, .75, .73))


# ------------------------------------------------------------------ trees, lamps, billboards
def arboles(mb, lista, seed=5, n=240):
    import json
    F = load_json(os.path.join(WORK, "follaje.json"))["cells"]; V = cfg.vecino("ucv", "veg"); rs = np.random.RandomState(seed)
    for x, d, r, h0, h1 in lista:
        lobes = [(a + rs.uniform(-.2, .2), rs.uniform(.42, .56), rs.uniform(-.35, .12)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]] + [(rs.uniform(0, 6.28), .2, .42), (rs.uniform(0, 6.28), .1, .1)]; mb.set(node="follaje", mat="follaje", nolm=True, col=(1, 1, 1))
        V.crown(mb, rs, (x, d, (h0 + h1) / 2), (r, r, (h1 - h0) / 2), lobes, n, n // 6, dict(a=F["mango_a"]["uv"], b=F["saman_a"]["uv"]), 1.5 + r * .22, (.8, .84, .8), lobe_r=(.5, .62), low=-.55, ao=(.45, 1.0)); mb.set(node="troncos"); M(mb, "corteza", col=(.8, .78, .74)); mb.set(nolm=True); mb.cyl((x, d, 0), (x, d, (h0 + h1) / 2), r * .07, r * .05, n=6)


def poste(mb, x, d, H, q, color=SODIO, I=230.0, e=11.0, L=1.7, g=0.0):
    q = np.array([q[0], q[1], 0.0]); q /= np.linalg.norm(q); mb.set(node="postes", mat="metal_pintado", nolm=True, col=(.36, .37, .36)); t = np.array([x, d, g + H]); mb.cyl((x, d, g), t, .09, .06, n=6); mb.tube([t, t + q * L * .5 + [0, 0, .35], t + q * L + [0, 0, .4]], .045, n=5, chart=None)
    v = t + q * (L + .1) + [0, 0, .32]; s = np.array([-q[1], q[0], 0]) * .16; emi(mb, [v - s - q * .3, v + s - q * .3, v + s + q * .3, v - s + q * .3], tuple(np.array(color) * e), (0, 0, -1)); emi(mb, [v - s - [0, 0, .05], v + s - [0, 0, .05], v + s + [0, 0, .09], v - s + [0, 0, .09]], tuple(np.array(color) * e), -q); luz(v - [0, 0, .2], color, I, .15)


def valla(mb, nombre, x, d, h, mira, k=1.0):
    """Billboard on a tall pole with its little lamps."""
    L = flota.letra(nombre); w, a = L["w"] * k, L["h"] * k; n = np.array([mira[0], mira[1], 0.0]); n /= np.linalg.norm(n); e = np.array([n[1] * -1, n[0], 0.0]) * -1; e = np.array([-n[1], n[0], 0.0]); o = np.array([x, d, h]); up = np.array([0, 0, 1.0]); u0, v0, u1, v1 = L["uv"]
    mb.set(node="vallas", mat="metal_pintado", nolm=True, col=(.30, .31, .31)); mb.cyl((x, d, 0), (x, d, h - a / 2), .42, .36, n=10); K.obox(mb, o - e * w / 2 - n * .5 - up * a / 2, e, n, up, (w, .42, a), col=(.22, .23, .23)); K.beam(mb, o - e * w / 2 + n * .9 - up * (a / 2 + .2), o + e * w / 2 + n * .9 - up * (a / 2 + .2), .5, .08)
    mb.set(mat="letras", col=(1, 1, 1)); q = [o + e * w / 2 - up * a / 2, o - e * w / 2 - up * a / 2, o - e * w / 2 + up * a / 2, o + e * w / 2 + up * a / 2]; P = np.array(q)
    mb.quad(*(P if np.cross(P[1] - P[0], P[3] - P[0]) @ n > 0 else P[[1, 0, 3, 2]]), uv=[[u0, v0], [u1, v0], [u1, v1], [u0, v1]], chart=None)
    for i in range(4):
        p = o + e * w * (-.375 + .25 * i) + n * 1.9 - up * (a / 2 + .1); luz(p, (1.0, .93, .80), 34.0, .1, hacia=o + e * w * (-.375 + .25 * i), cono=120)


# ------------------------------------------------------------------ scene per window
def escena(cual):
    LUCES.clear(); mb = MB(); meta = Meta(); meta.anchors = {}; autos = []
    if cual in ("frente", "anillo"):
        autos = estacionamiento(mb); torres(mb); ciudad_frente(mb)
        BD.viaducto(mb, meta, ds=np.concatenate([np.arange(92, 180, 5.0), np.arange(180, 261, 10.0)]), baranda=(95.0, 200.0, 0.0, 300.0), columnas=(109.5, 132, 154, 178, 202), postes=(100.0, 124.0, 150.0, 178.0, 208.0))
        BD.viaducto(mb, meta, ds=np.arange(20, 261, 8.0), baranda=(30.0, 200.0, 1e9, 1e9), columnas=(66, 90, 112, 136, 160, 184), postes=(72.0, 98.0, 126.0, 156.0), dx=34.0)
        arboles(mb, [(-20.5, 84, 3.6, 2.6, 8.6), (-27, 95, 4.6, 2.0, 7.4), (-37, 92, 5.0, 3.2, 11.5), (-46, 106, 5.0, 2.2, 8.6), (-58, 100, 6.5, 2.8, 12), (-72, 118, 7, 3, 12.5), (-88, 110, 7, 3, 12), (30, 118, 4.0, 2.2, 6.0), (44, 150, 4.5, 2.4, 6.0), (62, 96, 5, 2.4, 9), (74, 120, 6, 2.6, 10), (90, 100, 6, 3, 11),
                     (12, 300, 7, 3, 12), (-70, 320, 8, 3, 13), (-120, 300, 9, 3, 14), (66, 320, 8, 3, 12)])
        for x, d, q, I, e in ((-4.2, 77.0, (1, 0), 90, 5.0), (-.6, 97.0, (1, .3), 45, 3.2), (-30, 99, (0, 1), 120, 8.0), (-56, 118, (0, 1), 160, 9.0), (16, 128, (-1, 0), 60, 4.5), (30, 168, (-1, 0), 90, 6.0), (43, 205, (-1, 0), 90, 6.0)):
            poste(mb, x, d, 8.0, q, I=I, e=e)
        valla(mb, "valla1", 82.0, 205.0, 21.0, (-.36, -.93), 1.35); valla(mb, "valla2", 118.0, 190.0, 17.5, (-.55, -.83), 1.25)
        mb.set(node="suelo", nolm=True); M(mb, "asfalto", col=(1.1, 1.05, 1.0)); mb.set(nolm=True); K.fquad(mb, (-320, 6, -.05), (320, 6, -.05), (320, 560, -.05), (-320, 560, -.05), (0, 0, 1), chart=None)
    if cual in ("atras", "anillo"):
        ciudad_atras(mb, cual == "atras"); BD.viaducto(mb, meta, ds=np.arange(-150, -70, 6.0), baranda=(-148.0, -76.0, -150.0, -70.0), columnas=(-70, -92, -114, -136), postes=(-72.0, -98.0, -126.0)); BD.viaducto(mb, meta, ds=np.arange(-150, 21, 8.0), baranda=(-148.0, 20.0, 1e9, 1e9), columnas=(-136, -112, -90, -66, -44, -22, 2), postes=(-120.0, -92.0, -64.0, -36.0, -8.0), dx=34.0)
        arboles(mb, [(-7, -74, 4.4, 2.4, 9.0), (-15, -80, 5.0, 2.6, 10.0), (-26, -84, 5.6, 2.8, 11), (-40, -80, 6, 2.8, 11.5), (-55, -92, 7, 3, 13), (-72, -84, 7, 3, 13), (2, -88, 4.0, 2.4, 8.0), (12, -98, 4.6, 2.4, 8.5), (24, -92, 4.4, 2.4, 7.5), (44, -100, 5.5, 2.6, 9.5), (60, -96, 6, 2.8, 11), (78, -104, 6.5, 3, 12), (-90, -100, 8, 3, 14), (96, -90, 7, 3, 12)], seed=8)
        for x, d, q in ((-3.5, -72.0, (1, 0)), (6.0, -84.0, (1, 0)), (18.0, -96.0, (1, -.2)), (34.0, -108.0, (1, -.2)), (-24.0, -98.0, (0, 1)), (-48.0, -104.0, (0, 1)), (54.0, -112.0, (0, 1))):
            poste(mb, x, d, 8.0, q)
        mb.set(node="suelo"); M(mb, "asfalto", col=(1.1, 1.05, 1.0)); mb.set(nolm=True); K.fquad(mb, (-320, -500, -.05), (320, -500, -.05), (320, 6, -.05), (-320, 6, -.05), (0, 0, 1), chart=None)
        # a couple of cars that wait at the light
        for x, d, g in ((3.2, -79.0, 0.0), (6.6, -82.0, 0.0), (4.0, -86.0, 0.0)):
            for s in (-.58, .58):
                p = np.array([x + s, d, .68]); emi(mb, [p + [-.10, 0, -.08], p + [.10, 0, -.08], p + [.10, 0, .08], p + [-.10, 0, .08]], (14, 11.6, 8.2), (0, 1, 0)); luz(p + [0, .3, 0], (1.0, .86, .62), 34.0, .06, hacia=p + [0, 10, -.7], cono=60)
    if cual == "anillo":                                                         # sides: hills with houses, trees
        rs = np.random.RandomState(12)
        for az in list(np.arange(-140, -34, 5.5)) + list(np.arange(36, 138, 5.5)):
            a = math.radians(az + rs.uniform(-1.5, 1.5)); r = rs.uniform(230, 520); edificio(mb, rs, r * math.sin(a), r * math.cos(a), rs.uniform(18, 30), 16, rs.uniform(24, 70), rs.uniform(-.6, .6), (0, 0), tono=.06, vivo=.22, k=.8)
        arboles(mb, [(85 * math.sin(math.radians(a)) * rs.uniform(1.0, 1.5), 85 * math.cos(math.radians(a)) * rs.uniform(1.0, 1.5), rs.uniform(5, 8), 2.6, rs.uniform(9, 14)) for a in list(np.arange(-142, -36, 7.0)) + list(np.arange(60, 138, 8.0))], seed=21, n=170)
    return mb, autos


def autos_blender(obs, autos):
    """A few cars built once and copied to their places."""
    prot = []
    for i, (nom, pin) in enumerate((("chispa", "rojo"), ("centella", "plata"), ("lanchon", "crema"), ("cabra", "blanco"), ("centella", "azul"), ("chispa", "gris"), ("burra", "verde"))):
        mb = MB(); mb.set(node="auto%d" % i, nolm=True); flota.coche(mb, dict(modelo=nom, pintura=pin, d=i), "lejos"); o = bl.objects_from_builder(mb); prot.append(list(o.values()))
        for x in o.values():
            x.hide_render = True
    rs = np.random.RandomState(4); col = bpy.context.scene.collection
    for p, s in autos:
        t = np.array([W[0], W[1]]) * s; a = math.atan2(-t[0], t[1]); A = Matrix.Translation(Vector(p) - Vector((t[0] * 2, t[1] * 2, 0))) @ Matrix.Rotation(a, 4, "Z")
        for x in prot[rs.randint(len(prot))]:
            y = x.copy(); y.hide_render = False; y.matrix_world = A; col.objects.link(y)


def panoramica(sc, v):
    cd = bpy.data.cameras.new("pano"); cd.type = "PANO"; cd.panorama_type = "EQUIRECTANGULAR"; cd.latitude_min, cd.latitude_max = (math.radians(x) for x in v["el"]); a0, a1 = v["az"]; m = (a0 + a1) / 2; h = (a1 - a0) / 2
    cd.longitude_min, cd.longitude_max = math.radians(-h), math.radians(h); cd.clip_start = .1; cd.clip_end = 6000; ob = bpy.data.objects.new("pano", cd); sc.collection.objects.link(ob); ob.location = Vector(g2b(v["c"]))
    ob.rotation_euler = (math.pi / 2, 0, -math.radians(m)); return ob                       # looks along +d, turned by the middle azimuth


def pinta(cual, k=1.0, s=64):
    t0 = time.time(); v = VISTAS[cual]; w = int(v["w"] * k); h = int(round(w * (v["el"][1] - v["el"][0]) / (v["az"][1] - v["az"][0]))); sc = bl.reset(); bl.cycles(sc, samples=s, bounces=4)
    mb, autos = escena(cual); obs = bl.objects_from_builder(mb); autos_blender(obs, autos) if autos else None; import scene
    for key, ob in obs.items():
        if key[1] == "L_emi" or key[1].startswith("luz_"):
            ob.visible_diffuse = ob.visible_glossy = ob.visible_shadow = False
    for l in LUCES:
        scene.lamp(sc, l)
    bl.setup_world(sc, os.path.join(OUT_STAGE, "sky.hdr"), 1.0); sc.render.film_transparent = True; cam = panoramica(sc, v); sc.render.resolution_x, sc.render.resolution_y = w, h; sc.render.resolution_percentage = 100
    sc.render.image_settings.color_mode = "RGBA"; f = os.path.join(TMP, cual + ".exr"); bl.render(sc, cam, f, fmt="OPEN_EXR"); print(cual, w, h, "tris", mb.stats()["tris"], "luces", len(LUCES), round(time.time() - t0, 1), "s", flush=True)
    # second pass: what the air between lets through, exp(-distance / 260 m)
    m = bpy.data.materials.new("aire"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); out = nt.nodes.new("ShaderNodeOutputMaterial"); lp = nt.nodes.new("ShaderNodeLightPath"); e = nt.nodes.new("ShaderNodeEmission"); a = nt.nodes.new("ShaderNodeMath"); a.operation = "MULTIPLY"; a.inputs[1].default_value = -1 / 260.0
    b = nt.nodes.new("ShaderNodeMath"); b.operation = "EXPONENT"; nt.links.new(lp.outputs["Ray Length"], a.inputs[0]); nt.links.new(a.outputs[0], b.inputs[0]); nt.links.new(b.outputs[0], e.inputs["Strength"]); nt.links.new(e.outputs[0], out.inputs["Surface"])
    mf = bpy.data.materials.new("aire_hoja"); mf.use_nodes = True; nf = mf.node_tree; src = next((ob for key, ob in obs.items() if key[1] == "follaje"), None)
    if src is not None:                                                         # leaves: the same card cut out by its picture
        im = next(n.image for n in src.data.materials[0].node_tree.nodes if n.type == "TEX_IMAGE" and n.image and "base" in n.image.name); nf.nodes.clear(); o2 = nf.nodes.new("ShaderNodeOutputMaterial"); lp2 = nf.nodes.new("ShaderNodeLightPath"); a2 = nf.nodes.new("ShaderNodeMath"); a2.operation = "MULTIPLY"; a2.inputs[1].default_value = -1 / 260.0; b2 = nf.nodes.new("ShaderNodeMath"); b2.operation = "EXPONENT"; e2 = nf.nodes.new("ShaderNodeEmission")
        nf.links.new(lp2.outputs["Ray Length"], a2.inputs[0]); nf.links.new(a2.outputs[0], b2.inputs[0]); nf.links.new(b2.outputs[0], e2.inputs["Strength"]); ti = nf.nodes.new("ShaderNodeTexImage"); ti.image = im; gt = nf.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = .4; nf.links.new(ti.outputs["Alpha"], gt.inputs[0]); tr = nf.nodes.new("ShaderNodeBsdfTransparent"); mx = nf.nodes.new("ShaderNodeMixShader"); nf.links.new(gt.outputs[0], mx.inputs[0]); nf.links.new(tr.outputs[0], mx.inputs[1]); nf.links.new(e2.outputs[0], mx.inputs[2]); nf.links.new(mx.outputs[0], o2.inputs["Surface"])
    hecho = set()
    for ob in list(sc.objects):
        if ob.type == "MESH" and ob.data.name not in hecho:
            hecho.add(ob.data.name); hoja = any(mm and mm.name.startswith("follaje") for mm in ob.data.materials)
            for i in range(len(ob.data.materials)):
                ob.data.materials[i] = mf if hoja else m
    sc.cycles.samples = 12; sc.cycles.use_denoising = False; g = os.path.join(TMP, cual + "_aire.exr"); bl.render(sc, cam, g, fmt="OPEN_EXR"); print("   aire", round(time.time() - t0, 1), "s", flush=True)


def ruido1(x, seed, oct_=6, f0=1.0):
    """Fractal 1D noise in [-1, 1]."""
    rs = np.random.RandomState(seed); y = np.zeros_like(x); amp = 1.0; tot = 0
    for o in range(oct_):
        g = rs.rand(4096); f = f0 * 2 ** o; q = x * f + 1000.3; i = np.floor(q).astype(int); t = q - i; t = t * t * (3 - 2 * t); y += amp * ((g[i % 4096] * (1 - t) + g[(i + 1) % 4096] * t) * 2 - 1); tot += amp; amp *= .5
    return y / tot


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def compone(cual):
    v = VISTAS[cual]; im = bl.read_image(os.path.join(TMP, cual + ".exr")); al = im[..., 3:4]; C = im[..., :3]; T = bl.read_image(os.path.join(TMP, cual + "_aire.exr")); At = T[..., 3:4]; T = T[..., :1]; h, w = al.shape[:2]
    AZ = v["az"][0] + (np.arange(w) + .5) / w * (v["az"][1] - v["az"][0]); EL = v["el"][1] - (np.arange(h) + .5) / h * (v["el"][1] - v["el"][0]); A, E = np.meshgrid(AZ, EL)
    ta = np.radians(A) - math.pi / 2                                            # three.js azimuth: atan2(z, x) with x = sin(az), z = -cos(az)
    S = Sky().sample(np.radians(E), (ta + math.pi) % (2 * math.pi) - math.pi)
    # ---- the mountain: the ridge of the Avila goes down from left to right
    def cresta(a):
        a = (a + 180) % 360 - 180; base = 8.6 * np.exp(-((a + 40) / 38.0) ** 2) + 1.6 * np.exp(-((a - 30) / 30.0) ** 2) + 2.6 * np.exp(-((np.abs(a) - 180) / 50.0) ** 2) + 1.0; return base + .55 * ruido1(a / 9.0, 3) + .22 * ruido1(a / 1.6, 5, 5)
    r = cresta(A); mt = ss(-.05, .05, r - E); prof = np.clip((r - E) / np.maximum(r, .5), 0, 1); mon = S * (.30 + .42 * prof[..., None] ** 1.5) * np.array([.86, .95, 1.10])
    L = S * (1 - mt[..., None]) + mon * mt[..., None]
    rs = np.random.RandomState(77); G = np.zeros_like(L)                        # houses on the slopes: points of light
    n = int(520 * (v["az"][1] - v["az"][0]) / 64 * (.35 if cual == "anillo" else 1))
    for _ in range(n):
        a = rs.uniform(*v["az"]); e = rs.uniform(.2, 1.0) ** 1.8 * float(cresta(np.array([a]))[0]) * .62
        x = int((a - v["az"][0]) / (v["az"][1] - v["az"][0]) * w); y = int((v["el"][1] - e) / (v["el"][1] - v["el"][0]) * h)
        if 0 <= x < w and 0 <= y < h:
            G[y, x] += np.array(CALIDO if rs.rand() < .75 else FRIO) * rs.uniform(.4, 2.2) * (w / 3072 if cual != "anillo" else .10)
    G = cv2.GaussianBlur(G, (0, 0), .9 * w / 3072 + .35) * 3.0; L = L + G * mt[..., None] * .55
    # ---- glow of the stadium in the haze, stronger behind what is far
    if cual != "atras":
        d2 = ((A + 1.8) / 15.0) ** 2 + ((E - 5.2) / 4.6) ** 2; gl = np.exp(-d2)[..., None] * np.array([.56, .74, .95]) * .085; gl = gl + np.exp(-(((A + 1.5) / 26.0) ** 2 + ((E - 2.5) / 7.0) ** 2))[..., None] * np.array([.60, .70, .85]) * .028; gl = gl * (1 - .42 * np.exp(-((A / 7.5) ** 2 + ((E - .5) / 3.2) ** 2)))[..., None]
        for t in TORRES:                                                        # beams that go down to the field
            a0, e0 = t["az"], t["el"]; q = np.array([-2.2 - a0, 1.6 - e0]); q /= np.linalg.norm(q); s_ = (A - a0) * q[0] + (E - e0) * q[1]; p_ = -(A - a0) * q[1] + (E - e0) * q[0]; b = np.exp(-(p_ / (.55 + .30 * np.maximum(s_, 0))) ** 2) * ss(-.3, .8, s_) * np.exp(-np.maximum(s_, 0) / 3.4); hz = np.hypot(A - a0, E - e0); gl = gl + (b * .040 + .10 * np.exp(-(hz / .85) ** 2) + .045 * np.exp(-hz / 1.5))[..., None] * np.array([.70, .86, 1.0])
    else:
        gl = (np.exp(-(((A - 178) / 40.0) ** 2 + ((E - 1.5) / 4.0) ** 2)) * .075)[..., None] * np.array([1.0, .74, .54])
    T1 = np.where(At > .02, T / np.maximum(At, .02), .68); T1 = np.clip(T1, .02, 1); cerca = 1 - T1 ** .75                       # share of the glow in front of the object
    vd = np.clip((C[..., 1:2] - np.maximum(C[..., :1], C[..., 2:3])) / np.maximum(C[..., 1:2], 1e-4) * 4.5, 0, 1); C = C * (1 - vd) + (C @ np.array([.2126, .7152, .0722]))[..., None] * np.array([.92, .80, .30]) * .62 * vd      # leaves under a sodium lamp: olive, there is no green in that light
    if cual != "frente":                                                        # the avenue behind home: asphalt under old lamps, not sand
        detras = 1.0 if cual == "atras" else ss(100, 125, np.abs((A + 180) % 360 - 180)); piso = (ss(-.12, -.55, E) * detras)[..., None]; C = C * (1 - .56 * piso * ss(1.2, .6, C.max(2))[..., None]); gl = gl * (1 - .60 * piso)
    F = C * T1 ** .35 + gl * cerca * al; out = L * (1 - al) + gl * (1 - al) + F
    # ---- the top melts into the dome, the picture is kept in 8 bits with a little grain against banding
    a_ = np.ones((h, w)); top = v["el"][1]; a_ = 1 - ss(top - 3.2, top - .3, E) * (1 - al[..., 0]); a_ = np.maximum(a_, al[..., 0] * (1 - ss(top - .8, top - .1, E)))
    if cual != "anillo":                                                        # and the sides into the ring
        b0 = np.minimum(A - v["az"][0], v["az"][1] - A); a_ = a_ * ss(.1, 3.0, b0)
    mal = {"frente": 1.0, "atras": 1.0, "anillo": 1.0}[cual]; q = np.clip(out / mal, 0, 1); q = np.where(q <= .0031308, q * 12.92, 1.055 * np.power(np.maximum(q, 1e-9), 1 / 2.4) - .055); q = np.clip(q + (rs.rand(h, w, 1) - .5) * 1.6 / 255, 0, 1)
    from PIL import Image
    I = Image.fromarray(np.dstack([(q * 255 + .5).astype(np.uint8), (np.clip(a_, 0, 1) * 255 + .5).astype(np.uint8)]), "RGBA"); p = os.path.join(WORK, "tex", "lejos_%s_base.webp" % cual); I.save(p, quality=88, alpha_quality=90, method=5)
    J = load_json(os.path.join(WORK, "lejos.json")) if os.path.exists(os.path.join(WORK, "lejos.json")) else dict(K={}); J["K"][cual] = mal; save_json(os.path.join(WORK, "lejos.json"), J)
    z = np.clip(out * 2.2, 0, 1) ** (1 / 2.2); Image.fromarray((z * 255).astype(np.uint8)).save(os.path.join(PREV, "lejos_%s.jpg" % cual), quality=90); print(cual, I.size, os.path.getsize(p) // 1024, "KB", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; k = float(a[a.index("--k") + 1]) if "--k" in a else 1.0; s = int(a[a.index("--s") + 1]) if "--s" in a else 64; q = [x for x in a if x in VISTAS] or list(VISTAS)
    for x in q:
        if "--solo" not in a:
            pinta(x, k, s)
        compone(x)
