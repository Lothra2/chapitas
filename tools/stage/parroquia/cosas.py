"""Things of the street: the lamp that lights the game, the other lamp posts and their cables, the hot dog cart with its bulb, chairs, coolers,
crates, motorbikes, the fence and the lamps under the viaduct, stains on the asphalt and the painted glow under the cars."""
import cfg
from cfg import *
import math
import numpy as np
import matlib
import kit as K
from kit import M, rgb
import build as BD
from build import lm_at, cabeza, letrero, SODIO, FRIO, CALIDO, xl, xr

GRIS = (.36, .37, .36)


# ------------------------------------------------------------------ lamp posts
def poste(mb, meta, nodo, x, d, q, L, H, luz, k=1.25, g=CURB_H, sec=8, det=True, lm=None):
    """Steel street lamp: octagonal pole on a bolted base, an arm that leaves it in a curve and a cobra head.  Returns the glass."""
    l = lm_at(d, d) if lm is None else lm; q = np.asarray(q, float); M(mb, "metal_pintado", node=nodo, lm=l, dens=.45 if det else .15, col=GRIS); b = np.array([x, d, g])
    if det:
        K.slab(mb, (x - .20, d - .20, g), (x + .20, d + .20, g + .025), col=(.26, .25, .23)); mb.cyl((x, d, g + .02), (x, d, g + .75), .125, .125, n=sec, caps=(False, True))
        for sx in (-1, 1):
            for sd in (-1, 1):
                mb.cyl((x + sx * .155, d + sd * .155, g + .02), (x + sx * .155, d + sd * .155, g + .075), .018, .018, n=5, caps=(False, True))
                K.face(mb, [(x + sx * .11, d + sd * .11, g + .025), (x + sx * .19, d + sd * .19, g + .025), (x + sx * .085, d + sd * .085, g + .20)], (sx, -sd, 0))
        K.slab(mb, (x + .115, d - .05, g + .38), (x + .132, d + .05, g + .60), col=(.30, .31, .30), faces="XyYzZ")
    R = 1.5; z1 = H - .30 - R * .86
    mb.cyl((x, d, g + (.70 if det else 0)), (x, d, z1), .085, .062, n=sec, caps=(False, False))
    an = np.radians(np.linspace(0, 78, 7 if det else 4)); arc = [np.array([x, d, z1]) + q * R * (1 - math.cos(a)) + np.array([0, 0, 1.0]) * R * math.sin(a) for a in an]
    fin = b * [1, 1, 0] + q * (L - .36 * k) + np.array([0, 0, H + .02]); arc += [arc[-1] + (fin - arc[-1]) * .5 + np.array([0, 0, .04]), fin]
    r = np.interp(np.linspace(0, 1, len(arc)), [0, 1], [.060, .034]); mb.tube(arc, list(r), n=6, chart=mb.new_chart(dens=.3 if det else .1), st=(0, 0))
    if det:                                                                     # clamp and brace of the arm
        mb.cyl((x, d, z1 - .10), (x, d, z1 + .06), .078, .078, n=sec); K.beam(mb, (x, d, z1 + .25), arc[4], .022, .022)
    return cabeza(mb, fin, q, luz, k)


def farol(mb, meta):
    x, d = FAROL["poste"]; p = FAROL["p"]
    c = poste(mb, meta, "farol", x, d, (1, 0, 0), p[0] - x, p[1], "luz_poste", 1.35)
    meta.farol_vidrio = c
    letrero(mb, "calle", (x + .09, d, 2.75), (0, -1, 0), .82, (1, 0, 0), nodo="letreros"); M(mb, "metal_pintado", node="mobiliario", lm=0, dens=.5, col=(.05, .10, .28)); K.slab(mb, (x + .070, d - .47, 2.66), (x + .088, d + .47, 2.84))
    meta.box((x - .13, d - .13, 0), (x + .13, d + .13, 8.4), "pole", "poste_farol")
    # posters glued around the pole, half torn
    M(mb, "friso", node="mobiliario", lm=0, dens=.8, col=(.62, .60, .52)); mb.cyl((x, d, 1.25), (x, d, 1.78), .1285, .1285, n=8, caps=(False, False)); mb.set(col=(.50, .22, .08)); mb.cyl((x, d, 1.02), (x, d, 1.24), .1285, .1285, n=8, caps=(False, False))
    for i, (dd, y) in enumerate(((-22.0, 1), (28.4, 1), (50.0, 1))):
        c = poste(mb, meta, "mobiliario", -7.45 if dd > -10 else xl(dd) - .35, dd, (1, 0, 0), 2.5, 8.1, "luz_f_sodio", 1.2, det=dd > 0 and dd < 30, sec=6)
        meta.lights.append(dict(name="calle_%d" % i, type="spot", p=[c[0], c[2] - .08, -c[1]], color=SODIO, intensity=230.0 if dd > 0 else 190.0, cone_deg=138.0, penumbra=.5, radius=.12, baked=True))
        meta.box((-7.57, dd - .12, 0), (-7.33, dd + .12, 8.2), "pole", "poste_calle") if dd > -10 else None


def cables(mb):
    """Three wires from pole to pole and the drops to the houses."""
    mb.set(node="mobiliario", mat="caucho", nolm=True, col=(1, 1, 1)); P = [(xl(-22.0) - .35, -22.0), (-7.45, 4.0), (-7.45, 28.4), (-7.45, 50.0), (-7.6, 72.0)]
    def cable(a, b, flecha, r=.011, n=9):
        t = np.linspace(0, 1, n); p = np.array(a)[None] * (1 - t)[:, None] + np.array(b)[None] * t[:, None]; p[:, 2] -= flecha * 4 * t * (1 - t); mb.tube([tuple(q) for q in p], r, n=3, chart=None)
    for i in range(len(P) - 1):
        for j, (dx, h, f) in enumerate(((-.05, 7.02, .52), (.04, 6.72, .60), (.0, 6.36, .72))):
            cable((P[i][0] + dx, P[i][1], h), (P[i + 1][0] + dx, P[i + 1][1], h), f, .013 if j == 2 else .010)
    cable((-7.45, 4.0, 6.36), (-9.4, 1.5, 4.0), .25); cable((-7.45, 28.4, 6.4), (-8.75, 24.0, 5.5), .2); cable((-7.45, 4.0, 6.72), (-8.7, 14.3, 5.4), .4)
    mb.set(nolm=False)


# ------------------------------------------------------------------ hot dog cart
CARRITO = dict(x=-4.62, d=-6.35, giro=math.radians(-24.0))


def sombrilla(mb, c, h, r, cols, n=8, falda=.17):
    """Canvas umbrella with alternate colours, its scalloped skirt and its ribs."""
    M(mb, "tela", dens=.8); x, y = c; an = np.linspace(0, 2 * np.pi, n + 1) + .2
    for i in range(n):
        col = cols[i % len(cols)]; a, b = an[i], an[i + 1]; P = np.zeros((4, 4, 3))
        for k, (q, z) in enumerate(((0, .52), (.36, .40), (.72, .20), (1.0, 0))):
            for j, t in enumerate(np.linspace(0, 1, 4)):
                A = a + (b - a) * t; w = r * q * (1 - .035 * math.sin(math.pi * t) * q); P[k, j] = (x + w * math.cos(A), y + w * math.sin(A), h + z - .03 * math.sin(math.pi * t) * q)
        K.patch(mb, P, col=col, hint=(0, 0, 1))
        S = np.zeros((2, 7, 3))
        for j, t in enumerate(np.linspace(0, 1, 7)):
            A = a + (b - a) * t; w = r * (1 - .035 * math.sin(math.pi * t)); S[0, j] = (x + w * 1.01 * math.cos(A), y + w * 1.01 * math.sin(A), h - falda * (.72 + .28 * abs(math.sin(3 * math.pi * t))) - .03 * math.sin(math.pi * t)); S[1, j] = (x + w * math.cos(A), y + w * math.sin(A), h - .03 * math.sin(math.pi * t))
        K.patch(mb, S, col=col, hint=(math.cos((a + b) / 2), math.sin((a + b) / 2), 0))
    M(mb, "metal_pintado", dens=.4, col=(.7, .7, .68)); mb.cyl((x, y, .25), (x, y, h + .58), .019, .019, n=7); ch = mb.new_chart(dens=.3); mb.raw([(x, y, h)] * 3, [[0, 1, 2]], [[0, 0]] * 3, [[0, 0], [.2, 0], [0, .2]], ch)
    for a in an[:-1]:
        mb.tube([(x, y, h + .49), (x + r * .72 * math.cos(a), y + r * .72 * math.sin(a), h + .185), (x + r * .985 * math.cos(a), y + r * .985 * math.sin(a), h - .015)], .006, n=3, chart=ch, st=(.1, .1), col=(.62, .62, .60))
        mb.tube([(x, y, h - .06), (x + r * .52 * math.cos(a), y + r * .52 * math.sin(a), h + .27)], .005, n=3, chart=ch, st=(.1, .1), col=(.62, .62, .60))


def frasco(mb, x, y, z, col, r=.034, h=.17):
    K.lathe(mb, (x, y, z), [(r, 0), (r, h * .66), (r * .62, h * .74), (r * .30, h * .80), (.004, h)], n=8, col=col)


def carrito(mb, meta):
    F = K.trans(CARRITO["x"], CARRITO["d"], 0) @ K.rot_z(CARRITO["giro"]); mb.set(node="mobiliario", lm=1 if CARRITO["d"] < BD.S0 else 0, nolm=False)
    lm = 1; ROJO = (.50, .035, .025); AMAR = (.86, .52, .05)
    with K.xf(mb, F):                                                           # front = +y, towards the pitcher and the street
        M(mb, "acero", lm=lm, dens=1.5, col=(1, 1, 1))
        K.slab(mb, (-.86, -.36, .30), (.86, .36, .90), faces="xXyY"); K.slab(mb, (-.92, -.42, .90), (.92, .46, .935)); K.slab(mb, (-.92, .462, .855), (.92, .478, .935))
        M(mb, "metal_pintado", lm=lm, dens=1.2, col=ROJO); K.slab(mb, (-.855, .361, .325), (.855, .372, .875), faces="XxYzZ"); mb.set(col=AMAR); K.slab(mb, (-.855, .373, .335), (.855, .378, .41), faces="XxYzZ")
        for sx in (-1, 1):
            mb.set(col=ROJO); K.slab(mb, (sx * .861 - .004, -.34, .325), (sx * .861 + .004, .34, .875), faces="xXyYzZ")
        # what is on the counter: two steamers with their lids, the glass case with the bread, sauces, napkins
        M(mb, "acero", lm=lm, dens=1.5, col=(1, 1, 1)); K.slab(mb, (.05, -.30, .935), (.86, .20, 1.045), faces="xXyYZ")
        for cx in (.25, .66):
            an = np.linspace(0, math.pi, 8); P = np.zeros((2, 8, 3)); P[..., 0] = cx + .185 * np.cos(an); P[..., 2] = 1.045 + .10 * np.sin(an); P[0, :, 1] = -.28; P[1, :, 1] = .18
            K.patch(mb, P, hint=(0, 0, 1)); [K.face(mb, np.stack([P[i, :, 0], P[i, :, 1], P[i, :, 2]], 1), (0, s, 0)) for i, s in ((0, -1), (1, 1))]; K.beam(mb, (cx - .07, -.05, 1.165), (cx + .07, -.05, 1.165), .018, .018, col=(.08, .08, .08))
        M(mb, "metal_pintado", lm=lm, dens=1.0, col=(.72, .72, .70)); z0, z1 = .935, 1.36
        for x in (-.84, -.22):
            for y in (-.26, .20):
                K.beam(mb, (x, y, z0), (x, y, z1), .022, .022)
        for y in (-.26, .20):
            K.beam(mb, (-.84, y, z1), (-.22, y, z1), .022, .022); K.beam(mb, (-.84, y, 1.145), (-.22, y, 1.145), .012, .012)
        K.slab(mb, (-.86, -.28, z1 + .008), (-.20, .22, z1 + .026)); K.slab(mb, (-.83, -.25, 1.140), (-.23, .19, 1.150)); K.slab(mb, (-.83, -.25, z0), (-.83 + .008, .19, z1), faces="xX", col=(.55, .60, .60))
        PAN = (.72, .40, .13); mb.set(col=PAN)
        for i in range(6):
            for z, k in ((.975, 6), (1.19, 5)):
                if i < k:
                    x = -.775 + i * .098; K.lathe(mb, (x, -.20, z), [(0, 0), (.030, .02), (.040, .07), (.040, .27), (.030, .33), (0, .35)], n=6, col=tuple(np.array(PAN) * (.85 + .3 * ((i * 7) % 5) / 5)), axis=np.array([[1, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]).T @ np.eye(3))
        M(mb, "plastico", lm=lm, dens=1.0)
        for i, col in enumerate(((.62, .02, .015), (.85, .55, .03), (.80, .76, .62), (.08, .30, .05), (.75, .24, .20), (.85, .55, .03), (.62, .02, .015))):
            frasco(mb, .10 + .098 * i, .335 + .015 * (i % 2), .935, col)
        M(mb, "metal_pintado", lm=lm, dens=1.0, col=(.85, .85, .82)); K.slab(mb, (-.12, .24, .935), (.02, .36, 1.05)); mb.set(col=(.10, .22, .45)); K.slab(mb, (-.10, .361, .95), (.0, .364, 1.03), faces="Y")
        for i in range(3):                                                      # tubs with onion, cabbage and crisps
            M(mb, "acero", lm=lm, dens=.8, col=(1, 1, 1)); K.lathe(mb, (-.73 + i * .19, .335, .935), [(.055, 0), (.078, .09), (.082, .092)], n=10); M(mb, "metal_pintado", lm=lm, dens=.8); K.disc(mb, (-.73 + i * .19, .335, 1.018), 0, .076, n=8, col=((.80, .78, .66), (.48, .56, .24), (.82, .58, .16))[i], hfun=lambda r: .02 * (1 - r / .076))
        # wheels, legs, handle, gas bottle
        A = np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0]])
        for y in (-.41, .41):
            M(mb, "caucho", lm=lm, dens=.5, col=(1, 1, 1)); B = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]]).T; pr = [(.245, -.018), (.262, -.018), (.272, 0), (.262, .018), (.245, .018)]; K.lathe(mb, (-.42, y, .275), pr, n=20, axis=B)
            M(mb, "metal_pintado", lm=lm, dens=.5, col=(.70, .70, .68)); K.lathe(mb, (-.42, y, .275), [(.240, -.014), (.250, 0), (.240, .014), (.232, 0), (.240, -.014)], n=20, axis=B); mb.cyl((-.42, y - .03, .275), (-.42, y + .03, .275), .026, n=8)
            ch = mb.new_chart(dens=.4); mb.raw([(-.42, y, .3)] * 3, [[0, 1, 2]], [[0, 0]] * 3, [[0, 0], [.2, 0], [0, .2]], ch)
            for i in range(10):
                a = 2 * math.pi * i / 10; mb.bar((-.42, y, .275), (-.42 + .235 * math.cos(a), y, .275 + .235 * math.sin(a)), .006, .006, col=(.66, .66, .64), chart=ch, st=(.1, .1))
            K.beam(mb, (-.42, y - .03 * np.sign(y), .30), (-.42, y - .05 * np.sign(y), .33), .04, .04); K.beam(mb, (.70, y * .75, .0), (.70, y * .75, .32), .032, .032)
        for y in (-.30, .30):
            mb.tube([(.86, y, .82), (1.08, y, .90), (1.14, y, .92)], .016, n=6, chart=mb.new_chart(dens=.5), st=(0, 0))
        mb.cyl((1.14, -.31, .92), (1.14, .31, .92), .019, n=7, col=(.05, .05, .05))
        K.lathe(mb, (.46, -.02, .02), [(.10, 0), (.145, .03), (.15, .10), (.15, .24), (.12, .30), (.05, .33), (.03, .36)], n=12, col=(.55, .08, .04)); K.lathe(mb, (.46, -.02, .30), [(.085, .02), (.085, .10), (.075, .10), (.075, .02)], n=10, col=(.40, .06, .03))
        sombrilla(mb, (-.05, -.30), 2.22, 1.22, ((.62, .035, .025), (.88, .85, .76)))
        # bulb hanging from the umbrella with its cable
        M(mb, "metal_pintado", lm=lm, dens=.6, col=(.03, .03, .03)); p = (.10, .02, 1.93); mb.tube([(-.05, -.30, 2.52), (.02, -.15, 2.42), (p[0], p[1], p[2] + .10)], .006, n=4, chart=mb.new_chart(dens=.3), st=(0, 0)); K.lathe(mb, (p[0], p[1], p[2] + .03), [(.021, 0), (.021, .06), (.012, .075)], n=7)
        mb.set(mat="luz_bombillo", nolm=True, col=(1, 1, 1)); K.lathe(mb, (p[0], p[1], p[2] - .055), [(0, 0), (.026, .010), (.037, .035), (.034, .060), (.020, .088)], n=9, chart=None); mb.set(nolm=False)
        mb.set(node="letreros", lm=lm)
    w = lambda q: (F @ np.array([q[0], q[1], q[2], 1.0]))[:3]; r = lambda v: (F[:3, :3] @ np.array(v, float))
    letrero(mb, "perros", w((0, .380, .635)), r((-1, 0, 0)), .98, r((0, 1, 0)), lm=lm); letrero(mb, "menu", w((-.53, .222, 1.16)), r((-1, 0, 0)), .62, r((0, 1, 0)), lm=lm); mb.set(node="mobiliario")
    q = w(p); meta.lights.append(dict(name="bombillo_carrito", type="point", p=[q[0], q[2] - .02, -q[1]], color=CALIDO, intensity=52.0, radius=.04, baked=True)); meta.carrito = dict(F=F, bombillo=q)
    c = w((0, 0, 0)); meta.colliders.append(dict(type="box", center=[round(float(c[0]), 3), .7, round(float(-c[1]), 3)], size=[1.85, 1.4, .95], rotY=round(CARRITO["giro"], 4), tag="prop", name="carrito"))


# ------------------------------------------------------------------ small things
VERDE_S = (.018, .105, .050); BLANCO_S = (.80, .80, .77); VINO_S = (.26, .02, .025); AZUL_S = (.03, .10, .34)


def silla(mb, x, d, yaw, col, g=0.0, lm=None, caida=False):
    """Plastic armchair, the one of every party.  Faces +y of its own frame."""
    F = K.trans(x, d, g) @ K.rot_z(yaw)
    if caida:
        F = F @ K.trans(0, 0, .28) @ K.rot_x(math.radians(-92))
    l = lm_at(d, d) if lm is None else lm
    with K.xf(mb, F):
        M(mb, "plastico", node="mobiliario", lm=l, dens=1.0, col=col, nolm=False); W = .21
        P = np.zeros((5, 5, 3)); X, Y = np.meshgrid(np.linspace(-W, W, 5), np.linspace(.23, -.19, 5)); P[..., 0], P[..., 1] = X, Y; P[..., 2] = .425 - .030 * (Y < .1) * (1 - (X / W) ** 2) - .02 * np.clip((Y - .12) / .11, 0, 1) ** 2 - .02 * (Y < -.1); K.patch(mb, P, hint=(0, 0, 1)); Q = P - [0, 0, .012]; K.patch(mb, Q[::2, ::2], hint=(0, 0, -1), col=tuple(np.array(col) * .6))
        z = np.array([.42, .56, .72, .82, .865]); y = np.array([-.19, -.215, -.255, -.285, -.295]); a = np.linspace(-1, 1, 7)
        for i in range(6):                                                      # back: five slots between the slats
            if i in (0, 5):
                e0, e1 = a[i], a[i + 1]
            else:
                e0, e1 = a[i] + .05, a[i + 1] - .05
            B = np.zeros((5, 2, 3)); [B.__setitem__((k, j), (e * W * (1 + .06 * k / 4), y[k] + .045 * e * e, z[k])) for k in range(5) for j, e in enumerate((e0, e1))]; K.patch(mb, B, hint=(0, 1, 0)); K.patch(mb, B - [0, .012, 0], hint=(0, -1, 0))
        T = np.array([[(e * W * 1.07, -.297 + .045 * e * e + s, h) for e in np.linspace(-1, 1, 7)] for s, h in ((.004, .80), (.008, .885), (-.016, .885), (-.016, .80))]); K.patch(mb, T, hint=(0, 0, 1))
        for s in (-1, 1):
            K.beam(mb, (s * .245, -.255, .635), (s * .245, .205, .620), .055, .020); K.beam(mb, (s * .235, .215, .0), (s * .235, .195, .63), .050, .026, up=(0, 1, 0)); K.beam(mb, (s * .235, -.300, .0), (s * .225, -.235, .66), .050, .026, up=(0, 1, 0)); K.beam(mb, (s * .215, -.19, .41), (s * .215, .215, .41), .012, .045)


def gavera(mb, x, d, g, yaw, col, lm=None, dentro=(.01, .01, .01)):
    """Plastic bottle crate: two bands of holes on each side."""
    w, l, h = .31, .43, .265; F = K.trans(x, d, g) @ K.rot_z(yaw); osc = tuple(np.array(col) * .16)
    with K.xf(mb, F):
        M(mb, "plastico", node="mobiliario", lm=lm_at(d, d) if lm is None else lm, dens=1.3, col=col, nolm=False); mb.box((-w / 2, -l / 2, 0), (w / 2, l / 2, h), faces="xXyY", one_chart=True, col=col)
        for z0, z1 in ((.035, .105), (.135, .205)):
            for ex, n, W in (((1, 0), (0, 1), l / 2), ((0, 1), (1, 0), w / 2)):
                k = 3 if ex == (1, 0) else 4; T = (w if ex == (1, 0) else l) - .05
                for s in (-1, 1):
                    for i in range(k):
                        a, b = -T / 2 + T * i / k + .012, -T / 2 + T * (i + 1) / k - .012; o = np.array([n[0], n[1], 0.0]) * s * (W + .0015); e = np.array([ex[0], ex[1], 0.0]); K.fquad(mb, o + e * a + [0, 0, z0], o + e * b + [0, 0, z0], o + e * b + [0, 0, z1], o + e * a + [0, 0, z1], o, col=osc)
        for lo, hi in (((-w / 2, -l / 2, h), (w / 2, -l / 2 + .018, h)), ((-w / 2, l / 2 - .018, h), (w / 2, l / 2, h)), ((-w / 2, -l / 2, h), (-w / 2 + .018, l / 2, h)), ((w / 2 - .018, -l / 2, h), (w / 2, l / 2, h))):
            K.fquad(mb, (lo[0], lo[1], h), (hi[0], lo[1], h), (hi[0], hi[1], h), (lo[0], hi[1], h), (0, 0, 1))
        K.fquad(mb, (-w / 2, -l / 2, h - .05), (w / 2, -l / 2, h - .05), (w / 2, l / 2, h - .05), (-w / 2, l / 2, h - .05), (0, 0, 1), col=dentro)


# every cooler of the street: where, turned how much, what colour. The game takes the sound of the ice from here too.
CAVAS = [((4.05, -5.75, .35, (.05, .20, .50)), dict(abierta=True)), ((-5.6, .9, 1.5, (.80, .80, .76)), {}), ((5.0, -10.4, 1.2, (.48, .05, .03)), {}),
         ((-5.75, 1.75, 1.35, (.05, .24, .12)), dict(k=.85)), ((-6.05, 14.15, -.5, (.05, .20, .50)), dict(k=.95))]


def cava(mb, x, d, yaw, col, tapa=(.84, .84, .80), g=0.0, abierta=False, lm=None, k=1.0):
    """Cooler with its lid; open ones show the ice."""
    F = K.trans(x, d, g) @ K.rot_z(yaw) @ K.scale(k); w, l, h = .62, .36, .33; o = .04
    oct_ = lambda a, b: [(a - o, -b), (a, -b + o), (a, b - o), (a - o, b), (-a + o, b), (-a, b - o), (-a, -b + o), (-a + o, -b)]
    with K.xf(mb, F):
        M(mb, "plastico", node="mobiliario", lm=lm_at(d, d) if lm is None else lm, dens=1.2, col=col, nolm=False); K.prism(mb, oct_(w / 2, l / 2), .015, h, top=False); K.prism(mb, oct_(w / 2 + .008, l / 2 + .008), h - .05, h - .015, top=False, col=tuple(np.array(col) * .7))
        for s in (-1, 1):
            K.beam(mb, (s * (w / 2 + .012), -.09, .24), (s * (w / 2 + .012), .09, .24), .024, .03, col=tapa)
        if abierta:
            rs = np.random.RandomState(int(abs(x * 100 + d * 10))); K.prism(mb, oct_(w / 2 - .035, l / 2 - .035), h - .06, h - .055, sides=False, col=(.62, .72, .76)); P = np.zeros((5, 8, 3)); X, Y = np.meshgrid(np.linspace(-w / 2 + .04, w / 2 - .04, 8), np.linspace(-l / 2 + .04, l / 2 - .04, 5)); P[..., 0], P[..., 1] = X, Y; P[..., 2] = h - .045 + rs.rand(5, 8) * .045
            K.patch(mb, P, hint=(0, 0, 1), col=(.70, .80, .84), flat=True); K.prism(mb, oct_(w / 2, l / 2), h - .001, h, sides=False, col=tuple(np.array(col) * .9)) if False else None
            with K.xf(mb, K.trans(0, -l / 2 - .02, h) @ K.rot_x(math.radians(104)) @ K.trans(0, l / 2, 0)):
                K.prism(mb, oct_(w / 2 + .01, l / 2 + .01), 0, .05, bottom=True, col=tapa)
        else:
            K.prism(mb, oct_(w / 2 + .012, l / 2 + .012), h, h + .045, col=tapa); K.prism(mb, oct_(w / 2 - .06, l / 2 - .05), h + .045, h + .055, col=tuple(np.array(tapa) * .93))


def banco(mb, meta, x, d0, d1, lado):
    """Plank on concrete blocks: seat at 0.385."""
    M(mb, "bloque", node="mobiliario", lm=lm_at(d0, d1), dens=1.2, col=(.60, .59, .56), nolm=False)
    for d in (d0 + .18, d1 - .18):
        for i in range(2):
            K.slab(mb, (x - .10 + .01 * i, d - .20, .175 * i), (x + .10 + .01 * i, d + .20, .175 * i + .172), faces="xXyYZ")
    M(mb, "metal_pintado", lm=lm_at(d0, d1), dens=1.2, col=(.30, .185, .095)); K.slab(mb, (x - .14, d0, .348), (x + .14, d1, .385)); mb.set(col=(.24, .15, .08)); K.slab(mb, (x - .145, d0 + .02, .352), (x - .140, d1 - .02, .381), faces="x")
    meta.box((x - .15, d0, 0), (x + .15, d1, .385), "prop", "banco")


def tablon(mb, meta, x, d0, d1):
    """A long plank over beer crates lying on their side: the bench of the right hand side, seat at 0.385."""
    l = lm_at(d0, d1); n = 3
    for i, col in enumerate(((.72, .40, .03), (.45, .03, .025), (.72, .40, .03))):
        d = d0 + .26 + (d1 - d0 - .52) * i / (n - 1)
        with K.xf(mb, K.trans(x + .010 * (i - 1), d + .1325, .155) @ K.rot_z(.05 * (i - 1)) @ K.rot_x(math.radians(90)) @ K.rot_z(math.radians(90)) @ K.trans(0, 0, 0)):
            gavera(mb, 0, 0, 0, 0, col, lm=l)
    M(mb, "metal_pintado", node="mobiliario", lm=l, dens=1.2, nolm=False)
    for j, (dx, a, b, c) in enumerate(((-.095, 0, .03, (.31, .19, .095)), (.095, .05, 0, (.26, .155, .08)))):
        K.slab(mb, (x + dx - .088, d0 + a, .318), (x + dx + .088, d1 - b, .352), col=tuple(np.array(c) * .8)); K.slab(mb, (x + dx - .090, d0 + a + .02, .352), (x + dx + .090, d1 - b - .015, .385), col=c)
    meta.box((x - .19, d0, 0), (x + .19, d1, .385), "prop", "tablon")


def vaso(mb, x, d, g=0.0, yaw=0.0, caido=False, col=(.78, .79, .80), lm=None):
    """Plastic cup, standing or on its side."""
    F = K.trans(x, d, g) @ K.rot_z(yaw)
    if caido:
        F = F @ K.trans(0, 0, .036) @ K.rot_x(math.radians(94))
    with K.xf(mb, F):
        M(mb, "plastico", node="mobiliario", lm=lm_at(d, d) if lm is None else lm, dens=.8, col=col, nolm=False); K.lathe(mb, (0, 0, 0), [(.024, 0), (.036, .098), (.034, .098), (.030, .062), (0, .060)], n=8, cols=[tuple(col) + (1.0,)] * 3 + [(.36, .20, .05, 1.0)] * 2)


def moto(mb, meta, x, d, g, yaw, paint, name, lm=1):
    """Street motorbike on its side stand (the one of the UCV stage).  Frame: x forward, y left, z up."""
    V = cfg.vecino("ucv", "detail"); F = K.trans(x, d, g) @ K.rot_z(yaw) @ K.rot_x(math.radians(-9)); osc = (.05, .05, .055)
    with K.xf(mb, F):
        mb.set(node="mobiliario", mat="caucho", nolm=True, col=(1, 1, 1))
        for w in (-.62, .63):
            V.torus(mb, (w, 0, .295), .245, .05, (0, 1, 0), n=16, m=5)
        K.extrude(mb, [(-.66, .70), (-.06, .70), (-.02, .79), (-.62, .81)], (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), .25, one_chart=False)
        mb.set(mat="carro_cromo", col=(1, 1, 1))
        for w in (-.62, .63):
            mb.cyl((w, -.035, .295), (w, .035, .295), .07, .07, n=10, caps=(True, True))
            for i in range(9):
                a = 2 * math.pi * i / 9 + .3; mb.bar((w, 0, .295), (w + .235 * math.cos(a), 0, .295 + .235 * math.sin(a)), .008, .008, chart=None)
        for s in (-1, 1):
            mb.tube([(.63, s * .075, .295), (.44, s * .075, .80), (.40, s * .075, .95)], .02, n=5); mb.tube([(-.62, s * .10, .30), (-.36, s * .10, .66)], .018, n=5)
        mb.tube([(.39, -.33, 1.02), (.37, -.12, .97), (.37, .12, .97), (.39, .33, 1.02)], .014, n=5); mb.tube([(.10, -.14, .33), (-.30, -.15, .30), (-.80, -.16, .38)], [.022, .03, .04], n=6, caps=True); mb.cyl((.44, 0, .86), (.535, 0, .86), .085, .095, n=10, caps=(False, False)); mb.tube([(-.05, .12, .30), (-.10, .27, .02)], .012, n=4)
        M(mb, "metal_pintado", lm=lm, nolm=False, dens=1.0, col=paint); K.extrude(mb, [(-.04, .63), (.40, .63), (.46, .74), (.36, .85), (.04, .83), (-.05, .73)], (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), .25); K.extrude(mb, [(-.86, .60), (-.62, .62), (-.62, .70), (-.90, .72)], (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), .20)
        an = np.linspace(math.radians(35), math.radians(150), 7); P = np.zeros((2, 7, 3))
        for j, a in enumerate(an):
            P[0, j] = (.63 + .33 * math.cos(a), -.06, .295 + .33 * math.sin(a)); P[1, j] = (.63 + .33 * math.cos(a), .06, .295 + .33 * math.sin(a))
        K.patch(mb, P, hint=(0, 0, 1)); mb.set(col=osc); K.slab(mb, (-.24, -.12, .26), (.20, .12, .60)); K.slab(mb, (-.50, -.09, .42), (-.24, .09, .66))
        K.face(mb, [(.536, -.075, .795), (.536, .075, .795), (.536, .075, .925), (.536, -.075, .925)], (1, 0, 0), col=(.8, .8, .74)); K.face(mb, [(-.905, -.07, .62), (-.905, .07, .62), (-.905, .07, .70), (-.905, -.07, .70)], (-1, 0, 0), col=(.5, .03, .02))
    meta.box((x - .5, d - .5, 0), (x + .5, d + .5, g + 1.05), "prop", name)


def pipote(mb, meta, x, d, g, col, lm=None):
    """Bin with a dome lid."""
    M(mb, "plastico", node="mobiliario", lm=lm_at(d, d) if lm is None else lm, dens=.9, col=col, nolm=False); K.lathe(mb, (x, d, g), [(.20, 0), (.255, .72), (.27, .74), (.27, .79)], n=14); mb.set(col=tuple(np.array(col) * .75)); K.lathe(mb, (x, d, g + .79), [(.275, 0), (.25, .12), (.18, .22), (0, .27)], n=14); mb.set(col=(.01, .01, .01)); K.fquad(mb, (x + .236, d - .10, g + .86), (x + .236, d + .10, g + .86), (x + .215, d + .10, g + .97), (x + .215, d - .10, g + .97), (1, 0, .3))
    meta.box((x - .25, d - .25, 0), (x + .25, d + .25, g + 1.05), "prop", "pipote")


def bolsa(mb, x, d, g, r, seed, lm=None):
    """Tied rubbish bag."""
    rs = np.random.RandomState(seed); M(mb, "plastico", node="mobiliario", lm=lm_at(d, d) if lm is None else lm, dens=.8, col=(.014, .014, .015), nolm=False); n = 11; pr = [(.55, 0), (.95, .16), (1.0, .42), (.80, .78), (.42, 1.02), (.12, 1.12), (.10, 1.2), (.22, 1.36)]; P = np.zeros((len(pr), n + 1, 3)); an = np.linspace(0, 2 * np.pi, n + 1); j = 1 + .16 * rs.randn(len(pr), n); j = np.concatenate([j, j[:, :1]], 1)
    for i, (q, h) in enumerate(pr):
        P[i, :, 0] = x + r * q * j[i] * np.cos(an + .15 * i); P[i, :, 1] = d + r * q * j[i] * np.sin(an + .15 * i); P[i, :, 2] = g + h * r * .9
    K.patch(mb, P, hint=None)


# ------------------------------------------------------------------ under the viaduct
def bajo_viaducto(mb, meta):
    """Chain link fence on its kerb, cold tubes on the columns, concrete barriers and what people leave there."""
    ds = np.arange(-14.0, 52.1, 3.0); H = 2.75
    for a, b in ((0, 10), (10, len(ds) - 1)):
        P = np.zeros((2, b - a + 1, 3)); UV = np.zeros((2, b - a + 1, 2)); q = ds[a:b + 1]; P[:, :, 0] = xr(q) + .11; P[:, :, 1] = q; P[0, :, 2] = .15; P[1, :, 2] = H; s = q / .34; UV[0, :, 0] = UV[1, :, 0] = s; UV[1, :, 1] = (H - .15) / .34
        M(mb, "malla", node="mobiliario", lm=1, dens=.10, col=(.42, .43, .43), nolm=False); K.patch(mb, P, uv=UV, hint=(-1, 0, 0))
    M(mb, "metal_pintado", node="mobiliario", lm=1, dens=.25, col=(.40, .41, .40), nolm=False); ch = mb.new_chart(dens=.15); mb.raw([(8, 0, 1)] * 3, [[0, 1, 2]], [[0, 0]] * 3, [[0, 0], [.4, 0], [0, .4]], ch)
    for i, d in enumerate(ds):
        x = float(xr(d)) + .11; mb.cyl((x, d, .10), (x, d, H + .03), .030, n=6, caps=(False, False))
        if i:
            mb.tube([(float(xr(ds[i - 1])) + .11, ds[i - 1], H), (x, d, H)], .021, n=5, chart=ch, st=(.1, .1)); mb.tube([(float(xr(ds[i - 1])) + .11, ds[i - 1], .22), (x, d, .22)], .010, n=3, chart=ch, st=(.1, .1))
    a, b = -14.0, 52.0; P = [np.array([float(xr(d)) + .11, d]) for d in np.linspace(a, b, 5)]
    for p, q in zip(P[:-1], P[1:]):
        t = q - p; L = float(np.linalg.norm(t)); t /= L; c = (p + q) / 2; meta.colliders.append(dict(type="box", center=[round(float(c[0]), 3), H / 2, round(float(-c[1]), 3)], size=[.10, H, round(L + .05, 3)], rotY=round(math.atan2(-t[0], t[1]), 4), tag="wall", name="malla"))
    for i, d in enumerate((-3.0, 19.5, 42.0)):                                  # tubes on the columns, looking at the street
        p, t, q = BD.via_eje(d); c = p + q * 7.4 - q * .74; M(mb, "metal_pintado", lm=1, dens=.4, col=(.7, .7, .68)); K.beam(mb, np.append(c - t * .64, 4.25), np.append(c + t * .64, 4.25), .10, .07)
        mb.set(mat="luz_f_tubo", nolm=True, col=(1, 1, 1)); a_, b_ = np.append(c - q * .05 - t * .58, 4.19), np.append(c - q * .05 + t * .58, 4.19); mb.cyl(a_, b_, .021, n=6, caps=(False, False), chart=None); mb.set(nolm=False)
        z = c - q * .16; meta.lights.append(dict(name="tubo_columna_%d" % i, type="point", p=[z[0], 4.1, -z[1]], color=FRIO, intensity=46.0 if i < 2 else 34.0, radius=.25, baked=True))
    M(mb, "viaducto", node="mobiliario", lm=1, dens=.35, col=(1.2, 1.18, 1.1), nolm=False)
    for x, d, yaw in ((10.6, 9.0, .1), (10.9, 11.4, -.06), (12.2, 27.0, .5), (11.0, 33.0, .1)):
        with K.xf(mb, K.trans(x, d, .06) @ K.rot_z(yaw)):
            K.extrude(mb, [(-.30, 0), (.30, 0), (.26, .10), (.11, .34), (.08, .84), (-.08, .84), (-.11, .34), (-.26, .10)], (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), 2.2)


# ------------------------------------------------------------------ on the ground
def manchas(mb, meta):
    D = load_json(os.path.join(WORK, "decals.json"))["cells"]; road = meta.anchors["road"]; V = cfg.vecino("ucv", "detail"); TONO = dict(parche_2=.27, cemento=.30, alcantarilla=.46, parche=.44, tapa=.62)
    def suelo(name, x, d, rot=0.0, s=1.0, z=0.0, cs=road, col=None):
        c = D[name]; w, l = c["size"][0] * s, c["size"][1] * s; ca, sa = math.cos(math.radians(rot)), math.sin(math.radians(rot)); p = [(x + ca * a - sa * b, d + sa * a + ca * b) for a, b in ((-w / 2, -l / 2), (w / 2, -l / 2), (w / 2, l / 2), (-w / 2, l / 2))]
        a, b = min(q[1] for q in p), max(q[1] for q in p); ch = next((c_ for c_ in cs if c_["d0"] + .03 <= a and b <= c_["d1"] - .03), None)
        if ch is None:
            print("   (mancha %s at %.1f, %.1f skipped)" % (name, x, d)); return
        k = TONO.get(name, 1.0); V.decal(mb, [(q[0], q[1], z + .003) for q in p], c["uv"], ch["chart"], [(q[0], q[1]) for q in p], col=(k, k, k * .98) if col is None else col, mat="decals", node="calle")
    for i, d in enumerate(np.arange(18.6, 62, 6.0)):                             # the line of the middle, rubbed out where people park and play
        suelo("raya" if i % 2 else "raya_b", .05, d + (1.6 if 38 < d < 41.7 else 0), 90.0, 1.0, col=(.8, .8, .8))
    for d in (-9.6, -15.6):
        suelo("raya", .05, d, 90.0, 1.0, col=(.75, .75, .75))
    for it in (("zanja", 0.0, 23.6, 1.5, 1.0), ("zanja", -.4, -4.0 + 1.4, -2.0, .9), ("parche", 1.3, 15.2, 4.0, 1.0), ("parche", -1.1, 30.4, -6.0, .9), ("parche_2", 1.6, 5.4, 90.0, .8), ("parche_2", -1.6, 26.2, 2.0, 1.0), ("alcantarilla", 1.3, 21.8, 6.0, 1.0), ("alcantarilla", -1.2, -3.2 + 5.4, 20.0, .9),
               ("grieta", .4, 19.6, 14.0, .8), ("grieta", -1.0, 8.4, -24.0, .7), ("grieta", 1.0, 28.6, 70.0, .7), ("grieta", -.2, 3.0, 18.0, .55), ("aceite_1", -4.6, 12.2, 30.0, 1.0), ("aceite_3", -4.8, 9.2, 120.0, .9), ("aceite_2", 4.9, 10.0, 0.0, 1.1), ("aceite_3", 4.7, 14.4, 45.0, 1.0), ("aceite_1", 4.8, 5.6, 200.0, 1.0),
               ("aceite_2", -4.4, 24.0, 200.0, 1.1), ("aceite_1", -4.4, 19.0 + 3.2, 250.0, 1.0), ("aceite_3", 4.6, 23.6, 0.0, 1.0), ("cemento", 2.4, 20.0, 30.0, 1.0),
               ("aceite_3", 4.8, -8.6, 10.0, 1.1), ("aceite_1", 5.0, -13.4, 100.0, 1.1), ("parche", -1.0, -11.4, 86.0, 1.0), ("grieta", .6, -8.6, 60.0, .8), ("alcantarilla", 1.5, -7.2, 0.0, 1.0), ("parche_2", .8, -15.6, 4.0, 1.0), ("parche", 1.4, 44.0, 0.0, 1.1), ("parche_2", -1.6, 48.6, 90.0, 1.0),
               # tyre marks in pairs: somebody left in a hurry
               ("frenazo", -1.05, 13.2, 84.0, 1.0), ("frenazo", .35, 13.4, 84.0, 1.0), ("frenazo_b", 1.75, 30.6, 97.0, 1.1), ("frenazo_b", .35, 30.8, 97.0, 1.1), ("frenazo_b", -1.5, -12.6, 80.0, 1.0), ("frenazo", -.1, -12.4, 80.0, .9),
               # rain of the afternoon
               ("charco_a", 2.55, 11.1, 82.0, 1.0), ("charco_b", -2.75, 15.0, 100.0, 1.0), ("charco_a", 2.45, -10.6, 100.0, .95), ("charco_b", -2.5, -9.6, 60.0, 1.0), ("charco_a", -5.9, 5.0, 80.0, .8), ("charco_a", 5.9, 3.6, 92.0, .8),
               # leaves of the mangoes, rubbish of a Friday, water of the coolers
               ("hojas", -5.4, 4.6, 20.0, 1.1), ("hojas", -6.1, 8.6, 110.0, 1.0), ("hojas", -3.3, 7.9, 200.0, .8), ("hojas", -6.0, 27.5, 60.0, 1.2), ("hojas", -4.9, 31.6, 160.0, 1.2), ("hojas", -2.0, 33.0, 10.0, 1.2), ("hojas", -5.7, -3.6, 80.0, 1.0), ("hojas", 6.4, 11.2, 0.0, 1.0),
               ("basura", -3.55, 3.4, 15.0, 1.0), ("basura", 3.55, 4.6, 190.0, 1.0), ("basura", -3.3, 8.8, 100.0, .9), ("basura", 3.2, 9.9, 60.0, .9), ("basura", 3.25, 14.0, 10.0, 1.0), ("basura", -3.2, 1.2, 80.0, .9), ("basura", 3.3, 1.2, 260.0, .9), ("basura", -3.2, 17.6 + .3, 140.0, 1.0), ("basura", -3.5, -7.2, 30.0, 1.0), ("basura", -2.7, -7.9, 220.0, .9), ("basura", 3.1, -6.2, 0.0, 1.0), ("basura", 3.2, 22.6, 20.0, 1.0),
               ("mojado", 4.35, -6.75, 250.0, .9), ("mojado", -5.35, .95, 80.0, 1.0), ("mojado", -5.55, 1.95, 10.0, .8), ("mojado", 4.8, -9.7, 280.0, .9), ("mojado", -4.4, -7.05, 200.0, .8)):
        suelo(*it)
    ac = [c for c in meta.anchors.get("acera", [])]
    for x, d in ((-8.0, 7.9), (-7.95, 21.0), (-8.0, -1.2)):
        suelo("tapa", x, d, 1.0, 1.0, z=CURB_H, cs=ac)


def resplandores(mb, meta):
    """Painted glow: neon on the asphalt around every car that has it, and at the mouth of its boot."""
    for c in getattr(meta, "carros", ()):
        if not c.get("luz") or not getattr(meta, "bocas", {}).get(c["id"]) is not None:
            continue
        F, L, W = c["F"], c["L"], c["W"]; mat = "halo_r_" + c["luz"]; mb.set(node="escena", mat=mat, nolm=True, col=(1, 1, 1)); up = lambda p: (F @ np.array([p[0], p[1], p[2], 1.0]))[:3]
        a, b = W / 2 + .95, .85; q = [up((-a, -b, .012)), up((a, -b, .012)), up((a, L + b * .6, .012)), up((-a, L + b * .6, .012))]; mb.quad(*q, uv=[[0, 0], [1, 0], [1, 1], [0, 1]], chart=None, col=(.55, .55, .55, 1))
        q = [up((-1.0, -1.35, .014)), up((1.0, -1.35, .014)), up((1.0, .45, .014)), up((-1.0, .45, .014))]; mb.quad(*q, uv=[[0, 0], [1, 0], [1, 1], [0, 1]], chart=None, col=(.6, .6, .6, 1))
    mb.set(nolm=False)


def semaforo(mb, meta):
    """Traffic light at the bend, red, seen from the pitcher's place."""
    x, d = 1.4, -50.0; M(mb, "metal_pintado", node="mobiliario", lm=1, dens=.15, col=(.62, .40, .04), nolm=False); mb.cyl((x, d, 0), (x, d, 5.2), .07, .055, n=7); mb.tube([(x, d, 5.0), (x + 1.0, d, 5.5), (x + 2.6, d, 5.6)], .045, n=6, chart=mb.new_chart(dens=.1), st=(0, 0))
    for cx in (x + 2.5,):
        mb.set(col=(.66, .42, .03)); K.slab(mb, (cx - .17, d - .14, 4.55), (cx + .17, d + .14, 5.50)); mb.set(col=(.02, .02, .02))
        for i, z in enumerate((5.32, 5.02, 4.72)):
            K.lathe(mb, (cx, d + .142, z), [(.115, 0), (.115, .16)], n=9, axis=np.array([[1, 0, 0], [0, 0, 1.0], [0, 1.0, 0]]).T, col=(.02, .02, .02))
            if i == 0:
                mb.set(mat="luz_f_rojo", nolm=True); mb.cyl((cx, d + .143, z), (cx, d + .150, z), .105, n=10, caps=(False, True), chart=None); M(mb, "metal_pintado", nolm=False, col=(.02, .02, .02))
            else:
                K.lathe(mb, (cx, d + .145, z), [(.105, 0), (0, .02)], n=8, axis=np.array([[1, 0, 0], [0, 0, 1.0], [0, 1.0, 0]]).T, col=(.05, .045, .02))
    meta.lights.append(dict(name="semaforo", type="point", p=[x + 2.5, 5.32, -(d + .5)], color=(1.0, .08, .04), intensity=5.0, radius=.1, baked=True))


# plastic chairs: x, d, yaw.  gentio.py sits people on some of them
SILLAS = [(-3.35, -8.05, -3.02), (-4.95, -9.0, -2.32), (-5.95, -8.05, -2.45), (3.0, -5.3, 1.1), (3.35, -9.8, 1.9), (4.55, -4.6, 2.75), (-6.35, 1.3, -1.35), (-6.15, -.9, -1.7)]


def build(mb, meta):
    farol(mb, meta); cables(mb); carrito(mb, meta); bajo_viaducto(mb, meta); semaforo(mb, meta)
    # ---- seats of the spots
    banco(mb, meta, -3.96, -.75, .95, -1); tablon(mb, meta, 3.96, -.20, 2.70)
    # ---- by the cart and between the cars behind the plate
    for (x, d, yaw), col in zip(SILLAS, (VERDE_S, BLANCO_S, VERDE_S, VINO_S, BLANCO_S, VERDE_S, VERDE_S, BLANCO_S)):
        silla(mb, x, d, yaw, col)
    gavera(mb, -5.95, -6.0, 0, .3, (.72, .40, .03)); gavera(mb, -5.93, -6.02, .27, .22, (.72, .40, .03)); gavera(mb, -5.96, -6.0, .54, .38, (.45, .03, .025)); gavera(mb, 4.72, -5.55, 0, -.4, (.72, .40, .03)); gavera(mb, 4.70, -5.53, .27, -.3, (.72, .40, .03))
    gavera(mb, -6.65, 2.25, 0, .15, (.45, .03, .025)); gavera(mb, 5.05, 2.35, 0, .1, (.72, .40, .03)); gavera(mb, 5.06, 2.36, .27, .02, (.45, .03, .025)); gavera(mb, 5.1, 1.75, 0, 1.4, (.72, .40, .03))
    meta.box((-6.2, -6.3, 0), (-5.7, -5.7, .81), "prop", "gaveras"); meta.box((4.45, -5.85, 0), (4.98, -5.25, .54), "prop", "gaveras"); meta.box((4.8, 1.5, 0), (5.35, 2.65, .54), "prop", "gaveras")
    for (x, d, yaw, col), q in CAVAS:
        cava(mb, x, d, yaw, col, **q)
    for i, (x, d, g, c) in enumerate(((-3.42, 3.15, 0, 1), (-3.15, 8.95, 0, 1), (3.42, 4.9, 0, 1), (3.36, 9.35, 0, 0), (-4.02, .62, .385, 0), (3.99, 1.32, .385, 0), (3.93, 2.42, .385, 0), (-3.34, 1.05, 0, 0), (3.24, .95, 0, 0), (-3.30, 13.05, 0, 0), (3.30, 13.7, 0, 1), (3.18, -6.55, 0, 1), (-3.0, -7.6, 0, 1), (-3.5, 17.4, 0, 0), (4.62, -5.62, .54, 0), (-5.98, -5.9, .81, 0))):
        vaso(mb, x, d, g, i * 1.7, bool(c), col=((.78, .79, .80), (.62, .05, .035), (.74, .76, .80))[i % 3])
    # ---- left sidewalk
    pipote(mb, meta, -8.25, 3.35, CURB_H, (.24, .26, .27)); bolsa(mb, -8.2, 2.7, CURB_H, .27, 3); bolsa(mb, -7.85, 2.45, CURB_H, .22, 5); bolsa(mb, -8.35, 13.75, CURB_H, .26, 7)
    moto(mb, meta, -7.55, 16.6, CURB_H, math.radians(100), (.42, .03, .02), "moto_a"); moto(mb, meta, -7.65, 18.0 - .5, CURB_H, math.radians(112), (.03, .06, .26), "moto_b"); moto(mb, meta, -6.3, -3.4, 0, math.radians(200), (.035, .035, .04), "moto_c", lm=0)
    # parking sign at the end of the wall
    M(mb, "metal_pintado", node="mobiliario", lm=1, dens=.2, col=(.55, .56, .55), nolm=False); mb.cyl((-6.6, 60.0, 0), (-6.6, 60.0, 3.1), .035, n=6); K.slab(mb, (-7.02, 59.97, 2.25), (-6.18, 59.99, 3.2), col=(.05, .10, .30)); letrero(mb, "estac", (-6.6, 59.965, 2.72), (1, 0, 0), 1.0, (0, -1, 0), lm=1)
    manchas(mb, meta); resplandores(mb, meta)
