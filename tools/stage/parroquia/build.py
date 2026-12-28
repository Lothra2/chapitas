"""Procedural construction of La Parroquia (numpy only, no bpy).

build() returns (mb, meta): mb is a meshkit.MB with every mesh grouped by (node, material, lightmap atlas), meta holds the colliders,
landmarks, lamps and the numbers for stage.json.  Authoring space: x = game X, d = distance down the street = game -Z, h = height."""
import cfg
from cfg import *
import math, zlib
import numpy as np
from meshkit import MB
import matlib
import stage_build as SB
from stage_build import Meta
import kit as K
from kit import rgb, M

S0, S1 = LM_SPLIT_D
CEMENTO = (.60, .59, .55); BLANCO = (.86, .85, .80); CREMA = (.80, .71, .50); LADRILLO_R = (.36, .075, .05); LADRILLO_N = (.86, .30, .12); VERDE = (.03, .11, .06); ROJO_T = (.42, .085, .055); GRISAZUL = (.22, .28, .34)
SODIO = (1.0, .66, .32)            # colour of the street lamps that are baked
FRIO = (.72, .90, 1.0)             # fluorescent tubes
LUZ_CARRO = 6.0                    # candela of the neon of a boot
CALIDO = (1.0, .76, .46)           # bulbs


def lm_at(d0, d1):
    return 0 if S0 <= (d0 + d1) / 2 < S1 else 1


def vnoise(x, d, scale, seed):
    """Cheap smooth value noise in [0, 1] for vertex tints."""
    g = np.random.RandomState(seed).rand(64, 64); fx = (np.asarray(x) / scale) % 63.0; fd = (np.asarray(d) / scale) % 63.0
    ix = np.floor(fx).astype(int); iy = np.floor(fd).astype(int); tx = fx - ix; ty = fd - iy; tx = tx * tx * (3 - 2 * tx); ty = ty * ty * (3 - 2 * ty)
    a = g[iy, ix]; b = g[iy, ix + 1]; c = g[iy + 1, ix]; e = g[iy + 1, ix + 1]
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + e * tx) * ty


def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ edges of the street
_LD = (-64.0, -56.0, -44.0, -31.0, -20.0, -8.0, 40.0, 58.0, 66.0, 76.0, 88.0, 100.0)
_LX = (8.6, 4.8, -0.8, -4.9, -6.7, -7.05, -7.05, -7.0, -6.4, -4.2, -0.4, 4.0)


def xl(d):
    return cfg._pchip(_LD, _LX, d)


def xr(d):
    return cfg._pchip(VIA_D, VIA_X, d) + 2.6


def suelo(mb, fx0, fx1, d0, d1, nx, nd, h, col, chart="new"):
    """Ground between two curves x = fx0(d) .. fx1(d); h and col are functions of (x, d) (or a number / a colour)."""
    ds = np.linspace(d0, d1, nd + 1); a = np.broadcast_to(np.asarray(fx0(ds) if callable(fx0) else fx0, float), ds.shape); b = np.broadcast_to(np.asarray(fx1(ds) if callable(fx1) else fx1, float), ds.shape)
    P = np.zeros((nd + 1, nx + 1, 3)); P[..., 0] = a[:, None] + (b - a)[:, None] * np.linspace(0, 1, nx + 1); P[..., 1] = ds[:, None]
    P[..., 2] = h(P[..., 0], P[..., 1]) if callable(h) else h
    return K.patch(mb, P, uv=P[..., :2] * mb.uvs, st=P[..., :2].copy(), hint=(0, 0, 1), col=col(P[..., 0], P[..., 1]) if callable(col) else col, chart=chart)


def calle(mb, meta):
    def tinte(x, d):
        n = .55 * vnoise(x + 9, d + 80, 3.3, 5) + .45 * vnoise(x + 9, d + 80, 1.1, 6); v = .40 + .42 * n; v = v * (1 - .34 * ss(.52, .68, vnoise(x + 31, d + 97, 4.6, 77)))     # damp zones of the rain of the afternoon
        huella = np.exp(-((np.abs(x) - .85) / .45) ** 2); v = v * (1 + .16 * huella)                                  # polished by the wheels
        borde = ss(3.4, 6.8, np.abs(x)); v = v * (1 - .34 * borde * (.4 + .6 * vnoise(x, d + 60, 2.2, 8)))             # drips of the parked cars
        c = np.stack([v * (1.0 + .05 * n), v, v * (1.0 - .04 * n)], -1)
        polvo = (ss(6.2, 7.0, -x) * .5 + ss(6.6, 8.2, x) * .6)[..., None]
        return c * (1 - polvo) + np.array([1.60, 1.40, 1.14]) * v[..., None] * polvo
    meta.anchors["road"] = []
    mb.set(node="calle")
    for a, b, nx, cel in ((-64, -20, 9, 3.0), (-20, S0, 13, 1.7), (S0, S1, 18, 1.0), (S1, 40, 14, 1.6), (40, 66, 10, 2.6), (66, 100, 8, 4.2)):
        M(mb, "asfalto", lm=lm_at(a, b), dens=1.15 if a == S0 else .62 if -20 <= a <= 17 else .24, col=(1, 1, 1))
        ch = suelo(mb, xl, xr, a, b, nx, max(1, int(round((b - a) / cel))), 0.0, tinte); meta.anchors["road"].append(dict(chart=ch, d0=a, d1=b))
    meta.box((-9.0, -64.0, -0.5), (16.0, 100.0, 0.0), "ground", "calle")
    # ---- left sidewalk with its kerb
    def tc(x, d):
        v = .78 + .34 * vnoise(x + 20, d + 90, 1.7, 11); return np.stack([v, v * .985, v * .95], -1)
    meta.anchors["acera"] = []
    for a, b, cel in ((-40, S0, 2.4), (S0, S1, 1.9), (S1, 40, 2.4), (40, 64, 4.0)):
        M(mb, "acera", lm=lm_at(a, b), dens=.75 if a == S0 else .42 if a > -41 and a < 20 else .2)
        ch = suelo(mb, lambda d: np.full(np.shape(d), MURO), lambda d: xl(d) - .02, a, b, 2, int(round((b - a) / cel)), CURB_H, tc); meta.anchors["acera"].append(dict(chart=ch, d0=a, d1=b, sx=-1))
        ds = np.linspace(a, b, int(round((b - a) / 3.0)) + 1); P = np.zeros((3, len(ds), 3)); P[..., 1] = ds
        P[0, :, 0] = xl(ds); P[1, :, 0] = xl(ds); P[2, :, 0] = xl(ds) - .03; P[0, :, 2] = 0; P[1, :, 2] = CURB_H - .03; P[2, :, 2] = CURB_H
        am = (np.floor(ds / 6.0) % 2)[None, :, None]                               # old yellow paint on the kerb, worn
        K.patch(mb, P, hint=(1, 0, 0), col=np.tile(np.array([1.35, 1.12, .46]) * .82 * am + np.array([.95, .93, .88]) * (1 - am), (3, 1, 1)))
    # (no collider for the sidewalk: it is far behind the line where a cap is lost, and a raised "ground" box would keep the play alive)
    # ---- right: kerb and the ground under the viaduct
    def tierra(x, d):
        v = .85 + .5 * vnoise(x + 3, d + 90, 2.9, 21); return np.stack([v * 1.08, v, v * .92], -1)
    for a, b in ((-64, -20), (-20, S1), (S1, 45), (45, 100)):
        M(mb, "acera", lm=1, dens=.3)
        ds = np.linspace(a, b, int((b - a) / 4) + 1); P = np.zeros((4, len(ds), 3)); P[..., 1] = ds; x = xr(ds)
        for i, (o, h) in enumerate(((0, 0), (.02, .13), (.20, .15), (.22, .05))):
            P[i, :, 0] = x + o; P[i, :, 2] = h
        K.patch(mb, P, hint=(-1, 0, 1), col=(.95, .92, .85))
        M(mb, "tierra", lm=1, dens=.34 if a in (-20, 17) else .16)
        suelo(mb, lambda d: xr(d) + .2, lambda d: xr(d) + 19.0, a, b, 7, max(2, int((b - a) / 4)), lambda x, d: .05 + .10 * vnoise(x + 7, d + 70, 4.0, 23), tierra)
    # ---- the yard of the parish behind the gate, and the wedge of grass before the parking building
    M(mb, "asfalto", lm=1, dens=.22); suelo(mb, -34.0, MURO, 3.2, 14.0, 6, 4, .02, (1.25, 1.2, 1.1)); suelo(mb, -34.0, -20.0, 14.0, 30.0, 3, 4, .02, (1.2, 1.15, 1.05))
    M(mb, "monte", lm=1, dens=.10); suelo(mb, -58.0, lambda d: xl(d) - .1, 64.0, 100.0, 10, 9, lambda x, d: .06 + .25 * vnoise(x + 60, d, 9.0, 31) * ss(0, 6, np.minimum(xl(d) - x, 60)), lambda x, d: np.stack([.7 + .5 * vnoise(x + 60, d, 5.0, 33)] * 3, -1))


# ------------------------------------------------------------------ walls along the street (planes x = const or d = const)
def pared(mb, eje, c, a0, a1, h0, h1, mira, mat, col, dens=.6, chart="new", st0=(0, 0), lm=None, **kw):
    """Vertical rectangle: eje "x" = plane x = c along d from a0 to a1, eje "d" = plane d = c along x.  mira = +1 / -1 the side it faces."""
    if eje == "x":
        q = [(c, a0, h0), (c, a1, h0), (c, a1, h1), (c, a0, h1)]; n = (mira, 0, 0); l = lm_at(a0, a1)
    else:
        q = [(a0, c, h0), (a1, c, h0), (a1, c, h1), (a0, c, h1)]; n = (0, mira, 0); l = lm_at(c, c)
    M(mb, mat, lm=l if lm is None else lm, dens=dens, col=col)
    w, hh = a1 - a0, h1 - h0; st = np.array([[0, 0], [w, 0], [w, hh], [0, hh]], float) + st0; uv = np.array([[a0, h0], [a1, h0], [a1, h1], [a0, h1]], float) * mb.uvs
    return K.fquad(mb, *q, n, st=st, uv=uv, chart=chart, **kw)


def pared_sucia(mb, x, a0, a1, h0, h1, mat, col, dens, chart, lm, st0=(0, 0), chorros=(), seed=0, na=None, eje="x"):
    """Side wall in the plane x (or front wall in the plane d = x) with rain stains: darker foot, runs under every sill in `chorros` (d0, d1, h), damp patches."""
    na = na or max(2, int((a1 - a0) / .32)); nh = max(2, int((h1 - h0) / .34)); D, H = np.meshgrid(np.linspace(a0, a1, na + 1), np.linspace(h0, h1, nh + 1)); P = np.stack([np.full(D.shape, x), D, H] if eje == "x" else [D, np.full(D.shape, x), H], -1)
    v = .80 + .34 * vnoise(D + seed, H + 11, 1.5, 51) + .16 * (vnoise(D + seed, H * .35 + 5, .55, 53) - .5); v = v * (1 - .42 * ss(1.1, .0, H - .1) * (.45 + .55 * vnoise(D, H, .7, 57)))
    for d0, d1, h in chorros:
        for q in np.linspace(d0, d1, 3):
            v = v * (1 - .38 * np.exp(-((D - q) / .13) ** 2) * ss(h + .05, h - .15, H) * ss(h - 1.7 - .5 * ((q * 7) % 1), h - .2, H))
    v = v * (1 - .30 * ss(h1 - .55, h1, H) * vnoise(D + 3, H * 0, .8, 59)); c = np.array(col)[None, None] * v[..., None] * (1 + np.array([.05, 0, -.06]) * (1 - v)[..., None])
    M(mb, mat, lm=lm, dens=dens, col=col); st = np.stack([D - a0 + st0[0], H - h0 + st0[1]], -1); K.patch(mb, P, uv=np.stack([D, H], -1) * mb.uvs, st=st, hint=(1, 0, 0) if eje == "x" else (0, -1, 0), chart=chart, col=c)


def reja_ventana(mb, x, dc, hc, w, h, mira=1, col=BLANCO, n=6, luz=None, lm=None):
    """Window of a side street wall in the plane x: dark glass (or a lit curtain), frame and white bars."""
    l = lm_at(dc, dc) if lm is None else lm; s = mira
    M(mb, "metal_pintado", lm=l, dens=.8, col=(.72, .71, .66))
    for a, b in ((dc - w / 2 - .06, dc - w / 2), (dc + w / 2, dc + w / 2 + .06)):
        K.slab(mb, (min(x, x + s * .05), a, hc - h / 2 - .06), (max(x, x + s * .05), b, hc + h / 2 + .06))
    for a, b in ((hc - h / 2 - .06, hc - h / 2), (hc + h / 2, hc + h / 2 + .06)):
        K.slab(mb, (min(x, x + s * .05), dc - w / 2, a), (max(x, x + s * .05), dc + w / 2, b))
    if luz:
        mb.set(mat=luz, nolm=True, col=(1, 1, 1)); K.fquad(mb, (x + s * .012, dc - w / 2, hc - h / 2), (x + s * .012, dc + w / 2, hc - h / 2), (x + s * .012, dc + w / 2, hc + h / 2), (x + s * .012, dc - w / 2, hc + h / 2), (s, 0, 0)); mb.set(nolm=False)
    else:
        pared(mb, "x", x + s * .012, dc - w / 2, dc + w / 2, hc - h / 2, hc + h / 2, s, "vidrio_n", (1, 1, 1), dens=.5, lm=l)
    M(mb, "metal_pintado", lm=l, dens=.5, col=col); ch = mb.new_chart(dens=.4)
    mb.raw([(x, dc, hc)] * 3, [[0, 1, 2]], [[0, 0]] * 3, [[0, 0], [.2, 0], [0, .2]], ch)
    for i in range(n + 1):
        a = dc - w / 2 + w * i / n; mb.tube([(x + s * .09, a, hc - h / 2 - .02), (x + s * .09, a, hc + h / 2 + .02)], .009, n=4, chart=ch, st=(.1, .1), col=col)
    for a in (hc - h / 4, hc + h / 4):
        mb.bar((x + s * .09, dc - w / 2 - .04, a), (x + s * .09, dc + w / 2 + .04, a), .022, .010, col=col, chart=ch, st=(.1, .1))


def iglesia(mb, meta):
    """Back of the parish: one storey, dark red brick over a cream base, green fascia, corrugated red roof, tubes under the eaves."""
    N = "iglesia"; mb.set(node=N); x = MURO; d0, d1 = -31.0, 3.2; xo = -20.6; xm = (x + xo) / 2; he, hr = 3.30, 6.30; al = .72
    for a, b in ((d0, S0 - 8.4), (S0 - 8.4, d1)):
        l = 1 if a == d0 else 0; de = .42 if l else .62; M(mb, "friso", lm=l, dens=de); ch = mb.new_chart()
        pared(mb, "x", x, a, b, CURB_H, 1.05, 1, "friso", CREMA, dens=de, chart=ch, lm=l); pared(mb, "x", x, a, b, 1.05, 1.12, 1, "friso", (.62, .55, .40), dens=de, chart=ch, st0=(0, .9), lm=l)
        pared(mb, "x", x, a, b, 1.12, 2.95, 1, "ladrillo", LADRILLO_R, dens=de, chart=ch, st0=(0, .97), lm=l); pared(mb, "x", x, a, b, 2.95, 3.28, 1, "metal_pintado", VERDE, dens=de, chart=ch, st0=(0, 2.8), lm=l)
    for dc in (-27.5, -22.5, -17.0, -12.0, -7.0, -2.0):                       # high windows with black grilles
        reja_ventana(mb, x, dc, 2.35, 1.7, .62, 1, col=(.03, .03, .032), n=8, luz="luz_f_iglesia" if dc in (-17.0, -7.0) else None)
    # gable toward the yard
    pared(mb, "d", d1, xo, x, 0, 1.05, 1, "friso", CREMA, dens=.3); pared(mb, "d", d1, xo, x, 1.05, he - .02, 1, "ladrillo", LADRILLO_R, dens=.3)
    M(mb, "ladrillo", lm=0, dens=.3, col=LADRILLO_R); K.face(mb, [(xo, d1, he - .02), (x, d1, he - .02), (xm, d1, hr - .1)], (0, 1, 0), world_uv=(0, 2))
    M(mb, "friso", lm=0, dens=.7, col=(.82, .76, .60)); K.slab(mb, (xm - .13, d1, 1.6), (xm + .13, d1 + .10, 5.2)); K.slab(mb, (xm - 1.0, d1, 3.75), (xm + 1.0, d1 + .10, 4.01))        # relief cross of cream bricks
    # roof: two slopes, the street one flies over the sidewalk
    for sx, xa in ((1, x + al), (-1, xo - al)):
        k = (hr - he) / (x - xm); ha = hr - k * abs(xa - xm)
        for a, b in ((d0 - .5, -14.0), (-14.0, d1 + .6)):
            M(mb, "techo", lm=1, dens=.24, col=ROJO_T); L = math.hypot(xa - xm, hr - ha); n = 5; ds = np.linspace(a, b, n + 1); P = np.zeros((3, n + 1, 3)); UV = np.zeros((3, n + 1, 2)); C = np.zeros((3, n + 1, 3))
            for i, t in enumerate((0, .5, 1)):
                P[i, :, 0] = xa + (xm - xa) * t; P[i, :, 1] = ds; P[i, :, 2] = ha + (hr - ha) * t; UV[i, :, 0] = ds * mb.uvs; UV[i, :, 1] = L * t * mb.uvs; C[i] = np.array(ROJO_T) * (.72 + .6 * vnoise(ds + 40, np.full(n + 1, t * 9 + sx), 3.0, 41))[:, None]
            K.patch(mb, P, uv=UV, hint=(0, 0, 1), col=C); M(mb, "friso", lm=1, dens=.2, col=(.40, .37, .30)); K.patch(mb, P[:2] - [0, 0, .05], hint=(0, 0, -1), col=(.40, .37, .30))
        M(mb, "metal_pintado", lm=1, dens=.4, col=VERDE); K.slab(mb, (min(xa, xa + sx * .04), d0 - .5, ha - .20), (max(xa, xa + sx * .04), d1 + .6, ha + .03))
    M(mb, "techo", lm=1, dens=.3, col=ROJO_T); K.slab(mb, (xm - .22, d0 - .5, hr - .02), (xm + .22, d1 + .6, hr + .07))
    M(mb, "metal_pintado", lm=0, dens=.4, col=VERDE)
    for a, b in ((xo - al, xm), (xm, x + al)):                                # barge boards of the gable
        k = (hr - he) / (x - xm); K.beam(mb, (a, d1 + .58, hr - k * abs(a - xm) + .0), (b, d1 + .58, hr - k * abs(b - xm)), .05, .24)
    # fluorescent tubes under the eave
    for i, dc in enumerate((-27.0, -19.5, -12.5, -5.5, 0.8)):
        px = x + .42; h = he - .24; M(mb, "metal_pintado", lm=lm_at(dc, dc), dens=.6, col=(.8, .8, .78)); K.slab(mb, (px - .05, dc - .62, h + .03), (px + .05, dc + .62, h + .08))
        if i != 1:                                                            # one of them burnt out
            mb.set(mat="luz_f_tubo", nolm=True, col=(1, 1, 1)); mb.cyl((px, dc - .58, h), (px, dc + .58, h), .019, n=6, caps=(False, False), chart=None); mb.set(nolm=False)
            meta.lights.append(dict(name="tubo_iglesia_%d" % i, type="area", p=[px, h - .03, -dc], hacia=[px + .10, h - 1.0, -dc], size=[.05, 1.16], color=FRIO, intensity=60.0, baked=True))
    meta.box((xo, d0, 0), (x, d1, he), "wall", "iglesia"); meta.box((xo - al, d0 - .5, he - .5), (x + al, d1 + .6, he + .1), "roof", "iglesia_alero"); meta.box((x - 9.6, d0 - .5, he), (x - 1.8, d1 + .6, hr - .6), "roof", "iglesia_techo")


def linterna(mb, meta, x, d, g, h=2.9, dos=False, i=0):
    """Green lantern post of the parish: a thin pole with one or two lanterns under a flat hat."""
    M(mb, "metal_pintado", node="mobiliario", lm=lm_at(d, d), dens=.7, col=VERDE); mb.cyl((x, d, g), (x, d, g + .35), .075, .07, n=8, caps=(False, True)); mb.cyl((x, d, g + .35), (x, d, g + h), .036, .032, n=8, caps=(False, True))
    for s in ((-1, 1) if dos else (0,)):
        cx = x + s * .34; z = g + h + (.02 if not dos else -.18)
        if dos:
            K.beam(mb, (x, d, g + h - .06), (cx, d, g + h - .06), .03, .03)
        K.lathe(mb, (cx, d, z), [(.05, 0), (.085, .02), (.085, .04)], n=6, col=VERDE); K.lathe(mb, (cx, d, z + .30), [(.19, 0), (.17, .03), (.03, .08), (0, .10)], n=8, col=VERDE); K.lathe(mb, (cx, d, z + .30), [(0, -.002), (.19, 0)], n=8, col=VERDE)
        mb.set(mat="luz_f_linterna", nolm=True, col=(1, 1, 1)); K.lathe(mb, (cx, d, z + .04), [(.055, 0), (.085, .06), (.085, .20), (.07, .26)], n=8, chart=None); mb.set(nolm=False)
        meta.lights.append(dict(name="linterna_%d%s" % (i, "ab"[s > 0] if dos else ""), type="point", p=[cx, z + .16, -d], color=(1.0, .80, .52), intensity=13.0 if not dos else 8.0, radius=.07, baked=True))


def porton(mb, meta):
    """The parish gate: two white leaves of iron bars between block pillars, a small sign, the yard behind."""
    mb.set(node="porton"); x = MURO; d0, d1 = 4.6, 13.2
    for dc in (3.75, d0 - .0, d1 + .2):                                       # pillars
        M(mb, "bloque", lm=0, dens=.7, col=(.95, .93, .88)); K.slab(mb, (x - .42, dc - .22, 0), (x, dc + .22, 2.75), faces="xXyY"); M(mb, "acera", lm=0, dens=.6, col=(1.4, 1.38, 1.3)); K.slab(mb, (x - .48, dc - .28, 2.75), (x + .06, dc + .28, 2.86))
    M(mb, "bloque", lm=0, dens=.6, col=(.95, .93, .88)); K.slab(mb, (x - .16, 3.2, 0), (x, 3.55, 2.5), faces="xXyYZ"); K.slab(mb, (x - .16, 3.95, 0), (x, 4.4, 2.5), faces="xXyYZ")
    col = (.78, .77, .72); M(mb, "metal_pintado", lm=0, dens=.6, col=col); px = x - .20; ch = mb.new_chart(dens=.5); mb.raw([(px, 6, 1)] * 3, [[0, 1, 2]], [[0, 0]] * 3, [[0, 0], [.3, 0], [0, .3]], ch)
    L = d1 - d0 - .10; mid = (d0 + d1) / 2 + .1
    for a, b in ((d0 + .26, mid - .03), (mid + .03, d1 - .06)):
        for h in (.18, 1.10, 2.28):
            K.beam(mb, (px, a, h), (px, b, h), .045, .06, col=col)
        for c in (a, b):
            K.beam(mb, (px, c, .10), (px, c, 2.34), .055, .055, col=col)
        n = int(round((b - a) / .135))
        for i in range(1, n):
            c = a + (b - a) * i / n; mb.bar((px, c, .18), (px, c, 2.50 if i % 2 else 2.42), .016, .016, col=col, chart=ch, st=(.1, .1))
        K.slab(mb, (px - .012, a + .03, .22), (px + .004, b - .03, .62), col=(.74, .73, .68))          # kick plate
    linterna(mb, meta, x - .21, 4.6, 2.86, .32, i=1); linterna(mb, meta, x - .21, 13.4, 2.86, .32, i=2)
    meta.box((x - .42, 3.2, 0), (x, 13.7, 2.6), "wall", "porton")


def caseta(mb, meta):
    """Two storey guard house: the near half raw cement with white window bars, the far half orange brick."""
    mb.set(node="caseta"); x = MURO; xo = -19.5; d0, dm, d1 = 14.0, 21.0, 28.0; H = 5.75
    for a, b, mat, col in ((d0, dm, "friso", (.47, .46, .43)), (dm, d1, "ladrillo", LADRILLO_N)):
        l = lm_at(a, b); M(mb, mat, lm=l, dens=.55); ch = mb.new_chart()
        ab, ar = (((15.35, 16.65, 1.02), (18.3, 19.4, 2.35)), ((15.3, 16.7, 3.72), (18.45, 19.55, 3.72), (17.35, 18.15, 3.5))) if a == d0 else (((22.55, 23.85, 1.02), (25.35, 26.45, 1.02)), ((23.7, 25.1, 3.72),))
        pared_sucia(mb, x, a, b, 0, 2.86, mat, col, .55, ch, l, chorros=ab, seed=a); pared(mb, "x", x, a, b, 2.86, 3.10, 1, "friso", (.42, .41, .38), dens=.55, chart=ch, st0=(0, 2.86), lm=l); pared_sucia(mb, x, a, b, 3.10, H, mat, tuple(np.array(col) * .97), .55, ch, l, st0=(0, 3.1), chorros=ar, seed=a + 3)
    M(mb, "friso", lm=0, dens=.42); ch = mb.new_chart(); pared_sucia(mb, d0, xo, x, 0, H, "friso", (.45, .44, .41), .42, ch, 0, chorros=((-12.9, -11.9, 5.7), (-16.4, -15.8, 5.7)), seed=9, eje="d", na=20)
    letrero(mb, "valla1", (-13.0, d0, 3.02), (1, 0, 0), .50, (0, -1, 0), lm=0, col=(.60, .58, .56))                                                     # a shop that painted its ad on somebody else's wall
    M(mb, "metal_pintado", lm=0, dens=.6, col=(.52, .53, .51)); K.slab(mb, (-9.62, d0 - .16, 1.35), (-9.18, d0, 2.0)); mb.set(col=(.16, .17, .18)); K.slab(mb, (-9.54, d0 - .17, 1.62), (-9.26, d0 - .16, 1.90)); mb.tube([(-9.4, d0 - .06, 2.0), (-9.4, d0 - .06, 4.9), (-9.15, d0 - .06, 5.3)], .025, n=5, chart=mb.new_chart(dens=.2), st=(0, 0))
    M(mb, "friso", lm=1, dens=.25, col=(.52, .51, .47)); K.slab(mb, (xo - .1, d0 - .35, H), (x + .38, d1 + .3, H + .16))                                  # flat roof slab
    M(mb, "friso", lm=0, dens=.5, col=(.50, .49, .46)); K.slab(mb, (x - .02, dm - .14, 0), (x + .05, dm + .14, H)); K.slab(mb, (x - .02, d0, 0), (x + .04, d0 + .24, H))
    for dc in (15.6, 18.9, 22.4, 26.0):                                       # rebars left for a third floor that never came
        ch = mb.new_chart(dens=.3); mb.raw([(x, dc, H)] * 3, [[0, 1, 2]], [[0, 0]] * 3, [[0, 0], [.2, 0], [0, .2]], ch)
        for k in range(4):
            q = (x - .3 + .12 * (k % 2), dc + .12 * (k // 2)); mb.tube([(q[0], q[1], H + .16), (q[0] + .03 * (k - 1.5), q[1] + .02, H + .75 + .08 * k)], .008, n=4, chart=ch, st=(.1, .1), col=(.20, .10, .06))
    reja_ventana(mb, x, 16.0, 1.62, 1.30, 1.10); reja_ventana(mb, x, 23.2, 1.62, 1.30, 1.10); reja_ventana(mb, x, 25.9, 1.62, 1.10, 1.10)
    reja_ventana(mb, x, 16.0, 4.35, 1.40, 1.15, luz="luz_f_ventana"); reja_ventana(mb, x, 19.0, 4.35, 1.10, 1.15); reja_ventana(mb, x, 24.4, 4.35, 1.40, 1.15, luz="luz_f_cortina")
    # iron door, bulb over it, sign, water tank, air conditioner
    M(mb, "metal_pintado", lm=1, dens=.8, col=(.10, .20, .34)); K.slab(mb, (x - .02, 18.35, CURB_H), (x + .035, 19.35, 2.25)); mb.set(col=(.20, .30, .42)); K.slab(mb, (x + .035, 18.45, 1.25), (x + .05, 19.25, 2.12)); K.slab(mb, (x + .035, 18.45, .28), (x + .05, 19.25, 1.12))
    bombillo(mb, meta, x, 18.85, 2.62, "caseta", 24.0)
    M(mb, "metal_pintado", lm=lm_at(17, 17), dens=.7, col=(.70, .69, .64)); K.slab(mb, (x, 17.35, 3.55), (x + .42, 18.15, 4.02)); mb.set(col=(.12, .12, .12)); K.fquad(mb, (x + .423, 17.42, 3.60), (x + .423, 17.96, 3.60), (x + .423, 17.96, 3.97), (x + .423, 17.42, 3.97), (1, 0, 0))
    M(mb, "metal_pintado", lm=1, dens=.4, col=(.05, .13, .30)); K.lathe(mb, (x - 3.0, 25.4, H + .16), [(.62, 0), (.68, .10), (.68, 1.05), (.60, 1.18), (.30, 1.32), (.28, 1.42), (0, 1.44)], n=12)
    M(mb, "metal_pintado", lm=1, dens=.4, col=(.55, .54, .50)); mb.tube([(x + .05, 21.35, H), (x + .05, 21.35, .2)], .045, n=6, chart=mb.new_chart(dens=.2), st=(0, 0))
    letrero(mb, "vigila", (x + .012, 20.2, 2.5), (0, 1, 0), 1.0, (1, 0, 0), lm=1)
    meta.box((xo, d0, 0), (x, d1, H + .16), "wall", "caseta")


def bombillo(mb, meta, x, d, h, nombre, I, mira=1, color=CALIDO):
    """Bare bulb on an iron arm over a door of a side wall."""
    M(mb, "metal_pintado", lm=lm_at(d, d), dens=.8, col=(.10, .10, .10)); K.beam(mb, (x, d, h + .10), (x + mira * .30, d, h + .10), .022, .022); K.lathe(mb, (x + mira * .30, d, h), [(.13, .0), (.045, .075), (.02, .10)], n=8, col=(.12, .20, .16)); K.lathe(mb, (x + mira * .30, d, h - .002), [(.045, .075), (.13, .0)], n=8, col=(.6, .6, .55))
    mb.set(mat="luz_bombillo", nolm=True, col=(1, 1, 1)); K.lathe(mb, (x + mira * .30, d, h - .05), [(0, 0), (.030, .012), (.040, .04), (.030, .072), (.016, .10)], n=8, chart=None); mb.set(nolm=False)
    meta.lights.append(dict(name="bombillo_" + nombre, type="point", p=[x + mira * .30, h - .03, -d], color=color, intensity=I, radius=.04, baked=True))


def letrero(mb, nombre, c, eu, k, n, lm=None, nodo="letreros", col=(1, 1, 1), ev=(0, 0, 1), mat="letras"):
    """A cell of the letters atlas centred at c, reading along eu, facing n."""
    import flota
    L = flota.letra(nombre); w, h = L["w"] * k, L["h"] * k; c = np.array(c, float) + np.array(n, float) * .006; eu = np.array(eu, float); ev = np.array(ev, float); u0, v0, u1, v1 = L["uv"]
    if np.cross(eu, ev) @ np.asarray(n, float) < 0:
        eu = -eu
    old = mb.node; M(mb, mat, node=nodo, lm=lm_at(c[1], c[1]) if lm is None else lm, dens=.6, col=col)
    mb.quad(c - eu * w / 2 - ev * h / 2, c + eu * w / 2 - ev * h / 2, c + eu * w / 2 + ev * h / 2, c - eu * w / 2 + ev * h / 2, uv=[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]); mb.set(node=old)


def muro(mb, meta):
    """White block wall with its grey blue base, pilasters and razor wire, from the guard house to the wedge of grass."""
    mb.set(node="muro"); x = MURO; d0, d1 = 28.0, 64.0; H = 2.55
    for a, b in ((d0, 46.0), (46.0, d1)):
        M(mb, "bloque", lm=1, dens=.42); ch = mb.new_chart()
        pared(mb, "x", x, a, b, 0, .55, 1, "bloque", GRISAZUL, dens=.42, chart=ch, lm=1); pared(mb, "x", x, a, b, .55, H, 1, "bloque", (.98, .97, .93), dens=.42, chart=ch, st0=(0, .55), lm=1)
    M(mb, "acera", lm=1, dens=.3, col=(1.5, 1.48, 1.4)); K.slab(mb, (x - .24, d0, H), (x + .05, d1, H + .08), faces="xXyYZz"); M(mb, "bloque", lm=1, dens=.4, col=(.95, .94, .90))
    for dc in np.arange(d0 + 4.0, d1 + .1, 4.0):
        K.slab(mb, (x, dc - .14, 0), (x + .06, dc + .14, H), faces="XyY")
    pared(mb, "d", d1, x - .2, x, 0, H, 1, "bloque", (.95, .94, .9), dens=.3, lm=1)
    # razor wire: two crossed strips
    mb.set(mat="puas", nolm=True, col=(1, 1, 1)); L = d1 - d0; P = []; n = int(L / 2.4)
    for i in range(n):
        a, b = d0 + L * i / n, d0 + L * (i + 1) / n
        for dx in (-.17, .17):
            q = [(x - .1 - dx, a, H + .07), (x - .1 - dx, b, H + .07), (x - .1 + dx, b, H + .66), (x - .1 + dx, a, H + .66)]; mb.quad(*q, uv=[[i, 0], [i + 1, 0], [i + 1, 1], [i, 1]], chart=None)
    mb.set(nolm=False); letrero(mb, "noest", (x, 35.2, 1.55), (0, -1, 0), 1.0, (1, 0, 0), lm=1); letrero(mb, "pinta1", (x, 41.6, 1.50), (0, -1, 0), 1.35, (1, 0, 0), lm=1); letrero(mb, "pinta2", (x, 50.0, 1.60), (0, -1, 0), 1.3, (1, 0, 0), lm=1)
    meta.box((x - .25, d0, 0), (x, d1, H + .1), "wall", "muro_blanco")


# ------------------------------------------------------------------ the viaduct
def via_eje(d):
    """Point of the near edge and the unit vectors (t along the deck, n toward the inside of the deck)."""
    e = .5; a, b = via_x(d - e), via_x(d + e); t = np.array([b - a, 2 * e]); t /= np.linalg.norm(t)
    return np.array([via_x(d), d]), t, np.array([t[1], -t[0]])


def desplaza(d, dx):
    p, t, q = via_eje(d); return p + q * dx, t, q


def viaducto(mb, meta, ds=None, baranda=(-44.0, 95.0, 6.0, 80.0), columnas=None, postes=(-46.0, -20.0, 4.0, 28.0, 52.0, 76.0), dx=0.0):
    """The deck with its girders, parapet, columns and lamp posts.  The painted distance (lejos.py) calls it again for the stretches
    beyond the real one; dx moves it sideways (the second viaduct)."""
    mb.set(node="viaducto"); CON = (1.55, 1.52, 1.44); real = ds is None; via_eje = lambda d: desplaza(d, dx)
    ds = np.concatenate([np.arange(-75, -20, 7.0), np.arange(-20, 96.1, 4.0)]) if real else np.asarray(ds, float); E = [via_eje(d) for d in ds]
    def tira(lo, hi, perfil, mat, col, dens, lm=1, uvk=None):
        """Sweeps a profile [(offset toward the inside, h)] along the deck between two indices."""
        n = hi - lo; P = np.zeros((len(perfil), n + 1, 3)); s = [0.0]
        for j in range(n + 1):
            p, t, q = E[lo + j]
            if j:
                s.append(s[-1] + float(np.linalg.norm(p - E[lo + j - 1][0])))
            for i, (o, h) in enumerate(perfil):
                P[i, j, :2] = p + q * o; P[i, j, 2] = h
        w = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.array(perfil, float), axis=0), axis=1))]); s = np.array(s); st = np.stack(np.meshgrid(s, w), -1); M(mb, mat, lm=lm, dens=dens, col=col)
        uv = np.stack(np.meshgrid(s + ds[lo], w), -1) * mb.uvs
        return P, uv, st
    corte = [0, int(np.argmin(abs(ds + 20))), int(np.argmin(abs(ds - 16))), int(np.argmin(abs(ds - 52))), len(ds) - 1] if real else [0, len(ds) - 1]
    cara = [(.36, 6.30), (.30, 7.45), (.0, 7.55), (.0, 8.43), (.03, 8.46)]
    for k in range(len(corte) - 1):
        lo, hi = corte[k], corte[k + 1]; de = (.12, .30, .30, .20)[k]
        for perf, h, c in ((cara, (-1, 0, 0), CON), ([(1.05, 6.30), (.36, 6.30)], (0, 0, -1), CON), ([(1.05, 6.92), (1.05, 6.30)], (1, 0, 0), (1.3, 1.28, 1.22)), ([(VIA_W, 6.92), (1.05, 6.92)], (0, 0, -1), (1.2, 1.18, 1.12))):
            P, uv, st = tira(lo, hi, perf, "viaducto", c, de if perf is cara else de * .5); n0 = np.cross(P[0, 1] - P[0, 0], P[1, 0] - P[0, 0])
            tgt = {(-1, 0, 0): -np.append(E[lo][2], 0), (1, 0, 0): np.append(E[lo][2], 0), (0, 0, -1): np.array([0, 0, -1.0])}[h]; K.patch(mb, P, uv=uv, st=st, hint=tgt, flat=False, col=c)
        P, uv, st = tira(lo, hi, [(0.03, 8.46), (.30, 8.46), (.30, 8.02), (VIA_W, 8.02)], "asfalto", (1, 1, 1), .06); K.patch(mb, P, uv=uv, st=st, hint=(0, 0, 1))
        for o in (4.2, 8.4, 12.4):                                            # inner girders
            P, uv, st = tira(lo, hi, [(o, 6.92), (o, 6.34), (o + .5, 6.34), (o + .5, 6.92)], "viaducto", (1.1, 1.08, 1.02), .07); K.patch(mb, P, uv=uv, st=st, hint=(0, 0, -1), col=(1.1, 1.08, 1.02))
    # ---- the rail: rounded frames of 3 m on top of the solid base
    s = baranda[0]; i = 0
    while s < baranda[1]:
        p, t, q = via_eje(s + 1.5); a, _, _ = via_eje(s); L = 2.94; e = np.append(t, 0); o = np.array([p[0], p[1], 0]) + np.append(q, 0) * .16; cerca = baranda[2] < s < baranda[3]
        M(mb, "viaducto", lm=1, dens=.30 if cerca else .1, col=(1.72, 1.69, 1.60)); w = .15; z0, z1 = 8.44, 9.05; m = np.append(q, 0)
        if cerca:
            r1, r0, g = .17, .10, .115; an = np.radians([0, 30, 60, 90]); f = lambda hx, z, sx, r: [(sx * (hx - r + r * math.cos(x_)), z - r + r * math.sin(x_)) for x_ in an]
            ext = [(-L / 2, z0)] + [(x_, z_) for x_, z_ in f(L / 2, z1, -1, r1)] + [(x_, z_) for x_, z_ in f(L / 2, z1, 1, r1)][::-1] + [(L / 2, z0)]
            hi_ = L / 2 - .13; ins = [(-hi_, z0)] + [(x_, z_) for x_, z_ in f(hi_, z1 - g, -1, r0)] + [(x_, z_) for x_, z_ in f(hi_, z1 - g, 1, r0)][::-1] + [(hi_, z0)]
            A = np.array([o + e * x_ + [0, 0, z_] for x_, z_ in ext]); B = np.array([o + e * x_ + [0, 0, z_] for x_, z_ in ins]); ch = mb.new_chart(); len_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]); tt = lambda v0, v1: np.stack([np.stack([len_, np.full(len(len_), v0)], 1), np.stack([len_, np.full(len(len_), v1)], 1)])
            K.patch(mb, np.stack([A - m * w / 2, B - m * w / 2]), st=tt(0, .12), hint=-m, chart=ch); K.patch(mb, np.stack([A + m * w / 2, B + m * w / 2]), st=tt(.14, .26), hint=m, chart=ch)
            K.patch(mb, np.stack([A - m * w / 2, A + m * w / 2]), st=tt(.28, .43), hint=(0, 0, 1), chart=ch); K.patch(mb, np.stack([B - m * w / 2, B + m * w / 2]), st=tt(.45, .60), hint=(0, 0, -1), chart=ch)
        else:
            K.beam(mb, o - e * L / 2 + [0, 0, z1 - .06], o + e * L / 2 + [0, 0, z1 - .06], w, .12)
            for x_ in (-L / 2 + .07, L / 2 - .07):
                K.beam(mb, o + e * x_ + [0, 0, z0], o + e * x_ + [0, 0, z1 - .11], .14, w, up=e)
        s += 3.0 / max(.35, t[1] / 1.0) * t[1]; i += 1
    # ---- columns with their hammerheads
    for d in ([d for d in VIA_COL if d < 90] if columnas is None else columnas):
        p, t, q = via_eje(d); c = p + q * 7.4; m = np.append(q, 0); e = np.append(t, 0); cen = np.append(c, 0); de = .30 if -30 < d < 45 else .14
        M(mb, "viaducto", lm=1, dens=de, col=(1.45, 1.42, 1.34)); mb.cyl((c[0], c[1], 0), (c[0], c[1], 5.5), .68, .68, n=16, caps=(False, False))
        M(mb, "friso", lm=1, dens=de, col=(.84, .83, .78)); mb.cyl((c[0], c[1], .0), (c[0], c[1], 1.25), .692, .692, n=16, caps=(False, False))
        M(mb, "viaducto", lm=1, dens=de, col=(1.45, 1.42, 1.34)); poly = [(-6.2, 6.34), (-6.2, 5.72), (-1.1, 5.05), (1.1, 5.05), (6.2, 5.72), (6.2, 6.34)]; K.extrude(mb, poly, cen, m, (0, 0, 1), e, 1.5)
        meta.box((c[0] - .68, c[1] - .68, 0), (c[0] + .68, c[1] + .68, 6.3), "pole", "columna")
    # ---- deck colliders, one box per stretch
    for a, b in () if not real else ((-56, -31), (-31, -12), (-12, 20), (20, 38), (38, 52), (52, 70), (70, 90)):
        p0, p1 = np.array([via_x(a), a]), np.array([via_x(b), b]); t = (p1 - p0) / np.linalg.norm(p1 - p0); q = np.array([t[1], -t[0]]); c = (p0 + p1) / 2 + q * VIA_W / 2; L = np.linalg.norm(p1 - p0) + .6
        meta.colliders.append(dict(type="box", center=[round(float(c[0]), 3), 7.68, round(float(-c[1]), 3)], size=[VIA_W, 2.76, round(float(L), 3)], rotY=round(math.atan2(-t[0], t[1]), 4), tag="wall", name="viaducto"))
    # ---- lamp posts on the edge
    for i, d in enumerate(postes):
        p, t, q = via_eje(d); poste_via(mb, meta, p + q * .55, 8.4, np.append(q, 0), i, luz=True)


def poste_via(mb, meta, p, g, q, i, H=9.0, luz=True):
    """Tall thin lamp post with one curved arm and a cobra head."""
    M(mb, "metal_pintado", lm=1, dens=.18, col=(.42, .43, .42)); b = np.array([p[0], p[1], g]); mb.cyl(b, b + [0, 0, H - 1.2], .085, .055, n=7, caps=(False, False)); an = np.radians(np.linspace(0, 82, 6)); R = 1.25
    arc = [b + [0, 0, H - 1.2] + np.asarray(q) * R * (1 - math.cos(a)) + np.array([0, 0, 1.0]) * R * math.sin(a) for a in an]; arc.append(arc[-1] + np.asarray(q) * .75 + np.array([0, 0, .06]))
    mb.tube(arc, [.055, .052, .048, .044, .04, .036, .034], n=6, chart=mb.new_chart(dens=.1), st=(0, 0)); cabeza(mb, arc[-1], q, "luz_f_sodio")
    if luz:
        c = arc[-1] + np.asarray(q) * .32; meta.lights.append(dict(name="via_%d" % i, type="spot", p=[c[0], c[2] - .08, -c[1]], color=SODIO, intensity=170.0, cone_deg=140.0, penumbra=.5, radius=.12, baked=True))


def cabeza(mb, p, q, luz, k=1.0, halo=True):
    """Cobra head lamp: a flattened body with its glass below.  Returns the centre of the glass."""
    q = np.asarray(q, float); q = q / np.linalg.norm(q); s = np.cross([0, 0, 1.0], q); M(mb, "metal_pintado", dens=.6, col=(.46, .47, .46)); P = []
    for y, w, h0, h1 in ((-.02, .05, -.03, .05), (.10, .10, -.045, .075), (.32, .155, -.05, .095), (.56, .13, -.05, .075), (.68, .05, -.03, .02)):
        an = np.linspace(0, 2 * np.pi, 9); P.append([np.asarray(p) + q * y * k + s * math.cos(a) * w * k + np.array([0, 0, (h1 if math.sin(a) > 0 else -h0) * math.sin(a) * k]) for a in an])
    K.patch(mb, np.array(P), hint=None); c = np.asarray(p) + q * .36 * k - np.array([0, 0, .052 * k])
    mb.set(mat=luz, nolm=True, col=(1, 1, 1)); K.lathe(mb, c, [(.0, -.045 * k), (.07 * k, -.032 * k), (.115 * k, 0)], n=9, chart=None, axis=np.stack([q * 1.5, s, [0, 0, 1.0]], 1)); mb.set(nolm=False)
    return c


# ------------------------------------------------------------------ the cars
def coloca(cd):
    s = cd["lado"]; a = math.radians(cd.get("giro", ANG)); return K.trans(cd["x"], cd["d"], 0) @ K.rot_z(-s * a if cd.get("frente", 1) > 0 else -s * (math.pi - a))


CAJA = dict(chispa=(1.66, 1.40), centella=(1.68, 1.38), lanchon=(1.84, 1.36), cabra=(1.62, 1.78), burra=(1.68, 1.58))
CABINA = dict(chispa=(.25, 2.45), centella=(.90, 2.75), lanchon=(1.35, 3.40), cabra=(.08, 2.35), burra=(1.87, 3.20))      # y of the cabin, half way up the glass
CAPO = dict(chispa=.95, centella=.95, lanchon=.94, cabra=1.04, burra=.98)
CUEVA = dict(chispa=(.50, .36), centella=(.43, .31), lanchon=(.43, .31), cabra=(.66, .27))                               # open boot: height of its floor, y of the speakers
BOCA = dict(chispa=(-.10, .95), centella=(-.10, .92), lanchon=(-.10, .92), cabra=(-.12, 1.08), burra=(.12, 1.32))         # middle of the prize: y, height


def choques(meta, cd, F, m, tag):
    """What a cap finds: the body up to the bonnet, the cabin, and in an open boot the hole down to its floor."""
    W, H = CAJA[cd["modelo"]]; L = m["L"]; hb = CAPO[cd["modelo"]]; c0, c1 = CABINA[cd["modelo"]]; rot = round(math.atan2(-F[0, 1], F[1, 1]), 4)

    def caja(n, y0, y1, w, h0, h1, tag=tag):
        c = (F @ np.array([0, (y0 + y1) / 2, 0, 1.0]))[:3]; meta.colliders.append(dict(type="box", center=[round(c[0], 3), round((h0 + h1) / 2, 3), round(-c[1], 3)], size=[round(w, 3), round(h1 - h0, 3), round(y1 - y0, 3)], rotY=rot, tag=tag, name="carro_%s%s" % (cd["id"], n)))
    y = 0.0
    if cd.get("abierta") and cd["modelo"] in CUEVA:
        h, y = CUEVA[cd["modelo"]]; caja("_piso", 0, y, W, 0, h, "prop"); c0 = max(c0, y + .25)      # (the bumper does not set the alarm off)
    caja("", y, L, W, 0, hb); caja("_techo", c0, c1, W - .22, hb, H)
    if cd.get("abierta") and cd["modelo"] == "burra":
        caja("_pared", .40, 1.02, 1.60, hb, 2.06)


def carros(mb, meta, detalle=None):
    import flota, coche as CO
    n = 0; meta.carros = []
    for i_, cd in enumerate(COCHES):
        cd = dict(cd, placa=i_); F = coloca(cd); m = CO.modelo(cd["modelo"]).m
        mb.set(node="escena", lm=lm_at(cd["d"], cd["d"] + 2.5), dens=.85 if cd["det"] == "cerca" else .55 if cd["det"] == "medio" else .3, nolm=False)
        with K.xf(mb, F):
            r = flota.coche(mb, dict(cd, cara=-cd["lado"] * cd.get("frente", 1)), detalle or cd["det"])
        pw = lambda p: (F @ np.array([p[0], p[1], p[2], 1.0]))[:3]
        for k, l in enumerate(r["luces"]):
            p = pw(l["p"]); meta.lights.append(dict(name="%s_%d" % (cd["id"], k), type="point", p=[p[0], p[2], -p[1]], color=flota.LUZ[l["c"]], intensity=LUZ_CARRO * l["k"], radius=.05, baked=True))
        W, H = CAJA[cd["modelo"]]; L = m["L"]; lejos = cd["d"] > 21 or cd["d"] < -9; choques(meta, cd, F, m, "prop" if lejos else "car")
        if cd.get("abierta") and r.get("boca") is not None:
            b = pw(r["boca"]); meta.bocas = getattr(meta, "bocas", {}); meta.bocas[cd["id"]] = b
            if cd["d"] > 0:
                n += 1; y, h = BOCA[cd["modelo"]]; q = pw((0, y, h)); meta.mark("maleta_%d" % n, (q[0], q[1], q[2]), premio="doble", r=PREMIO_R, carro=cd["id"])
        meta.carros.append(dict(id=cd["id"], F=F, L=L, W=W, H=H, falda=r.get("falda"), luz=cd.get("luz")))


BACK = dict(R=104.0, center=CAMS["bateador"]["pos"], az=(-32.0, 32.0), el=(-2.5, 15.0), Rb=96.0, centro_b=CAMS["pitcher"]["pos"], azb=(140.0, 220.0), elb=(-2.5, 14.5), anillo=(-3.0, 13.0))


def fondo(mb, meta):
    """Three unlit shells with the painted distance: the window of the batter, the window of the pitcher and a ring for the rest."""
    def tapa(mat, c, R, az, el, na, ne):
        c = g2b(c); A, E = np.meshgrid(np.linspace(*az, na), np.linspace(*el, ne)); a, e = np.radians(A), np.radians(E)
        P = np.stack([c[0] + R * np.cos(e) * np.sin(a), c[1] + R * np.cos(e) * np.cos(a), c[2] + R * np.sin(e)], -1); UV = np.stack([(A - az[0]) / (az[1] - az[0]), (E - el[0]) / (el[1] - el[0])], -1)
        mb.set(node="backdrop", mat=mat, nolm=True, col=(1, 1, 1)); K.patch(mb, P, uv=UV, st=UV, flip=False, chart=None)
    tapa("backdrop_fondo", BACK["center"], 170.0, (-180.0, 180.0), BACK["anillo"], 61, 4); tapa("backdrop_frente", BACK["center"], BACK["R"], BACK["az"], BACK["el"], 25, 8); tapa("backdrop_atras", BACK["centro_b"], BACK["Rb"], BACK["azb"], BACK["elb"], 25, 7); mb.set(nolm=False)
    c = BACK["center"]; meta.backdrop = dict(center=list(c), radius=BACK["R"], unlit=True, fog=False, meshes=dict(backdrop_fondo=dict(az_deg=[-180, 180], el_deg=list(BACK["anillo"]), origin=[c[0], c[1], c[2] - 200.0]),
        backdrop_frente=dict(az_deg=list(BACK["az"]), el_deg=list(BACK["el"]), origin=[c[0], c[1], c[2] - 95.0]), backdrop_atras=dict(az_deg=list(BACK["azb"]), el_deg=list(BACK["elb"]), origin=[c[0], c[1], c[2] + 60.0])))


def brillos(mb, meta):
    """What is brighter than a painting can be: the lamps of the stadium in front of their painted towers, and the glow of the lamps that are near."""
    import lejos
    c = g2b(CAMS["bateador"]["pos"]); mb.set(node="brillos", nolm=True, col=(1, 1, 1))
    def tarjeta(mat, p, ojo, w, h, col, giro=0.0):
        n = np.asarray(ojo, float) - p; n /= np.linalg.norm(n); s = np.cross([0, 0, 1.0], n); s /= np.linalg.norm(s); u = np.cross(n, s); mb.set(mat=mat)
        mb.quad(p - s * w / 2 - u * h / 2, p + s * w / 2 - u * h / 2, p + s * w / 2 + u * h / 2, p - s * w / 2 + u * h / 2, uv=[[0, 0], [1, 0], [1, 1], [0, 1]], chart=None, col=tuple(col) + (1,))
    for t in lejos.TORRES:
        a, e = math.radians(t["az"]), math.radians(t["el"]); u = np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)]); r = (t["d"] + c[1]) / math.cos(a); k = 103.4 / r; giro = 1.0
        tarjeta("luz_f_torre", c + u * 103.4, c, 7.6 * k * .97, 8.8 * k * .97, (1, 1, 1)); tarjeta("halo_poste", c + u * 103.0, c, 9.5, 9.5, (.060, .074, .090))
    mb.set(node="escena")
    for l in meta.lights:                                                        # the lamps on the viaduct, seen from home or from the pitcher
        p = np.array([l["p"][0], -l["p"][2], l["p"][1]])
        if l["name"].startswith("via_"):
            tarjeta("halo_poste", p + [0, 0, -.05], c if p[1] > 0 else g2b(CAMS["pitcher"]["pos"]), 3.4, 3.4, (.34, .20, .085))
        elif l["name"].startswith(("bombillo_", "carrito")):
            tarjeta("halo_poste", p + np.array([.02, 0, 0]), c if p[1] > 0 else g2b(CAMS["pitcher"]["pos"]), 1.5, 1.5, (.30, .19, .09))
    mb.set(nolm=False)


def finish_meta(mb, meta):
    meta.mark("home", (0, 0, 0)); meta.mark("pitcher", (0, 10.0, 0)); blanco = np.array([0.0, 3.5])
    for i, (x, d, h, sit) in enumerate(PUESTOS):
        to = blanco - (x, d)
        if sit:
            to = np.array([-np.sign(x), .45 * np.sign(to[1])])
        kw = dict(facing=round(math.atan2(to[0], -to[1]), 4), sit=bool(sit))
        if sit:
            kw["asiento"] = "propio"
        meta.mark("spot_%d" % i, (x, d, h), **kw)
    meta.bounds = dict(min=[-34.0, -1.0, -100.0], max=[34.0, 26.0, 76.0])
    b = meta.bocas["R0"]; meta.mark("radio", (b[0], b[1], b[2]))                # the loudest one: the tower of the blue car
    meta.terreno = cfg.TERRENO; meta.probe_grid = dict(cfg.SONDAS)
    # caps on the floor [x, z, spread] and weeds [x, floor, from z, to z, weight]
    meta.menudo = dict(chapas=[[-2.86, .2, .8], [2.86, -1.2, .9], [-2.80, -5.3, .7], [2.82, -6.6, .8], [.9, 2.2, .7], [-2.75, -13.8, 1.0], [2.80, -15.2, 1.1], [2.70, 5.4, .8], [-2.70, 7.2, .8], [-.7, -3.4, 1.4], [2.84, -10.8, .8]],
                       monte=[[MURO + .07, CURB_H, -28.0, -62.0, 1.6], [MURO + .07, CURB_H, 3.0, -4.5, .8], [-7.02, 0.0, 4.0, -40.0, 1.6], [MURO + .07, CURB_H, -14.4, -27.6, .8], [8.32, .02, 6.0, -40.0, 1.4]])
    # lights that move: the near lane of the viaduct comes towards the batter (and runs away from the pitcher), the motorway behind the columns, the avenue behind the plate
    borde = lambda a, b, n, o=.8: [[round(float(via_x(d)) + o, 2), VIA_ALTO, round(-float(d), 2)] for d in np.linspace(a, b, n)]
    meta.noche = dict(rutas=[dict(puntos=borde(94, 34, 13), n=2, vel=14.0, tam=.30, brillo=5.0), dict(puntos=borde(-12, -70, 13), n=2, vel=14.0, van=True, tam=.26, brillo=3.2),
                             dict(puntos=[[19.5, 0, -95.0], [24.0, 0, -80.0], [30.0, 0, -62.0], [38.0, 0, -40.0]], n=3, vel=16.0, tam=.28, brillo=4.0), dict(puntos=[[42.0, 0, -42.0], [33.5, 0, -64.0], [27.0, 0, -82.0], [22.8, 0, -95.0]], n=2, vel=15.0, van=True, tam=.24, brillo=2.6),
                             dict(puntos=[[-46.0, 0, 73.0], [-10.0, 0, 77.0], [30.0, 0, 74.0], [46.0, 0, 68.0]], n=3, vel=8.0, tam=.26, brillo=3.0), dict(puntos=[[48.0, 0, 71.0], [28.0, 0, 77.0], [-8.0, 0, 79.0], [-46.0, 0, 76.0]], n=3, vel=8.0, van=True, tam=.22, brillo=2.2)])


FIJOS = ("calle", "iglesia", "porton", "caseta", "muro", "viaducto", "mobiliario", "arboles", "letreros", "cosas")


def merge_nodes(mb, names, into):
    """What never moves is drawn per (material, lightmap) and not per building."""
    out = {}
    for key, g in mb.groups.items():
        node, mat, lm = key; k2 = (into if node in names else node, mat, lm); t = out.get(k2)
        if t is None:
            g.node = k2[0]; out[k2] = g; continue
        assert not (g.extras and node in names), "merging a group with extras: %s" % (key,)
        b = t.n; t.P += g.P; t.UV += g.UV; t.COL += g.COL; t.CH += g.CH; t.ST += g.ST; t.BORROW += g.BORROW; t.T += [x + b for x in g.T]; t.n += g.n
        t.extras.pop("N", None) if t.extras.get("N") and not g.extras.get("N") else None
    mb.groups = out


def build(merge=True, con=("todo",)):
    mb = MB(); meta = Meta(); meta.pivots = {}; meta.parent_pivots = {}; meta.animados = {}; todo = "todo" in con
    calle(mb, meta); iglesia(mb, meta); porton(mb, meta); caseta(mb, meta); muro(mb, meta); viaducto(mb, meta)
    if todo or "carros" in con:
        carros(mb, meta)
    if todo or "cosas" in con:
        import cosas
        cosas.build(mb, meta)
    if todo or "arboles" in con:
        import arboles
        arboles.build(mb, meta)
    finish_meta(mb, meta); fondo(mb, meta)
    if merge:
        brillos(mb, meta)
    meta.farol = dict(cfg.FAROL_JSON)
    if todo or "arboles" in con:
        arboles.alumbra(mb, meta)
    if merge:
        merge_nodes(mb, FIJOS, "escena")
    return mb, meta


if __name__ == "__main__":
    import collections
    mb, meta = build(); print(mb.stats()); c = collections.Counter(); dn = collections.Counter()
    for (node, mat, lm), g in mb.groups.items():
        n = sum(len(t) for t in g.T); c[node] += n; dn[mat] += n
    print(dict(c)); print(dict(dn.most_common())); print(len(mb.groups), "draw calls;", len(meta.colliders), "colliders;", len(meta.lights), "lamps")
