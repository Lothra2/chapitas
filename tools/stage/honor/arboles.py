"""Trees of the Cancha de Honor: old, twisted, with thick leaning trunks on bare dirt and feathery crowns that let the sky through.

Each tree is grown: trunk, limbs, branches, and sprays of leaves (cards whose twig starts on the branch) along the last ones.  Wood is
lightmapped (it joins the static node); the sprays are nodes `follaje_*`: the game sways them, they carry normals that point out of their
crown and the light of the lamps near them is painted in their vertex colours.
"""
import cfg
from cfg import *
import math
import numpy as np
K = prestado("kit")
from kit import M
VEG = prestado("veg")

# x, d, height, crown radius, lean (x, d), kind, number of sprays, node, seed of its shape
ARBOLES = [
    dict(n="viejo", x=-16.6, d=41.2, h=9.4, r=5.6, inclina=(3.0, -1.0), tipo=("pluma_a", "pluma_a", "pluma_b"), hojas=635, nodo="follaje_norte", r0=0.46, s=11, ramas=6),
    dict(n="oro", x=18.4, d=44.6, h=8.6, r=4.6, inclina=(-1.6, -0.4), tipo=("pluma_b", "pluma_b", "seco"), hojas=405, nodo="follaje_norte", r0=0.36, s=5),
    dict(n="bajo", x=9.4, d=60.0, h=5.2, r=3.4, inclina=(0.8, 0.0), tipo=("hoja_a", "pluma_a"), hojas=205, nodo="follaje_norte", r0=0.24, s=23, basto=True),
    dict(n="fondo_o", x=-27.0, d=51.0, h=11.6, r=6.0, inclina=(1.2, 0.0), tipo=("pluma_a", "hoja_a"), hojas=365, nodo="follaje_norte", r0=0.45, s=31, basto=True),
    dict(n="fondo_e", x=29.5, d=51.0, h=10.4, r=5.6, inclina=(-1.0, 0.6), tipo=("pluma_a", "pluma_b"), hojas=340, nodo="follaje_norte", r0=0.42, s=37, basto=True),
    dict(n="seco", x=-7.6, d=56.0, h=6.6, r=3.0, inclina=(-1.1, 0.2), tipo=("seco",), hojas=110, nodo="follaje_norte", r0=0.22, s=41),
    dict(n="este_1", x=24.0, d=21.0, h=8.4, r=5.2, inclina=(-2.4, 0.4), tipo=("pluma_a", "pluma_b"), hojas=405, nodo="follaje_este", r0=0.40, s=43, piso=PLAZA_H),
    dict(n="este_2", x=24.6, d=5.5, h=7.8, r=4.8, inclina=(-1.6, -0.6), tipo=("hoja_a", "pluma_a"), hojas=315, nodo="follaje_este", r0=0.36, s=47, piso=PLAZA_H),
    dict(n="sur_1", x=-13.2, d=-23.5, h=8.2, r=5.0, inclina=(1.8, 0.6), tipo=("pluma_a", "pluma_b"), hojas=405, nodo="follaje_sur", r0=0.38, s=53, piso=PLAZA_H),
    dict(n="sur_2", x=13.8, d=-25.0, h=8.6, r=5.0, inclina=(-1.0, 0.4), tipo=("pluma_a", "pluma_a", "hoja_a"), hojas=405, nodo="follaje_sur", r0=0.40, s=59, piso=PLAZA_H),
    dict(n="sur_3", x=3.4, d=-46.0, h=7.4, r=4.4, inclina=(0.9, 0.0), tipo=("pluma_a",), hojas=205, nodo="follaje_sur", r0=0.32, s=61, piso=PLAZA_H, basto=True),
]

def norm(v):
    return v / max(1e-9, float(np.linalg.norm(v)))


def luz_en(p, lamps):
    """Colour that the lamps near a card add to its leaves (they are not lightmapped)."""
    out = np.zeros(3)
    for l in lamps:
        if l["type"] == "area":
            continue
        q = np.array([l["p"][0], -l["p"][2], l["p"][1]])
        v = p - q; d2 = float(v @ v) + 0.5
        k = l["intensity"] / d2
        if l["type"] == "spot":
            e = norm(np.array([l["hacia"][0], -l["hacia"][2], l["hacia"][1]]) - q)
            c = float(norm(v) @ e); ce = math.cos(math.radians(l["cone_deg"] / 2)); ci = math.cos(math.radians(l["cone_deg"] / 2 * (1 - l.get("penumbra", 0.5))))
            t = np.clip((c - ce) / max(1e-6, ci - ce), 0, 1)
            k *= t * t * (3 - 2 * t)
        out += min(k, 6.0) * np.asarray(l["color"])
    return out * min(1.0, 5.0 / max(1e-6, float(out.max())))


def gajo(rs, p, az, el0, el1, L, n, tuerce=0.20, onda=0.16):
    """Polyline of a limb: it leaves at elevation el0 and ends near el1, wandering sideways like the old trees of the plaza."""
    P = [np.asarray(p, float)]
    f, w = rs.uniform(0, 6.28), rs.uniform(2.6, 4.4)
    for i in range(n):
        q = (i + 0.5) / n
        az += rs.normal(0, tuerce)
        el = el0 + (el1 - el0) * q ** 0.8 + onda * math.sin(f + w * q * 2.0)
        P.append(P[-1] + np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]) * L / n)
    return np.array(P), az


def arbol(mb, meta, F, t):
    """Trunk that forks low into thick twisted limbs; they rise, then spread almost flat; the leaves hang from their branches in layers
    with sky between them."""
    rs = np.random.RandomState(t["s"])
    g = t.get("piso", 0.0)
    basto = t.get("basto", False)
    base = np.array([t["x"], t["d"], g - 0.12])
    li = np.array([t["inclina"][0], t["inclina"][1], 0.0])
    ht = t["h"] * t.get("horqueta", 0.27)
    # ---- trunk
    n = 7
    P = []
    f1, f2 = rs.uniform(0, 6.28, 2)
    for i in range(n + 1):
        q = i / n
        P.append(base + li * (q ** 1.2) * 0.40 + np.array([0.17 * math.sin(f1 + 4.6 * q) * q, 0.15 * math.sin(f2 + 5.4 * q) * q, ht * q]))
    P = np.array(P)
    rr = t["r0"] * np.array([1.70, 1.18, 1.00, 0.95, 0.88, 0.90, 0.98, 1.02])
    M(mb, "corteza", node="arboles", lm=1, nolm=False, dens=0.10 if basto else 0.26, col=(0.95, 0.93, 0.88))
    VEG.limb(mb, P, rr, n=8 if basto else 11)
    # ---- limbs, branches: `finas` keeps the wood that carries leaves with the share of leaves it gets
    nl = t.get("ramas", 4 if basto else 5)
    a0 = math.atan2(li[1], li[0]) + rs.uniform(-0.3, 0.3)
    finas = []
    lados = 5 if basto else 7
    for k in range(nl):
        a = a0 + 2 * math.pi * k / nl + rs.uniform(-0.30, 0.30)
        fav = 0.5 + 0.5 * math.cos(a - a0)                                                 # the side it leans to reaches further
        L = t["r"] * (0.86 + 0.34 * fav) * rs.uniform(0.9, 1.1)
        alto = t["h"] - ht
        e0 = math.radians(rs.uniform(52, 72)); e1 = math.radians(rs.uniform(4, 24))
        Q, az = gajo(rs, P[-1] - [0, 0, 0.16], a, e0, e1, L * 1.22, 7)
        lift = (g + ht + alto * rs.uniform(0.52, 0.86) - Q[-1][2]) / 7.0                   # each limb ends at its own height
        Q[:, 2] += lift * np.arange(8)
        ra = t["r0"] * rs.uniform(0.50, 0.66)
        VEG.limb(mb, Q, ra * np.linspace(1, 0.24, 8) ** 0.9, n=lados)
        lado = 1 if rs.rand() < 0.5 else -1
        for i in range(2, 8):
            lado = -lado
            u = Q[i] - Q[i - 1]; au = math.atan2(u[1], u[0])
            nb = 2 if (not basto and i >= 5) else 1
            for m in range(nb):
                ab = au + (lado if m == 0 else -lado) * rs.uniform(0.55, 1.15) if i < 7 else au + (0.35 if m == 0 else -0.45)
                LL = t["r"] * rs.uniform(0.30, 0.46) * (1.12 - 0.05 * i)
                R, _ = gajo(rs, Q[i], ab, math.radians(rs.uniform(18, 46)), math.radians(rs.uniform(-8, 20)), LL, 4, 0.26, 0.2)
                VEG.limb(mb, R, np.linspace(ra * 0.26, 0.016, 5), n=3 if basto else 4)
                finas.append((R, LL))
    todas = np.concatenate([R for R, _ in finas])
    copa = np.array([todas[:, 0].mean(), todas[:, 1].mean(), g + ht + (t["h"] - ht) * 0.40])
    rad = np.array([t["r"] * 1.1, t["r"] * 1.1, (t["h"] - ht) * 0.60])
    # ---- sprays: they leave the branch to both sides, a little up, the last ones hang
    C, NC, NS, SZ, TI, CE, UP = [], [], [], [], [], [], []
    pes = np.array([l for _, l in finas]); pes = pes / pes.sum()
    por = np.maximum(3, np.round(pes * t["hojas"])).astype(int)
    for (R, LL), m in zip(finas, por):
        s1 = 1
        for i in range(m):
            q = 0.22 + 0.78 * (i + rs.uniform(0.2, 0.9)) / m
            s1 = -s1
            s = q * (len(R) - 1); j = min(len(R) - 2, int(s)); p = R[j] + (R[j + 1] - R[j]) * (s - j)
            u = norm(R[j + 1] - R[j])
            lat = norm(np.cross(u, [0, 0, 1.0])) * s1
            ab = rs.uniform(0.5, 1.25) if q < 0.92 else rs.uniform(0.0, 0.5)
            w = norm(u * math.cos(ab) + lat * math.sin(ab) + np.array([0, 0, rs.normal(0.10, 0.26)]) + rs.normal(0, 0.10, 3))
            tipo = t["tipo"][rs.randint(len(t["tipo"]))]
            size = F[tipo]["size"][0] * t.get("hoja", 0.74) * rs.uniform(0.75, 1.2) * (1.35 if basto else 1.0)
            # the card lies in the plane of the spray: mostly flat like the real ones, never exactly edge on to the court
            plano = norm(np.array([rs.normal(0, 0.55), rs.normal(0, 0.55) - 0.35, 1.0]))
            nrm = norm(plano - w * float(plano @ w))
            c = p + w * size * 0.46
            C.append(c); NC.append(nrm); UP.append(w); SZ.append(size); CE.append(F[tipo]["uv"])
            o = (c - copa) / rad
            NS.append(0.75 * norm(o) + 0.25 * w + np.array([0, 0, 0.25]))
            hrel = float(np.clip(0.5 + 0.5 * o[2], 0, 1)); hondo = float(np.clip(np.linalg.norm(o), 0, 1.1))
            sombra = (0.36 + 0.34 * hrel) * (0.60 + 0.40 * hondo)                          # dusk: the inside and the belly of a crown are dark
            Lz = luz_en(c, meta.lights)
            Lz = Lz * [0.78, 1.0, 0.70] / (1 + 0.40 * Lz.max())                            # the leaves near a lamp do not burn out and stay green
            TI.append(np.clip(sombra * rs.uniform(0.80, 1.20) + 0.40 * Lz, 0, 1.0) * np.array([rs.uniform(0.80, 0.98), 1.0, rs.uniform(0.80, 1.00)]))
    mb.set(node=t["nodo"], mat="follaje", nolm=True, col=(1, 1, 1))
    n = len(C)
    VEG.add_cards(mb, np.array(C), np.array(NC), np.array(NS), np.array(SZ), np.array(CE), np.clip(np.array(TI), 0, 1), up=np.array(UP), flip=rs.rand(n) < 0.5)
    mb.set(nolm=False)
    if abs(t["x"]) < 20 and 34 < t["d"] < 48:
        meta.box((t["x"] - 0.4, t["d"] - 0.4, 0.0), (t["x"] + 0.4, t["d"] + 0.4, ht), "pole", "arbol")


def monte(mb, meta, F):
    """Weeds along the foot of the fence outside and tufts on the bank, areca palms by the small room."""
    rs = np.random.RandomState(77)
    mb.set(node="matas", mat="follaje", nolm=True, col=(1, 1, 1))
    import build as BD
    for i in range(46):
        x = rs.uniform(-13.2, 14.0); d = 34.25 + abs(rs.normal(0, 0.55))
        VEG.plant(mb, rs, F, "monte", (x, d, float(BD.h_norte(x, d))), rs.uniform(0.25, 0.62), tint=np.array([0.62, 0.62, 0.56]) * rs.uniform(0.7, 1.1), n=2)
    for i in range(40):
        x = rs.uniform(-24, 26); d = rs.uniform(37, 56)
        VEG.plant(mb, rs, F, "monte", (x, d, float(BD.h_norte(x, d))), rs.uniform(0.3, 0.8), tint=np.array([0.38, 0.38, 0.36]) * rs.uniform(0.7, 1.1), n=2)
    for (x, d, g, n, h) in ((13.4, 38.6, 0.0, 9, 3.0), (21.6, 36.2, 1.6, 8, 2.7), (-18.8, 36.4, 0.0, 8, 2.8)):
        C, NC, NS, SZ, TI, UP = [], [], [], [], [], []
        w = F["areca"]["size"][0] / F["areca"]["size"][1]
        for k in range(n):
            a = 2 * math.pi * k / n + rs.uniform(-0.3, 0.3); e = math.radians(rs.uniform(42, 80))
            u = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
            L = h * rs.uniform(0.8, 1.05)
            p = np.array([x, d, g]) + np.array([math.cos(a), math.sin(a), 0]) * 0.14
            C.append(p + u * L / 2); UP.append(u); NC.append(np.cross(u, np.array([-math.sin(a), math.cos(a), 0.0]))); NS.append(u + np.array([0, 0, 0.6])); SZ.append(L * w)
            TI.append(np.clip(np.array([0.42, 0.42, 0.40]) * rs.uniform(0.8, 1.2) + 0.45 * np.minimum(luz_en(p + u * L * 0.6, meta.lights), 1.2), 0, 1))
        VEG.add_cards(mb, np.array(C), np.array(NC), np.array(NS), np.array(SZ), np.array(F["areca"]["uv"]), np.array(TI), up=np.array(UP), aspect=1 / w)
    mb.set(nolm=False)


def build(mb, meta):
    F = VEG._cells()
    if F is None:
        return
    for t in ARBOLES:
        arbol(mb, meta, F, t)
    monte(mb, meta, F)
