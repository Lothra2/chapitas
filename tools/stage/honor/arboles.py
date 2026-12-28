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

# x, d, height, crown radius, lean (x, d), kind, cards, node, twist seed
ARBOLES = [
    dict(n="viejo", x=-16.2, d=40.4, h=10.4, r=5.0, inclina=(2.6, -0.8), tipo=("pluma_a", "pluma_a", "pluma_b"), hojas=330, nodo="follaje_norte", r0=0.46, s=11),
    dict(n="oro", x=17.6, d=43.6, h=9.2, r=4.0, inclina=(-1.4, -0.4), tipo=("pluma_b", "seco"), hojas=190, nodo="follaje_norte", r0=0.36, s=5),
    dict(n="bajo", x=8.6, d=58.0, h=6.2, r=3.4, inclina=(0.8, 0.0), tipo=("hoja_a", "pluma_a"), hojas=170, nodo="follaje_norte", r0=0.26, s=23),
    dict(n="fondo_o", x=-27.0, d=50.0, h=12.5, r=6.0, inclina=(1.2, 0.0), tipo=("pluma_a", "hoja_a"), hojas=260, nodo="follaje_norte", r0=0.45, s=31, basto=True),
    dict(n="fondo_e", x=29.0, d=50.0, h=11.0, r=5.4, inclina=(-1.0, 0.6), tipo=("pluma_a", "pluma_b"), hojas=230, nodo="follaje_norte", r0=0.42, s=37, basto=True),
    dict(n="seco", x=-8.4, d=54.0, h=7.6, r=3.0, inclina=(-1.1, 0.2), tipo=("seco",), hojas=80, nodo="follaje_norte", r0=0.24, s=41),
    dict(n="este_1", x=23.6, d=21.0, h=9.0, r=4.8, inclina=(-2.4, 0.4), tipo=("pluma_a", "pluma_b"), hojas=230, nodo="follaje_este", r0=0.40, s=43, piso=PLAZA_H),
    dict(n="este_2", x=24.4, d=5.5, h=8.4, r=4.4, inclina=(-1.6, -0.6), tipo=("hoja_a", "pluma_a"), hojas=190, nodo="follaje_este", r0=0.36, s=47, piso=PLAZA_H),
    dict(n="sur_1", x=-13.2, d=-23.5, h=8.8, r=4.6, inclina=(1.8, 0.6), tipo=("pluma_a", "pluma_b"), hojas=230, nodo="follaje_sur", r0=0.38, s=53, piso=PLAZA_H),
    dict(n="sur_2", x=13.4, d=-25.0, h=9.4, r=4.8, inclina=(-1.0, 0.4), tipo=("pluma_a", "hoja_a"), hojas=230, nodo="follaje_sur", r0=0.40, s=59, piso=PLAZA_H),
    dict(n="sur_3", x=3.4, d=-44.0, h=8.0, r=4.4, inclina=(0.9, 0.0), tipo=("pluma_a",), hojas=150, nodo="follaje_sur", r0=0.32, s=61, piso=PLAZA_H, basto=True),
]


def norm(v):
    return v / max(1e-9, float(np.linalg.norm(v)))


def rama(rs, p, u, L, n, sube=0.10, tuerce=0.22):
    """Polyline of a branch: it wanders and looks for the light."""
    P = [np.asarray(p, float)]
    u = norm(np.asarray(u, float))
    for i in range(n):
        u = norm(u + rs.normal(0, tuerce, 3) * np.array([1, 1, 0.7]) + np.array([0, 0, sube]))
        P.append(P[-1] + u * L / n)
    return np.array(P), u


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
        out += k * np.asarray(l["color"])
    return out


def arbol(mb, meta, F, t):
    rs = np.random.RandomState(t["s"])
    g = t.get("piso", 0.0)
    basto = t.get("basto", False)
    base = np.array([t["x"], t["d"], g - 0.12])
    li = np.array([t["inclina"][0], t["inclina"][1], 0.0])
    ht = t["h"] * 0.36
    # ---- trunk: it leans, twists and opens at the foot
    n = 6
    P = []
    f1, f2 = rs.uniform(0, 6.28, 2)
    for i in range(n + 1):
        q = i / n
        P.append(base + li * (q ** 1.25) * 0.62 + np.array([0.20 * math.sin(f1 + 4.2 * q) * q, 0.16 * math.sin(f2 + 5.0 * q) * q, ht * q]))
    P = np.array(P)
    rr = t["r0"] * np.array([1.55, 1.08, 0.94, 0.90, 0.84, 0.86, 0.92])
    M(mb, "corteza", node="arboles", lm=1, nolm=False, dens=0.10 if basto else 0.26, col=(0.95, 0.93, 0.88))
    VEG.limb(mb, P, rr, n=8 if basto else 10)
    copa = P[-1] + np.array([li[0] * 0.55, li[1] * 0.55, t["h"] * 0.30])                 # centre of the crown
    # ---- limbs and branches
    nl = 4 if basto else 5
    a0 = rs.uniform(0, 6.28)
    finas = []
    for k in range(nl):
        a = a0 + 2 * math.pi * k / nl + rs.uniform(-0.35, 0.35)
        el = math.radians(rs.uniform(28, 58))
        u = np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)]) + 0.28 * norm(li)
        L = t["r"] * rs.uniform(0.62, 0.86)
        Q, ue = rama(rs, P[-1] - [0, 0, 0.12], u, L, 5, 0.06, 0.24)
        ra = t["r0"] * rs.uniform(0.44, 0.58)
        VEG.limb(mb, Q, np.linspace(ra, ra * 0.42, 6), n=5 if basto else 6)
        for j, (i0, kk) in enumerate(((3, 1), (4, 2), (5, 3)) if not basto else ((3, 1), (5, 3))):
            for m in range(kk if kk < 3 else 3):
                b = rs.uniform(0, 6.28); w = norm(ue + 0.95 * np.array([math.cos(b), math.sin(b), rs.uniform(-0.1, 0.5)]))
                R, _ = rama(rs, Q[i0], w, t["r"] * rs.uniform(0.36, 0.56), 4, 0.10, 0.26)
                VEG.limb(mb, R, np.linspace(ra * 0.34, 0.018, 5), n=4 if not basto else 3)
                finas.append(R)
    # ---- sprays along the thin branches, thicker toward their ends
    tot = t["hojas"]
    C, NC, NS, SZ, TI, CE, UP = [], [], [], [], [], [], []
    rad = np.array([t["r"], t["r"], t["h"] * 0.36])
    for i in range(tot):
        R = finas[rs.randint(len(finas))]
        q = 1 - rs.beta(1.1, 2.4)                                                          # 0 = root of the branch, 1 = its tip
        s = q * (len(R) - 1); j = min(len(R) - 2, int(s)); p = R[j] + (R[j + 1] - R[j]) * (s - j)
        u = norm(R[j + 1] - R[j])
        fuera = (p - copa) / rad
        w = norm(0.75 * u + 0.55 * norm(fuera) + rs.normal(0, 0.42, 3) + np.array([0, 0, 0.05 - 0.34 * rs.rand()]))
        tipo = t["tipo"][rs.randint(len(t["tipo"]))]
        size = F[tipo]["size"][0] * rs.uniform(0.78, 1.18) * (1.25 if basto else 1.0)
        nrm = norm(np.cross(w, norm(rs.normal(0, 1, 3)))); 
        c = p + w * size * 0.46
        C.append(c); NC.append(nrm); UP.append(w); SZ.append(size); CE.append(F[tipo]["uv"])
        o = (c - copa) / rad
        NS.append(0.75 * norm(o) + 0.25 * w + np.array([0, 0, 0.25]))
        hrel = float(np.clip(0.5 + 0.5 * o[2], 0, 1)); hondo = float(np.clip(np.linalg.norm(o), 0, 1.1))
        sombra = (0.34 + 0.36 * hrel) * (0.55 + 0.45 * hondo)                              # dusk: the inside and the belly of a crown are dark
        L = luz_en(c, meta.lights)
        L = L / (1 + 0.35 * L.max())                                                       # the leaves near a lamp do not burn out
        TI.append(np.clip(sombra * rs.uniform(0.82, 1.18) + 0.42 * L, 0, 1.0) * np.array([rs.uniform(0.92, 1.08), 1.0, rs.uniform(0.86, 1.08)]))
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
    for (x, d, g, n, h) in ((13.4, 38.6, 0.0, 9, 3.0), (21.6, 36.2, 1.6, 8, 2.7), (-18.8, 36.4, 0.0, 8, 2.8), (20.8, 31.2, PLAZA_H, 7, 2.5)):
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
