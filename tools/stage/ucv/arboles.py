"""Trees of the UCV stage: an old saman whose umbrella dapples the street, an araguaney in full bloom, a mango, a pink apamate behind the
end of the street and the trees of the lawns to the south.

Each tree is grown: trunk, limbs, branches that climb to the roof of the crown, and sprays of leaves (cards whose twig starts on the
branch) along the last ones.  Wood is lightmapped (node `arboles`, it joins the static node); the sprays are nodes `follaje*`: the game
sways them and lights them with the sun and the probes, they carry normals that point out of their crown, and the shade that a crown
throws on itself is painted in their vertex colours.
"""
import cfg
from cfg import *
import math
import numpy as np
import kit as K
from kit import M

AMARILLA = (0.95, 0.56, 0.018)                          # araguaney
ROSADA = (0.80, 0.30, 0.47)                             # apamate
# x, d, height, radius of the crown; cae = how much the roof of the crown falls toward its rim; capa = thickness of the leafy layer;
# horqueta = height of the fork; ramas = limbs; hojas = sprays; tam = metres of a spray; piso = ground
ARBOLES = [
    dict(n="saman", x=-16.0, d=26.0, h=10.6, r=9.6, cae=0.24, capa=1.5, horqueta=2.5, ramas=8, hojas=1500, tam=1.55, r0=0.56, e0=(34, 54), nodo="follaje", tipo=("ramo_saman",), s=11, hijas=6, nietas=2, dens=0.3),
    dict(n="araguaney", x=-10.5, d=-10.5, h=7.4, r=3.6, cae=0.42, capa=2.2, horqueta=2.1, ramas=6, hojas=330, tam=1.15, r0=0.21, e0=(48, 70), nodo="follaje_sur", tipo=("flor",), tinte=AMARILLA, s=5, hijas=4, nietas=1,
         piso=PLAZA_H, alcorque=True, dens=0.3),
    dict(n="mango", x=12.0, d=-14.5, h=7.0, r=3.9, cae=0.50, capa=2.8, horqueta=1.9, ramas=6, hojas=430, tam=1.20, r0=0.27, e0=(40, 66), nodo="follaje_sur", tipo=("ramo_mango",), s=23, hijas=5, nietas=1,
         piso=PLAZA_H, alcorque=True, cuelga=0.35, dens=0.3),
    dict(n="apamate", x=-8.8, d=63.5, h=12.6, r=4.8, cae=0.42, capa=2.6, horqueta=4.6, ramas=6, hojas=360, tam=1.45, r0=0.26, e0=(50, 72), nodo="follaje_norte", tipo=("flor",), tinte=ROSADA, s=31, hijas=5, nietas=1, piso=0.15),
    dict(n="patio", x=7.0, d=64.5, h=6.9, r=4.2, cae=0.40, capa=2.4, horqueta=2.0, ramas=6, hojas=360, tam=1.40, r0=0.26, e0=(40, 62), nodo="follaje_norte", tipo=("ramo_saman", "ramo_mango"), s=37, hijas=5, nietas=1, piso=0.15),
    dict(n="sur_1", x=8.2, d=-26.0, h=8.8, r=5.2, cae=0.34, capa=2.2, horqueta=2.3, ramas=6, hojas=430, tam=1.55, r0=0.30, e0=(40, 60), nodo="follaje_sur", tipo=("ramo_saman",), s=43, hijas=5, nietas=1, piso=PLAZA_H),
    dict(n="sur_2", x=-7.4, d=-27.5, h=8.0, r=4.6, cae=0.48, capa=3.0, horqueta=2.0, ramas=6, hojas=380, tam=1.45, r0=0.30, e0=(42, 64), nodo="follaje_sur", tipo=("ramo_mango",), s=47, hijas=5, nietas=1, piso=PLAZA_H, cuelga=0.3),
    dict(n="sur_3", x=-18.4, d=-25.0, h=9.4, r=5.6, cae=0.30, capa=2.0, horqueta=2.5, ramas=6, hojas=430, tam=1.60, r0=0.34, e0=(38, 58), nodo="follaje_sur", tipo=("ramo_saman",), s=53, hijas=5, nietas=1, piso=PLAZA_H),
    dict(n="sur_4", x=18.8, d=-31.0, h=8.4, r=5.0, cae=0.46, capa=3.0, horqueta=2.2, ramas=5, hojas=330, tam=1.60, r0=0.30, e0=(42, 62), nodo="follaje_sur", tipo=("ramo_mango", "ramo_saman"), s=59, hijas=4, nietas=1, piso=PLAZA_H),
    dict(n="sur_5", x=-2.6, d=-44.0, h=7.2, r=4.4, cae=0.40, capa=2.2, horqueta=2.0, ramas=5, hojas=250, tam=1.75, r0=0.26, e0=(42, 62), nodo="follaje_sur", tipo=("ramo_saman",), s=61, hijas=4, nietas=1, piso=PLAZA_H),
]


def sombras():
    """Where the trees that the shadow map does not reach throw their shade on the lawns: x, d, radius."""
    return [(t["x"] + 1.09 * 0.62 * t["h"], t["d"] + 0.36 * 0.62 * t["h"], t["r"] * 0.95) for t in ARBOLES if t["d"] < -18.5]


def norm(v):
    return v / max(1e-9, float(np.linalg.norm(v)))


def gajo(rs, p, az, el0, el1, L, n, tuerce=0.16, onda=0.12):
    """Polyline of a limb: it leaves at elevation el0 and ends near el1, wandering sideways."""
    P = [np.asarray(p, float)]
    f, w = rs.uniform(0, 6.28), rs.uniform(2.6, 4.4)
    for i in range(n):
        q = (i + 0.5) / n
        az += rs.normal(0, tuerce)
        el = el0 + (el1 - el0) * q ** 0.8 + onda * math.sin(f + w * q * 2.0)
        P.append(P[-1] + np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]) * L / n)
    return np.array(P), az


def arbol(mb, meta, F, t, detail=1):
    import veg as VG
    rs = np.random.RandomState(t["s"])
    g = t.get("piso", 0.0)
    basto = "sur_" in t["n"] or t["n"] in ("patio", "apamate")
    base = np.array([t["x"], t["d"], g - 0.12])
    eje = base[:2]

    def techo(p):
        """Roof of the crown over the point p."""
        q = min(1.2, float(np.hypot(*(p[:2] - eje))) / t["r"])
        return g + t["h"] * (1 - t["cae"] * q * q)

    # ---- trunk: flared foot, a slight S
    n = 6
    f1, f2 = rs.uniform(0, 6.28, 2)
    ht = t["horqueta"]
    P = np.array([base + np.array([0.10 * math.sin(f1 + 3.6 * q) * q, 0.09 * math.sin(f2 + 4.0 * q) * q, (ht + 0.12) * q]) for q in np.linspace(0, 1, n + 1)])
    rr = t["r0"] * np.array([1.60, 1.16, 1.02, 0.96, 0.94, 0.98, 1.06])
    M(mb, "corteza", node="arboles", lm=1, nolm=False, dens=t.get("dens", 0.10), col=(0.95, 0.93, 0.88))
    VG.limb(mb, P, rr, n=8 if basto else 12)
    # ---- limbs: they fan out at the fork and rise to the leafy layer
    nl = t["ramas"]
    a0 = rs.uniform(0, 6.28)
    finas = []
    lados = 5 if basto else (8 if t["r"] > 6 else 6)
    ns = 7
    for k in range(nl):
        a = a0 + 2 * math.pi * k / nl + rs.uniform(-0.22, 0.22)
        L = t["r"] * rs.uniform(0.86, 1.02)
        e0 = math.radians(rs.uniform(*t["e0"])); e1 = math.radians(rs.uniform(4, 20))
        Q, az = gajo(rs, P[-1] - [0, 0, 0.14], a, e0, e1, L * 1.12, ns)
        alza = (techo(Q[-1]) - t["capa"] * rs.uniform(0.45, 0.85) - Q[-1][2]) / ns
        Q[:, 2] += alza * np.arange(ns + 1)
        ra = t["r0"] * rs.uniform(0.44, 0.56)
        VG.limb(mb, Q, ra * np.linspace(1, 0.22, ns + 1) ** 0.9, n=4 if basto else lados)
        lado = 1 if rs.rand() < 0.5 else -1
        puntos = np.linspace(0.30, 1.0, t["hijas"])
        for i, q in enumerate(puntos):
            lado = -lado
            s = q * ns; j = min(ns - 1, int(s)); p = Q[j] + (Q[j + 1] - Q[j]) * (s - j)
            u = Q[j + 1] - Q[j]; au = math.atan2(u[1], u[0])
            for m in range(2 if q > 0.55 else 1):
                ab = au + (lado if m == 0 else -lado) * (rs.uniform(0.60, 1.10) if q < 0.95 else rs.uniform(0.25, 0.5))
                LL = t["r"] * rs.uniform(0.30, 0.42) * (1.10 - 0.25 * q)
                R, ab1 = gajo(rs, p, ab, math.radians(rs.uniform(24, 52)), math.radians(rs.uniform(-4, 18)), LL, 4, 0.24, 0.18)
                al = (techo(R[-1]) - t["capa"] * rs.uniform(0.10, 0.70) - R[-1][2]) / 4
                R[:, 2] += al * np.arange(5)
                if basto:                                                   # far trees: two stretches are enough
                    VG.limb(mb, R[[0, 2, 4]], np.array([ra * 0.30, ra * 0.17, 0.018]), n=3)
                else:
                    VG.limb(mb, R, np.linspace(ra * 0.30, 0.018, 5), n=4)
                finas.append((R, LL))
                for w in range(t["nietas"]):                                # twigs that fill the gaps of the roof
                    i2 = 2 + (w % 2)
                    R2, _ = gajo(rs, R[i2], ab1 + (1 if w % 2 else -1) * rs.uniform(0.6, 1.1), math.radians(rs.uniform(15, 45)), 0.1, LL * 0.55, 3, 0.2, 0.1)
                    al = (techo(R2[-1]) - t["capa"] * rs.uniform(0.0, 0.5) - R2[-1][2]) / 3
                    R2[:, 2] += al * np.arange(4)
                    if not basto:
                        VG.limb(mb, R2[[0, 2, 3]], np.array([ra * 0.14, 0.022, 0.012]), n=3)
                    finas.append((R2, LL * 0.6))
    if F is None:
        return
    # ---- sprays: they leave the branch to both sides, a little up
    C, NC, NS, SZ, TI, CE, UP = [], [], [], [], [], [], []
    pes = np.array([l for _, l in finas]); pes = pes / pes.sum()
    por = np.maximum(2, np.round(pes * t["hojas"] * detail)).astype(int)
    tinte = np.asarray(t.get("tinte", (1, 1, 1)), float)
    cuelga = t.get("cuelga", 0.0)
    for (R, LL), m in zip(finas, por):
        s1 = 1
        for i in range(m):
            q = 0.16 + 0.84 * (i + rs.uniform(0.2, 0.9)) / m
            s1 = -s1
            s = q * (len(R) - 1); j = min(len(R) - 2, int(s)); p = R[j] + (R[j + 1] - R[j]) * (s - j)
            u = norm(R[j + 1] - R[j])
            lat = norm(np.cross(u, [0, 0, 1.0])) * s1
            ab = rs.uniform(0.45, 1.25) if q < 0.92 else rs.uniform(0.0, 0.5)
            w = norm(u * math.cos(ab) + lat * math.sin(ab) + np.array([0, 0, rs.normal(0.16, 0.26) - cuelga]) + rs.normal(0, 0.10, 3))
            tipo = t["tipo"][rs.randint(len(t["tipo"]))]
            size = t["tam"] * rs.uniform(0.74, 1.2)
            # the card lies in the plane of the spray: mostly flat like the real ones, never exactly edge on to the street
            plano = norm(np.array([rs.normal(0, 0.60), rs.normal(0, 0.60) - 0.45, 1.0]))
            nrm = norm(plano - w * float(plano @ w))
            c = p + w * size * 0.47
            hondo = float((techo(c) - c[2]) / (t["capa"] * 1.5))                                       # 0 on the roof, 1 under the leafy layer
            if hondo > 1.12:                                                                           # a lone spray hanging from a low twig looks cut out
                continue
            hondo = min(1.0, max(0.0, hondo))
            fuera = np.append((c[:2] - eje) / t["r"], 0.0)
            C.append(c); NC.append(nrm); UP.append(w); SZ.append(size); CE.append(F[tipo]["uv"])
            NS.append(fuera * 0.85 + np.array([0, 0, 0.75 - 0.35 * hondo]) + rs.normal(0, 0.10, 3))
            TI.append(np.clip((1.0 - 0.50 * hondo) * rs.uniform(0.84, 1.10) * tinte * np.array([rs.uniform(0.90, 1.04), 1.0, rs.uniform(0.86, 1.06)]), 0, 1))
    mb.set(node=t["nodo"], mat="follaje", nolm=True, col=(1, 1, 1))
    n = len(C)
    VG.add_cards(mb, np.array(C), np.array(NC), np.array(NS), np.array(SZ), np.array(CE), np.array(TI), up=np.array(UP), flip=rs.rand(n) < 0.5)
    mb.set(nolm=False)


def suelo(mb, rs, F, tipo, puntos, tam, tinte=(1, 1, 1)):
    """Fallen leaves or petals: cards that lie a centimetre over the ground.  puntos = [(x, d, h)]."""
    n = len(puntos)
    if not n:
        return
    import veg as VG
    mb.set(node="matas", mat="follaje", nolm=True, col=(1, 1, 1))
    C = np.array(puntos, float); C[:, 2] += 0.012 + 0.004 * (np.arange(n) % 5)
    a = rs.uniform(0, 6.28, n)
    VG.add_cards(mb, C, np.tile([0, 0, 1.0], (n, 1)), np.tile([0, 0, 1.0], (n, 1)), tam * rs.uniform(0.7, 1.25, n), np.array(F[tipo]["uv"]),
                 np.clip(np.asarray(tinte) * rs.uniform(0.75, 1.0, (n, 1)), 0, 1), up=np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1))
    mb.set(nolm=False)


BORDE = 0.43                                                                # height of the ring: that of a chair


def alcorque(mb, meta, t, i):
    """The ring of concrete around the foot, as around every tree of a plaza: people sit on it."""
    g = t["piso"]
    M(mb, "concreto", node="arboles", lm=1, nolm=False, dens=0.35, col=(0.96, 0.95, 0.92))
    K.band(mb, (t["x"], t["d"], 0), 1.25, g, g + BORDE, n=18)
    K.disc(mb, (t["x"], t["d"], g + BORDE), 1.05, 1.25, n=18)
    K.band(mb, (t["x"], t["d"], 0), 1.05, g + BORDE - 0.08, g + BORDE, n=18, out=False)
    M(mb, "tierra", col=(1, 1, 1))
    K.disc(mb, (t["x"], t["d"], g + BORDE - 0.08), 0.0, 1.05, n=18)
    meta.box((t["x"] - 1.1, t["d"] - 1.1, 0.0), (t["x"] + 1.1, t["d"] + 1.1, g + BORDE), "wall", "alcorque_%d" % i)


def build(mb, meta, F, detail=1):
    import build as BD
    rs = np.random.RandomState(1984)
    i = 0
    for t in ARBOLES:
        t = dict(t)
        t.setdefault("piso", float(BD.lawn_h(t["x"], t["d"])))
        arbol(mb, meta, F, t, detail)
        if t.get("alcorque"):
            alcorque(mb, meta, t, i)
            meta.box((t["x"] - 0.3, t["d"] - 0.3, 0.0), (t["x"] + 0.3, t["d"] + 0.3, t["piso"] + t["horqueta"]), "pole", "arbol_%d" % i)
            i += 1
        if t["n"] == "saman":
            meta.box((t["x"] - 0.6, t["d"] - 0.6, 0.0), (t["x"] + 0.6, t["d"] + 0.6, 3.0), "pole", "saman")
            meta.mark("saman", (t["x"], t["d"], t["h"] - 1.5), r=t["r"])
    if F is None:
        return
    # ---- what the trees dropped: petals on the plaza and in the ring, leaves on the grass, on the walkway and along the curb
    ar, sm = ARBOLES[1], ARBOLES[0]
    P = []
    for k in range(46):
        a = rs.uniform(0, 6.28); r = 0.3 + abs(rs.normal(0, 1.0)) * 2.0
        x, d = ar["x"] + 0.5 + r * math.cos(a), ar["d"] + 0.2 + r * math.sin(a)
        rc = math.hypot(x - ar["x"], d - ar["d"])
        if d > -6.5 or 0.55 < rc < 2.0:                                                             # not across the rim of the ring
            continue
        P.append((x, d, PLAZA_H + (BORDE - 0.08 if rc < 1.0 else 0.0)))
    suelo(mb, rs, F, "petalos", P, 1.35, AMARILLA)
    P = []
    for k in range(80):
        a = rs.uniform(0, 6.28); r = sm["r"] * math.sqrt(rs.uniform(0.02, 1.0))
        x, d = sm["x"] + r * math.cos(a), sm["d"] + r * math.sin(a)
        if x > -9.6 or d > 35:
            continue
        P.append((x, d, float(BD.lawn_h(x, d)) + 0.02))
    suelo(mb, rs, F, "hojarasca", P, 1.5, (0.95, 0.90, 0.78))
    P = [(rs.uniform(-8.2, -7.0), rs.uniform(16, 34), CURB_H) for _ in range(14)]
    suelo(mb, rs, F, "hojarasca", P, 1.0, (0.95, 0.90, 0.78))
    P = [(-2.62 + rs.uniform(-0.05, 0.10), rs.uniform(18.5, 35), 0.0) for _ in range(16)] + [(2.60, rs.uniform(24, 35), 0.0) for _ in range(6)]
    suelo(mb, rs, F, "hojarasca", P, 0.62, (0.95, 0.90, 0.78))
    P = [(-8.8 + rs.normal(0, 2.4), rs.uniform(53.9, 57.2), COR["floor"]) for _ in range(6)]
    suelo(mb, rs, F, "petalos", P, 1.0, ROSADA)
