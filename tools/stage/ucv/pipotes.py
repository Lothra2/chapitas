"""The oil drums ("pipotes") of the UCV stage and the radio of the bench.

Where other streets have a parked car, the students of petroleum piled the empty drums of the crude oil lab like the cans of a fair: three
below, two on them and one on top.  Another one, on the sidewalk, is the trash bin.  A cap that hits any of them in the air is a double.

Every drum is its own node with its pivot at its foot, so the game can rock it.  Its lightmap is the one of the drum at rest.
"""
import cfg
from cfg import *
import math
import numpy as np
import kit as K
from kit import M

AZUL_P, BLANCO_P, AMA_P, ROJO_P, VERDE_P = (0.022, 0.11, 0.40), (0.80, 0.79, 0.74), (0.80, 0.47, 0.03), (0.50, 0.045, 0.022), (0.05, 0.24, 0.10)
OXIDO = np.array([0.17, 0.062, 0.022])
POLVO = np.array([0.34, 0.29, 0.21])

# number, x, d, height of its foot, turn, paint, paint of the middle band, seed, what is written on it: (sign, height, width, angle)
SUR = -math.pi / 2                                      # the side that looks at the batter
Q1, Q2 = 0.881, 1.762                                   # the feet of the second and the third floor
PILA = [
    dict(n=1, x=-2.552, d=16.63, h=0.0, pinta=AMA_P, cinta=AMA_P, s=8, letras=(("pip_liviano", 0.445, 0.50, SUR + 0.13),)),
    dict(n=2, x=-1.936, d=16.60, h=0.0, pinta=ROJO_P, cinta=ROJO_P, s=14, letras=(("pip_mediano", 0.445, 0.50, SUR + 0.03),)),
    dict(n=3, x=-1.320, d=16.64, h=0.0, pinta=AZUL_P, cinta=BLANCO_P, s=3, letras=(("pip_pesado", 0.445, 0.50, SUR + 0.10),)),
    dict(n=4, x=-2.240, d=16.62, h=Q1, pinta=AZUL_P, cinta=BLANCO_P, s=17, letras=(("pip_crudo", 0.445, 0.50, SUR + 0.06),)),
    dict(n=5, x=-1.622, d=16.61, h=Q1, pinta=AMA_P, cinta=AMA_P, s=26, letras=(("pip_fumar", 0.445, 0.50, SUR + 0.12),)),
    dict(n=6, x=-1.934, d=16.62, h=Q2, pinta=ROJO_P, cinta=ROJO_P, s=21, letras=(("pip_doble", 0.455, 0.60, SUR + 0.09),), casco=True),
    dict(n=7, x=3.49, d=25.62, h=CURB_H, pinta=VERDE_P, cinta=VERDE_P, s=30, letras=(("pip_basura", 0.46, 0.56, SUR - 0.42),), abierto=True),
]


def tambor(mb, meta, R, t):
    r, H = PIPOTE["r"], PIPOTE["h"]
    rs = np.random.RandomState(t["s"])
    node = "pipote_%d" % t["n"]
    c = np.array([t["x"], t["d"], t["h"]], float)
    NA = 26
    # profile: chimes at both ends, two rolling hoops
    prof = np.array([(r - 0.014, 0.0), (r + 0.004, 0.006), (r + 0.004, 0.022), (r - 0.005, 0.032), (r - 0.005, 0.150), (r - 0.005, 0.284), (r + 0.011, 0.304), (r - 0.005, 0.324),
                     (r - 0.005, 0.445), (r - 0.005, 0.566), (r + 0.011, 0.586), (r - 0.005, 0.606), (r - 0.005, 0.730), (r - 0.005, 0.848), (r + 0.004, 0.858), (r + 0.004, 0.876),
                     (r - 0.004, H), (r - 0.010, 0.866)])
    a0 = SUR + math.pi + t.get("gira", 0.0)                       # the seam looks away from the plate
    an = np.linspace(a0, a0 + 2 * math.pi, NA + 1)
    seg = np.concatenate([[0], np.cumsum(np.hypot(np.diff(prof[:, 0]), np.diff(prof[:, 1])))])
    m = len(prof)
    # dents: nobody handles an empty drum with care
    golpes = [(rs.uniform(0, 2 * math.pi), rs.uniform(0.10, 0.80), rs.uniform(0.010, 0.026), rs.uniform(0.25, 0.5), rs.uniform(0.07, 0.16)) for _ in range(4)]

    def abolla(a, h):
        q = np.zeros(np.broadcast(a, h).shape)
        for ga, gh, k, wa, wh in golpes:
            da = (a - ga + math.pi) % (2 * math.pi) - math.pi
            q = q - k * np.exp(-(da / wa) ** 2 - ((h - gh) / wh) ** 2)
        return q

    A, HH = np.meshgrid(an, prof[:, 1])
    RR = prof[:, 0][:, None] + abolla(A, HH)
    P = np.stack([c[0] + RR * np.cos(A), c[1] + RR * np.sin(A), c[2] + HH], -1)
    st = np.stack([(A - a0) * r, np.repeat(seg[:, None], NA + 1, 1)], -1)
    # paint: the band between the hoops may be of another colour; rust on what rubs, dust at the foot
    base = np.where(((prof[:, 1] > 0.310) & (prof[:, 1] < 0.580))[:, None], np.array(t["cinta"]), np.array(t["pinta"]))
    f1, f2, f3 = rs.uniform(0, 6.28, 3)
    mancha = 0.5 + 0.25 * np.sin(A * 2 + f1 + HH * 5) + 0.25 * np.sin(A * 5 + f2 - HH * 11 + np.sin(A * 3 + f3))
    roce = np.clip((prof[:, 0] - r) / 0.011, 0, 1)[:, None] * 0.75 + np.clip(1 - HH / 0.09, 0, 1) * 0.7 + np.clip((HH - 0.80) / 0.08, 0, 1) * 0.35
    ox = np.clip(roce * (0.25 + 1.0 * mancha) + np.clip((mancha - 0.80) * 3.0, 0, 1) * 0.5, 0, 0.92)[..., None]
    pv = (np.clip(1 - HH / 0.30, 0, 1) * 0.40)[..., None]
    C = base[:, None, :] * (0.86 + 0.20 * mancha)[..., None]
    C = C * (1 - ox) + OXIDO * ox
    C = C * (1 - pv) + POLVO * pv
    M(mb, "metal_pintado", node=node, lm=lm_for(t["d"]), nolm=False, dens=1.1, col=(1, 1, 1))
    ch = mb.new_chart()
    K.patch(mb, P, uv=st * 1.0, st=st, col=C, chart=ch)
    # ---- the lid and its two plugs, or the open mouth of the trash bin
    if t.get("abierto"):
        M(mb, "negro", node=node, nolm=True, col=(1, 1, 1))
        K.disc(mb, c + [0, 0, 0.80], 0.0, r - 0.006, n=NA)
        K.band(mb, (c[0], c[1], c[2]), r - 0.010, 0.80, 0.868, n=NA, out=False)
        M(mb, "tela", col=(0.80, 0.80, 0.76))                          # what sticks out: a cup, paper
        for k in range(5):
            a, q = rs.uniform(0, 6.28), rs.uniform(0.02, 0.17)
            o = c + [q * math.cos(a), q * math.sin(a), 0.80]
            e = np.array([math.cos(a + 1), math.sin(a + 1), 0.3]) * rs.uniform(0.06, 0.10); u = np.array([rs.normal(0, 0.05), rs.normal(0, 0.05), rs.uniform(0.06, 0.13)])
            col = [(0.82, 0.80, 0.74), (0.62, 0.50, 0.32), (0.75, 0.10, 0.06)][rs.randint(3)]
            K.fquad(mb, o - e, o + e, o + e + u, o - e + u, (0, -1, 0), col=col)
    else:
        lid = np.array(t["pinta"]) * 0.72 + POLVO * 0.22
        M(mb, "metal_pintado", nolm=False, dens=1.0, col=lid)
        K.disc(mb, c + [0, 0, 0.866], 0.0, r - 0.010, n=NA)
        mb.set(col=tuple(np.array([0.30, 0.29, 0.27])), dens=0.8)
        for a, q, rr in ((0.6, 0.20, 0.034), (0.6 + math.pi, 0.20, 0.018)):
            o = c + [q * math.cos(a), q * math.sin(a), 0.0]
            mb.cyl(o + [0, 0, 0.866], o + [0, 0, 0.882], rr, rr * 0.9, n=8, caps=(False, True))
    # ---- what is painted on it: it follows the hoops and the dents
    for name, hc, w, ac in t.get("letras", ()):
        if not R or name not in R:
            continue
        g = R[name]; u0, v0, u1, v1 = g["uv"]
        hh = w * g["size"][1] / g["size"][0]
        da = w / r
        aa = np.linspace(ac - da / 2, ac + da / 2, 13)
        hs = np.array(sorted({hc - hh / 2, hc + hh / 2} | {float(q) for q in prof[:, 1] if hc - hh / 2 < q < hc + hh / 2} | set(np.linspace(hc - hh / 2, hc + hh / 2, 4))))
        AA, HS = np.meshgrid(aa, hs)
        rd = np.interp(hs, prof[1:-2, 1], prof[1:-2, 0])[:, None] + abolla(AA, HS) + 0.0035
        PP = np.stack([c[0] + rd * np.cos(AA), c[1] + rd * np.sin(AA), c[2] + HS], -1)
        UV = np.stack([u0 + (u1 - u0) * (AA - aa[0]) / da, v0 + (v1 - v0) * (HS - hs[0]) / hh], -1)
        rel = (AA - a0) % (2 * math.pi)
        ST = np.stack([rel * r, np.repeat(np.interp(hs, prof[:-1, 1], seg[:-1])[:, None], len(aa), 1)], -1)
        M(mb, "rotulos", node=node, lm=mb.charts[ch].lm, nolm=False)
        T = K.grid_tris(len(hs), len(aa))
        mb.raw(PP.reshape(-1, 3), T, UV.reshape(-1, 2), ST.reshape(-1, 2), ch, (1, 1, 1, 1), borrow=True)
    if t.get("casco"):
        import props
        props.casco(mb, (c[0] + 0.05, c[1] - 0.05, c[2] + 0.866), 0.5, (0.86, 0.80, 0.70), node=node, lm=lm_for(t["d"]))
    meta.parent_pivots[node] = tuple(c)
    # the box of a round drum: a square of the same area
    k = r * 0.90
    meta.box((c[0] - k, c[1] - k, c[2]), (c[0] + k, c[1] + k, c[2] + H), "prop", node)
    meta.mark(node, (c[0], c[1], c[2] + H / 2), r=0.5, premio="doble", solido=True, note="a cap that hits this drum before touching anything else is a double")


def radio(mb, meta, x, d, h, yaw, lm):
    """A big portable radio, no brand: two speakers, the deck, the handle and the aerial.  The music of the street comes out of here."""
    F = K.trans(x, d, h) @ K.rot_z(yaw)                                # its front looks toward +x of this frame
    w, hh, t = 0.50, 0.215, 0.135
    with K.xf(mb, F):
        M(mb, "metal_pintado", node="mobiliario", lm=lm, nolm=False, dens=2.0, col=(0.062, 0.064, 0.070))
        mb.box((-t / 2, -w / 2, 0.012), (t / 2, w / 2, hh), faces="xXyYZ", one_chart=True)
        xf = t / 2 + 0.0015
        for sd in (-1, 1):                                              # speakers: silver ring, grille, cone
            for rr, col, e in ((0.086, (0.50, 0.51, 0.53), 0.0), (0.077, (0.022, 0.022, 0.025), 0.0010), (0.030, (0.10, 0.10, 0.11), 0.0020)):
                an = np.linspace(0, 2 * math.pi, 17)[:-1]
                Q = [(xf + e, sd * 0.155 + rr * math.cos(a), 0.105 + rr * math.sin(a)) for a in an]
                K.face(mb, Q, (1, 0, 0), col=col)
        for (a0, a1, b0, b1, col) in ((-0.060, 0.060, 0.030, 0.105, (0.33, 0.34, 0.36)), (-0.045, 0.045, 0.045, 0.092, (0.03, 0.034, 0.04)), (-0.060, 0.060, 0.118, 0.140, (0.62, 0.60, 0.50)),
                                      (-0.060, 0.060, 0.150, 0.156, (0.55, 0.06, 0.04)), (-0.235, 0.235, 0.196, 0.206, (0.50, 0.51, 0.53))):
            K.fquad(mb, (xf + 0.001, a0, b0), (xf + 0.001, a1, b0), (xf + 0.001, a1, b1), (xf + 0.001, a0, b1), (1, 0, 0), col=col)
        mb.set(col=(0.30, 0.31, 0.33))
        for k in range(5):                                              # the keys on top
            K.slab(mb, (-0.005, -0.055 + 0.024 * k, hh), (0.022, -0.037 + 0.024 * k, hh + 0.010), faces="xXyYZ")
        mb.set(col=(0.05, 0.05, 0.055))
        mb.tube([(-0.02, -0.215, hh - 0.01), (-0.02, -0.215, hh + 0.060), (-0.02, 0.215, hh + 0.060), (-0.02, 0.215, hh - 0.01)], 0.011, n=6)
        M(mb, "cromo", nolm=True, col=(1, 1, 1))
        mb.tube([(-0.045, 0.21, hh), (-0.10, 0.40, hh + 0.42)], 0.0028, n=4)
        mb.set(nolm=False)
    meta.mark("radio", (x, d, h + 0.12), note="the music of the street comes out of here")


def build(mb, meta):
    p = os.path.join(WORK, "rotulos.json")
    R = load_json(p)["rects"] if os.path.exists(p) else None
    for t in PILA:
        tambor(mb, meta, R, t)
    x, d, _ = meta.spots[1]
    radio(mb, meta, -FACADE + 0.17, d + 0.57, CURB_H + 0.385, math.radians(-14), lm_for(d))
    mb.set(nolm=False)
