"""Vegetation of the UCV stage: royal palms, the clipped hedge of the walkway, the shrubs of the island and small plants (the trees are
in arboles.py).

Leaves are cards of the foliage atlas without lightmap: the game sways them and lights them with the sun and the probes.  Every card
carries a shading normal that leans toward "out of the plant", so a plant shades as one volume: bright on the side of the sun, dark
below.  Trunks are lightmapped (node `arboles`).  Small plants and the leaves of the hedge are node `matas`.
"""
import cfg
from cfg import *
import math
import numpy as np
import kit as K
from kit import M

# royal palms: x, d, height of the top of the trunk.  The row west of the walkway throws its shade across the street; the far
# ones are placed where the batter (north) and the pitcher (south) see their crowns against the mountain or the sky.
PALMS = [(-9.8, 3.0, 12.4), (-9.8, 10.2, 13.4), (-9.8, 17.4, 12.8),
         (-10.7, 52.9, 8.6), (3.7, 66.5, 10.2), (1.2, 70.0, 8.7), (9.8, 67.5, 12.6), (-16.4, 50.5, 11.2), (16.6, 55.0, 10.8),
         (-20.0, 6.0, 12.0), (-3.6, -76.0, 10.6), (10.4, -74.0, 11.4), (-11.0, -78.0, 10.0), (18.5, -70.0, 11.8), (-19.0, -72.0, 11.0)]


def _cells():
    p = os.path.join(WORK, "follaje.json")
    return load_json(p)["cells"] if os.path.exists(p) else None


def add_cards(mb, C, NC, NS, size, cell, tint, roll=None, flip=None, up=None, aspect=1.0):
    """Bulk leaf cards.  C centres (n, 3), NC card normals, NS shading normals, size (n,) metres across, cell uv rect(s),
    tint (n, 3).  Each card is its own piece (the game sways every piece around its lowest edge)."""
    n = len(C)
    C = np.asarray(C, float); NC = np.asarray(NC, float); NS = np.asarray(NS, float)
    NC = NC / np.linalg.norm(NC, axis=1, keepdims=True)
    NS = NS / np.maximum(np.linalg.norm(NS, axis=1, keepdims=True), 1e-9)
    upw = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1)) if up is None else np.asarray(up, float)
    R = np.cross(upw, NC)
    bad = np.linalg.norm(R, axis=1) < 1e-3
    R[bad] = np.cross(np.array([1.0, 0, 0]), NC[bad])
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    U = np.cross(NC, R)
    if roll is not None:
        c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
        R, U = R * c + U * s, U * c - R * s
    hw = (np.asarray(size, float) / 2)[:, None]
    hh = hw * aspect
    P = np.stack([C - R * hw - U * hh, C + R * hw - U * hh, C + R * hw + U * hh, C - R * hw + U * hh], 1).reshape(-1, 3)
    cell = np.asarray(cell, float)
    if cell.ndim == 1:
        cell = np.tile(cell, (n, 1))
    u0, v0, u1, v1 = cell[:, 0], cell[:, 1], cell[:, 2], cell[:, 3]
    if flip is not None:
        u0, u1 = np.where(flip, u1, u0), np.where(flip, u0, u1)
    UV = np.stack([np.stack([u0, v0], 1), np.stack([u1, v0], 1), np.stack([u1, v1], 1), np.stack([u0, v1], 1)], 1).reshape(-1, 2)
    COL = np.repeat(np.concatenate([np.asarray(tint, float), np.ones((n, 1))], 1), 4, axis=0)
    T = (np.arange(n)[:, None] * 4 + np.array([[0, 1, 2, 0, 2, 3]])).reshape(-1, 3)
    g = mb.g()
    g.add(P, UV, COL, None, None, T)
    g.extras.setdefault("N", []).append(np.repeat(NS, 4, axis=0))


def add_raw(mb, P, T, UV, COL, NS):
    """Raw foliage geometry with its shading normals (palm fronds)."""
    g = mb.g()
    g.add(P, UV, COL, None, None, T)
    g.extras.setdefault("N", []).append(np.asarray(NS, float))


def limb(mb, pts, radii, n=6, col=None):
    """Tapered tube along a polyline, one lightmap chart, bark texture wrapped around."""
    pts = np.asarray(pts, float); radii = np.asarray(radii, float)
    m = len(pts)
    ang = np.linspace(0, 2 * np.pi, n + 1)
    P = np.zeros((m, n + 1, 3))
    ex = None
    for i in range(m):
        a = pts[min(i + 1, m - 1)] - pts[max(i - 1, 0)]
        a /= np.linalg.norm(a)
        if ex is None:
            t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
            ex = np.cross(t, a)
        else:
            ex = ex - a * (ex @ a)
        ex /= np.linalg.norm(ex)
        ey = np.cross(a, ex)
        P[i] = pts[i] + (np.cos(ang)[:, None] * ex + np.sin(ang)[:, None] * ey) * radii[i]
    seg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    circ = 2 * np.pi * radii.max()
    st = np.zeros((m, n + 1, 2)); st[..., 0] = (ang / (2 * np.pi) * circ)[None, :]; st[..., 1] = seg[:, None]
    uv = st * mb.uvs
    uv[..., 0] = (ang / (2 * np.pi))[None, :] * max(1.0, round(circ * mb.uvs))          # whole repeats around: no seam
    c = pts.mean(0)
    hint = None
    K.patch(mb, P, uv=uv, st=st, col=col, hint=hint)                  # front = outward (ring x axis)


def palm(mb, rs, F, x, d, h, g=0.2, nf=17):
    """Royal palm: pale ringed trunk with a slight belly, green crownshaft, a round head of arching feathery fronds."""
    lejos = d < -60
    M(mb, "palma", node="arboles", lm=1, nolm=False, dens=0.12 if lejos else 0.22, col=(1, 1, 1))
    hs = np.array([0.0, 0.25, 0.7, 1.6, 0.30 * h, 0.55 * h, 0.8 * h, h - 1.5])
    rr = np.interp(hs, [0.0, 0.25, 0.7, 1.6, 0.45 * h, h - 1.5], [0.40, 0.33, 0.275, 0.25, 0.275, 0.19])
    lean = rs.uniform(-0.25, 0.25, 2)
    pts = np.stack([x + lean[0] * (hs / h) ** 2, d + lean[1] * (hs / h) ** 2, g + hs], 1)
    limb(mb, pts, rr, n=8 if lejos else 14)
    top = pts[-1]
    # crownshaft: smooth bright green column where the fronds clasp the trunk
    limb(mb, [top, top + [0, 0, 0.12], top + [0, 0, 0.5], top + [0, 0, 1.15], top + [0, 0, 1.5]], [0.19, 0.225, 0.225, 0.17, 0.09], n=8 if lejos else 12, col=(0.46, 0.88, 0.22))
    base = top + np.array([0, 0, 1.36])
    if F is None:
        return
    cell = F["palma"]["uv"]
    mb.set(node="follaje_sur" if d < 0 else ("follaje_norte" if d > 40 else "follaje"), mat="follaje", nolm=True)
    ns = 5 if lejos else 7
    a0 = rs.uniform(0, 2 * math.pi)
    Pall, Tall, UVall, Call, Nall = [], [], [], [], []
    nv = 0
    for k in range(nf):
        a = a0 + k * 2.399963 + rs.normal(0, 0.08)
        age = (k + 0.5) / nf                                            # 0 = young, upright; 1 = old, hanging
        e0 = math.radians(80 - 92 * age + rs.normal(0, 5))
        Lf = rs.uniform(3.2, 3.9) * (0.80 + 0.20 * math.sin(math.pi * age))
        bend = math.radians(66 + 44 * age)                              # how much the rachis bows over its length
        hd = np.array([math.cos(a), math.sin(a), 0.0])
        p = base.copy(); pts_f = []; tans = []
        for i in range(ns):
            t = i / (ns - 1)
            e = e0 - bend * t ** 1.5
            tg = hd * math.cos(e) + np.array([0, 0, math.sin(e)])
            pts_f.append(p.copy()); tans.append(tg)
            p = p + tg * Lf / (ns - 1)
        pts_f = np.array(pts_f); tans = np.array(tans)
        side = np.cross(hd, [0, 0, 1.0]); side /= np.linalg.norm(side)
        tint = np.array([1.0, 1.0, 1.0]) * rs.uniform(0.84, 1.06) * (1.0 - 0.22 * age) * np.array([1.0 + 0.25 * max(0.0, age - 0.8), 1.0, 1.0])
        # the leaflets of a royal palm stand in several planes: a broad pair of rows that droops and, near the camera, a raised one
        for capa, (ancho, sube) in enumerate(((1.0, 0.0),) if lejos else ((1.0, 0.0), (0.74, 1.0))):
            for i in range(ns):
                t = i / (ns - 1)
                upv = np.cross(side, tans[i]); upv /= np.linalg.norm(upv)
                if upv[2] < 0:
                    upv = -upv
                wdt = 0.5 * F["palma"]["size"][0] * ancho * (0.9 + 0.1 * math.sin(math.pi * t))
                droop = math.radians(20 + 30 * age + 18 * t) if not sube else -math.radians(46 - 26 * t)
                for sgn, uu in ((-1, 0.0), (0, 0.5), (1, 1.0)):
                    q = pts_f[i] + side * sgn * wdt * math.cos(droop) - upv * abs(sgn) * wdt * math.sin(droop)
                    Pall.append(q)
                    UVall.append([cell[0] + (cell[2] - cell[0]) * uu, cell[1] + (cell[3] - cell[1]) * (0.02 + 0.98 * t)])
                    Call.append(np.append(np.clip(tint * (0.86 if not sgn else 1.0) * (1.0 if sube else 0.92), 0, 1), 1.0))
                    nn = upv * math.cos(droop * 0.6) + side * sgn * math.sin(droop * 0.6) + np.array([0, 0, 0.35]) + hd * 0.25
                    Nall.append(nn / np.linalg.norm(nn))
            for i in range(ns - 1):
                for j in range(2):
                    a_, b_ = nv + i * 3 + j, nv + i * 3 + j + 1
                    c_, d_ = a_ + 3, b_ + 3
                    Tall += [[a_, b_, d_], [a_, d_, c_]]
            nv += ns * 3
    add_raw(mb, np.array(Pall), np.array(Tall), np.array(UVall), np.array(Call), np.array(Nall))


def plant(mb, rs, F, kind, p, h, tint=(1, 1, 1), n=3):
    """A small plant: crossed cards standing on p."""
    c = F[kind]
    w = h * c["size"][0] / c["size"][1]
    a0 = rs.uniform(0, math.pi)
    C, NC, NS, SZ, TI = [], [], [], [], []
    for k in range(n):
        a = a0 + k * math.pi / n + rs.uniform(-0.2, 0.2)
        nrm = np.array([math.cos(a), math.sin(a), 0.0])
        C.append(np.asarray(p, float) + [0, 0, h / 2]); NC.append(nrm); NS.append(nrm * 0.35 + np.array([0, 0, 1.0]))
        SZ.append(w * rs.uniform(0.9, 1.1)); TI.append(np.asarray(tint) * rs.uniform(0.85, 1.1))
    add_cards(mb, np.array(C), np.array(NC), np.array(NS), np.array(SZ), np.array(c["uv"]), np.array(TI), flip=rs.rand(n) < 0.5, aspect=h / w)


def _salta(rs, n=3):
    """Spends the draws of one `plant`: what is planted after it stays where the lightmaps saw it."""
    rs.uniform(0, math.pi)
    for _ in range(n):
        rs.uniform(-0.2, 0.2); rs.uniform(0.9, 1.1); rs.uniform(0.85, 1.1)
    rs.rand(n)


HEDGE = [(-3.7, 5.0), (7.2, 15.2), (18.4, 27.2), (29.6, 35.7)]            # the gaps are where people cut through to the walkway


def hedge_top(d):
    """Height of the ridge of the clipped hedge: nobody trims it dead level."""
    return 1.13 + 0.035 * math.sin(d * 1.7 + 1.3) + 0.022 * math.sin(d * 4.3 + 0.4)


def hedge(mb, rs, F):
    """Clipped hedge in the planter of the walkway: a dark body, uneven along its length and round at its ends, under a skin of small
    leaves (sprigs that stand on its surface; those of the ridge break its outline)."""
    prof = np.array([(-0.50, 0.0), (-0.55, 0.22), (-0.48, 0.40), (-0.32, 0.49), (0.0, 0.52), (0.31, 0.49), (0.48, 0.40), (0.54, 0.22), (0.49, 0.0)])
    xc, zb = -4.62, 0.56
    S1 = LM_SPLIT_D[1]

    def seccion(d, d0, d1):
        """Cross section at d: (n, 2) points x, h.  It closes like the end of a loaf."""
        e = min(d - d0, d1 - d)
        tp = math.sqrt(max(0.0, 1 - (1 - min(1.0, max(e, 0.0) / 0.55)) ** 2))
        wn = (1.0 + 0.05 * math.sin(d * 2.3 + 2.0) + 0.03 * math.sin(d * 6.1)) * (0.12 + 0.88 * tp)
        hn = (hedge_top(d) - 0.03 - zb) / 0.52 * (0.35 + 0.65 * tp)
        xo = 0.025 * math.sin(d * 1.1)
        return np.stack([xc + xo + prof[:, 0] * wn, zb + prof[:, 1] * hn], 1)

    for d0, d1 in HEDGE:
        parts = [(d0, d1)] if not (d0 < S1 < d1) else [(d0, S1), (S1, d1)]
        for a, b in parts:
            ds = np.linspace(a, b, max(2, int(math.ceil((b - a) / 0.6))) + 1)
            extra = ([a + 0.03, a + 0.12, a + 0.30] if a == d0 else []) + ([b - 0.30, b - 0.12, b - 0.03] if b == d1 else [])
            ds = np.array(sorted(list(ds) + extra))
            P = np.zeros((len(ds), len(prof), 3)); C = np.zeros((len(ds), len(prof), 3))
            for i, d in enumerate(ds):
                q = seccion(d, d0, d1)
                P[i, :, 0] = q[:, 0]; P[i, :, 1] = d; P[i, :, 2] = q[:, 1]
                tone = (0.50 + 0.40 * prof[:, 1] / 0.52) * (0.92 + 0.14 * np.sin(d * 3.1 + np.arange(len(prof)) * 1.7))
                C[i] = tone[:, None] * np.array([1.0, 1.0, 0.94])
            M(mb, "seto", node="pasillo", lm=lm_for((a + b) / 2), nolm=False, dens=0.6, col=(1, 1, 1))
            K.patch(mb, P, col=C)
    if F is None:
        return
    mb.set(node="matas", mat="follaje", nolm=True)
    C, NC, NS, SZ, TI, UP = [], [], [], [], [], []
    seg = np.concatenate([[0], np.cumsum(np.hypot(np.diff(prof[:, 0]), np.diff(prof[:, 1])))])
    for d0, d1 in HEDGE:
        for i in range(int((d1 - d0) * 17) + 16):
            d = rs.uniform(d0, d1) if i >= 16 else (d0 + abs(rs.normal(0, 0.10)) if i % 2 else d1 - abs(rs.normal(0, 0.10)))
            q = seccion(d, d0, d1); q2 = seccion(min(d + 0.05, d1), d0, d1); q1 = seccion(max(d - 0.05, d0), d0, d1)
            s = rs.uniform(0.10, 0.90) * seg[-1]                            # nothing at the foot: it hides in the planter
            f = lambda Q: np.array([np.interp(s, seg, Q[:, 0]), np.interp(s, seg, Q[:, 1])])
            p, pa, pb = f(q), f(q1), f(q2)
            ds_ = 0.03
            g = lambda Q, ss: np.array([np.interp(ss, seg, Q[:, 0]), np.interp(ss, seg, Q[:, 1])])
            tv = g(q, min(seg[-1], s + ds_)) - g(q, max(0, s - ds_))
            t1 = np.array([tv[0], 0.0, tv[1]]); t2 = np.array([pb[0] - pa[0], max(1e-3, min(d + 0.05, d1) - max(d - 0.05, d0)), pb[1] - pa[1]])
            nrm = np.cross(t1, t2); nrm /= max(1e-9, np.linalg.norm(nrm))
            if nrm @ np.array([p[0] - xc, 0.0, p[1] - zb - 0.1]) < 0:
                nrm = -nrm
            size = rs.uniform(0.22, 0.34)
            w = nrm * rs.uniform(0.45, 0.9) + np.array([0, 0, 0.55]) + rs.normal(0, 0.35, 3); w /= np.linalg.norm(w)
            pl = nrm + rs.normal(0, 0.55, 3); pl -= w * (pl @ w)
            C.append(np.array([p[0], d, p[1]]) - nrm * 0.03 + w * size * 0.42); UP.append(w); NC.append(pl); SZ.append(size)
            NS.append(nrm * 0.8 + np.array([0, 0, 0.5]) + rs.normal(0, 0.12, 3))
            alto = float(np.clip((p[1] - zb) / 0.5, 0, 1))
            TI.append(np.clip((0.55 + 0.45 * alto) * rs.uniform(0.82, 1.10) * np.array([rs.uniform(0.85, 1.05), 1.0, 0.95]), 0, 1))
    n = len(C)
    add_cards(mb, np.array(C), np.array(NC), np.array(NS), np.array(SZ), np.array(F["ramo_seto"]["uv"]), np.array(TI), up=np.array(UP), flip=rs.rand(n) < 0.5)


def arbusto(mb, rs, F, p, r, h, n=11, kind="ixora", tint=(1, 1, 1)):
    """A round shrub: sprigs that leave its foot in every direction, their flowers on the outside."""
    p = np.asarray(p, float)
    C, NC, NS, SZ, TI, UP = [], [], [], [], [], []
    for k in range(n):
        a = 2.399963 * k + rs.uniform(-0.3, 0.3); e = math.radians(12 + 78 * ((k + 0.5) / n) ** 0.9)
        u = np.array([math.cos(a) * math.cos(e) * r, math.sin(a) * math.cos(e) * r, math.sin(e) * h])
        L = float(np.linalg.norm(u)); w = u / L
        size = L * rs.uniform(1.0, 1.2)
        pl = np.array([-math.sin(a), math.cos(a), 0.0]) * rs.uniform(-0.8, 0.8) + np.array([math.cos(a), math.sin(a), 0.0]) * 0.8 + [0, 0, 0.5]; pl -= w * (pl @ w)
        C.append(p + w * size * 0.44); UP.append(w); NC.append(pl); SZ.append(size); NS.append(w + np.array([0, 0, 0.45]))
        TI.append(np.clip(np.asarray(tint) * rs.uniform(0.80, 1.05) * (0.72 + 0.28 * math.sin(e)), 0, 1))
    add_cards(mb, np.array(C), np.array(NC), np.array(NS), np.array(SZ), np.array(F[kind]["uv"]), np.array(TI), up=np.array(UP), flip=rs.rand(n) < 0.5)


def build(mb, meta, detail=1):
    import build as BD
    F = _cells()
    rs = np.random.RandomState(1958)
    import arboles
    arboles.build(mb, meta, F, detail)
    # ------------------------------------------------------------------ royal palms
    for i, (x, d, h) in enumerate(PALMS):
        if d < -60:
            g = PLAZA_H - 0.3
        elif d < -18:
            g = PLAZA_H
        elif x < -8.6 and d < 36:
            g = float(BD.lawn_h(x, d))
        elif abs(x) < 15 and 36 <= d < 58:                              # in the paved court: a small ring of soil
            g = 0.10
            M(mb, "concreto", node="arboles", lm=1, nolm=False, dens=0.35, col=(0.96, 0.95, 0.92))
            K.band(mb, (x, d, 0), 0.75, 0.0, 0.16, n=10)
            K.disc(mb, (x, d, 0.16), 0.62, 0.75, n=10)
            M(mb, "tierra", col=(1, 1, 1))
            K.disc(mb, (x, d, 0.11), 0.0, 0.62, n=10)
            meta.box((x - 0.7, d - 0.7, 0.0), (x + 0.7, d + 0.7, 0.16), "ground", "alcorque_palma")
        else:
            g = 0.15
        palm(mb, rs, F, x, d, h, g=g)
        if abs(x) < 16 and -20 < d < 58:
            meta.box((x - 0.3, d - 0.3, 0.0), (x + 0.3, d + 0.3, min(h, 8.0)), "pole", "palma_%d" % i)
    # ------------------------------------------------------------------ hedge and small plants
    hedge(mb, rs, F)
    if F is not None:
        mb.set(node="matas", mat="follaje", nolm=True)
        for sx in (1, -1):                                              # planters at both ends of the steps of the plaza
            for k in range(9):
                x = sx * rs.uniform(11.4, 16.6); d = rs.uniform(-7.3, -5.8)
                if rs.rand() < 0.45:
                    plant(mb, rs, F, "mata_a", (x, d, PLAZA_H + 0.40), rs.uniform(0.55, 0.95))
                else:
                    arbusto(mb, rs, F, (x, d, PLAZA_H + 0.36), rs.uniform(0.36, 0.50), rs.uniform(0.45, 0.70))
        for k in range(19):                                             # flowering shrubs around the pump jacks, in groups
            a = 2 * math.pi * (k + rs.uniform(-0.30, 0.30)) / 19
            r = ISLA["r"] - rs.uniform(0.75, 1.35)
            x, d = ISLA["x"] + r * math.cos(a), ISLA["d"] + r * math.sin(a)
            arbusto(mb, rs, F, (x, d, BD.island_h(x, d) - 0.04), rs.uniform(0.42, 0.60), rs.uniform(0.50, 0.78), n=12)
        for k in range(26):                                             # weeds between them and around the pads
            a = rs.uniform(0, 6.28); r = ISLA["r"] - abs(rs.normal(0.5, 1.6)) - 0.35
            x, d = ISLA["x"] + r * math.cos(a), ISLA["d"] + r * math.sin(a)
            plant(mb, rs, F, "monte", (x, d, BD.island_h(x, d) - 0.02), rs.uniform(0.22, 0.42), tint=np.array([1.0, 1.0, 0.95]) * rs.uniform(0.75, 1.0), n=2)
        rs2 = np.random.RandomState(77)
        for (x, d, matica) in ((-4.7, 5.9, 0), (-4.62, 15.62, 0.40), (-4.70, 17.98, 0.36), (-4.6, 28.5, 0), (-4.7, -3.85, 0)):  # in the gaps of the hedge
            h = rs.uniform(0.5, 0.75)
            if matica:                                                  # next to the drums the camera comes close: low shrubs, as if the hedge went on
                _salta(rs)
                arbusto(mb, rs2, F, (x, d, 0.52), matica, matica * 1.05, n=13, kind="ramo_seto", tint=(0.80, 0.84, 0.78))
                arbusto(mb, rs2, F, (x + 0.12, d + (0.42 if d < 16.7 else -0.40), 0.52), matica * 0.62, matica * 0.66, n=9, kind="ixora", tint=(0.86, 0.9, 0.84))
            else:
                plant(mb, rs, F, "mata_a", (x, d, 0.55), h, tint=(0.62, 0.70, 0.60))
        # ---- tufts that the mower forgets: along the walkway, around the trunks, at the foot of the low walls and over the lawns
        P = [(rs.uniform(-9.05, -8.72), rs.uniform(-3.5, 35.5)) for _ in range(46)]
        P += [(-16.0 + 1.1 * math.cos(q), 26.0 + 1.1 * math.sin(q)) for q in rs.uniform(0, 6.28, 9)]
        P += [(rs.uniform(-23, -9.2), rs.uniform(-3, 35.5)) for _ in range(90)]
        for (x, d) in P:
            plant(mb, rs, F, "monte", (x, d, float(BD.lawn_h(x, d)) - 0.02), rs.uniform(0.16, 0.36), tint=np.array([0.95, 1.0, 0.85]) * rs.uniform(0.62, 0.95), n=2)
        P = [(rs.uniform(-16.5, 18.5), rs.uniform(-19.0, -18.05)) for _ in range(60)] + [(rs.uniform(-17, 19), -18.3 - abs(rs.normal(0, 9.0))) for _ in range(90)]
        for (x, d) in P:
            plant(mb, rs, F, "monte", (x, d, PLAZA_H - 0.02), rs.uniform(0.20, 0.46), tint=np.array([0.95, 1.0, 0.85]) * rs.uniform(0.62, 0.95), n=2)
        for t in arboles.ARBOLES[1:3]:
            for k in range(4):
                a = rs.uniform(0, 6.28)
                plant(mb, rs, F, "mata_a", (t["x"] + 0.7 * math.cos(a), t["d"] + 0.7 * math.sin(a), PLAZA_H + 0.28), rs.uniform(0.35, 0.55), tint=(0.62, 0.70, 0.60))
        # shrubs at the foot of the south lawn, in front of the far blocks, and behind the screen of the corridor
        for k in range(30):
            x = rs.uniform(-16, 24); d = rs.uniform(-37, -33) if k % 2 else rs.uniform(-23, -19.5)
            if -3.5 < x < 6.5 and d > -30:
                continue
            arbusto(mb, rs, F, (x, d, PLAZA_H - 0.05), rs.uniform(0.7, 1.2), rs.uniform(0.8, 1.4), n=12, kind="ixora" if k % 3 else "ramo_seto", tint=(0.9, 0.95, 0.9))
        for k in range(16):
            x = 2.9 + 12.0 * (k + rs.uniform(-0.3, 0.3)) / 15; d = FONDO["d"] + rs.uniform(1.0, 2.2)
            arbusto(mb, rs, F, (x, d, 0.12), rs.uniform(0.9, 1.3), rs.uniform(2.3, 3.2), n=12, kind="ramo_seto", tint=(0.86, 0.92, 0.82))
    mb.set(nolm=False)
