"""Vegetation of the UCV stage: a saman, two mangos, royal palms, the clipped hedge of the walkway and small plants.

Crowns are leaf cluster cards spread over lumpy volumes (node `follaje`, material `follaje`, no lightmap: the game sways
them and lights them with the sun and the probes).  Every card carries a shading normal that leans toward "out of the
crown", so a crown shades as one volume: bright on the side of the sun, dark below.  Trunks and limbs are lightmapped
(node `arboles`).  Small plants and the loose shoots of the hedge are node `matas`.
"""
import cfg
from cfg import *
import math
import numpy as np
import kit as K
from kit import M

SAMAN = dict(x=-16.0, d=26.0, r=9.6, h0=4.4, h1=10.4)
MANGOS = [dict(x=-10.5, d=-10.5, r=4.5, h0=2.7, h1=8.6), dict(x=12.0, d=-14.5, r=3.7, h0=2.8, h1=7.6)]
# royal palms: x, d, height of the top of the trunk.  The row west of the walkway throws its shade across the street; the far
# ones are placed where the batter (north) and the pitcher (south) see their crowns against the mountain or the sky.
PALMS = [(-9.8, 3.0, 12.4), (-9.8, 10.2, 13.4), (-9.8, 17.4, 12.8),
         (-10.7, 55.6, 8.6), (3.7, 66.5, 10.2), (1.2, 70.0, 8.7), (9.8, 67.5, 12.6), (-16.4, 50.5, 11.2), (16.6, 55.0, 10.8),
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


def crown(mb, rs, c, rad, lobes, n_shell, n_inner, cells, size, tint, lobe_r=(0.50, 0.62), low=-0.30, ao=(0.42, 1.0), squash=1.0):
    """Leaf cards over a crown made of overlapping lobes.  c centre, rad (rx, rd, rh).  Returns the lobe centres (for limbs)."""
    c = np.asarray(c, float); rad = np.asarray(rad, float)
    L = []
    for (a, rr, e) in lobes:                                           # azimuth, distance from the axis (0..1), height (-1..1)
        lc = c + rad * np.array([rr * math.cos(a), rr * math.sin(a), e])
        lr = rad * rs.uniform(*lobe_r) * np.array([1.0, 1.0, squash])
        L.append((lc, lr))
    C, NC, NS, SZ, TI = [], [], [], [], []
    per = max(1, n_shell // len(L))
    for li, (lc, lr) in enumerate(L):
        k = 0; tries = 0
        while k < per and tries < per * 30:
            tries += 1
            z = rs.uniform(low, 1.0); a = rs.uniform(0, 2 * math.pi); q = math.sqrt(max(0.0, 1 - z * z))
            u = np.array([q * math.cos(a), q * math.sin(a), z])
            p = lc + lr * u * rs.uniform(0.9, 1.02)
            buried = False
            for lj, (oc, orr) in enumerate(L):
                if lj != li and np.sum(((p - oc) / orr) ** 2) < 0.62:
                    buried = True; break
            if buried:
                continue
            nrm = u / lr; nrm /= np.linalg.norm(nrm)
            out = (p - c) / rad; out = out / max(np.linalg.norm(out), 1e-6)
            tilt = rs.normal(0, 0.38, 3)
            C.append(p); NC.append(nrm + tilt); NS.append(0.55 * out + 0.45 * nrm + np.array([0, 0, 0.18]))
            SZ.append(size * rs.uniform(0.82, 1.28))
            hrel = float(np.clip((p[2] - (c[2] - rad[2])) / (2 * rad[2]), 0, 1))
            shade = ao[0] + (ao[1] - ao[0]) * (hrel ** 0.8) * (0.75 + 0.25 * max(0.0, nrm[2]))
            TI.append(np.asarray(tint) * shade * rs.uniform(0.86, 1.12) * np.array([rs.uniform(0.92, 1.08), 1.0, rs.uniform(0.9, 1.1)]))
            k += 1
    for i in range(n_inner):                                           # a few deeper cards close the gaps
        lc, lr = L[rs.randint(len(L))]
        z = rs.uniform(-0.2, 0.9); a = rs.uniform(0, 2 * math.pi); q = math.sqrt(max(0.0, 1 - z * z))
        u = np.array([q * math.cos(a), q * math.sin(a), z])
        p = lc + lr * u * rs.uniform(0.45, 0.8)
        out = (p - c) / rad; out = out / max(np.linalg.norm(out), 1e-6)
        C.append(p); NC.append(u + rs.normal(0, 0.5, 3)); NS.append(out + np.array([0, 0, 0.2]))
        SZ.append(size * rs.uniform(0.9, 1.3))
        TI.append(np.asarray(tint) * ao[0] * rs.uniform(0.8, 1.15))
    n = len(C)
    names = list(cells.keys()) if isinstance(cells, dict) else None
    cell = np.array([cells[names[rs.randint(len(names))]] for _ in range(n)])
    add_cards(mb, np.array(C), np.array(NC), np.array(NS), np.array(SZ), cell, np.clip(np.array(TI), 0, 1.6), roll=rs.uniform(-0.6, 0.6, n), flip=rs.rand(n) < 0.5)
    return [l[0] for l in L]


def palm(mb, rs, F, x, d, h, g=0.2, nf=15):
    """Royal palm: pale ringed trunk with a slight belly, green crownshaft, arching fronds."""
    M(mb, "palma", node="arboles", lm=1, nolm=False, dens=0.22, col=(1, 1, 1))
    hs = np.array([0.0, 0.5, 1.5, 0.45 * h, 0.8 * h, h - 1.5]) if h > 6 else np.array([0.0, 0.5, 1.5, 0.5 * h, h - 1.5])
    rr = np.interp(hs, [0.0, 0.5, 1.5, 0.45 * h, h - 1.5], [0.36, 0.29, 0.25, 0.27, 0.19])
    lean = rs.uniform(-0.25, 0.25, 2)
    pts = np.stack([x + lean[0] * (hs / h) ** 2, d + lean[1] * (hs / h) ** 2, g + hs], 1)
    limb(mb, pts, rr, n=8)
    top = pts[-1]
    # crownshaft: smooth bright green column where the fronds clasp the trunk
    limb(mb, [top, top + [0, 0, 0.5], top + [0, 0, 1.25], top + [0, 0, 1.5]], [0.2, 0.215, 0.17, 0.10], n=8, col=(0.42, 0.86, 0.20))
    base = top + np.array([0, 0, 1.38])
    if F is None:
        return
    cell = F["palma"]["uv"]
    mb.set(node="follaje", mat="follaje", nolm=True)
    ns = 6
    a0 = rs.uniform(0, 2 * math.pi)
    Pall, Tall, UVall, Call, Nall = [], [], [], [], []
    nv = 0
    for k in range(nf):
        a = a0 + k * 2.399963 + rs.normal(0, 0.08)
        age = (k + 0.5) / nf                                            # 0 = young, upright; 1 = old, hanging
        e0 = math.radians(74 - 96 * age + rs.normal(0, 5))
        Lf = rs.uniform(3.3, 4.1) * (0.82 + 0.18 * math.sin(math.pi * age))
        bend = math.radians(70 + 40 * age)                              # how much the rachis bows over its length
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
        tint = np.array([1.0, 1.0, 1.0]) * rs.uniform(0.8, 1.1) * (1.0 - 0.3 * age)
        for i in range(ns):
            t = i / (ns - 1)
            upv = np.cross(side, tans[i]); upv /= np.linalg.norm(upv)
            if upv[2] < 0:
                upv = -upv
            wdt = 0.5 * F["palma"]["size"][0] * (0.9 + 0.1 * math.sin(math.pi * t))
            droop = math.radians(22 + 30 * age + 18 * t)                # the leaflets hang more on old fronds and toward the tip
            for sgn, uu in ((-1, 0.0), (0, 0.5), (1, 1.0)):
                q = pts_f[i] + side * sgn * wdt * math.cos(droop) - upv * abs(sgn) * wdt * math.sin(droop)
                Pall.append(q)
                UVall.append([cell[0] + (cell[2] - cell[0]) * uu, cell[1] + (cell[3] - cell[1]) * (0.02 + 0.98 * t)])
                Call.append(np.append(tint * (0.8 if sgn else 1.0), 1.0))
                nn = upv * math.cos(droop * 0.6) + side * sgn * math.sin(droop * 0.6) + np.array([0, 0, 0.35])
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


HEDGE = [(-3.7, 5.0), (7.2, 15.2), (18.4, 27.2), (29.6, 35.7)]            # the gaps are where people cut through to the walkway


def hedge_top(d):
    """Height of the ridge of the clipped hedge: nobody trims it dead level."""
    return 1.13 + 0.035 * math.sin(d * 1.7 + 1.3) + 0.022 * math.sin(d * 4.3 + 0.4)


def hedge(mb, rs, F):
    """Clipped hedge in the planter of the walkway: a rounded leafy body, uneven along its length, and loose shoots that
    break its outline (their dense foot is buried in the body, only the twigs stand out)."""
    prof = np.array([(-0.52, 0.0), (-0.58, 0.24), (-0.50, 0.44), (-0.33, 0.54), (0.0, 0.57), (0.32, 0.54), (0.50, 0.44), (0.57, 0.24), (0.51, 0.0)])
    xc, zb = -4.62, 0.56
    S1 = LM_SPLIT_D[1]
    for d0, d1 in HEDGE:
        parts = [(d0, d1)] if not (d0 < S1 < d1) else [(d0, S1), (S1, d1)]
        for a, b in parts:
            n = max(2, int(math.ceil((b - a) / 0.5)))
            ds = np.linspace(a, b, n + 1)
            P = np.zeros((n + 1, len(prof), 3)); C = np.zeros((n + 1, len(prof), 3))
            for i, d in enumerate(ds):
                e = min(d - d0, d1 - d)                                # distance to the nearest free end
                tp = 0.70 + 0.30 * math.sqrt(min(1.0, max(e, 0.0) / 0.4))
                wn = (1.0 + 0.045 * math.sin(d * 2.3 + 2.0)) * tp
                hn = (hedge_top(d) - zb) / 0.57 * (0.86 + 0.14 * tp)
                xo = 0.025 * math.sin(d * 1.1)
                P[i, :, 0] = xc + xo + prof[:, 0] * wn; P[i, :, 1] = d; P[i, :, 2] = zb + prof[:, 1] * hn
                hrel = prof[:, 1] / 0.57
                tone = (0.60 + 0.40 * hrel) * (0.92 + 0.14 * np.sin(d * 3.1 + np.arange(len(prof)) * 1.7))
                C[i] = tone[:, None] * np.array([1.0, 1.0, 0.94])
            M(mb, "seto", node="pasillo", lm=lm_for((a + b) / 2), nolm=False, dens=0.6, col=(1, 1, 1))
            K.patch(mb, P, col=C)
            for i, sg in ((0, -1), (n, 1)):                            # the two cut ends
                if (sg < 0 and a == d0) or (sg > 0 and b == d1):
                    K.face(mb, P[i], (0, sg, 0), col=(0.62, 0.62, 0.58))
    if F is None:
        return
    c = F["borde"]["uv"]
    cu, cv = c[2] - c[0], c[3] - c[1]
    mb.set(node="matas", mat="follaje", nolm=True)
    C, NC, NS, SZ, TI, CE, AS = [], [], [], [], [], [], []

    def shoot(x, d, nrm, w, h, ns):
        """One card of twigs: its foot (the dense part of the picture) stays 0.25 m inside the hedge."""
        u0 = rs.uniform(0.0, 1.0 - w)
        v0 = rs.uniform(0.05, 0.10)
        C.append([x, d, hedge_top(d) - 0.25 + h / 2]); NC.append(nrm); NS.append(ns)
        SZ.append(w); AS.append(h / w); TI.append(np.array([1.0, 1.0, 0.95]) * rs.uniform(0.85, 1.15))
        CE.append([c[0] + cu * u0, c[1] + cv * v0, c[0] + cu * (u0 + w), c[1] + cv * min(1.0, v0 + h)])

    for d0, d1 in HEDGE:
        d = d0 + 0.45
        while d < d1 - 0.4:                                             # across the ridge: seen face on by the batter and the pitcher
            ang = rs.uniform(-0.45, 0.45)
            shoot(xc + rs.uniform(-0.06, 0.06), d, [math.sin(ang), math.cos(ang), 0.0], rs.uniform(0.55, 0.72), rs.uniform(0.40, 0.56), [0.0, 0.0, 1.0])
            d += rs.uniform(0.30, 0.52)
        for xs, nx in ((xc + 0.2, 1.0), (xc - 0.22, -1.0)):             # along the ridge: seen from the sidewalk and from the walkway
            d = d0 + rs.uniform(0.3, 0.5)
            while d < d1 - 1.1:
                w = rs.uniform(0.75, 1.0)
                shoot(xs + rs.uniform(-0.04, 0.04), d + w / 2, [nx, rs.uniform(-0.18, 0.18), 0.0], w, rs.uniform(0.38, 0.52), [nx * 0.4, 0.0, 1.0])
                d += w * rs.uniform(0.8, 1.15)
    n = len(C)
    add_cards(mb, np.array(C), np.array(NC), np.array(NS), np.array(SZ), np.array(CE), np.array(TI), flip=rs.rand(n) < 0.5, aspect=np.array(AS)[:, None])


def build(mb, meta, detail=1):
    import build as BD
    F = _cells()
    rs = np.random.RandomState(1958)
    fol = lambda: mb.set(node="follaje", mat="follaje", nolm=True, col=(1, 1, 1))
    # ------------------------------------------------------------------ saman: short thick trunk, wide umbrella
    s = SAMAN
    g = float(BD.lawn_h(s["x"], s["d"]))
    cz = (s["h0"] + s["h1"]) / 2
    rad = (s["r"], s["r"] * 0.97, (s["h1"] - s["h0"]) / 2)
    lobes = [(a + rs.uniform(-0.15, 0.15), rs.uniform(0.56, 0.68), rs.uniform(-0.25, 0.1)) for a in np.linspace(0, 2 * math.pi, 10)[:-1]]
    lobes += [(a + 0.4, rs.uniform(0.22, 0.34), rs.uniform(0.2, 0.42)) for a in np.linspace(0, 2 * math.pi, 5)[:-1]] + [(0.0, 0.0, 0.5)]
    if F is not None:
        fol()
        cells = {k: F[k]["uv"] for k in ("saman_a", "saman_b")}
        lc = crown(mb, rs, (s["x"], s["d"], cz), rad, lobes, int(1250 * detail), int(200 * detail), cells, 3.0, (1.0, 1.0, 0.92), lobe_r=(0.36, 0.46), low=-0.45,
                   ao=(0.40, 1.0), squash=1.15)
    else:
        lc = [np.array([s["x"] + rad[0] * l[1] * math.cos(l[0]), s["d"] + rad[1] * l[1] * math.sin(l[0]), cz + rad[2] * l[2]]) for l in lobes]
    M(mb, "corteza", node="arboles", lm=1, nolm=False, dens=0.3, col=(0.92, 0.9, 0.86))
    fork = np.array([s["x"] + 0.15, s["d"], g + 2.9])
    limb(mb, [(s["x"], s["d"], g - 0.15), (s["x"] + 0.03, s["d"], g + 0.5), (s["x"] + 0.1, s["d"], g + 1.8), fork], [0.86, 0.62, 0.52, 0.5], n=10)
    for i in range(0, 9, 1):                                            # the big limbs fan out low, as in every saman
        e = lc[i].copy(); e[2] -= 0.4
        mid = fork + (e - fork) * 0.45 + np.array([0, 0, 0.9])
        limb(mb, [fork - [0, 0, 0.3], mid, e], [0.3, 0.19, 0.07], n=6)
        for j in range(2):
            t2 = e + np.array([rs.uniform(-2.2, 2.2), rs.uniform(-2.2, 2.2), rs.uniform(0.4, 1.4)])
            limb(mb, [mid, (mid + t2) / 2 + [0, 0, 0.3], t2], [0.12, 0.08, 0.03], n=4)
    meta.box((s["x"] - 0.6, s["d"] - 0.6, 0.0), (s["x"] + 0.6, s["d"] + 0.6, 3.2), "pole", "saman")
    meta.mark("saman", (s["x"], s["d"], cz), r=s["r"])
    # ------------------------------------------------------------------ mangos: dense dark domes
    for i, t in enumerate(MANGOS):
        g = PLAZA_H
        cz = (t["h0"] + t["h1"]) / 2
        rad = (t["r"], t["r"] * 0.95, (t["h1"] - t["h0"]) / 2)
        lobes = [(a + rs.uniform(-0.2, 0.2), rs.uniform(0.42, 0.55), rs.uniform(-0.3, 0.15)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
        lobes += [(rs.uniform(0, 6.28), 0.2, 0.42), (rs.uniform(0, 6.28), 0.1, 0.1)]
        if F is not None:
            fol()
            cells = dict(a=F["mango_a"]["uv"], b=F["mango_a"]["uv"], c=F["mango_b"]["uv"])      # one twig end in three carries new leaves
            lc = crown(mb, rs, (t["x"], t["d"], cz), rad, lobes, int((560 if i == 0 else 340) * detail), int(90 * detail), cells, 1.9, (1.0, 1.0, 1.0),
                       lobe_r=(0.5, 0.62), low=-0.5, ao=(0.38, 1.0))
        else:
            lc = [np.array([t["x"] + rad[0] * l[1] * math.cos(l[0]), t["d"] + rad[1] * l[1] * math.sin(l[0]), cz + rad[2] * l[2]]) for l in lobes]
        M(mb, "corteza", node="arboles", lm=1, nolm=False, dens=0.3, col=(0.8, 0.78, 0.74))
        fork = np.array([t["x"], t["d"], g + 1.9])
        limb(mb, [(t["x"], t["d"], g - 0.05), (t["x"], t["d"], g + 0.5), fork], [0.42, 0.31, 0.28], n=8)
        for j in range(5):
            e = lc[j].copy(); e[2] -= 0.3
            limb(mb, [fork - [0, 0, 0.2], fork + (e - fork) * 0.5 + [0, 0, 0.5], e], [0.17, 0.11, 0.04], n=5)
        meta.box((t["x"] - 0.35, t["d"] - 0.35, 0.0), (t["x"] + 0.35, t["d"] + 0.35, 2.6), "pole", "mango_%d" % i)
        # a ring of concrete around the foot, as around every tree of a plaza
        M(mb, "concreto", node="arboles", lm=1, dens=0.35, col=(0.96, 0.95, 0.92))
        K.band(mb, (t["x"], t["d"], 0), 1.25, g, g + 0.38, n=14)
        K.disc(mb, (t["x"], t["d"], g + 0.38), 1.05, 1.25, n=14)
        K.band(mb, (t["x"], t["d"], 0), 1.05, g + 0.30, g + 0.38, n=14, out=False)
        M(mb, "tierra", col=(1, 1, 1))
        K.disc(mb, (t["x"], t["d"], g + 0.30), 0.0, 1.05, n=14)
        meta.box((t["x"] - 1.1, t["d"] - 1.1, 0.0), (t["x"] + 1.1, t["d"] + 1.1, g + 0.38), "wall", "alcorque_%d" % i)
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
                kind = "mata_a" if rs.rand() < 0.55 else "mata_b"
                plant(mb, rs, F, kind, (x, d, PLAZA_H + 0.40), rs.uniform(0.55, 0.95))
        for k in range(17):                                             # flowering shrubs around the pump jacks
            a = 2 * math.pi * (k + rs.uniform(-0.25, 0.25)) / 17
            r = ISLA["r"] - rs.uniform(0.9, 1.5)
            x, d = ISLA["x"] + r * math.cos(a), ISLA["d"] + r * math.sin(a)
            plant(mb, rs, F, "mata_b", (x, d, BD.island_h(x, d) - 0.03), rs.uniform(0.6, 0.9))
        for (x, d) in ((-4.7, 5.9), (-4.6, 16.4), (-4.75, 17.5), (-4.6, 28.5), (-4.7, -3.85)):      # in the gaps of the hedge
            plant(mb, rs, F, "mata_a", (x, d, 0.55), rs.uniform(0.5, 0.75))
        for t in MANGOS:
            for k in range(3):
                a = rs.uniform(0, 6.28)
                plant(mb, rs, F, "mata_a", (t["x"] + 0.7 * math.cos(a), t["d"] + 0.7 * math.sin(a), PLAZA_H + 0.28), rs.uniform(0.4, 0.6))
    mb.set(nolm=False)
