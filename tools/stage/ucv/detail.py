"""The small print of the UCV stage: painted signs, notice boards, flyers, the mosaic, stains, street decals, air
conditioners, the banner of the tournament, lamp posts and the motorbikes of the plaza.

Signs and stains are alpha blended quads a few millimetres in front of a surface whose lightmap they reuse
(material `rotulos` / `decals` / `mosaico_fig`, extras decal: true).
"""
import cfg
from cfg import *
import math
import numpy as np
import matlib
import kit as K
from kit import M
import build as BD

LET = "letreros"                     # every painted sign and stain lives in this node (two draw calls, one per lightmap)
AZ = (0.03, 0.115, 0.42); AZ2 = (0.13, 0.36, 0.60); AM = (0.84, 0.56, 0.045); NG = (0.03, 0.03, 0.035); BL = (0.90, 0.89, 0.85)


def _json(name):
    p = os.path.join(WORK, name)
    return load_json(p) if os.path.exists(p) else None


def decal(mb, corners, uvr, chart, sts, col=(1, 1, 1), mat="rotulos", node=None):
    """corners = bottom left, bottom right, top right, top left (seen from the front)."""
    u0, v0, u1, v1 = uvr
    if node is not None:
        mb.set(node=node)
    M(mb, mat, lm=mb.charts[chart].lm, nolm=False)
    mb.raw(np.array(corners, float), [[0, 1, 2], [0, 2, 3]], [[u0, v0], [u1, v0], [u1, v1], [u0, v1]], np.array(sts, float), chart,
           np.append(np.asarray(col, float)[:3], 1.0), borrow=True)


class Wall:
    """A vertical plane with a lightmap chart: p(a, h) gives the point at `a` metres along and height h, st(a, h) its
    lightmap coordinates.  right = direction in which a text reads for somebody standing in front."""

    def __init__(self, chart, origin, right, st_fn, normal):
        self.chart, self.o, self.r, self.st, self.n = chart, np.asarray(origin, float), np.asarray(right, float), st_fn, np.asarray(normal, float)

    def put(self, mb, R, name, a, h, scale=1.0, proud=0.006, col=(1, 1, 1), size=None, node=LET, crop=None, mat="rotulos"):
        """Centre the sign `name` at (a along, h up)."""
        r = R[name]
        w, hh = (size or (r["size"][0] * scale, r["size"][1] * scale))
        uv = list(r["uv"])
        if crop is not None:                                          # (fu0, fv0, fu1, fv1) part of the sign
            uv = [uv[0] + (uv[2] - uv[0]) * crop[0], uv[1] + (uv[3] - uv[1]) * crop[1], uv[0] + (uv[2] - uv[0]) * crop[2], uv[1] + (uv[3] - uv[1]) * crop[3]]
        pts, sts = [], []
        for (da, dh) in ((-w / 2, -hh / 2), (w / 2, -hh / 2), (w / 2, hh / 2), (-w / 2, hh / 2)):
            p = self.o + self.r * (a + da) + np.array([0, 0, h + dh]) + self.n * proud
            pts.append(p); sts.append(self.st(p))
        decal(mb, pts, uv, self.chart, sts, col, mat=mat, node=node)


def school_walls(meta):
    """Ground floor wall of the school (two lightmap charts), parametrised by a = -d (a text reads toward the south)."""
    W = {}
    for lm in (0, 1):
        A = meta.anchors["escuela_pb_%d" % lm]
        W[lm] = Wall(A["chart"], (A["x"], 0.0, 0.0), (0, -1, 0), (lambda p, A=A: (A["d1"] - p[1], p[2] - A["hb"])), (-1, 0, 0))
    return W


# =====================================================================================================================
def signs(mb, meta, holes, R):
    W = school_walls(meta)
    on = lambda d: W[lm_for(d)]
    put = lambda name, d, h, **kw: on(d).put(mb, R, name, -d, h, **kw)
    # ---- painted names over the doors
    for (name, d0, w, h, _), key in zip(BD.DOORS, ("puerta_centro", "puerta_biblioteca", "puerta_crudos", "puerta_perforacion")):
        dc = d0 + w / 2 + (0.14 if name == "centro" else 0.0) + (0.2 if name == "perforacion" else 0.0)
        put(key, dc, CURB_H + h + 0.24)
    # ---- the prohibition next to the plate, and what people wrote around it
    put("prohibido", 1.5, 2.17)
    put("corazon", 2.55, 1.12)
    put("humedad", 26.7, 0.47, scale=0.9)
    put("humedad", 6.4, 0.40, size=(1.25, 0.44), crop=(0.0, 0, 0.55, 1))
    put("humedad", 33.9, 0.42, size=(1.9, 0.5), crop=(0.2, 0, 1.0, 1))
    # ---- flyers: on the pilasters (5 cm proud of the wall) and straight on the plaster
    PIL = 0.056
    for name, d, h, pr in (("afiche_torneo", 3.3, 1.62, PIL), ("afiche_calculo", -0.3, 1.70, PIL), ("afiche_busca", -0.3, 1.33, PIL), ("afiche_tesis", 6.72, 1.72, 0.006),
                           ("afiche_fiesta", 21.42, 1.6, 0.006), ("afiche_asamblea", 28.5, 2.02, PIL), ("afiche_torneo", 28.5, 1.55, PIL), ("afiche_tesis", 32.1, 1.66, PIL),
                           ("afiche_calculo", 32.1, 1.30, PIL), ("afiche_fiesta", 35.7 - 0.02, 1.6, PIL)):
        put(name, d, h, proud=pr)
    # ---- flyers taped to the doors (the doors sit 20 cm inside the wall)
    for dn, items in (("centro", (("afiche_fiesta", 0.30, 1.50), ("afiche_asamblea", 0.70, 1.62))), ("biblioteca", (("afiche_calculo", 0.38, 1.55), ("afiche_tesis", 1.12, 1.50))),
                      ("crudos", (("afiche_busca", 0.48, 1.55),)), ("perforacion", (("afiche_torneo", 0.47, 1.5),))):
        hi = holes[dn]
        a0, b0, a1, b1 = hi["inner"]
        for name, fu, hz in items:
            r = R[name]; w, hh = r["size"]
            uc = hi["u0"] + fu; vc = hz - CURB_H
            pts, sts = [], []
            for (du, dv) in ((-w / 2, -hh / 2), (w / 2, -hh / 2), (w / 2, hh / 2), (-w / 2, hh / 2)):
                pts.append(hi["P"](uc + du, vc + dv, -hi["depth"] + 0.005))
                sts.append((a0 + (a1 - a0) * (uc + du - hi["u0"]) / hi["w"], b0 + (b1 - b0) * (vc + dv - hi["v0"]) / hi["h"]))
            decal(mb, pts, r["uv"], hi["chart"], sts, node=LET)
    # ---- notice boards: aluminium frame, cork full of paper
    for (d0, wb), key in zip(BD.BOARDS, ("cartelera_a", "cartelera_b")):
        z0, z1 = 1.04, 2.04
        M(mb, "metal_pintado", node="escuela", lm=lm_for(d0), nolm=False, dens=1.5, col=(0.50, 0.51, 0.52))
        chs = mb.box((FACADE - 0.035, d0, z0), (FACADE, d0 + wb, z1), faces="xyYzZ", one_chart=True)
        ch = chs[0]
        r = R[key]
        w, hh = r["size"]
        dc, hc = d0 + wb / 2, (z0 + z1) / 2
        pts = [(FACADE - 0.039, dc + w / 2, hc - hh / 2), (FACADE - 0.039, dc - w / 2, hc - hh / 2), (FACADE - 0.039, dc - w / 2, hc + hh / 2), (FACADE - 0.039, dc + w / 2, hc + hh / 2)]
        sts = [(d0 + wb - p[1], p[2] - z0) for p in pts]
        decal(mb, pts, r["uv"], ch, sts, node=LET)
    # ---- on the planter of the walkway (it faces the street)
    for lm in (0, 1):
        A = meta.anchors.get("jardinera_%d" % lm)
        if not A:
            continue
        Wp = Wall(A["chart"], (A["x"], 0.0, 0.0), (0, 1, 0), (lambda p, A=A: (p[1] - A["d0"], p[2] - CURB_H)), (1, 0, 0))
        for name, d, h, kw in (("promo", 1.75, 0.385, dict(size=(0.459, 0.37))), ("no_estacione", 13.6, 0.41, dict(size=(1.5, 0.2))), ("humedad", 8.6, 0.36, dict(size=(2.4, 0.40))),
                               ("humedad", 21.0, 0.35, dict(size=(2.0, 0.36))), ("humedad", 30.6, 0.36, dict(size=(2.4, 0.40))), ("chorro_b", 4.3, 0.385, dict(size=(0.30, 0.45), crop=(0, 0.45, 1, 1))),
                               ("chorro_b", 11.4, 0.385, dict(size=(0.30, 0.45), crop=(0, 0.45, 1, 1))), ("chorro_a", 26.6, 0.385, dict(size=(0.36, 0.45), crop=(0, 0.5, 1, 1))),
                               ("chorro_a", 17.2, 0.385, dict(size=(0.36, 0.45), crop=(0, 0.5, 1, 1))), ("corazon", 6.1, 0.40, dict(size=(0.3, 0.24)))):
            hw_ = kw["size"][0] / 2 + 0.03
            if A["d0"] < d - hw_ and d + hw_ < A["d1"]:
                Wp.put(mb, R, name, d, h, **kw)
    # ---- metal letters on the tall volume at the end of the street, with what the rain left under them
    A = meta.anchors["remate_alto"]
    Wr = Wall(A["chart"], (0.0, A["d"], 0.0), (1, 0, 0), (lambda p, A=A: (p[0] - A["x0"], p[2] - A["h0"])), (0, -1, 0))
    top = BD.REMATE["h_tall"]
    Wr.put(mb, R, "chorro_c", -8.75, top - 1.3, proud=0.004)
    Wr.put(mb, R, "chorro_a", -2.75, top - 1.0, proud=0.004)
    Wr.put(mb, R, "chorro_b", -6.6, 3.2, proud=0.004)
    Wr.put(mb, R, "chorro_b", -4.3, 3.25, proud=0.004, scale=0.9)
    Wr.put(mb, R, "humedad", -6.0, 0.66, proud=0.004, scale=1.2)
    Wr.put(mb, R, "letras", -5.85, 5.05, proud=0.008)
    # ---- the clock of the tower
    A = meta.anchors["reloj"]
    c = A["c"]; r = A["r"] * 0.9
    Wc = Wall(A["chart"], (c[0], c[1], 0.0), (-1, 0, 0), (lambda p, c=c: (p[0] - c[0], p[2] - c[2] + 3.0)), (0, 1, 0))
    Wc.put(mb, R, "reloj", 0.0, c[2], size=(2 * r, 2 * r), proud=0.02)
    kiosk_signs(mb, meta, R)


def ring_decal(mb, R, name, A, a_c, h_c, size=None, proud=0.008, crop=None):
    """A sign wrapped around the drum of the kiosk, centred at angle a_c and height h_c (above the plaza).
    Seen from outside a text reads toward growing angles."""
    r = R[name]
    w, hh = size or r["size"]
    u0, v0, u1, v1 = r["uv"]
    if crop:
        u0, v0, u1, v1 = u0 + (u1 - u0) * crop[0], v0 + (v1 - v0) * crop[1], u0 + (u1 - u0) * crop[2], v0 + (v1 - v0) * crop[3]
    rad = A["r"] + proud
    da = w / (2 * A["r"])
    lo, hi = A["a_mid"] - A["half"], A["a_mid"] + A["half"]
    cuts = sorted({a_c - da, a_c + da} | {x for x in (lo, hi) if a_c - da < x < a_c + da})
    c = np.asarray(A["c"], float)
    h0, h1 = h_c - hh / 2, h_c + hh / 2
    for ca, cb in zip(cuts[:-1], cuts[1:]):
        n = max(1, int(math.ceil((cb - ca) / math.radians(7.0))))
        mid = (ca + cb) / 2
        if lo < mid < hi:
            part = A["lintel"] if h_c > 1.6 else A["sill"]
            rel = lambda a, part=part: a - part["a0"]
        else:
            part = A["drum"]
            rel = lambda a, part=part: (a - part["a0"]) % (2 * math.pi)
        tt = lambda h, part=part: float(np.interp(h, part["ph"], part["pt"]))
        for i in range(n):
            a_, b_ = ca + (cb - ca) * i / n, ca + (cb - ca) * (i + 1) / n
            ra, rb = rel(a_ + 1e-9), rel(b_ - 1e-9)
            pts = [c + [rad * math.cos(x), rad * math.sin(x), z] for x, z in ((a_, h0), (b_, h0), (b_, h1), (a_, h1))]
            sts = [(ra * part["rmax"], tt(h0)), (rb * part["rmax"], tt(h0)), (rb * part["rmax"], tt(h1)), (ra * part["rmax"], tt(h1))]
            fa, fb = (a_ - (a_c - da)) / (2 * da), (b_ - (a_c - da)) / (2 * da)
            ua, ub = u0 + (u1 - u0) * fa, u0 + (u1 - u0) * fb
            M(mb, "rotulos", node=LET, lm=mb.charts[part["chart"]].lm, nolm=False)
            mb.raw(np.array(pts), [[0, 1, 2], [0, 2, 3]], [[ua, v0], [ub, v0], [ub, v1], [ua, v1]], np.array(sts), part["chart"], (1, 1, 1, 1), borrow=True)


def kiosk_signs(mb, meta, R):
    A = meta.anchors["kiosco"]
    am, hf = A["a_mid"], A["half"]
    ring_decal(mb, R, "barril", A, am, 2.37)                                   # CAFETIN EL BARRIL, over the hatch
    ring_decal(mb, R, "barril_sub", A, am, 0.52, size=(1.95, 0.1425))          # empanadas, cafe, malta
    ring_decal(mb, R, "menu", A, am + hf + 0.21, 1.38, size=(0.56, 0.76))
    ring_decal(mb, R, "afiche_torneo", A, am - hf - 0.17, 1.42)
    ring_decal(mb, R, "afiche_busca", A, am - hf - 0.38, 1.36)
    ring_decal(mb, R, "chorro_b", A, am + hf + 0.9, 1.38, size=(0.42, 0.78), proud=0.005, crop=(0, 0.3, 1, 1))
    ring_decal(mb, R, "chorro_a", A, am - hf - 1.0, 1.36, size=(0.5, 0.76), proud=0.005, crop=(0, 0.4, 1, 1))


def aires(mb, meta, R):
    """Window air conditioners that stick out of the labs over the sidewalk, each with its streak; the streaks that the
    rain leaves on the slab edges and under the parapet."""
    W = school_walls(meta)
    for k, (dc, stain, sz, crop) in enumerate(((-1.5, "chorro_b", (0.34, 0.72), (0, 0.52, 1, 1)), (6.3, "chorro_b", (0.46, 1.4), None), (23.9, "chorro_b", (0.34, 0.72), (0, 0.52, 1, 1)),
                                               (31.0, "chorro_b", (0.5, 1.5), None), (33.9, "chorro_a", (0.56, 1.6), None))):
        z0 = 2.80
        lm = lm_for(dc)
        lo, hi = (FACADE - 0.34, dc - 0.31, z0), (FACADE, dc + 0.31, z0 + 0.40)
        M(mb, "metal_pintado", node="escuela", lm=lm, nolm=False, dens=1.4, col=(0.62, 0.60, 0.53))
        ch = mb.box(lo, hi, faces="xyYzZ", one_chart=True)[0]
        # grille and control strip, painted on the front (2 mm proud, same lightmap as the front)
        for (a, b, za, zb, col) in ((0.03, 0.59, 0.10, 0.37, (0.10, 0.11, 0.12)), (0.03, 0.59, 0.03, 0.08, (0.34, 0.33, 0.30))):
            P = [(lo[0] - 0.002, dc + 0.31 - a, z0 + za), (lo[0] - 0.002, dc + 0.31 - b, z0 + za), (lo[0] - 0.002, dc + 0.31 - b, z0 + zb), (lo[0] - 0.002, dc + 0.31 - a, z0 + zb)]
            mb.raw(np.array(P), [[0, 1, 2], [0, 2, 3]], np.zeros((4, 2)), [[a, za], [b, za], [b, zb], [a, zb]], ch, np.append(col, 1.0), borrow=True)
        for dd in (dc - 0.24, dc + 0.24):                                      # two angle brackets under it
            K.beam(mb, (FACADE - 0.30, dd, z0 - 0.012), (FACADE, dd, z0 - 0.012), 0.03, 0.024, col=(0.20, 0.20, 0.20))
            K.beam(mb, (FACADE - 0.28, dd, z0 - 0.02), (FACADE - 0.01, dd, z0 - 0.27), 0.03, 0.024, col=(0.20, 0.20, 0.20))
        meta.box((FACADE - 0.34, dc - 0.31, z0 - 0.02), (FACADE, dc + 0.31, z0 + 0.40), "wall", "aire")
        W[lm].put(mb, R, stain, -(dc + 0.04 * (-1) ** k), z0 - 0.03 - sz[1] / 2, size=sz, crop=crop, proud=0.004)
    A = meta.anchors.get("escuela_testero")
    if A:                                                 # the blank end wall over the terrace: rain marks from its parapet
        Wt = Wall(A["chart"], (A["x0"], A["d"], 0.0), (1, 0, 0), (lambda p, A=A: (p[0] - A["x0"], p[2] - A["z0"])), (0, -1, 0))
        top = A["z0"] + ESC["floor"] * ESC["floors"] + 0.95
        for a, name, sc in ((1.6, "chorro_c", 1.0), (4.9, "chorro_a", 1.15), (7.3, "chorro_c", 0.8), (10.6, "chorro_b", 1.3)):
            r = R[name]
            Wt.put(mb, R, name, a, top - 0.02 - r["size"][1] * sc / 2, proud=0.004, scale=sc)
    A = meta.anchors.get("escuela_terraza")
    if A:
        Wf = Wall(A["chart"], (A["x"], 0.0, 0.0), (0, -1, 0), (lambda p, A=A: (p[1] - A["da"], p[2] - A["zs"])), (-1, 0, 0))
        Wf.put(mb, R, "goteo", -(A["da"] + 3.4), A["zs"] + 0.45 - 0.2, proud=0.004, size=(3.6, 0.40), crop=(0.0, 0.27, 1.0, 1.0))
    for lm in (0, 1):
        A = meta.anchors.get("escuela_parapeto_%d" % lm)
        if A:
            Wf = Wall(A["chart"], (A["x"], 0.0, 0.0), (0, -1, 0), (lambda p, A=A: (p[1] - A["da"], p[2] - A["zs"])), (-1, 0, 0))
            d = A["da"] + 2.4
            k = 0
            while d + 1.9 < A["db"]:
                sc = 1.0 if k % 2 == 0 else 0.86
                Wf.put(mb, R, "goteo", -d, A["zs"] + 0.608 - 0.55 * sc / 2, proud=0.004, scale=sc)
                d += 5.3 + 1.7 * (k % 3); k += 1
        for f in range(3):
            A = meta.anchors.get("escuela_losa_%d_%d" % (lm, f))
            if not A:
                continue
            Wf = Wall(A["chart"], (A["x"], 0.0, 0.0), (0, -1, 0), (lambda p, A=A: (p[1] - A["da"], p[2] - A["zs"])), (-1, 0, 0))
            d = A["da"] + 2.1 + 2.3 * f
            k = f
            while d + 1.6 < A["db"]:
                Wf.put(mb, R, "goteo", -d, A["zs"] + 0.17, proud=0.004, size=(3.0, 0.335), crop=(0.0, 0.40, 1.0, 1.0))
                d += 6.1 + 2.2 * (k % 3); k += 1


# =====================================================================================================================
# the mosaic: an abstraction of the game itself (a bottle cap, a broomstick, the crate, the mountain and the sun)
# =====================================================================================================================
def mosaic(mb, meta):
    d0, d1 = BD.MURAL
    A = meta.anchors["escuela_pb_0"]
    x = FACADE - 0.06 - 0.004
    v0, v1 = 0.42, 3.14                                                # panel in wall coordinates (above hb)
    Wd = d1 - d0; Hh = v1 - v0
    s = matlib.uvs("mosaico")
    M(mb, "mosaico_fig", node="escuela", lm=mb.charts[A["chart"]].lm, nolm=False, col=(1, 1, 1))

    layer = [0]                                                        # later layers sit 0.4 mm in front of the earlier ones

    def emit(P2, tris, col):
        """P2: (n, 2) points in panel coordinates (a = metres from the south end of the panel, b = metres above its base)."""
        P2 = np.asarray(P2, float)
        P2 = np.stack([np.clip(P2[:, 0], 0.0, Wd), np.clip(P2[:, 1], 0.0, Hh)], 1)
        d = d0 + P2[:, 0]; h = A["hb"] + v0 + P2[:, 1]
        P = np.stack([np.full(len(d), x - 0.0004 * layer[0]), d, h], 1)
        st = np.stack([A["d1"] - d, h - A["hb"]], 1)
        T = np.asarray(tris, int)
        # the wall faces -x: a triangle must be clockwise in (a, b) to be seen from the street
        e1 = P2[T[:, 1]] - P2[T[:, 0]]; e2 = P2[T[:, 2]] - P2[T[:, 0]]
        area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        T = np.where((area > 0)[:, None], T[:, [0, 2, 1]], T)
        T = T[np.abs(area) > 1e-9]
        if len(T):
            mb.raw(P, T, st * s, st, A["chart"], np.append(np.asarray(col, float)[:3], 1.0), borrow=True)

    def poly(pts, col):
        n = len(pts)
        emit(pts, [[0, i, i + 1] for i in range(1, n - 1)], col)

    def fan(c, ring, col):
        P2 = [c] + list(ring)
        n = len(ring)
        emit(P2, [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)], col)

    def circle(c, r, col, n=28, a0=0.0, a1=2 * math.pi, teeth=0, depth=0.0):
        an = np.linspace(a0, a1, n + 1)[:-1] if abs(a1 - a0 - 2 * math.pi) < 1e-6 else np.linspace(a0, a1, n + 1)
        rr = np.full(len(an), r)
        if teeth:
            rr = r * (1 - depth * (0.5 - 0.5 * np.cos(an * teeth)))
        ring = [(c[0] + rr[i] * math.cos(a), c[1] + rr[i] * math.sin(a)) for i, a in enumerate(an)]
        if abs(a1 - a0 - 2 * math.pi) < 1e-6:
            fan(c, ring, col)
        else:
            P2 = [c] + ring
            emit(P2, [[0, 1 + i, 2 + i] for i in range(len(ring) - 1)], col)

    def band(fa, fb, a0, a1, col, n=24):
        """Strip between two curves b = fa(a) and b = fb(a) (fb above)."""
        aa = np.linspace(a0, a1, n + 1)
        P2 = [(a, fa(a)) for a in aa] + [(a, fb(a)) for a in aa]
        T = []
        for i in range(n):
            T += [[i, i + 1, n + 1 + i + 1], [i, n + 1 + i + 1, n + 1 + i]]
        emit(P2, T, col)

    def bar(p, q, w, col):
        p = np.asarray(p, float); q = np.asarray(q, float)
        t = (q - p) / np.linalg.norm(q - p); nrm = np.array([-t[1], t[0]]) * w / 2
        poly([p - nrm, q - nrm, q + nrm, p + nrm], col)

    # ---- the mountain: two long blue waves along the top third
    ridge = lambda a: 1.86 + 0.34 * math.sin(a * 0.52 + 0.4) + 0.16 * math.sin(a * 1.31 + 1.2)
    band(lambda a: 1.30 + 0.10 * math.sin(a * 0.4), ridge, 0.0, Wd, AZ, n=40)
    band(lambda a: 1.02 + 0.08 * math.sin(a * 0.7 + 2.0), lambda a: 1.30 + 0.10 * math.sin(a * 0.4), 0.0, Wd, AZ2, n=40)
    # ---- the sun, low and yellow at the north end
    layer[0] = 1
    circle((11.6, 2.12), 0.52, AM, n=26)
    for k in range(9):
        a = math.radians(20 + 40 * k)
        p = (11.6 + 0.66 * math.cos(a), 2.12 + 0.66 * math.sin(a)); q = (11.6 + 0.92 * math.cos(a), 2.12 + 0.92 * math.sin(a))
        bar(p, q, 0.075, AM)
    # ---- the crate: a black frame with a yellow grid, where the pitches should land
    gx, gy, gw, gh = 0.75, 0.34, 1.5, 1.05
    poly([(gx, gy), (gx + gw, gy), (gx + gw, gy + gh), (gx, gy + gh)], NG)
    layer[0] = 2
    for i in range(4):
        for j in range(3):
            cx0 = gx + 0.09 + i * (gw - 0.09) / 4; cy0 = gy + 0.09 + j * (gh - 0.09) / 3
            poly([(cx0, cy0), (cx0 + (gw - 0.09) / 4 - 0.09, cy0), (cx0 + (gw - 0.09) / 4 - 0.09, cy0 + (gh - 0.09) / 3 - 0.09), (cx0, cy0 + (gh - 0.09) / 3 - 0.09)],
                 AM if (i + j) % 2 == 0 else BL)
    # ---- the broomstick: one long black diagonal across the wall, with its yellow shadow
    layer[0] = 3
    bar((2.9, 0.30), (9.9, 2.42), 0.17, AM)
    layer[0] = 4
    bar((2.75, 0.42), (9.75, 2.54), 0.13, NG)
    layer[0] = 5
    # ---- the flight of the cap: a dotted arc of small squares that grows toward the big cap
    arc = lambda t: (3.2 + 4.4 * t, 0.70 + 1.9 * t - 1.25 * t * t)
    for k in range(9):
        t = (k + 0.5) / 9
        c = arc(t); hs = 0.05 + 0.012 * k
        poly([(c[0] - hs, c[1] - hs), (c[0] + hs, c[1] - hs), (c[0] + hs, c[1] + hs), (c[0] - hs, c[1] + hs)], NG if k % 2 else AZ)
    # ---- the cap: a crown of 21 teeth, black rim, yellow field, a blue wave across it
    cc = (8.55, 1.30)
    layer[0] = 6
    circle(cc, 0.98, NG, n=84, teeth=21, depth=0.11)
    layer[0] = 7
    circle(cc, 0.80, AM, n=36)
    layer[0] = 8
    circle(cc, 0.56, BL, n=30)
    layer[0] = 9
    band(lambda a: cc[1] - 0.16 + 0.07 * math.sin((a - cc[0]) * 9), lambda a: cc[1] + 0.04 + 0.07 * math.sin((a - cc[0]) * 9), cc[0] - 0.50, cc[0] + 0.50, AZ, n=16)
    band(lambda a: cc[1] + 0.13 + 0.05 * math.sin((a - cc[0]) * 9 + 1), lambda a: cc[1] + 0.22 + 0.05 * math.sin((a - cc[0]) * 9 + 1), cc[0] - 0.42, cc[0] + 0.42, NG, n=14)
    layer[0] = 10
    # ---- rhythm of small upright bars at the south end (the fans on the sidewalk) and a base line
    for k, (a, hgt, col) in enumerate(((2.55, 0.5, AZ), (12.9, 0.95, NG), (13.25, 0.62, AZ), (13.6, 1.2, AM), (0.28, 0.9, AZ), (0.5, 0.55, NG))):
        poly([(a, 0.16), (a + 0.2, 0.16), (a + 0.2, 0.16 + hgt), (a, 0.16 + hgt)], col)
    poly([(0.0, 0.0), (Wd, 0.0), (Wd, 0.12), (0.0, 0.12)], NG)
    poly([(0.0, Hh - 0.10), (Wd, Hh - 0.10), (Wd, Hh), (0.0, Hh)], AZ)
    meta.mark("mosaico", ((FACADE), (d0 + d1) / 2, A["hb"] + (v0 + v1) / 2), size=[Wd, Hh], note="abstract mosaic of the stage's own design")


# =====================================================================================================================
def street_decals(mb, meta):
    J = _json("decals.json")
    if not J:
        return
    D = J["cells"]
    road = meta.anchors["road"]
    TONE = dict(parche_2=0.55, cemento=0.5, alcantarilla=0.78, parche=0.9, tapa=0.85)

    def ground(name, x, d, rot=0.0, scale=1.0, z=0.0, charts=road, xlim=(-2.97, 2.97), flipu=False):
        c = D[name]
        w, l = c["size"][0] * scale, c["size"][1] * scale
        ca, sa = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        pts = [(x + ca * a - sa * b, d + sa * a + ca * b) for a, b in ((-w / 2, -l / 2), (w / 2, -l / 2), (w / 2, l / 2), (-w / 2, l / 2))]
        dmin, dmax = min(p[1] for p in pts), max(p[1] for p in pts)
        ch = next((cc for cc in charts if cc["d0"] + 0.05 <= dmin and dmax <= cc["d1"] - 0.05), None)
        if ch is None or min(p[0] for p in pts) < xlim[0] or max(p[0] for p in pts) > xlim[1]:
            print("   (street decal %s at %.1f, %.1f skipped)" % (name, x, d))
            return
        r = c["uv"]
        uv = [r[0], r[1], r[2], r[3]] if not flipu else [r[2], r[1], r[0], r[3]]
        k = TONE.get(name, 1.0)                                       # fresh cement would shout under this sun: these patches are old
        decal(mb, [(p[0], p[1], z + 0.003) for p in pts], uv, ch["chart"], [(p[0], p[1]) for p in pts], col=(k, k, k * 0.98), mat="decals", node="calle")

    # the plate (d 0) and the pitcher's line (d 10) stay clean; the chalk lines of the game are at d 12, 20, 28, 34
    for it in (
        ("zanja", 0.0, 23.4, 1.5, 1.0), ("zanja", 0.0, -3.3, -2.0, 1.0),
        ("parche", 1.2, 15.4, 4.0, 1.0), ("parche", -0.9, 30.6, -6.0, 0.9), ("parche_2", 1.45, 5.6, 90.0, 0.9), ("parche_2", -1.3, 26.0, 2.0, 1.0),
        ("alcantarilla", 1.2, 21.9, 6.0, 1.0), ("alcantarilla", -0.3, 32.2, -12.0, 1.0),
        ("grieta", 0.4, 17.9, 14.0, 0.9), ("grieta", -0.8, 8.2, -24.0, 0.7), ("grieta", 0.9, 29.6, 70.0, 0.7), ("grieta", -0.2, 3.6, 18.0, 0.6),
        ("aceite_1", -2.05, 15.9, 30.0, 1.0), ("aceite_3", -2.2, 18.4, 120.0, 0.9), ("aceite_2", -2.15, 9.3, 0.0, 1.0), ("aceite_3", -2.1, 12.3, 45.0, 0.9),
        ("aceite_2", -2.2, 23.8, 200.0, 0.9), ("aceite_1", -2.1, 28.3, 250.0, 0.9), ("aceite_3", -2.0, 31.9, 0.0, 1.0), ("aceite_2", 2.2, 33.6, 80.0, 0.8),
        ("cemento", 2.3, 20.1, 30.0, 1.0), ("cemento", 2.2, 4.9, 200.0, 0.8),
        ("agua", 2.64, 9.2, 180.0, 1.0), ("agua", 2.63, 10.9, 181.0, 1.0), ("agua", 2.64, 12.6, 179.0, 1.0), ("agua", 2.63, 14.3, 180.0, 0.9),
        ("agua", 2.64, 27.4, 180.0, 1.0), ("agua", 2.63, 29.1, 181.0, 1.0), ("agua", -2.64, 20.6, 0.0, 0.9), ("agua", 2.64, 6.3, 180.0, 0.8),
        ("aceite_2", 9.0, 40.5, 40.0, 1.2), ("aceite_1", -9.5, 39.2, 0.0, 1.3), ("grieta", 10.6, 47.0, 80.0, 1.0), ("parche", -10.6, 50.6, 20.0, 1.2), ("grieta", -8.5, 38.95, -20.0, 0.8),
        ("aceite_3", 6.4, 37.9, 10.0, 1.0), ("parche_2", 9.2, 53.2, 35.0, 1.0), ("aceite_1", -6.2, 53.4, 100.0, 1.0),
    ):
        ground(*it, xlim=(-14.5, 14.5) if it[2] > D_N else (-2.97, 2.97))
    ac = meta.anchors.get("acera") or []
    for (x, d, rot) in ((3.52, 6.2, 1.0), (-3.5, 9.6, -2.0), (3.5, 19.6, 0.0), (-3.52, 22.3, 2.0), (3.5, 31.0, -1.0), (-3.5, 33.2, 0.0), (3.54, -1.9, 2.0)):
        sx = 1 if x > 0 else -1
        ground("tapa", x, d, rot, 1.0, z=CURB_H, charts=[c for c in ac if c["sx"] == sx], xlim=(3.18, 3.88) if sx > 0 else (-3.88, -3.18))
    mb.set(nolm=False)


# =====================================================================================================================
def lamp_post(mb, x, d, g, h=5.4, arm=(1, 0)):
    M(mb, "metal_pintado", node="mobiliario", lm=1, nolm=False, dens=0.5, col=(0.30, 0.32, 0.32))
    mb.cyl((x, d, g), (x, d, g + 0.5), 0.10, 0.10, n=8, caps=(False, True))
    mb.cyl((x, d, g + 0.5), (x, d, g + h), 0.065, 0.045, n=8, caps=(False, True))
    ax = np.array([arm[0], arm[1], 0.0])
    a = np.array([x, d, g + h - 0.12]); b = a + ax * 1.0 + np.array([0, 0, 0.10])
    K.beam(mb, a, b, 0.05, 0.05)
    c = b + ax * 0.22
    K.obox(mb, c - ax * 0.30 - np.array([-ax[1], ax[0], 0]) * 0.11 - np.array([0, 0, 0.05]), ax, np.array([-ax[1], ax[0], 0.0]), (0, 0, 1), (0.6, 0.22, 0.10), col=(0.36, 0.37, 0.37))


def banner(mb, meta, R):
    """GRAN TORNEO DE CHAPITAS, strung between two lamp posts at the top of the steps of the plaza: from the pitcher's
    spot it hangs over the batter, with the clock tower above it."""
    d = -8.2
    xa, xb = 3.95, -3.95                                              # the text reads from east to west for who looks south
    for x in (xa, xb):
        lamp_post(mb, x, d, PLAZA_H, arm=(0, -1))
        mb_box = meta.box((x - 0.1, d - 0.1, 0.0), (x + 0.1, d + 0.1, PLAZA_H + 5.4), "pole", "poste")
    r = R["pancarta"]
    u0, v0, u1, v1 = r["uv"]
    x0, x1 = xa - 0.08, xb + 0.08
    w = abs(x1 - x0); hgt = w * r["size"][1] / r["size"][0]
    top = PLAZA_H + 3.62
    nx, nz = 21, 5
    P = np.zeros((nz, nx, 3)); UV = np.zeros((nz, nx, 2))
    for i in range(nz):
        for j in range(nx):
            fu = j / (nx - 1); fv = i / (nz - 1)
            sag = 0.10 * math.sin(math.pi * fu)
            belly = 0.07 * math.sin(math.pi * fu) * (0.4 + 0.6 * fv) + 0.02 * math.sin(fu * 17.0) * fv
            P[i, j] = (x0 + (x1 - x0) * fu, d + belly, top - sag - hgt * fv)
            UV[i, j] = (u0 + (u1 - u0) * fu, v1 + (v0 - v1) * fv)
    mb.set(node="ropa", mat="pancarta", nolm=True, col=(1, 1, 1))
    K.patch(mb, P, uv=UV, st=UV, hint=(0, 1, 0), chart=None)
    mb.set(nolm=False)
    meta.mark("pancarta", ((xa + xb) / 2, d, top - hgt / 2), size=[w, hgt], text="GRAN TORNEO DE CHAPITAS")


def torus(mb, c, R, r, axis, n=14, m=5, col=None):
    """Tyre: ring of radius R around `axis` through c (no lightmap chart)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    t = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(axis, t); e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
    P = np.zeros((m + 1, n + 1, 3))
    for i in range(m + 1):
        b = 2 * math.pi * i / m
        for j in range(n + 1):
            a = 2 * math.pi * j / n
            rad = e1 * math.cos(a) + e2 * math.sin(a)
            P[i, j] = np.asarray(c, float) + rad * (R + r * math.cos(b)) + axis * r * math.sin(b)
    K.patch(mb, P, col=col, chart=None, hint=None)
    # make sure it faces out: compare one triangle with the outward direction
    return P


def moto(mb, meta, x, d, g, yaw, paint, name):
    """A small street motorbike on its side stand.  Frame: x forward, y left, z up."""
    lean = math.radians(-9.0)
    F = K.trans(x, d, g) @ K.rot_z(yaw) @ K.rot_x(lean)
    dark = (0.06, 0.06, 0.065)
    with K.xf(mb, F):
        # tyres and seat
        mb.set(node="mobiliario", mat="caucho", nolm=True, col=(1, 1, 1))
        for wx_ in (-0.62, 0.63):
            torus(mb, (wx_, 0.0, 0.295), 0.245, 0.05, (0, 1, 0), n=14, m=5)
        K.extrude(mb, [(-0.66, 0.70), (-0.06, 0.70), (-0.02, 0.79), (-0.62, 0.81)], (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), 0.25, one_chart=False)
        # chrome and bare metal
        mb.set(mat="cromo", col=(1, 1, 1))
        for wx_ in (-0.62, 0.63):
            mb.cyl((wx_, -0.035, 0.295), (wx_, 0.035, 0.295), 0.20, 0.20, n=12, caps=(True, True))
        for sy in (-1, 1):
            mb.tube([(0.63, sy * 0.075, 0.295), (0.44, sy * 0.075, 0.80), (0.40, sy * 0.075, 0.95)], 0.02, n=5)
            mb.tube([(-0.62, sy * 0.10, 0.30), (-0.36, sy * 0.10, 0.66)], 0.018, n=5)
        mb.tube([(0.39, -0.33, 1.02), (0.37, -0.12, 0.97), (0.37, 0.12, 0.97), (0.39, 0.33, 1.02)], 0.014, n=5)
        mb.tube([(0.10, -0.14, 0.33), (-0.30, -0.15, 0.30), (-0.80, -0.16, 0.38)], [0.022, 0.03, 0.04], n=6, caps=True)
        mb.cyl((0.44, 0.0, 0.86), (0.535, 0.0, 0.86), 0.085, 0.095, n=10, caps=(False, False))
        mb.tube([(-0.05, 0.12, 0.30), (-0.10, 0.27, 0.02)], 0.012, n=4)                       # side stand
        # painted parts (lightmapped)
        M(mb, "metal_pintado", node="mobiliario", lm=1, nolm=False, dens=1.0, col=paint)
        K.extrude(mb, [(-0.04, 0.63), (0.40, 0.63), (0.46, 0.74), (0.36, 0.85), (0.04, 0.83), (-0.05, 0.73)], (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), 0.25)
        K.extrude(mb, [(-0.86, 0.60), (-0.62, 0.62), (-0.62, 0.70), (-0.90, 0.72)], (0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), 0.20)
        an = np.linspace(math.radians(35), math.radians(150), 7)                               # front mudguard
        P = np.zeros((2, len(an), 3))
        for j, a in enumerate(an):
            P[0, j] = (0.63 + 0.33 * math.cos(a), -0.06, 0.295 + 0.33 * math.sin(a)); P[1, j] = (0.63 + 0.33 * math.cos(a), 0.06, 0.295 + 0.33 * math.sin(a))
        K.patch(mb, P, hint=(0, 0, 1))
        mb.set(col=dark)
        K.slab(mb, (-0.24, -0.12, 0.26), (0.20, 0.12, 0.60))                                   # engine
        K.slab(mb, (-0.50, -0.09, 0.42), (-0.24, 0.09, 0.66))
        K.face(mb, [(0.536, -0.075, 0.795), (0.536, 0.075, 0.795), (0.536, 0.075, 0.925), (0.536, -0.075, 0.925)], (1, 0, 0), col=(0.8, 0.8, 0.74))   # lamp glass
        K.face(mb, [(-0.905, -0.07, 0.62), (-0.905, 0.07, 0.62), (-0.905, 0.07, 0.70), (-0.905, -0.07, 0.70)], (-1, 0, 0), col=(0.5, 0.03, 0.02))
    meta.box((x - 0.55, d - 0.55, 0.0), (x + 0.55, d + 0.55, g + 1.05), "prop", name)


def build(mb, meta, holes, detail=1):
    R = (_json("rotulos.json") or {}).get("rects")
    mosaic(mb, meta)
    if R:
        signs(mb, meta, holes, R)
        aires(mb, meta, R)
        banner(mb, meta, R)
    street_decals(mb, meta)
    moto(mb, meta, -5.2, -9.5, PLAZA_H, math.radians(62), (0.05, 0.10, 0.38), "moto_a")
    moto(mb, meta, -6.4, -9.9, PLAZA_H, math.radians(74), (0.50, 0.05, 0.03), "moto_b")
    moto(mb, meta, -7.7, -9.6, PLAZA_H, math.radians(55), (0.07, 0.07, 0.075), "moto_c")
    lamp_post(mb, 8.4, -9.6, PLAZA_H, arm=(-1, 0))
    meta.box((8.3, -9.7, 0.0), (8.5, -9.5, PLAZA_H + 5.4), "pole", "poste")
    mb.set(nolm=False)
