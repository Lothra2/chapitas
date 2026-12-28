"""Procedural construction of the Cancha de Honor stage (numpy only; the floor is cut with Blender's Delaunay).

build() returns (mb, meta): mb is a meshkit.MB with every mesh grouped by (node, material, lightmap atlas) and meta holds
colliders / landmarks / lamps / play field for stage.json.

Authoring space: x = game X, d = distance from the plate = game -Z, h = height.  North (El Avila) is +d, west is -x.
The key light comes from the east stand side, a little from behind the batter: shadows fall toward -x and +d.
"""
import cfg
from cfg import *
import math, zlib
import numpy as np
from meshkit import MB, V, unit
import matlib
import stage_build as SB
from stage_build import Meta
K = prestado("kit")
from kit import rgb, M

S0, S1 = LM_SPLIT_D

# ------------------------------------------------------------------ paint (linear, it multiplies a near white base)
AZUL_PISO = rgb("27558f")                 # the whole court is one blue with white lines, as it was around 2005
RAYA = rgb("dcd8ca")

CRUDO = (0.31, 0.30, 0.28)              # raw concrete of the strip around the paint
AZUL = rgb("1d4f9c")                      # the tube railings
BLANCO = (0.86, 0.85, 0.80)
PALIDO = (0.80, 0.79, 0.75)
OSCURO = (0.30, 0.295, 0.285)
AMARILLO = rgb("e2a81c")
ROJO = rgb("a8231c")
GRIS_M = (0.46, 0.475, 0.48)
NEGRO = (0.03, 0.03, 0.034)

HALOS = []                                # filled by the builders: glow cards that look at the play


def seed_of(name):
    return zlib.crc32(name.encode()) & 0xffffff


def vnoise(x, d, scale, seed):
    """Cheap smooth value noise in [0, 1] for vertex tints."""
    rs = np.random.RandomState(seed)
    g = rs.rand(64, 64)
    fx = (np.asarray(x, float) / scale) % 63.0; fd = (np.asarray(d, float) / scale) % 63.0
    x0 = np.floor(fx); y0 = np.floor(fd)
    ix = x0.astype(int) % 63; iy = y0.astype(int) % 63
    tx = fx - x0; ty = fd - y0
    tx = tx * tx * (3 - 2 * tx); ty = ty * ty * (3 - 2 * ty)
    a = g[iy, ix]; b = g[iy, ix + 1]; c = g[iy + 1, ix]; e = g[iy + 1, ix + 1]
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + e * tx) * ty


def flat(mb, x0, x1, d0, d1, h, nx=1, nd=1, col=None, colfn=None, hfn=None, up=True):
    """Horizontal rectangle (or height field) with world aligned texture and lightmap coordinates."""
    xs = np.linspace(x0, x1, nx + 1); ds = np.linspace(d0, d1, nd + 1)
    P = np.zeros((nd + 1, nx + 1, 3)); P[..., 0] = xs[None, :]; P[..., 1] = ds[:, None]
    P[..., 2] = h if hfn is None else hfn(P[..., 0], P[..., 1])
    C = col
    if colfn is not None:
        C = colfn(P[..., 0], P[..., 1])
    return K.patch(mb, P, uv=P[..., :2] * mb.uvs, st=P[..., :2].copy(), hint=(0, 0, 1 if up else -1), col=C)


def tubo(mb, a, b, r, n=6, col=None, dens=0.35, caps=(False, False)):
    """A steel tube with its own (tiny) lightmap chart."""
    old = mb.dens
    mb.dens = dens
    ch = mb.cyl(a, b, r, r, n=n, caps=caps, col=col)
    mb.dens = old
    return ch


# =====================================================================================================================
# the floor: one opaque mesh cut along every painted line
# =====================================================================================================================
LW = 0.08                                 # width of the lines


def _rect(x0, x1, d0, d1):
    return [(x0, d0), (x1, d0), (x1, d1), (x0, d1)]


def _area(sur, r):
    """Outline of the goal area from the west post side to the east one: two quarter circles joined by a straight."""
    g = LINEA_S if sur else LINEA_N
    s = 1.0 if sur else -1.0
    px = ARCO["w"] / 2
    a = np.linspace(math.pi, math.pi / 2, 17)
    izq = [(-px + r * math.cos(t), g + s * r * math.sin(t)) for t in a]
    der = [(-x, d) for x, d in izq[::-1]]
    return izq + der


def en_area(x, d, r=AREA_R):
    px = ARCO["w"] / 2
    ax = max(0.0, abs(x) - px)
    for g, s in ((LINEA_S, 1), (LINEA_N, -1)):
        y = (d - g) * s
        if y >= 0 and math.hypot(ax, y) < r:
            return True
    return False


def zona(x, d):
    if not (abs(x) < MEDIA + BORDE and LINEA_S - BORDE < d < LINEA_N + BORDE):
        return "crudo"
    dentro = abs(x) < MEDIA and LINEA_S < d < LINEA_N
    if not dentro:
        return "borde"
    if abs(x) > MEDIA - LW or d < LINEA_S + LW or d > LINEA_N - LW or abs(d - CENTRO) < LW / 2:
        return "raya"
    rc = math.hypot(x, d - CENTRO)
    if 3.0 - LW < rc < 3.0 or rc < 0.10:
        return "raya"
    if en_area(x, d) and not en_area(x, d, AREA_R - LW):
        return "raya"
    for g, s in ((LINEA_S, 1), (LINEA_N, -1)):
        if math.hypot(x, d - (g + s * 10.0)) < 0.10:
            return "raya"
        q = math.hypot(MEDIA - abs(x), d - g)
        if 0.30 - LW < q < 0.30:
            return "raya"
    if rc < 3.0:
        return "circulo"
    if en_area(x, d):
        return "area"
    return "campo"


def pista(mb, meta):
    import bpy  # noqa: F401  (mathutils comes with it)
    from mathutils.geometry import delaunay_2d_cdt
    from mathutils import Vector
    pts, seg = [], []

    def poly(P, cerrado=True):
        b = len(pts)
        pts.extend(P)
        n = len(P)
        for i in range(n if cerrado else n - 1):
            seg.append((b + i, b + (i + 1) % n))

    X0, X1, D0, D1 = VALLA["x0"], VALLA["x1"], GS["d"], VALLA["d"]
    poly(_rect(X0, X1, D0, D1))
    poly(_rect(-MEDIA - BORDE, MEDIA + BORDE, LINEA_S - BORDE, LINEA_N + BORDE))
    poly(_rect(-MEDIA, MEDIA, LINEA_S, LINEA_N))
    poly(_rect(-MEDIA + LW, MEDIA - LW, LINEA_S + LW, LINEA_N - LW))
    for s in (-1, 1):
        poly([(-MEDIA + LW, CENTRO + s * LW / 2), (MEDIA - LW, CENTRO + s * LW / 2)], False)
    for r, n in ((3.0, 48), (3.0 - LW, 48), (0.10, 8)):
        poly([(r * math.cos(2 * math.pi * i / n), CENTRO + r * math.sin(2 * math.pi * i / n)) for i in range(n)])
    for sur in (True, False):
        for r in (AREA_R, AREA_R - LW):
            poly(_area(sur, r), False)
        g, s = (LINEA_S, 1) if sur else (LINEA_N, -1)
        poly([(0.10 * math.cos(2 * math.pi * i / 8), g + s * 10.0 + 0.10 * math.sin(2 * math.pi * i / 8)) for i in range(8)])
        for sx in (-1, 1):
            for r in (0.30, 0.30 - LW):
                poly([(sx * (MEDIA - r * math.cos(t)), g + s * r * math.sin(t)) for t in np.linspace(0, math.pi / 2, 6)], False)
    # loose points: the stains of the paint are vertex colours and need vertices
    rs = np.random.RandomState(4)
    for x in np.arange(X0 + 0.9, X1 - 0.3, 1.35):
        for d in np.arange(D0 + 0.8, D1 - 0.3, 1.35):
            pts.append((x + rs.uniform(-0.3, 0.3), d + rs.uniform(-0.3, 0.3)))
    r = delaunay_2d_cdt([Vector(p) for p in pts], seg, [], 0, 1e-5)
    P2 = np.array([(p.x, p.y) for p in r[0]]); T = np.array([list(f) for f in r[2]], int)
    e1, e2 = P2[T[:, 1]] - P2[T[:, 0]], P2[T[:, 2]] - P2[T[:, 0]]
    ar = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    T = np.where((ar < 0)[:, None], T[:, [0, 2, 1]], T)[np.abs(ar) > 1e-9]
    c = P2[T].mean(1)
    Z = np.array([zona(*q) for q in c])
    M(mb, "cancha", node="cancha", lm=0, nolm=False, dens=1.0, col=(1, 1, 1))
    ch = mb.new_chart()
    n1, n2, n3 = vnoise(P2[:, 0], P2[:, 1], 2.3, 5), vnoise(P2[:, 0] + 40, P2[:, 1], 6.5, 6), vnoise(P2[:, 0], P2[:, 1] + 70, 1.1, 7)
    d_ = P2[:, 1]; x_ = P2[:, 0]
    # dust and rubber: darker toward the corners and the stands, polished and paler where everybody plays
    orilla = np.clip((np.abs(x_) - 9.0) / 4.5, 0, 1)
    trote = np.exp(-((np.abs(x_) - 2.6) / 3.4) ** 2) * np.exp(-((d_ - 12) / 15.0) ** 4)
    base = (0.80 + 0.30 * n1 * n2 + 0.10 * (n3 - 0.5)) * (1 - 0.16 * orilla) + 0.05 * trote
    TONO = dict(campo=AZUL_PISO, circulo=AZUL_PISO, area=AZUL_PISO, borde=AZUL_PISO, raya=RAYA, crudo=CRUDO)
    for z, col in TONO.items():
        t = T[Z == z]
        if not len(t):
            continue
        idx, inv = np.unique(t.reshape(-1), return_inverse=True)
        q = P2[idx]
        k = base[idx][:, None] * np.asarray(col)[None, :]
        # years of sun and rain take the colour out of the paint: it drifts to a chalky pale blue in patches, and the lines get dirty
        g = (0.06 + 0.26 * n2[idx] * (0.5 + n1[idx]))[:, None] if z not in ("raya", "crudo") else (0.02 + 0.20 * n2[idx] * n3[idx])[:, None] * (z == "raya")
        k = k * (1 - g) + g * (np.array([0.235, 0.29, 0.36]) if z != "raya" else np.array([0.20, 0.21, 0.23])) * base[idx][:, None]
        mb.raw(np.column_stack([q, np.zeros(len(q))]), inv.reshape(-1, 3), q * mb.uvs, q, ch, k)
    meta.anchors["cancha"] = [dict(chart=ch, d0=D0, d1=D1)]
    meta.box((X0, D0, -0.5), (X1, D1, 0.0), "ground", "cancha")
    # ---- the worn places: raw concrete showing through, alpha blended over the paint
    mb.set(node="cancha", col=(1, 1, 1))
    xs = np.linspace(-MEDIA - BORDE, MEDIA + BORDE, 19); ds = np.linspace(LINEA_S - BORDE, LINEA_N + BORDE, 31)
    G = np.zeros((len(ds), len(xs), 3)); G[..., 0] = xs[None, :]; G[..., 1] = ds[:, None]; G[..., 2] = 0.003
    a = 0.12 + 0.66 * vnoise(G[..., 0] + 11, G[..., 1] + 3, 3.7, 21) ** 1.6
    a += 0.20 * np.exp(-(G[..., 0] / 2.6) ** 2)                                                          # the lane from goal to goal
    a += 0.42 * np.exp(-(np.hypot(G[..., 0], G[..., 1] - LINEA_N + 1.5) / 3.2) ** 2) + 0.40 * np.exp(-(np.hypot(G[..., 0], G[..., 1] - LINEA_S - 1.5) / 3.2) ** 2)
    a += 0.20 * np.exp(-(np.hypot(G[..., 0], G[..., 1] - CENTRO) / 3.0) ** 2)
    C = np.ones(G.shape[:2] + (4,)); C[..., 3] = np.clip(a, 0.04, 0.92)
    M(mb, "desgaste")
    Gv = G.reshape(-1, 3); T2 = K.grid_tris(len(ds), len(xs))
    mb.raw(Gv, T2, Gv[:, :2] * mb.uvs, Gv[:, :2], ch, C.reshape(-1, 4), borrow=True)


# =====================================================================================================================
# stands
# =====================================================================================================================
RIS = 0.34                                # share of a row's texture taken by the riser (textures.py paints it like that)


def graderio(mb, P, filas, s0, s1, h_ini, fuera, dens=0.3, tono=None, ns=None, seed=1, ch=None, t0=0.0, mapa=4.0):
    """Rows of a concrete stand.  P(s, q, h) -> (x, d, h); filas = [(q front, q back, h)]; fuera = direction of the court.
    The texture of `grada` holds one row per repeat: v 0..RIS is the riser, RIS..1 the tread."""
    M(mb, "grada", nolm=False, dens=dens)
    ns = ns or max(2, int((s1 - s0) / 2.6))
    ss = np.linspace(s0, s1, ns + 1)
    ch = mb.new_chart() if ch is None else ch
    t = t0
    h = h_ini
    base = np.asarray(tono or (1, 1, 1), float)
    corre = lambda k: (k * 0.382 + seed * 0.171) % 1.0             # the same stain never sits on two rows, one above the other
    for k, (qa, qb, hk) in enumerate(filas):
        # riser
        if hk - h > 1e-4:
            G = np.array([[P(s, qa, h) for s in ss], [P(s, qa, hk) for s in ss]], float)
            uv = np.zeros((2, len(ss), 2)); uv[..., 0] = ss / mapa + corre(k); uv[0, :, 1] = k; uv[1, :, 1] = k + RIS
            st = np.zeros((2, len(ss), 2)); st[..., 0] = ss - s0; st[0, :, 1] = t; st[1, :, 1] = t + hk - h
            w = 0.80 + 0.26 * vnoise(ss, np.full(len(ss), k * 3.1), 3.0, seed)
            C = np.repeat((w[:, None] * base)[None], 2, 0)
            K.patch(mb, G, uv=uv, st=st, hint=fuera, col=C, chart=ch)
            t += hk - h + 0.02
        G = np.array([[P(s, qa, hk) for s in ss], [P(s, qb, hk) for s in ss]], float)
        uv = np.zeros((2, len(ss), 2)); uv[..., 0] = ss / mapa + corre(k); uv[0, :, 1] = k + RIS; uv[1, :, 1] = k + 1.0
        L = abs(qb - qa)
        st = np.zeros((2, len(ss), 2)); st[..., 0] = ss - s0; st[0, :, 1] = t; st[1, :, 1] = t + L
        w = 0.84 + 0.26 * vnoise(ss, np.full(len(ss), k * 3.1 + 20), 3.4, seed + 1)
        C = np.repeat((w[:, None] * base)[None], 2, 0)
        K.patch(mb, G, uv=uv, st=st, hint=(0, 0, 1), col=C, chart=ch)
        t += L + 0.02
        h = hk
    return ch, t


def escalera(mb, P, filas, sc, h_ini, ancho=1.0, dens=0.3, piso=None):
    """Half steps that turn the rows into a stair aisle centred at s = sc."""
    M(mb, "concreto", nolm=False, dens=dens, col=(0.92, 0.90, 0.86))
    h = h_ini
    for k, (qa, qb, hk) in enumerate(filas):
        if k == 0:
            q0 = qa - (qb - qa) * 0.5 if piso is None else piso
            lo, hi = P(sc - ancho / 2, q0, h), P(sc + ancho / 2, qa, h + (hk - h) / 2)
        else:
            pa, pb, _ = filas[k - 1]
            lo, hi = P(sc - ancho / 2, pa + (pb - pa) * 0.5, h), P(sc + ancho / 2, pb, h + (hk - h) / 2)
        a = np.minimum(lo, hi); b = np.maximum(lo, hi)
        mb.box(a, b, faces="xXyYZ", one_chart=True)
        h = hk


def baranda(mb, pts, h=0.95, barras=(0.5, 0.95), paso=2.4, r=0.026, col=AZUL, n=6, dens=0.3, node=None):
    """Tube railing along a polyline of floor points (x, d, h)."""
    M(mb, "metal_pintado", nolm=False, dens=dens, col=col)
    if node:
        mb.set(node=node)
    pts = [np.asarray(p, float) for p in pts]
    for a, b in zip(pts[:-1], pts[1:]):
        L = float(np.linalg.norm(b - a))
        for z in barras:
            tubo(mb, a + [0, 0, z], b + [0, 0, z], r, n=n, dens=dens)
        m = max(1, int(round(L / paso)))
        for i in range(m + 1):
            p = a + (b - a) * i / m
            tubo(mb, p, p + [0, 0, h], r * 1.05, n=n, dens=dens)


def grada_oeste(mb, meta):
    N = "gradas"
    g = GO
    baja, pasillo, alta = filas_oeste()
    P = lambda s, q, h: (q, s, h)
    d0, d1 = g["d0"], g["d1"]
    mb.set(node=N, lm=1)
    # ---- front wall with the painted name (detalle.py)
    M(mb, "concreto", dens=0.55, col=(0.88, 0.87, 0.83), nolm=False)
    ch = mb.new_chart()
    n = 16
    ds = np.linspace(d0, d1, n + 1)
    w = 0.80 + 0.28 * vnoise(ds, ds * 0, 3.0, 31)
    G = np.array([[(g["x"], d, 0.0) for d in ds], [(g["x"], d, 0.16) for d in ds], [(g["x"], d, g["h0"]) for d in ds]])
    st = np.zeros((3, n + 1, 2)); st[..., 0] = ds - d0; st[..., 1] = np.array([0, 0.16, g["h0"]])[:, None]
    C = np.stack([np.stack([w * k * 0.88, w * k * 0.87, w * k * 0.83], -1) for k in (0.55, 0.92, 1.0)])
    K.patch(mb, G, uv=st * mb.uvs, st=st, hint=(1, 0, 0), col=C, chart=ch)
    meta.anchors["muro_oeste"] = dict(chart=ch, x=g["x"], d0=d0)
    # ---- lower tier, aisle, upper tier
    mb.set(node=N, lm=1)
    graderio(mb, P, [(a, b, h) for a, b, h in baja], d0, d1, g["h0"], (1, 0, 0), dens=0.36, seed=41)
    M(mb, "grada", dens=0.36)
    ch = mb.new_chart()
    ss = np.linspace(d0, d1, 17)
    G = np.array([[(pasillo[0], s, pasillo[2]) for s in ss], [(pasillo[1], s, pasillo[2]) for s in ss]])
    uv = np.zeros((2, 17, 2)); uv[..., 0] = ss / 4.0; uv[0, :, 1] = RIS + 0.06; uv[1, :, 1] = 1.0
    st = np.zeros((2, 17, 2)); st[..., 0] = ss - d0; st[1, :, 1] = g["pasillo"]
    w = 0.80 + 0.26 * vnoise(ss, ss * 0 + 9, 3.2, 47)
    K.patch(mb, G, uv=uv, st=st, hint=(0, 0, 1), col=np.repeat(np.repeat(w[None, :, None], 2, 0), 3, 2), chart=ch)
    graderio(mb, P, [(a, b, h) for a, b, h in alta], d0, d1, pasillo[2], (1, 0, 0), dens=0.34, seed=43)
    for s in ESC_O1:
        escalera(mb, P, baja, min(max(s, d0 + 0.5), d1 - 0.5), 0.0, dens=0.34, piso=g["x"] + 0.36)
    for s in ESC_O2:
        escalera(mb, P, alta, min(max(s, d0 + 0.5), d1 - 0.5), pasillo[2], dens=0.34, piso=pasillo[1] + 0.33)
    # ---- the exits: small pale cabins on the aisle
    hp = pasillo[2]
    for a, b in VOMITORIOS:
        x0, x1 = -21.55, -19.62
        a, b = max(a, d0 + 0.02), min(b, d1)
        M(mb, "concreto", dens=0.4, col=PALIDO)
        for q0, q1 in ((a, a + 0.16), (b - 0.16, b)):
            K.slab(mb, (x0, q0, hp), (x1, q1, hp + 2.25), faces="xXyY")
        K.slab(mb, (x0 - 0.1, a - 0.10, hp + 2.25), (x1 + 0.18, b + 0.10, hp + 2.40))
        M(mb, "interior", col=(1, 1, 1))
        K.fquad(mb, (x0 + 0.2, a + 0.16, hp), (x0 + 0.2, b - 0.16, hp), (x0 + 0.2, b - 0.16, hp + 2.25), (x0 + 0.2, a + 0.16, hp + 2.25), (1, 0, 0))
        meta.roof((x0, a, hp), (x1, b, hp + 2.4), "salida", "roof")
    # ---- parapet behind the last row, with its thin rail
    x, ht, hp2 = PARAPETO["x"], alta[-1][2], PARAPETO["h"]
    M(mb, "liso", dens=0.36, col=PALIDO)
    ch = mb.new_chart()
    G = np.array([[(x, d, ht) for d in ss], [(x, d, hp2) for d in ss], [(x - 0.18, d, hp2) for d in ss]])
    st = np.zeros((3, 17, 2)); st[..., 0] = ss - d0; st[..., 1] = np.array([0, hp2 - ht, hp2 - ht + 0.18])[:, None]
    w = 0.84 + 0.2 * vnoise(ss, ss * 0 + 4, 4.0, 51)
    C = np.stack([np.stack([w * k * c for c in PALIDO], -1) for k in (0.74, 1.0, 0.8)])
    K.patch(mb, G, uv=st * mb.uvs, st=st, hint=(1, 0, 0.4), col=C, chart=ch)
    M(mb, "metal_pintado", col=GRIS_M)
    tubo(mb, (x - 0.09, d0, hp2 + 0.16), (x - 0.09, d1, hp2 + 0.16), 0.022, n=6)
    # what is behind the parapet, dark
    M(mb, "interior", col=(1, 1, 1))
    K.fquad(mb, (-28.6, d0, 0.0), (-28.6, d1, 0.0), (-28.6, d1, TECHO["hb"] - 0.6), (-28.6, d0, TECHO["hb"] - 0.6), (1, 0, 0))
    # ---- side walls: a stepped slab, hollow and dark below
    prof = [(g["x"], 0.0), (g["x"], g["h0"])]
    for a, b, h in baja + [pasillo] + alta:
        prof += [(a, h), (b, h)]
    prof += [(x, hp2), (x - 0.18, hp2), (x - 0.18, 0.0)]
    for d, s in ((d1, 1), (d0, -1)):
        M(mb, "concreto", dens=0.3, col=(0.80, 0.785, 0.75))
        ch = mb.new_chart()
        for i in range(1, len(prof) - 2):                     # vertical slices down to 1.0 m below the profile
            (xa, ha), (xb_, hb_) = prof[i], prof[i + 1]
            if abs(xa - xb_) < 1e-6:
                continue
            hh = min(ha, hb_)
            lo = max(0.0, hh - 1.05)
            K.fquad(mb, (xa, d, lo), (xb_, d, max(0.0, lo)), (xb_, d, hh), (xa, d, hh), (0, s, 0), chart=ch,
                    st=[[-xa, lo], [-xb_, lo], [-xb_, hh], [-xa, hh]])
        M(mb, "interior", col=(1, 1, 1))
        for i in range(1, len(prof) - 2):
            (xa, ha), (xb_, hb_) = prof[i], prof[i + 1]
            hh = min(ha, hb_)
            if abs(xa - xb_) < 1e-6 or hh - 1.05 <= 0:
                continue
            K.fquad(mb, (xa, d - s * 0.12, 0), (xb_, d - s * 0.12, 0), (xb_, d - s * 0.12, hh - 1.0), (xa, d - s * 0.12, hh - 1.0), (0, s, 0))
    # ---- railings: along the front (open at the stairs) and along the aisle
    cortes = sorted(min(max(s, d0 + 0.5), d1 - 0.5) for s in ESC_O1)
    a = d0 + 0.06
    for c in cortes + [d1 + 0.5]:
        b = min(c - 0.55, d1 - 0.06)
        if b - a > 0.6:
            baranda(mb, [(g["x"] - 0.10, a, g["h0"]), (g["x"] - 0.10, b, g["h0"])], node=N)
        a = c + 0.55
    # ---- simulation: one box per row (a cap that lands there stays in the stands)
    for k, (a, b, h) in enumerate(baja + [pasillo] + alta):
        meta.roof((x - 0.2, d0, 0.0), (a, d1, h), "grada_oeste", "roof")
    meta.box((x - 1.2, d0, 0.0), (x, d1, hp2), "wall", "fondo_oeste")


def techo(mb, meta):
    """Roof of the west stand: thin slab over nine concrete frames, eight bays of 5 m."""
    N = "gradas"
    T = TECHO
    xf, xb, hf, hb, ca = T["xf"], T["xb"], T["hf"], T["hb"], T["canto"]
    dp = T["d_portico"]
    da, db = dp[-1] - 0.30, dp[0] + 0.30
    hu = lambda x: hf + (hb - hf) * (x - xf) / (xb - xf)          # underside
    ht = lambda x: hf + ca + (hb + 0.18 - hf - ca) * (x - xf) / (xb - xf)
    mb.set(node=N, lm=1, nolm=False)
    # underside: board marked, one strip per bay
    M(mb, "concreto", dens=0.32, col=(0.62, 0.61, 0.585))
    xs = np.linspace(xf - 0.02, xb, 5); ds = np.linspace(da, db, 25)
    G = np.array([[(x, d, hu(x)) for d in ds] for x in xs])
    st = np.zeros(G.shape[:2] + (2,)); st[..., 0] = ds - da; st[..., 1] = (np.abs(xs - xf) * 1.012)[:, None]
    K.patch(mb, G, uv=st[..., ::-1] * mb.uvs, st=st, hint=(0, 0, -1))
    # top: pale panels between dark ribs (seen by the flying cameras only)
    M(mb, "liso", dens=0.12, col=(0.70, 0.70, 0.67))
    G = np.array([[(x, d, ht(x)) for d in ds] for x in xs[[0, 4]]])
    st = np.zeros((2, len(ds), 2)); st[..., 0] = ds - da; st[1, :, 1] = 8.7
    K.patch(mb, G, uv=st * mb.uvs, st=st, hint=(0, 0, 1))
    M(mb, "concreto", dens=0.15, col=(0.34, 0.33, 0.32))
    for d in dp:
        K.beam(mb, (xf + 0.02, d, ht(xf) + 0.05), (xb, d, ht(xb) + 0.05), 0.34, 0.14, faces="xXYyZ")
    # front edge: dark and weathered, with the pale drip line under it; ends
    M(mb, "concreto", dens=0.42, col=(0.46, 0.45, 0.43))
    ch = mb.new_chart()
    w = 0.42 + 0.22 * vnoise(ds, ds * 0 + 2, 2.4, 61)
    G = np.array([[(xf, d, hf + 0.05) for d in ds], [(xf, d, hf + ca) for d in ds]])
    st = np.zeros((2, len(ds), 2)); st[..., 0] = ds - da; st[1, :, 1] = ca
    C = np.stack([np.stack([w * k] * 3, -1) for k in (1.0, 0.72)])
    K.patch(mb, G, uv=st * mb.uvs, st=st, hint=(1, 0, 0), col=C, chart=ch)
    meta.anchors["canto"] = dict(chart=ch, x=xf, d0=da, h0=hf + 0.05)
    M(mb, "liso", dens=0.3, col=PALIDO)
    K.slab(mb, (xf - 0.02, da, hf - 0.02), (xf + 0.05, db, hf + 0.05), faces="XZz")
    M(mb, "concreto", dens=0.3, col=(0.5, 0.49, 0.47))
    for d, s in ((db, 1), (da, -1)):
        K.face(mb, [(xf, d, hf), (xb, d, hu(xb)), (xb, d, ht(xb)), (xf, d, hf + ca)], (0, s, 0))
    K.fquad(mb, (xb, da, hb), (xb, db, hb), (xb, db, ht(xb)), (xb, da, ht(xb)), (-1, 0, 0))
    # the nine frames: tapered rib under the slab and the slanted column behind the parapet
    for i, d in enumerate(dp):
        M(mb, "concreto", dens=0.42, col=(0.66, 0.65, 0.62))
        poly = [(xf - 0.05, hu(xf - 0.05) + 0.01), (xf - 0.05, hu(xf) - 0.20), (-26.9, hu(-26.9) - 0.98), (-28.0, hu(-28.0) - 0.98), (xb + 0.1, hu(xb) - 0.35), (xb + 0.1, hu(xb) + 0.01)]
        K.extrude(mb, poly, (0, d, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), 0.34, skip=(5,))
        M(mb, "liso", dens=0.42, col=PALIDO)
        poly = [(-25.62, 0.0), (-26.35, 0.0), (-28.05, hu(-28.0) - 0.96), (-26.85, hu(-26.9) - 0.96)]
        K.extrude(mb, poly, (0, d, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), 0.30, skip=(0, 2))
    meta.roof((xb, da, hf), (xf, db, hb + 0.2), "techo_oeste", "roof")


def grada_este(mb, meta):
    N = "gradas"
    g = GE
    F = filas_este()
    P = lambda s, q, h: (q, s, h)
    mb.set(node=N, lm=1, col=(1, 1, 1))
    graderio(mb, P, F, g["d0"], g["d1"], 0.0, (-1, 0, 0), dens=0.36, seed=71)
    for s in ESC_E:
        escalera(mb, P, F, min(max(s, g["d0"] + 0.5), g["d1"] - 0.5), 0.0, dens=0.32, piso=g["x"] - 0.36)
    # north end: stepped slab, dark below
    for d, s in ((g["d1"], 1), (g["d0"], -1)):
        M(mb, "concreto", dens=0.35, col=(0.78, 0.765, 0.73))
        ch = mb.new_chart()
        for a, b, h in F:
            K.fquad(mb, (a, d, 0.0), (b, d, 0.0), (b, d, h), (a, d, h), (0, s, 0), chart=ch, st=[[a, 0], [b, 0], [b, h], [a, h]])
    for k, (a, b, h) in enumerate(F):
        meta.roof((a, g["d0"], 0.0), (F[-1][1] + 0.4, g["d1"], h), "grada_este", "roof")
    # the edge of the plaza: blue railing with three bars
    baranda(mb, [(19.55, -8.0, PLAZA_H), (19.55, g["d1"] + 0.4, PLAZA_H)], h=1.05, barras=(0.35, 0.70, 1.05), paso=2.7, node=N)


def grada_sur(mb, meta):
    N = "gradas"
    g = GS
    baja, pasillo, alta = filas_sur()
    P = lambda s, q, h: (s, q, h)
    x0, x1 = g["x0"], g["x1"]
    mb.set(node=N, lm=1, col=(1, 1, 1))
    graderio(mb, P, baja, x0, x1, 0.0, (0, 1, 0), dens=0.46, seed=81)
    M(mb, "grada", dens=0.46)
    ss = np.linspace(x0, x1, 14)
    G = np.array([[(s, pasillo[0], pasillo[2]) for s in ss], [(s, pasillo[1], pasillo[2]) for s in ss]])
    uv = np.zeros((2, 14, 2)); uv[..., 0] = ss / 4.0; uv[0, :, 1] = RIS + 0.06; uv[1, :, 1] = 1.0
    st = np.zeros((2, 14, 2)); st[..., 0] = ss - x0; st[1, :, 1] = g["pasillo"]
    w = 0.80 + 0.26 * vnoise(ss, ss * 0 + 9, 3.2, 83)
    K.patch(mb, G, uv=uv, st=st, hint=(0, 0, 1), col=np.repeat(np.repeat(w[None, :, None], 2, 0), 3, 2))
    graderio(mb, P, alta, x0, x1, pasillo[2], (0, 1, 0), dens=0.46, seed=85)
    for s in ESC_S:
        escalera(mb, P, baja, s, 0.0, dens=0.4, piso=g["d"] + 0.36)
        escalera(mb, P, alta, s, pasillo[2], dens=0.4, piso=pasillo[1] + 0.34)
    for k, (a, b, h) in enumerate(baja + [pasillo] + alta):
        meta.roof((x0, alta[-1][1] - 0.4, 0.0), (x1, a, h), "grada_sur", "roof")
    for x, s in ((x0, -1), (x1, 1)):
        M(mb, "concreto", dens=0.3, col=(0.78, 0.765, 0.73))
        ch = mb.new_chart()
        for a, b, h in baja + [pasillo] + alta:
            K.fquad(mb, (x, a, 0.0), (x, b, 0.0), (x, b, h), (x, a, h), (s, 0, 0), chart=ch, st=[[-a, 0], [-b, 0], [-b, h], [-a, h]])
    baranda(mb, [(-24.0, -15.2, PLAZA_H), (24.0, -15.2, PLAZA_H)], h=1.05, barras=(0.35, 0.70, 1.05), paso=2.7, node=N)
    # the corner between the two stands: a solid block with the stairs that come down from the plaza
    M(mb, "concreto", lm=1, dens=0.3, col=(0.78, 0.765, 0.73))
    K.slab(mb, (17.5, -15.0, 0.0), (19.8, -6.35, PLAZA_H), faces="xYZ")
    K.slab(mb, (-19.8, -15.0, 0.0), (-17.5, -6.35, PLAZA_H), faces="XYZ")
    for sx in (-1, 1):
        for k in range(8):
            a, b = 13.5 + 0.5 * k, 17.5
            K.slab(mb, (min(sx * a, sx * b), -8.4, 0.42 * k), (max(sx * a, sx * b), -6.35, 0.42 * (k + 1)), faces="xXYZ")


# =====================================================================================================================
# north side: base, chain link, stop net, shade cloth
# =====================================================================================================================
def valla(mb, meta):
    N = "valla"
    d, x0, x1 = VALLA["d"], VALLA["x0"], VALLA["x1"]
    hb, hm, hr = VALLA["base"], VALLA["malla"], VALLA["red"]
    M(mb, "concreto", node=N, lm=0, nolm=False, dens=1.0, col=(0.80, 0.79, 0.75))
    xs = np.linspace(x0, x1, 15)
    w = 0.80 + 0.28 * vnoise(xs, xs * 0, 2.6, 91)
    ch = mb.new_chart()
    G = np.array([[(x, d - 0.09, 0.0) for x in xs], [(x, d - 0.09, 0.12) for x in xs], [(x, d - 0.09, hb) for x in xs], [(x, d + 0.09, hb) for x in xs]])
    st = np.zeros((4, 15, 2)); st[..., 0] = xs - x0; st[..., 1] = np.array([0, 0.12, hb, hb + 0.18])[:, None]
    C = np.stack([np.stack([w * k * c for c in (0.80, 0.79, 0.75)], -1) for k in (0.5, 0.9, 1.0, 1.05)])
    K.patch(mb, G, uv=st * mb.uvs, st=st, hint=(0, -1, 0.3), col=C, chart=ch)
    meta.anchors["muro_norte"] = dict(chart=ch, d=d - 0.09, x0=x0)
    M(mb, "concreto", lm=1, dens=0.2)
    K.slab(mb, (x0, d + 0.089, 0.0), (x1, d + 0.09, hb), faces="Y")
    # posts and rails
    M(mb, "metal_pintado", lm=0, dens=0.6, col=GRIS_M)
    nposte = 9
    for i in range(nposte):
        x = x0 + 0.06 + (x1 - x0 - 0.12) * i / (nposte - 1)
        tubo(mb, (x, d, hb), (x, d, hm + 0.04), 0.030, n=7, dens=0.5)
        if i % 2 == 0:                                        # the tall ones hold the stop net
            tubo(mb, (x, d + 0.10, 0.0), (x, d + 0.10, hr + 0.14), 0.045, n=8, dens=0.5, col=(0.62, 0.63, 0.62), caps=(False, True))
    for z in (hb + 0.05, hm):
        tubo(mb, (x0, d, z), (x1, d, z), 0.021, n=6, dens=0.5)
    # chain link and stop net: alpha blended, no lightmap of their own (they borrow the light of the base)
    mb.set(node="mallas", nolm=False, lm=0)
    borde = lambda x: (float(np.clip(x - x0, 0, x1 - x0)), hb * 0.8)
    s = matlib.uvs("malla")
    M(mb, "malla", col=(1, 1, 1))
    for a, b in zip(xs[:-1], xs[1:]):
        for z0, z1 in ((hb + 0.05, hm),):
            q = [(a, d, z0), (b, d, z0), (b, d, z1), (a, d, z1)]
            mb.raw(np.array(q), [[0, 1, 2], [0, 2, 3]], [[a * s, z0 * s], [b * s, z0 * s], [b * s, z1 * s], [a * s, z1 * s]],
                   [borde(a), borde(b), borde(b), borde(a)], ch, (0.92, 0.94, 0.95, 1.0), borrow=True)
    M(mb, "red_alta", col=(1, 1, 1))
    s = matlib.uvs("red_alta")
    X = np.linspace(x0, x1, 41); Z = np.linspace(hm, hr + 0.05, 5)
    G = np.zeros((5, 41, 3))
    for i, z in enumerate(Z):
        for j, x in enumerate(X):
            f = ((x - x0) / 6.75) % 1.0
            sag = 0.16 * math.sin(math.pi * f) * (i / 4.0)                   # the cable hangs between the tall posts
            G[i, j] = (x, d + 0.10 + 0.10 * math.sin(math.pi * f) * math.sin(math.pi * i / 4), z - sag)
    uv = np.stack([G[..., 0] * s, np.repeat(Z[:, None], 41, 1) * s], -1)
    mb.raw(G.reshape(-1, 3), K.grid_tris(5, 41), uv.reshape(-1, 2), np.array([borde(p[0]) for p in G.reshape(-1, 3)]), ch, (1, 1, 1, 1), borrow=True)
    # shade cloth behind the goal: dark green, wrinkled, tied with wire (it is also the dark ground the cap is seen against)
    mb.set(node=N, lm=0, nolm=False)
    M(mb, "lona", dens=1.0, col=(1, 1, 1))
    X = np.linspace(-7.0, 7.0, 29); Z = np.linspace(hb + 0.03, 2.92, 6)
    G = np.zeros((6, 29, 3)); C = np.zeros((6, 29, 3))
    rs = np.random.RandomState(9)
    f1 = vnoise(X * 1.0, X * 0, 0.9, 93); f2 = vnoise(X, X * 0 + 5, 2.2, 94)
    for i, z in enumerate(Z):
        t = i / 5.0
        for j, x in enumerate(X):
            fu = (x + 7.0) / 14.0
            cuelga = 0.06 * abs(math.sin(math.pi * (x + 7.0) / 1.75)) * t ** 3          # it hangs from ties every 1.75 m
            G[i, j] = (x, d - 0.05 - 0.05 * f1[j] * math.sin(math.pi * t) - 0.03 * f2[j], z - cuelga)
            C[i, j] = np.array((1, 1, 1)) * (0.80 + 0.35 * f2[j] * (0.5 + 0.5 * t))
    G[5, 28] += (-0.75, -0.10, -0.62); G[5, 27] += (-0.25, -0.05, -0.20); G[4, 28] += (-0.35, -0.12, -0.25)       # one corner came loose
    L = np.stack(np.meshgrid(X + 7.0, Z - hb), -1)
    K.patch(mb, G, uv=L * mb.uvs, st=L, hint=(0, -1, 0), col=C)
    meta.box((x0, d - 0.06, 0.0), (x1, d + 0.06, hr), "wall", "malla_norte")


# =====================================================================================================================
def arco(mb, meta, norte):
    """A futsal goal: 3 x 2 m, square steel tube, tubular net frame.  The net is its own node (the game shakes the north one)."""
    A = ARCO
    g, s = (LINEA_N, 1.0) if norte else (LINEA_S, -1.0)         # s: the way out of the court
    t = A["t"]; w = A["w"] / 2; h = A["h"]
    N = "arcos"
    M(mb, "metal_pintado", node=N, lm=0, nolm=False, dens=1.6, col=(0.80, 0.79, 0.75))
    ch = None
    rojo = (0.42, 0.035, 0.03)
    # posts with the red bands of a futsal goal, faded
    for sx in (-1, 1):
        xa, xb = sorted((sx * w, sx * (w + t)))
        z = 0.0
        for k, (zz, col) in enumerate(((0.28, (0.50, 0.40, 0.33)), (0.60, BLANCO), (0.80, rojo), (1.20, BLANCO), (1.40, rojo), (h + t, BLANCO))):
            K.slab(mb, (xa, g - t / 2, z), (xb, g + t / 2, zz), faces="xXyY", col=col)
            z = zz
    x = -w - t
    for k, xx in enumerate((-w + 0.32, -w + 0.52, -0.42, -0.22, 0.22, 0.42, w - 0.52, w - 0.32, w + t)):
        K.slab(mb, (x, g - t / 2, h), (xx, g + t / 2, h + t), faces="yYzZ", col=BLANCO if k % 2 == 0 else rojo)
        x = xx
    # frame of the net
    M(mb, "metal_pintado", dens=0.6, col=(0.55, 0.55, 0.53))
    p0, p1 = 0.72, A["prof"]
    r = 0.018
    for sx in (-1, 1):
        xx = sx * (w + t / 2)
        tubo(mb, (xx, g, h + t * 0.5), (xx, g + s * p0, h - 0.02), r, dens=0.6)
        tubo(mb, (xx, g + s * p0, h - 0.02), (xx, g + s * p1, 0.02), r, dens=0.6)
        tubo(mb, (xx, g, 0.02), (xx, g + s * p1, 0.02), r, dens=0.6)
    tubo(mb, (-w - t / 2, g + s * p0, h - 0.02), (w + t / 2, g + s * p0, h - 0.02), r, dens=0.6)
    tubo(mb, (-w - t / 2, g + s * p1, 0.02), (w + t / 2, g + s * p1, 0.02), r, dens=0.6)
    # the net: back (it hangs a little), top and sides, 10 cm squares
    nodo = "red_norte" if norte else "red_sur"
    mb.set(node=nodo, mat="red_arco", nolm=True, col=(1, 1, 1), uvs=matlib.uvs("red_arco"))
    u = mb.uvs
    X = np.linspace(-w - t / 2, w + t / 2, 23)
    T_ = np.linspace(0, 1, 13)
    G = np.zeros((13, 23, 3)); UV = np.zeros((13, 23, 2))
    for i, q in enumerate(T_):
        for j, x in enumerate(X):
            fu = (x + w) / (2 * w)
            pan = math.sin(math.pi * min(1, max(0, fu)))
            dep = p0 + (p1 - p0) * q + 0.10 * math.sin(math.pi * q) * pan
            G[i, j] = (x, g + s * dep, (h - 0.02) * (1 - q) + 0.02 - 0.05 * pan * (1 - q) * 2 * q)
            UV[i, j] = (x * u, -q * 2.05 * u)
    K.patch(mb, G, uv=UV, st=UV, hint=(0, -s, 0), chart=None)
    Q = np.linspace(0, 1, 5)
    G = np.zeros((5, 23, 3)); UV = np.zeros((5, 23, 2))
    for i, q in enumerate(Q):
        for j, x in enumerate(X):
            pan = math.sin(math.pi * min(1, max(0, (x + w) / (2 * w))))
            G[i, j] = (x, g + s * p0 * q, h + t * 0.5 + (-0.02 - t * 0.5) * q - 0.07 * pan * math.sin(math.pi * q) - 0.0 * q)
            UV[i, j] = (x * u, q * p0 * u)
    K.patch(mb, G, uv=UV, st=UV, hint=(0, 0, 1), chart=None)
    for sx in (-1, 1):
        G = np.zeros((9, 6, 3)); UV = np.zeros((9, 6, 2))
        for i, q in enumerate(np.linspace(0, 1, 9)):
            lim = p0 + (p1 - p0) * q
            for j, f in enumerate(np.linspace(0, 1, 6)):
                G[i, j] = (sx * (w + t / 2 - 0.03 * math.sin(math.pi * f) * math.sin(math.pi * q)), g + s * lim * f, h * (1 - q) + 0.01)
                UV[i, j] = (lim * f * u, -q * 2.0 * u)
        K.patch(mb, G, uv=UV, st=UV, hint=(-sx, 0, 0), chart=None)
    mb.set(nolm=False)
    # ---- simulation
    e = t / 2
    for sx in (-1, 1):
        xx = sx * (w + e)
        meta.box((xx - e, g - e, 0.0), (xx + e, g + e, h + t), "pole", "palo_arco")
        a, b = sorted((g + s * 0.1, g + s * p1))
        meta.box((xx - 0.015, a, 0.0), (xx + 0.015, b, h - 0.12), "prop", "red_lado")
    meta.box((-w - t, g - e, h), (w + t, g + e, h + t), "pole", "travesano")
    a, b = sorted((g + s * (p1 - 0.05), g + s * (p1 + 0.02)))
    meta.box((-w, a, 0.0), (w, b, 1.0), "prop", "red_fondo")
    a, b = sorted((g + s * (p0 + 0.06), g + s * (p0 + 0.14)))
    meta.box((-w, a, 1.0), (w, b, h - 0.05), "prop", "red_fondo")
    # people walk around the goal: a box under the floor is enough for them (gfx/fildeo looks at names that start with poste)
    a, b = sorted((g - s * 0.10, g + s * (p1 + 0.1)))
    meta.box((-w - t - 0.05, a, -0.4), (w + t + 0.05, b, -0.1), "pole", "poste_red")


# =====================================================================================================================
def postes(mb, meta):
    """Floodlight poles.  luz_* heads only show where the light is: the lamps of the bake are in meta.lights."""
    def halo(p, r, mira, col=(1, 1, 1), mat="halo_foco"):
        HALOS.append((np.asarray(p, float), r, mira, col, mat))

    def cabeza(c, mira, w, h, prof=0.22, col=(0.30, 0.31, 0.32), brillo=(1, 1, 1), lm=1):
        """One lamp housing centred at c whose glass looks at `mira`."""
        c = np.asarray(c, float); e = np.asarray(mira, float) - c; e /= np.linalg.norm(e)
        ex = np.cross(e, (0, 0, 1.0)); ex /= np.linalg.norm(ex); ey = np.cross(ex, e)
        M(mb, "metal_pintado", lm=lm, nolm=False, dens=0.4, col=col)
        K.obox(mb, c - ex * w / 2 - ey * h / 2 - e * prof, ex, e, ey, (w, prof, h), faces="xXyzZ")
        M(mb, "luz_foco", nolm=True, col=brillo)
        q = [c + ex * a * w * 0.46 + ey * b * h * 0.44 + e * 0.004 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        K.fquad(mb, *q, e, chart=None, uv=[[0, 0], [1, 0], [1, 1], [0, 1]])
        mb.set(nolm=False)

    centro = (0.0, 12.0, 0.0)
    # ---- two poles at the north corners, in the frame of the batter
    for sx, x, hd in ((-1, -16.3, 7.95), (1, 12.1, 6.95)):
        d = 36.6
        base = 0.0
        M(mb, "metal_pintado", node="postes", lm=1, nolm=False, dens=0.5, col=(0.62, 0.63, 0.62))
        mb.cyl((x, d, base), (x, d, base + 0.6), 0.16, 0.16, n=10, caps=(False, True))
        mb.cyl((x, d, base + 0.6), (x, d, hd + 0.3), 0.095, 0.065, n=10, caps=(False, True))
        K.beam(mb, (x - 0.75, d, hd - 0.05), (x + 0.75, d, hd - 0.05), 0.07, 0.07)
        for k in (-1, 1):
            c = (x + 0.52 * k, d - 0.16, hd + 0.02)
            cabeza(c, (centro[0] + 3.0 * k, 16.0, 0.0), 0.62, 0.42)
        halo((x, d - 0.5, hd), 2.3, "bateo", (0.55, 0.58, 0.62))
        halo((x, d - 0.4, hd), 0.85, "bateo", (1.0, 0.98, 0.92))
        meta.box((x - 0.1, d - 0.1, 0.0), (x + 0.1, d + 0.1, hd), "pole", "luminaria")
        meta.lights.append(dict(name="esquina_%s" % ("o" if sx < 0 else "e"), type="spot", p=[x, hd - 0.1, -(d - 0.45)], hacia=[sx * 1.0, 0.0, -26.0], color=[1.0, 0.91, 0.76],
                                intensity=1000.0 if sx < 0 else 640.0, cone_deg=54.0 if sx < 0 else 62.0, penumbra=0.75, radius=0.13, baked=True))
    # ---- the edge of the west roof
    for d in (31.2, 21.2, 11.2, 1.2):
        c = (TECHO["xf"] + 0.42, d, TECHO["hf"] + 0.52)
        mira = (-8.0, 3.0 + (d - 1.2) * 0.84, 0.0)
        M(mb, "metal_pintado", node="postes", lm=1, nolm=False, dens=0.4, col=(0.30, 0.31, 0.32))
        K.beam(mb, (TECHO["xf"], d, c[2] - 0.1), (c[0] - 0.12, d, c[2]), 0.06, 0.06)
        cabeza(c, mira, 0.72, 0.42)
        halo((c[0] + 0.3, d, c[2] - 0.12), 1.7, "bateo", (0.5, 0.55, 0.62))
        halo((c[0] + 0.3, d, c[2] - 0.12), 0.7, "bateo", (1.0, 1.0, 0.96))
        meta.lights.append(dict(name="borde_%d" % int(d), type="spot", p=[c[0] + 0.25, c[2] - 0.05, -d], hacia=[mira[0], 0.0, -mira[1]], color=[1.0, 0.94, 0.84],
                                intensity=130.0 if d > 30 else 230.0 if d > 5 else 200.0, cone_deg=58.0, penumbra=0.75, radius=0.16, baked=True))
    # ---- one more at the south end of that roof: it rakes over the south stand, which the key light only sees from behind
    d = -4.2
    c = (TECHO["xf"] + 0.42, d, TECHO["hf"] + 0.52); mira = (-5.0, -11.2, 1.8)
    M(mb, "metal_pintado", node="postes", lm=1, nolm=False, dens=0.4, col=(0.30, 0.31, 0.32))
    K.beam(mb, (TECHO["xf"], d, c[2] - 0.1), (c[0] - 0.12, d, c[2]), 0.06, 0.06)
    cabeza(c, mira, 0.72, 0.42)
    halo((c[0] + 0.3, d - 0.1, c[2] - 0.12), 1.7, "centro", (0.5, 0.55, 0.62)); halo((c[0] + 0.3, d - 0.1, c[2] - 0.12), 0.7, "centro", (1.0, 1.0, 0.96))
    meta.lights.append(dict(name="sur_o", type="spot", p=[c[0] + 0.25, c[2] - 0.05, -d], hacia=[mira[0], mira[2], -mira[1]], color=[1.0, 0.90, 0.74],
                            intensity=700.0, cone_deg=58.0, penumbra=0.75, radius=0.16, baked=True))
    # and one of the lamps of the middle tower looks at the same stand
    meta.lights.append(dict(name="sur_e", type="spot", p=[21.2, 20.2, 1.0], hacia=[3.0, 1.8, 10.8], color=[1.0, 0.90, 0.74],
                            intensity=1250.0, cone_deg=38.0, penumbra=0.75, radius=0.20, baked=True))
    # ---- the three tall poles behind the east stand: the key light of the game stands for them
    for (x, d, h) in TORRES_CLAVE:
        M(mb, "metal_pintado", node="torres_clave", lm=1, nolm=False, dens=0.25, col=(0.60, 0.61, 0.60))      # they are the light: no shadow
        mb.cyl((x, d, PLAZA_H), (x, d, h), 0.24, 0.12, n=10, caps=(False, True))
        for r_, z in enumerate((h - 0.15, h - 0.95)):
            K.beam(mb, (x - 0.1, d - 1.9, z), (x - 0.1, d + 1.9, z), 0.09, 0.09)
            for k in range(4):
                c = (x - 0.32, d - 1.5 + 1.0 * k, z + 0.05)
                cabeza(c, (0.0, d + 9.0 + 1.5 * k, 0.0), 0.62, 0.46, prof=0.28)
        halo((x - 0.7, d, h - 0.5), 5.5, "centro", (0.42, 0.45, 0.50))
        halo((x - 0.6, d, h - 0.5), 2.2, "centro", (0.9, 0.92, 0.95))
        meta.box((x - 0.25, d - 0.25, 0.0), (x + 0.25, d + 0.25, h), "pole", "torre")
    # ---- two on the plaza at both ends of the south stand, warm
    for sx in (-1, 1):
        x, d, h = sx * 15.6, -16.4, PLAZA_H + 6.2
        M(mb, "metal_pintado", node="postes", lm=1, nolm=False, dens=0.4, col=(0.62, 0.63, 0.62))
        mb.cyl((x, d, PLAZA_H), (x, d, h), 0.10, 0.06, n=9, caps=(False, True))
        K.beam(mb, (x, d, h - 0.1), (x, d + 0.9, h), 0.05, 0.05)
        c = (x, d + 1.0, h)
        M(mb, "luz_ambar", nolm=True, col=(1, 1, 1))
        K.fquad(mb, (x - 0.13, d + 0.75, h - 0.07), (x + 0.13, d + 0.75, h - 0.07), (x + 0.13, d + 1.2, h - 0.07), (x - 0.13, d + 1.2, h - 0.07), (0, 0, -1), chart=None)
        mb.set(nolm=False)
        halo((x, d + 1.0, h - 0.2), 1.5, "norte", (0.75, 0.42, 0.16), "halo_ambar")
        halo((x, d + 1.0, h - 0.15), 0.5, "norte", (1.0, 0.8, 0.5), "halo_ambar")
        meta.lights.append(dict(name="plaza_%s" % ("o" if sx < 0 else "e"), type="spot", p=[x, h - 0.2, -(d + 1.0)], hacia=[x * 0.8, 0.0, -(d + 7.0)], color=[1.0, 0.60, 0.26],
                                intensity=110.0, cone_deg=140.0, penumbra=0.7, radius=0.12, baked=True))


def tubos_techo(mb, meta):
    """Fluorescent tubes under the roof of the west stand, one of them dead."""
    T = TECHO
    for i, d in enumerate([31.25 - 5.0 * k for k in range(8)]):
        x = -24.6
        z = T["hf"] + (T["hb"] - T["hf"]) * (x - T["xf"]) / (T["xb"] - T["xf"]) - 0.30
        M(mb, "metal_pintado", node="postes", lm=1, nolm=False, dens=0.4, col=(0.70, 0.70, 0.66))
        K.slab(mb, (x - 0.09, d - 0.72, z), (x + 0.09, d + 0.72, z + 0.07), faces="xXyYz")
        if i == 5:
            continue
        M(mb, "luz_tubo", nolm=True, col=(1, 1, 1))
        for dx in (-0.045, 0.045):
            K.fquad(mb, (x + dx - 0.018, d - 0.62, z - 0.012), (x + dx + 0.018, d - 0.62, z - 0.012), (x + dx + 0.018, d + 0.62, z - 0.012), (x + dx - 0.018, d + 0.62, z - 0.012), (0, 0, -1), chart=None)
        mb.set(nolm=False)
        meta.lights.append(dict(name="tubo_%d" % i, type="area", p=[x, z - 0.05, -d], hacia=[x + 0.35, 0.0, -d], size=[0.22, 1.3], color=[0.80, 1.0, 0.86], intensity=15.0 if i != 2 else 9.0, baked=True))


# =====================================================================================================================
# around the court
# =====================================================================================================================
def h_norte(x, d):
    """Ground north of the fence: flat in front, a grassy bank that climbs to the plaza on the east side."""
    x = np.asarray(x, float); d = np.asarray(d, float)
    b = np.clip((x - 15.5) / 8.5, 0, 1)
    b = b * b * (3 - 2 * b) * np.clip((d - 34.0) / 5.0, 0, 1)
    loma = 0.10 * (vnoise(x, d, 5.0, 101) - 0.5) * np.clip((d - 34.2) / 2.0, 0, 1)
    return PLAZA_H * b * np.clip(1.25 - (d - 34) / 70.0, 0.35, 1.0) + loma - 0.02


def alrededores(mb, meta):
    N = "alrededor"

    def tono(x, d):
        n = vnoise(x, d, 4.0, 103)
        k = 0.72 + 0.45 * n
        return np.stack([k, k, k * 0.95], -1)
    # ---- north: bare dirt under the trees, grass further on
    M(mb, "tierra", node=N, lm=1, nolm=False, dens=0.22, col=(1, 1, 1))
    flat(mb, -27.0, 27.0, 34.04, 47.0, 0.0, nx=18, nd=6, hfn=h_norte, colfn=tono)
    M(mb, "cesped", dens=0.13)
    flat(mb, -40.0, 46.0, 47.0, 70.0, 0.0, nx=18, nd=7, hfn=h_norte, colfn=tono)
    meta.box((-40, 33.95, -0.5), (46, 70, 0.0), "ground", "norte")
    # ---- low curved wall of the Olympic stadium (its bowl) and the dark ground beyond it
    M(mb, "concreto", dens=0.12, col=(0.74, 0.73, 0.70))
    cx, cd, R = 4.0, 118.0, 56.0
    an = np.radians(np.linspace(-126, -38, 23))
    for h0, h1, rr in ((0.0, 1.35, R), ):
        G = np.array([[(cx + rr * math.cos(a), cd + rr * math.sin(a), h0) for a in an], [(cx + rr * math.cos(a), cd + rr * math.sin(a), h1) for a in an],
                      [(cx + (rr - 0.5) * math.cos(a), cd + (rr - 0.5) * math.sin(a), h1) for a in an]])
        K.patch(mb, G, hint=(0, -1, 0.2))
    M(mb, "cesped", dens=0.05)
    flat(mb, -70.0, 80.0, 70.0, 160.0, -0.4, nx=6, nd=4, col=(0.55, 0.58, 0.55))
    # ---- the plaza: brick coloured tiles with pale diagonal strips, level with the top of the open stands
    M(mb, "ladrillo", dens=0.12, col=(1, 1, 1))
    flat(mb, 19.35, 62.0, -15.0, 36.0, PLAZA_H, nx=8, nd=9, colfn=tono)
    flat(mb, -62.0, 62.0, -64.0, -15.0, PLAZA_H, nx=22, nd=9, colfn=tono)
    meta.box((19.35, -15, 0), (62, 36, PLAZA_H), "ground", "plaza")
    meta.box((-62, -64, 0), (62, -15, PLAZA_H), "ground", "plaza_sur")
    # west side, behind the roofed stand
    M(mb, "ladrillo", dens=0.05, col=(0.7, 0.7, 0.7))
    flat(mb, -62.0, -25.4, -15.0, 47.0, 0.0, nx=3, nd=4)


def tribuna_olimpica(mb, meta):
    """South end of the main tribune of the Olympic stadium: a long row of C shaped concrete ribs with a thin shell, seen
    from its end.  Lamps inside."""
    N = "tribuna"
    o = np.array([-12.6, 88.0, 0.0])
    a = math.radians(8.0)
    u = np.array([-math.sin(a), math.cos(a), 0.0])              # along the tribune, away from the court
    r = np.array([math.cos(a), math.sin(a), 0.0])               # toward the field (east)
    up = np.array([0, 0, 1.0])
    paso, n = 5.3, 14
    fuera = [(-6.2, 0.0), (-7.6, 3.4), (-8.6, 6.8), (-8.8, 9.6), (-8.0, 12.0), (-6.0, 13.8), (-3.0, 14.75), (1.0, 15.0), (5.4, 14.7), (9.6, 13.95)]
    dentro = [(-4.6, 0.0), (-5.9, 3.4), (-6.9, 6.8), (-7.1, 9.5), (-6.4, 11.4), (-4.7, 12.9), (-2.2, 13.75), (1.2, 14.25), (5.4, 14.25), (9.6, 13.75)]
    grad = [(10.2, 1.2), (8.6, 1.9), (7.0, 2.7), (5.4, 3.5), (3.8, 4.4), (2.2, 5.3), (0.6, 6.3), (-1.0, 7.3), (-2.6, 8.4), (-4.2, 9.5)]
    P = lambda s, q: o + u * s + r * q[0] + up * q[1]
    mb.set(node=N, lm=1, nolm=False)
    for i in range(n):
        s = i * paso
        near = i < 3
        M(mb, "concreto", dens=0.16 if near else 0.08, col=(0.74, 0.73, 0.70))
        t = 0.55
        st0 = mb.new_chart()
        for k in range(len(fuera) - 1):
            q = [fuera[k], fuera[k + 1], dentro[k + 1], dentro[k]]
            for side in ((-1,) if i > 0 else (-1,)):
                c = [P(s + side * t / 2, p) for p in q]
                K.fquad(mb, *c, -u, chart=st0, st=[[p[0] + 10, p[1]] for p in q], col=(0.80, 0.79, 0.76) if i == 0 else (0.62, 0.61, 0.59))
            c = [P(s - t / 2, dentro[k]), P(s + t / 2, dentro[k]), P(s + t / 2, dentro[k + 1]), P(s - t / 2, dentro[k + 1])]
            if near:
                K.fquad(mb, *c, r * 1.0 - up * 0.4, chart=st0, st=[[21 + 0.0, p] for p in (0, 0, 1, 1)] if False else [[21.0, dentro[k][1]], [21.6, dentro[k][1]], [21.6, dentro[k + 1][1]], [21.0, dentro[k + 1][1]]])
    L = (n - 1) * paso
    # shell: outside and underside
    M(mb, "concreto", dens=0.10, col=(0.78, 0.77, 0.74))
    ss = np.linspace(-0.6, L + 0.6, 9)
    top = fuera[4:]; bot = dentro[4:]
    K.patch(mb, np.array([[P(s, q) for s in ss] for q in top]), hint=tuple(up * 1.0 - r * 0.6))
    M(mb, "concreto", dens=0.16, col=(0.72, 0.71, 0.68))
    K.patch(mb, np.array([[P(s, q) for s in ss] for q in bot]), hint=tuple(-up + r * 0.4))
    # thin edge of the shell at the near end and along the front
    ch = mb.new_chart()
    for k in range(len(top) - 1):
        K.fquad(mb, P(-0.6, top[k]), P(-0.6, top[k + 1]), P(-0.6, bot[k + 1]), P(-0.6, bot[k]), -u, chart=ch, st=[[top[k][0] + 10, top[k][1]], [top[k + 1][0] + 10, top[k + 1][1]], [bot[k + 1][0] + 10, bot[k + 1][1]], [bot[k][0] + 10, bot[k][1]]])
    K.fquad(mb, P(-0.6, top[-1]), P(L + 0.6, top[-1]), P(L + 0.6, bot[-1]), P(-0.6, bot[-1]), r)
    # seats: a stepped wedge
    M(mb, "concreto", dens=0.12, col=(0.60, 0.59, 0.57))
    prof = []
    for (qa, ha), (qb, hb_) in zip(grad[:-1], grad[1:]):
        prof += [(qa, ha), (qb, ha), (qb, hb_)]
    ch = mb.new_chart()
    t = 0.0
    for (qa, ha), (qb, hb_) in zip(prof[:-1], prof[1:]):
        w = math.hypot(qb - qa, hb_ - ha)
        if w < 1e-6:
            continue
        K.fquad(mb, P(0.4, (qa, ha)), P(L, (qa, ha)), P(L, (qb, hb_)), P(0.4, (qb, hb_)), r + up, chart=ch, st=[[0, t], [L, t], [L, t + w], [0, t + w]])
        t += w
    # end wall of the wedge
    M(mb, "concreto", dens=0.16, col=(0.70, 0.69, 0.66))
    ch = mb.new_chart()
    for (qa, ha), (qb, hb_) in zip(grad[:-1], grad[1:]):
        K.fquad(mb, P(0.4, (qa, 0)), P(0.4, (qb, 0)), P(0.4, (qb, ha)), P(0.4, (qa, ha)), -u, chart=ch, st=[[qa + 5, 0], [qb + 5, 0], [qb + 5, ha], [qa + 5, ha]])
    # lamps under the shell: warm, a few big ones
    for i in (0, 3, 6, 9):
        s = i * paso + 2.6
        c = P(s, (-1.2, 13.3))
        M(mb, "luz_ambar", nolm=True, col=(1, 1, 1))
        e = 0.34
        K.fquad(mb, c - r * e - u * 0.2, c + r * e - u * 0.2, c + r * e + u * 0.2, c - r * e + u * 0.2, -up, chart=None)
        K.fquad(mb, c - r * e - u * 0.2 - up * 0.3, c + r * e - u * 0.2 - up * 0.3, c + r * e - u * 0.2, c - r * e - u * 0.2, -u, chart=None)
        mb.set(nolm=False)
        meta.lights.append(dict(name="tribuna_%d" % i, type="point", p=[float(c[0]), float(c[2] - 0.9), float(-c[1])], color=[1.0, 0.70, 0.40], intensity=70.0, radius=0.35, baked=True))
        HALOS.append((c - u * 0.8 - up * 0.3, 2.6 - 0.12 * i, "bateo", tuple(k * (0.62 - 0.035 * i) for k in (1.0, 0.56, 0.24)), "halo_ambar"))
    # the small lamp on the top of the shell
    c = P(3.0, (0.5, 15.0))
    M(mb, "metal_pintado", lm=1, dens=0.2, col=(0.4, 0.4, 0.4))
    tubo(mb, c, c + up * 2.0, 0.07, n=6, dens=0.2)
    M(mb, "luz_roja", nolm=True, col=(1, 1, 1))
    mb.box(c + up * 2.0 + [-0.16, -0.16, 0], c + up * 2.0 + [0.16, 0.16, 0.3], faces="xXyYzZ")
    mb.set(nolm=False)
    HALOS.append((c + up * 2.15, 0.9, "bateo", (0.6, 0.05, 0.03), "halo_ambar"))


def cuarto(mb, meta):
    """The small room of the watchman at the north-east corner, with its lamp."""
    N = "alrededor"
    x0, x1, d0, d1, h = 14.6, 20.6, 35.4, 39.4, 2.9
    M(mb, "liso", node=N, lm=1, nolm=False, dens=0.6, col=(0.80, 0.79, 0.74))
    ch, hol = SB.wall(mb, (x0, d0, -0.05), (1, 0, 0), (0, 0, 1), x1 - x0, h + 0.05,
                      [dict(rect=(3.6, 0.05, 0.95, 2.1), kind="hole"), dict(rect=(1.0, 1.15, 1.3, 0.75), kind="hole")],
                      bands=[(0.85, (0.10, 0.24, 0.42))], mat="liso", reveal=0.14, dens=0.8, name="cuarto")
    meta.anchors["cuarto"] = dict(chart=ch, x0=x0, d=d0, h0=-0.05)
    K.fquad(mb, (x0, d1, -0.05), (x0, d0, -0.05), (x0, d0, h), (x0, d1, h), (-1, 0, 0))
    M(mb, "metal_pintado", dens=0.6, col=(0.09, 0.22, 0.38))
    K.fquad(mb, (x0 + 3.6, d0 + 0.14, 0), (x0 + 4.55, d0 + 0.14, 0), (x0 + 4.55, d0 + 0.14, 2.1), (x0 + 3.6, d0 + 0.14, 2.1), (0, -1, 0))
    M(mb, "luz_ventana", nolm=True, col=(1, 1, 1))
    K.fquad(mb, (x0 + 1.0, d0 + 0.13, 1.1), (x0 + 2.3, d0 + 0.13, 1.1), (x0 + 2.3, d0 + 0.13, 1.85), (x0 + 1.0, d0 + 0.13, 1.85), (0, -1, 0), chart=None)
    mb.set(nolm=False)
    M(mb, "metal_pintado", dens=0.5, col=(0.10, 0.11, 0.12))
    for k in range(6):
        K.beam(mb, (x0 + 1.12 + 0.21 * k, d0 + 0.05, 1.1), (x0 + 1.12 + 0.21 * k, d0 + 0.05, 1.85), 0.018, 0.018)
    M(mb, "concreto", dens=0.4, col=(0.66, 0.65, 0.62))
    K.slab(mb, (x0 - 0.45, d0 - 0.6, h), (x1 + 0.2, d1 + 0.2, h + 0.16))
    meta.box((x0, d0, 0.0), (x1, d1, h + 0.16), "wall", "cuarto")
    x = x0 + 3.2
    M(mb, "luz_ambar", nolm=True, col=(1, 1, 1))
    mb.box((x - 0.05, d0 - 0.13, 2.28), (x + 0.05, d0 - 0.03, 2.42), faces="xXyzZ")
    mb.set(nolm=False)
    HALOS.append((np.array([x, d0 - 0.2, 2.35]), 0.8, "bateo", (0.9, 0.52, 0.2), "halo_ambar"))
    meta.lights.append(dict(name="cuarto", type="point", p=[x, 2.3, -(d0 - 0.3)], color=[1.0, 0.62, 0.28], intensity=3.4, radius=0.06, baked=True))
    meta.lights.append(dict(name="ventana", type="area", p=[x0 + 1.65, 1.5, -(d0 - 0.05)], hacia=[x0 + 1.65, 0.9, -(d0 - 4.0)], size=[1.3, 0.75], color=[1.0, 0.78, 0.48], intensity=0.9, baked=True))


def astas(mb, meta):
    """Tall pale flagpoles between the court and the Olympic stadium."""
    M(mb, "metal_pintado", node="alrededor", lm=1, nolm=False, dens=0.2, col=(0.82, 0.83, 0.82))
    for x, d, h in ((3.1, 60.0, 12.4), (6.9, 60.8, 12.2), (18.9, 60.6, 12.2), (23.0, 60.0, 12.0)):
        mb.cyl((x, d, 0), (x, d, h), 0.09, 0.045, n=7, caps=(False, True))


def estacionamiento(mb, meta):
    """What the pitcher sees over the south stand: the round ramp of the parking building, raw concrete bands with thin
    yellow bars, and the long building beside it."""
    N = "sur"
    g = PLAZA_H
    c = np.array([-9.5, -66.0, g]); R = 10.5
    an0, an1 = math.radians(8), math.radians(172)
    mb.set(node=N, lm=1, nolm=False)
    for k, h in enumerate((0.0, 2.75, 5.5)):
        M(mb, "concreto", dens=0.16, col=(0.74, 0.73, 0.70))
        K.band(mb, c, R, h + 1.0 if k else 0.6, h + 2.05 if k else 1.75, n=20, a0=an0, a1=an1)
        M(mb, "interior", col=(1, 1, 1))
        K.band(mb, c, R - 0.8, (h + 2.05 if k else 1.75), h + 3.75, n=16, a0=an0, a1=an1)
        M(mb, "metal_pintado", dens=0.1, col=(0.80, 0.52, 0.05))
        for a in np.linspace(an0 + 0.06, an1 - 0.06, 26):
            p = c + [(R - 0.12) * math.cos(a), (R - 0.12) * math.sin(a), 0]
            z0, z1 = (h + 2.05 if k else 1.75), h + 3.75
            mb.bar(p + [0, 0, z0], p + [0, 0, z1], 0.07, 0.07, chart=None if False else mb.new_chart(), st=(0, 0)) if False else mb.box(p + [-0.035, -0.035, z0], p + [0.035, 0.035, z1], faces="xXY", one_chart=True)
    M(mb, "concreto", dens=0.12, col=(0.78, 0.77, 0.74))
    K.band(mb, c, R, 9.25, 10.2, n=20, a0=an0, a1=an1)
    M(mb, "liso", dens=0.1, col=(0.66, 0.68, 0.70))
    K.band(mb, c, 4.2, 9.0, 12.6, n=16, a0=an0, a1=an1)
    # the long building to the west (right of the pitcher's frame) and the lower one to the east
    for x0, x1, d, H, nf in ((-58.0, -20.5, -60.0, 10.4, 3), (1.6, 34.0, -63.0, 7.2, 2)):
        fh = H / nf
        for f in range(nf):
            z = g + f * fh
            M(mb, "concreto", dens=0.09, col=(0.70, 0.69, 0.66))
            K.slab(mb, (x0, d - 0.3, z + fh - 1.25), (x1, d, z + fh - 0.15), faces="Yz")
            M(mb, "interior", col=(1, 1, 1))
            K.fquad(mb, (x0, d - 2.2, z), (x1, d - 2.2, z), (x1, d - 2.2, z + fh - 0.6), (x0, d - 2.2, z + fh - 0.6), (0, 1, 0))
            M(mb, "luz_tubo", nolm=True, col=(0.32, 0.36, 0.34))
            for x in np.arange(x0 + 3.0, x1 - 2.0, 6.4):
                if (int(x * 7) + f) % 4 == 0:
                    continue
                K.fquad(mb, (x, d - 2.1, z + fh - 1.45), (x + 1.2, d - 2.1, z + fh - 1.45), (x + 1.2, d - 2.1, z + fh - 1.37), (x, d - 2.1, z + fh - 1.37), (0, 1, 0), chart=None)
            mb.set(nolm=False)
        M(mb, "concreto", dens=0.09, col=(0.6, 0.59, 0.57))
        for x in np.arange(x0 + 0.4, x1, 6.4):
            K.slab(mb, (x, d - 0.7, g), (x + 0.45, d - 0.2, g + H - 0.2), faces="xXY")
    # lamps in the plaza: a warm pool every few metres
    for x, d in ((-24.0, -30.0), (-8.0, -34.0), (9.0, -30.0), (25.0, -36.0), (-2.0, -50.0)):
        M(mb, "metal_pintado", node=N, lm=1, nolm=False, dens=0.2, col=(0.20, 0.21, 0.22))
        mb.cyl((x, d, g), (x, d, g + 4.4), 0.07, 0.05, n=7, caps=(False, False))
        M(mb, "luz_globo", nolm=True, col=(1, 1, 1))
        K.lathe(mb, (x, d, g + 4.4), [(0.05, 0.0), (0.19, 0.10), (0.22, 0.24), (0.15, 0.38), (0.0, 0.44)], n=8, chart=None)
        mb.set(nolm=False)
        HALOS.append((np.array([x, d + 0.3, g + 4.62]), 1.7, "norte", (0.62, 0.36, 0.14), "halo_ambar"))
        meta.lights.append(dict(name="globo_%d_%d" % (abs(int(x)), abs(int(d))), type="point", p=[x, g + 4.7, -d], color=[1.0, 0.66, 0.34], intensity=22.0, radius=0.22, baked=True))


def torres_beisbol(mb):
    """Four light towers of the baseball stadium, on for tonight's game, behind the parking building: a mast and a panel of lamps each."""
    for x, d, h, k in ((87.8, -74.1, 12.3, 0.8), (73.6, -88.9, 12.8, 1.0), (55.3, -101.8, 11.9, 1.0), (37.5, -109.9, 12.4, 0.8)):
        c = np.array([x, d, h]); e = np.array([0.0, 12.0, 2.0]) - c; e /= np.linalg.norm(e)
        ex = np.cross(e, (0, 0, 1.0)); ex /= np.linalg.norm(ex); ey = np.cross(ex, e)
        M(mb, "metal_pintado", node="sur", nolm=True, col=(0.16, 0.17, 0.18))
        K.slab(mb, (x - 0.28, d - 0.28, PLAZA_H), (x + 0.28, d + 0.28, h - 1.2), faces="xXY")
        q = [c + ex * a * 1.25 + ey * b * 1.35 - e * 0.10 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        K.fquad(mb, *q, e, chart=None)
        M(mb, "luz_foco", node="sur", nolm=True, col=(0.42 * k,) * 3)
        for i in range(6):
            for j in range(5):
                p = c + ex * (j - 2) * 0.46 + ey * (2.5 - i) * 0.42
                K.fquad(mb, *[p + ex * a * 0.165 + ey * b * 0.15 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], e, chart=None, uv=[[0, 0], [1, 0], [1, 1], [0, 1]])
        mb.set(nolm=False)
        HALOS.append((c.copy(), 9.0, "centro", (0.20 * k, 0.21 * k, 0.22 * k), "halo_foco")); HALOS.append((c.copy(), 3.6, "centro", (0.42 * k, 0.42 * k, 0.40 * k), "halo_foco"))


# =====================================================================================================================
BACK = dict(R=170.0, center=(0.1, 1.55, 4.35), az=(-30.0, 30.0), el=(-1.5, 13.5), ring_el=(-2.0, 9.5))


def backdrop(mb, meta):
    """az 0 = north (toward -Z of the game, where the batter looks), positive toward +X (east)."""
    R = BACK["R"]
    c = g2b(BACK["center"])

    def shell(az, el, r=R):
        a, e = np.radians(az), np.radians(el)
        return np.stack([c[0] + r * np.cos(e) * np.sin(a), c[1] + r * np.cos(e) * np.cos(a), c[2] + r * np.sin(e)], -1)

    mb.set(node="backdrop", nolm=True, col=(1, 1, 1))
    mb.set(mat="backdrop_fondo")
    azs = np.linspace(-180, 180, 73); els = np.linspace(*BACK["ring_el"], 4)
    A, E = np.meshgrid(azs, els)
    UV = np.stack([(A + 180) / 360.0, (E - els[0]) / (els[-1] - els[0])], -1)
    K.patch(mb, shell(A, E, R * 1.02), uv=UV, st=UV, hint=None, flip=False, chart=None)
    mb.set(mat="backdrop_avila")
    azs = np.linspace(*BACK["az"], 31); els = np.linspace(*BACK["el"], 9)
    A, E = np.meshgrid(azs, els)
    UV = np.stack([(A - azs[0]) / (azs[-1] - azs[0]), (E - els[0]) / (els[-1] - els[0])], -1)
    K.patch(mb, shell(A, E, R), uv=UV, st=UV, hint=None, flip=False, chart=None)
    mb.set(nolm=False)
    cg = BACK["center"]
    meta.backdrop = dict(
        center=list(cg), radius=R, unlit=True, fog=False,
        meshes=dict(
            backdrop_fondo=dict(az_deg=[-180.0, 180.0], el_deg=list(BACK["ring_el"]), origin=[cg[0], cg[1], cg[2] - R * 1.3]),
            backdrop_avila=dict(az_deg=list(BACK["az"]), el_deg=list(BACK["el"]), origin=[cg[0], cg[1], cg[2] - R * 0.9]),
        ),
        angles="az 0 = -Z (north, where the batter looks), positive toward +X; el = elevation; both seen from the batting camera",
    )


OJOS = dict(bateo=(0.6, -4.8, 1.9), norte=(0.0, 18.0, 3.4), centro=(0.0, 8.0, 1.6))      # who the glow cards look at (x, d, h)


def halos(mb, meta):
    """Glow painted on cards around the lamps: added on screen by the game, never baked."""
    for (c, r, mira, col, mat) in HALOS:
        e = np.asarray(OJOS[mira], float) - c; e /= np.linalg.norm(e)
        ex = np.cross((0, 0, 1.0), e); ex /= np.linalg.norm(ex); ey = np.cross(e, ex)
        mb.set(node="halos", mat=mat, nolm=True, col=col)
        K.card(mb, c + e * 0.25, ex, ey, 2 * r, 2 * r, (0, 0, 1, 1), chart=None)
    mb.set(nolm=False)


# =====================================================================================================================
SPOTS = [(-3.72, -2.4, False), (-3.86, -0.2, True), (-3.80, 2.0, False), (-3.72, 4.4, False), (-3.86, 6.7, True),
         (3.72, -2.4, False), (3.86, 0.7, True), (3.80, 2.9, False), (3.86, 5.2, True), (3.72, 7.4, False)]


def piso_en(x, d):
    """Height of the ground or of the step of a stand at (x, d)."""
    h = 0.0
    baja, pasillo, alta = filas_oeste()
    if GO["d0"] <= d <= GO["d1"]:
        for a, b, hk in baja + [pasillo] + alta:
            if b <= x <= a:
                h = max(h, hk)
        for a, b, hk in filas_este():
            if a <= x <= b:
                h = max(h, hk)
        if x > filas_este()[-1][1]:
            h = PLAZA_H
    baja, pasillo, alta = filas_sur()
    if d < GS["d"]:
        for a, b, hk in baja + [pasillo] + alta:
            if b <= d <= a:
                h = max(h, hk)
        if d < alta[-1][1]:
            h = PLAZA_H
    return h


def finish_meta(mb, meta):
    meta.mark("home", (0, 0, 0))
    meta.mark("pitcher", (0, 10.0, 0))
    target = np.array([0.0, 3.5])                                                # (x, d)
    for i, (x, d, sit) in enumerate(SPOTS):
        to = target - (x, d)
        if sit:                                                                   # seated people sit square to the bench, turned a little
            to = np.array([-np.sign(x), 0.45 * np.sign(to[1])])
        facing = math.atan2(to[0], -to[1])                                        # game: dir = (sin f, cos f) in (x, z), z = -d
        kw = dict(facing=round(facing, 4), sit=sit)
        if sit:
            kw["asiento"] = "propio"
        meta.mark("spot_%d" % i, (x, d, 0.0), **kw)
    meta.spots = SPOTS
    # nobody chasing a cap runs through the people of the benches: boxes under the floor (see poste_red)
    for sx in (-1, 1):
        for a, b in ((-3.2, 8.1),):
            xa, xb = sorted((sx * 3.45, sx * 4.35))
            meta.box((xa, a, -0.4), (xb, b, -0.1), "pole", "poste_banco")
    # the goal at the back is worth a home run and one more: the cap has to go in through its mouth (half width, half height)
    meta.mark("arco", (0.0, LINEA_N, 1.0), r=1.0, premio="napa", texto="¡Golazo!", boca=[1.5, 1.0])
    meta.bounds = dict(min=[-62.0, -1.0, -160.0], max=[62.0, 40.0, 76.0])
    meta.terreno = TERRENO
    meta.alcance = ALCANCE
    meta.noche = dict(
        # cars on the avenue beyond the Olympic stadium, seen between the trees
        rutas=[dict(puntos=[[34.0, 3.2, -118.0], [58.0, 3.6, -112.0]], n=5, vel=9.0, brillo=0.6), dict(puntos=[[62.0, 3.2, -116.0], [36.0, 2.9, -122.0]], n=4, vel=8.0, van=True, brillo=0.5)],
        flashes=[])
    # rolled caps and weeds that the game scatters by itself
    meta.menudo = dict(chapas=[[-3.9, 1.6, 1.5], [3.9, -1.4, 1.5], [-13.0, -9.0, 2.4], [12.6, -4.0, 2.4], [-12.8, -27.0, 2.6], [12.9, -30.0, 2.2]],
                       monte=[[-13.42, 0.0, 6.0, -33.6, 1.0], [13.44, 0.0, 6.0, -33.4, 1.0], [-12.1, 0.0, 7.8, -32.2, 0.25], [12.1, 0.0, 7.8, -32.2, 0.25]])
    # the people of the stands take their light from the probes too: the grid covers them, and a probe that would fall inside the steps
    # is taken just above them (meta.probe_piso: floor under each column of the grid)
    meta.probe_grid = dict(x=[-23.0, -18.0, -13.0, -8.4, -4.2, 0.0, 4.2, 8.4, 13.0, 18.0], y=[0.6, 1.8, 4.4], z=[14.6, 12.0, 9.4, 6.0, 3.0, 0.0, -3.0, -6.0, -9.0, -12.0, -16.0, -20.0, -25.0, -32.0])
    meta.probe_piso = {(x, z): piso_en(x, -z) for x in meta.probe_grid["x"] for z in meta.probe_grid["z"]}


STATIC = ("cancha", "gradas", "valla", "arcos", "postes", "alrededor", "tribuna", "sur", "cosas", "arboles", "letreros")


def merge_nodes(mb, names, into):
    """Put the groups of several nodes under one node: what never moves is drawn per (material, lightmap) and not per piece."""
    out = {}
    for key, g in mb.groups.items():
        node, mat, lm = key
        if node not in names:
            out[key] = g
            continue
        assert not g.extras, "merging a group with extras: %s" % (key,)
        k2 = (into, mat, lm)
        t = out.get(k2)
        if t is None:
            g.node = into
            out[k2] = g
            continue
        base = t.n
        t.P += g.P; t.UV += g.UV; t.COL += g.COL; t.CH += g.CH; t.ST += g.ST; t.BORROW += g.BORROW
        t.T += [x + base for x in g.T]
        t.n += g.n
    mb.groups = out


def build(merge=True):
    mb = MB()
    meta = Meta()
    meta.pivots = {}
    meta.parent_pivots = {}
    meta.animados = {}
    HALOS.clear()
    pista(mb, meta)
    grada_oeste(mb, meta)
    techo(mb, meta)
    grada_este(mb, meta)
    grada_sur(mb, meta)
    valla(mb, meta)
    arco(mb, meta, True)
    arco(mb, meta, False)
    postes(mb, meta)
    tubos_techo(mb, meta)
    alrededores(mb, meta)
    tribuna_olimpica(mb, meta)
    cuarto(mb, meta)
    astas(mb, meta)
    estacionamiento(mb, meta)
    torres_beisbol(mb)
    finish_meta(mb, meta)
    for name in ("cosas", "detalle", "arboles"):
        if os.path.exists(os.path.join(HERE, name + ".py")):
            __import__(name).build(mb, meta)
    halos(mb, meta)
    backdrop(mb, meta)
    if merge:
        merge_nodes(mb, STATIC, "escena")
    return mb, meta


if __name__ == "__main__":
    mb, meta = build()
    print(mb.stats())
    import collections
    c = collections.Counter()
    for (node, mat, lm), g in mb.groups.items():
        c[(node, mat)] += sum(len(t) for t in g.T)
    for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
        print("  %-28s %6d" % ("/".join(k), v))
    print(len(mb.groups), "draw calls;", len(meta.colliders), "colliders")
