"""Procedural construction of the UCV stage (numpy only, no bpy).

build() returns (mb, meta): mb is a meshkit.MB with every mesh grouped by (node, material, lightmap atlas) and meta
holds colliders / roofs / landmarks / animated parts for stage.json.

Authoring space: x = game X, d = distance down the street = game -Z, h = height.  North (El Avila) is +d.
The sun comes from -x (west): shadows fall toward +x, 1.09 m per metre of height, and 0.36 m toward +d.
"""
import cfg
from cfg import *
import math, random, zlib
import numpy as np
from meshkit import MB, V, unit
import matlib
import stage_build as SB
from stage_build import Meta
import kit as K
from kit import rgb, M

S0, S1 = LM_SPLIT_D

# ------------------------------------------------------------------ paint (linear, they multiply a near white base)
CREMA = (0.80, 0.755, 0.62)
BLANCO = (0.92, 0.91, 0.875)
GRIS = (0.55, 0.55, 0.54)
ZOCALO = (0.20, 0.27, 0.33)
AZUL = (0.035, 0.13, 0.46)
CELESTE = (0.16, 0.44, 0.66)
AMARILLO = (0.86, 0.58, 0.05)
ROJO = (0.58, 0.07, 0.04)
NARANJA = (0.82, 0.27, 0.03)
VERDE = (0.08, 0.30, 0.14)
NEGRO = (0.035, 0.035, 0.04)
PUERTA = (0.10, 0.22, 0.30)
OCRE = (0.72, 0.47, 0.055)                             # the two mosaics of the railings
GRISMOS = (0.36, 0.385, 0.40)


def seed_of(name):
    return zlib.crc32(name.encode()) & 0xffffff


def flat(mb, x0, x1, d0, d1, h, nx=1, nd=1, col=None, colfn=None, hfn=None, up=True):
    """Horizontal rectangle (or height field) with world aligned texture and lightmap coordinates."""
    xs = np.linspace(x0, x1, nx + 1); ds = np.linspace(d0, d1, nd + 1)
    P = np.zeros((nd + 1, nx + 1, 3)); P[..., 0] = xs[None, :]; P[..., 1] = ds[:, None]
    P[..., 2] = h if hfn is None else hfn(P[..., 0], P[..., 1])
    C = col
    if colfn is not None:
        C = colfn(P[..., 0], P[..., 1])
    return K.patch(mb, P, uv=P[..., :2] * mb.uvs, st=P[..., :2].copy(), hint=(0, 0, 1 if up else -1), col=C)


def vnoise(x, d, scale, seed):
    """Cheap smooth value noise in [0, 1] for vertex tints."""
    rs = np.random.RandomState(seed)
    g = rs.rand(64, 64)
    fx = (np.asarray(x) / scale) % 63.0; fd = (np.asarray(d) / scale) % 63.0
    ix = np.floor(fx).astype(int); iy = np.floor(fd).astype(int)
    tx = fx - ix; ty = fd - iy
    tx = tx * tx * (3 - 2 * tx); ty = ty * ty * (3 - 2 * ty)
    a = g[iy, ix]; b = g[iy, ix + 1]; c = g[iy + 1, ix]; e = g[iy + 1, ix + 1]
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + e * tx) * ty


def island_h(x, d):
    r = math.hypot(x - ISLA["x"], d - ISLA["d"])
    return 0.22 + 0.12 * max(0.0, 1 - (r / (ISLA["r"] - 0.22)) ** 2)


def lawn_h(x, d):
    """Lawn west of the covered walkway: it rises gently away from the street."""
    return CURB_H + 0.028 * np.clip(-8.6 - np.asarray(x, float), 0, 26) + 0.05 * (vnoise(x, d, 7.0, 3) - 0.5)


# =====================================================================================================================
# ground
# =====================================================================================================================
def ground(mb, meta):
    N = "calle"

    def road_tint(x, d):
        t = 0.94 + 0.10 * vnoise(x, d, 3.1, 11)
        wear = np.exp(-((np.abs(x) - 1.35) / 0.55) ** 2) * 0.05                 # two lighter wheel tracks
        return np.stack([t + wear, t + wear, t + wear * 0.9], -1).clip(0, 1)

    # ---- the street
    M(mb, "road", node=N, col=(1, 1, 1), dens=0.5)
    meta.anchors["road"] = []
    meta.anchors["acera"] = []
    for d0, d1 in ((D_S, S1), (S1, D_N)):
        mb.set(lm=lm_for((d0 + d1) / 2))
        ch = flat(mb, -ROAD_HALF, ROAD_HALF, d0, d1, 0.0, nx=6, nd=max(2, int((d1 - d0) / 1.5)), colfn=road_tint)
        meta.anchors["road"].append(dict(chart=ch, d0=d0, d1=d1))          # lightmap st = (x, d)
    meta.box((-ROAD_HALF, D_S, -0.5), (ROAD_HALF, D_N, 0.0), "ground", "calle")
    # ---- the court of the pump jacks (the paving goes around the island)
    mb.set(lm=1, dens=0.28)
    ch = K.disc(mb, (ISLA["x"], ISLA["d"], 0.0), ISLA["r"] - 0.05, 30.0, n=48, nr=3, clamp=(PATIO["x0"], PATIO["x1"], D_N, FAR_D))
    meta.anchors["road"].append(dict(chart=ch, d0=D_N, d1=FAR_D))
    meta.box((PATIO["x0"], D_N, -0.5), (PATIO["x1"], FAR_D, 0.0), "ground", "patio")
    # ---- island
    cx, cd, r = ISLA["x"], ISLA["d"], ISLA["r"]
    M(mb, "concreto", node=N, lm=1, dens=0.5, col=(0.96, 0.95, 0.92))
    K.band(mb, (cx, cd, 0), r, 0.0, 0.22, n=48)
    K.disc(mb, (cx, cd, 0.22), r - 0.22, r, n=48)
    M(mb, "cesped", dens=0.35)
    ri = r - 0.22
    K.disc(mb, (cx, cd, 0.0), 0.0, ri, n=48, nr=4, hfun=lambda rr: 0.22 + 0.12 * (1 - (rr / ri) ** 2),      # flush with the curb at the rim
           col=None)
    for hx, hd in ((r, 3.0), (r * 0.8, 6.0), (r * 0.5, 7.3)):                    # three boxes that follow the disc
        meta.box((cx - hx, cd - hd, 0.0), (cx + hx, cd + hd, 0.24), "ground", "isla")
    # ---- sidewalks of the street: a cast curb and the slab
    for sx in (1, -1):
        for d0, d1 in ((D_S, S1), (S1, D_N)):
            mb.set(lm=lm_for((d0 + d1) / 2))
            xa, xb = (ROAD_HALF, ROAD_HALF + 0.16) if sx > 0 else (-ROAD_HALF - 0.16, -ROAD_HALF)
            xw = FACADE if sx > 0 else -FACADE
            # curb: painted yellow along the school (no parking), bare concrete on the other side
            if sx > 0:
                M(mb, "friso", dens=0.8, col=(0.80, 0.56, 0.07))
            else:
                M(mb, "concreto", dens=0.8, col=(1.0, 0.99, 0.96))
            ch = mb.new_chart()
            xf_, xo = (xa, xb) if sx > 0 else (xb, xa)                          # xf_ = face toward the road
            L = d1 - d0
            K.fquad(mb, (xf_, d0, 0), (xf_, d1, 0), (xf_, d1, CURB_H), (xf_, d0, CURB_H), (-sx, 0, 0), chart=ch,
                    st=[[0, 0], [L, 0], [L, CURB_H], [0, CURB_H]])
            K.fquad(mb, (xf_, d0, CURB_H), (xf_, d1, CURB_H), (xo, d1, CURB_H), (xo, d0, CURB_H), (0, 0, 1), chart=ch,
                    st=[[0, CURB_H + 0.03], [L, CURB_H + 0.03], [L, CURB_H + 0.19], [0, CURB_H + 0.19]])
            M(mb, "acera", dens=0.8, col=(1, 1, 1))
            ch = flat(mb, min(xo, xw), max(xo, xw), d0, d1, CURB_H, nx=1, nd=max(1, int(L / 3)))
            meta.anchors["acera"].append(dict(chart=ch, d0=d0, d1=d1, sx=sx))
        x0, x1 = (ROAD_HALF, FACADE) if sx > 0 else (-FACADE, -ROAD_HALF)
        meta.box((x0, D_S, 0.0), (x1, D_N, CURB_H), "ground", "acera_der" if sx > 0 else "acera_izq")
    # ---- the sidewalks turn the corner into the court (rounded corner blocks)
    M(mb, "acera", lm=1, dens=0.5, col=(1, 1, 1))
    for sx in (1, -1):
        rr = 1.0
        arc = [(ROAD_HALF + rr - rr * math.cos(a), D_N + 1.2 - rr + rr * math.sin(a)) for a in np.linspace(math.pi / 2, 0, 7)]
        poly = [(ROAD_HALF, D_N), (15.0, D_N), (15.0, D_N + 1.2)] + arc
        if sx < 0:
            poly = [(-x, d) for x, d in poly][::-1]
        skip = (0, 1) if sx > 0 else (len(poly) - 2, len(poly) - 3)
        K.prism(mb, poly, 0.0, CURB_H, skip=skip)
        meta.box((ROAD_HALF * sx, D_N, 0.0), (15.0 * sx, D_N + 1.2, CURB_H), "ground", "acera_patio")
    # ---- low walls that close the court on both sides
    M(mb, "concreto", lm=1, dens=0.3, col=(0.95, 0.94, 0.9))
    for sx in (1, -1):
        xa, xb = sorted((15.0 * sx, 15.3 * sx))
        K.slab(mb, (xa, D_N + 1.2 if sx > 0 else D_N, 0.0), (xb, FAR_D, 0.75), faces="xXZyY")
        meta.box((xa, D_N, 0.0), (xb, FAR_D, 0.75), "wall", "muro_patio")
    # ---- lawns
    import arboles
    SOMBRAS = arboles.sombras()

    def lawn_tint(x, d):
        a = vnoise(x, d, 6.0, 21); b = vnoise(x, d, 2.1, 22); c = vnoise(x, d, 17.0, 24)
        t = 0.50 + 0.30 * a + 0.16 * b + 0.14 * c
        dry = np.clip((vnoise(x, d, 9.0, 23) - 0.60) * 3.2, 0, 1) * 0.85         # sun-burnt patches
        col = np.stack([t * (0.84 + 0.42 * dry), t * (1.0 + 0.04 * dry), t * (0.86 - 0.22 * dry)], -1)
        for (sx, sd, sr) in SOMBRAS:                                             # the shade of the trees that the shadow map does not reach
            q = np.hypot((np.asarray(x) - sx) / sr, (np.asarray(d) - sd) / (sr * 0.8))
            col = col * (1 - 0.52 * np.clip((1.12 - q) * 2.6, 0, 1))[..., None]
        return col.clip(0, 1)

    M(mb, "cesped", node=N, lm=1, dens=0.16, col=(1, 1, 1))
    flat(mb, -24.0, -8.6, -4.0, D_N, 0, nx=14, nd=30, hfn=lawn_h, colfn=lawn_tint)                 # beside the walkway
    flat(mb, -46.0, -24.0, -4.0, D_N, 0, nx=8, nd=14, hfn=lawn_h, colfn=lawn_tint)
    flat(mb, -46.0, -15.3, D_N, 72.0, 0, nx=10, nd=10, hfn=lawn_h, colfn=lawn_tint)                # west of the court
    mb.set(dens=0.07)
    flat(mb, -46.0, -17.0, -60.0, -4.0, 0, nx=8, nd=12, hfn=lambda x, d: np.maximum(lawn_h(x, d), 0.5), colfn=lawn_tint)
    flat(mb, -17.0, 19.0, -44.0, -18.0, PLAZA_H, nx=18, nd=18, colfn=lawn_tint)                    # south of the plaza
    flat(mb, -17.0, 19.0, -60.0, -44.0, PLAZA_H, nx=9, nd=5, colfn=lawn_tint)
    flat(mb, 19.0, 46.0, -60.0, -18.0, PLAZA_H, nx=6, nd=8, colfn=lawn_tint)
    flat(mb, 17.0, 46.0, -18.0, 72.0, 0.15, nx=4, nd=8, colfn=lawn_tint)                           # behind the school
    flat(mb, 15.3, 17.0, D_N, 72.0, 0.15, colfn=lawn_tint)
    flat(mb, -15.3, 15.3, FONDO["d"], 72.0, 0.15, nx=8, nd=4, colfn=lawn_tint)                     # the garden behind the corridor
    mb.set(dens=0.02)
    flat(mb, -160.0, 160.0, -200.0, -60.0, PLAZA_H - 0.3, nx=8, nd=4, colfn=lawn_tint)             # far south, up to the clock tower


# =====================================================================================================================
# the plaza behind the plate
# =====================================================================================================================
def plaza(mb, meta):
    N = "calle"
    M(mb, "acera", node=N, lm=lm_for(-5.2), dens=0.6, col=(1, 1, 1))
    flat(mb, -17.0, 17.0, -5.5, -5.0, CURB_H, nx=8)                               # landing at sidewalk level
    flat(mb, FACADE, 17.0, -5.0, -4.2, CURB_H, nx=3)
    flat(mb, -9.0, -FACADE, -5.0, -4.0, CURB_H, nx=2)
    M(mb, "concreto", col=(1.0, 0.99, 0.96))
    K.fquad(mb, (-ROAD_HALF, D_S, 0), (ROAD_HALF, D_S, 0), (ROAD_HALF, D_S, CURB_H), (-ROAD_HALF, D_S, CURB_H), (0, 1, 0))
    meta.box((-17.0, -5.5, 0.0), (17.0, D_S, CURB_H), "ground", "descanso")
    # ---- three wide steps
    M(mb, "concreto", lm=1, dens=0.5, col=(0.97, 0.96, 0.93))
    hs = [CURB_H + (PLAZA_H - CURB_H) * k / 3 for k in range(4)]
    X0, X1 = -11.0, 11.0
    for k in range(3):
        dk = -5.5 - 0.42 * k
        ch = mb.new_chart()
        K.fquad(mb, (X0, dk, hs[k]), (X1, dk, hs[k]), (X1, dk, hs[k + 1]), (X0, dk, hs[k + 1]), (0, 1, 0), chart=ch,
                st=[[0, 0], [X1 - X0, 0], [X1 - X0, 0.163], [0, 0.163]])
        if k < 2:
            K.fquad(mb, (X0, dk, hs[k + 1]), (X1, dk, hs[k + 1]), (X1, dk - 0.42, hs[k + 1]), (X0, dk - 0.42, hs[k + 1]), (0, 0, 1), chart=ch,
                    st=[[0, 0.2], [X1 - X0, 0.2], [X1 - X0, 0.62], [0, 0.62]])
        meta.box((X0, dk - 0.42, 0.0), (X1, dk, hs[k + 1]), "ground", "escalon")
    d_top = -5.5 - 0.42 * 2
    # ---- cheek walls with planters at both ends of the steps
    for sx in (1, -1):
        xa, xb = sorted((11.0 * sx, 17.0 * sx))
        M(mb, "concreto", lm=1, dens=0.4, col=(0.95, 0.94, 0.9))
        K.slab(mb, (xa, -7.6, CURB_H), (xb, -5.5, PLAZA_H + 0.42), faces="xXYZy")
        M(mb, "tierra", col=(1, 1, 1))
        flat(mb, xa + 0.14, xb - 0.14, -7.46, -5.64, PLAZA_H + 0.425)
        meta.box((xa, -7.6, 0.0), (xb, -5.5, PLAZA_H + 0.42), "wall", "jardinera_plaza")
    # ---- plaza floor
    def piso_tint(x, d):
        t = 0.93 + 0.12 * vnoise(x, d, 4.0, 31)
        return np.stack([t, t, t * 0.985], -1).clip(0, 1)

    M(mb, "piso", lm=1, dens=0.34, col=(1, 1, 1))
    ch = flat(mb, -17.0, 17.0, -18.0, d_top, PLAZA_H, nx=17, nd=6, colfn=piso_tint)
    meta.anchors["plaza"] = dict(chart=ch, d0=-18.0, d1=d_top)
    meta.box((-17.0, -18.0, 0.0), (17.0, d_top, PLAZA_H), "ground", "plaza")
    meta.mark("plaza", (0.0, -11.0, PLAZA_H))


# =====================================================================================================================
# the school (+x): a white frame of columns and one long cornice; the walls stand a hand behind it.  Ground floor with doors and the
# mosaic, two upper floors with railings of yellow and gray tesserae and windows behind upright white blades
# =====================================================================================================================
COLS_D = [-3.9 + 3.6 * k for k in range(12)]           # column lines of the school
MURAL = (7.1, 21.1)                                    # the mosaic along d
DOORS = [                                              # name, d0, width, height, sign
    ("centro", -3.5, 0.95, 2.15, "CENTRO DE ESTUDIANTES"),
    ("biblioteca", 4.2, 1.5, 2.25, "BIBLIOTECA"),
    ("crudos", 21.9, 0.95, 2.15, "LAB. DE CRUDOS"),
    ("perforacion", 29.2, 0.95, 2.15, "LAB. DE PERFORACIÓN"),
]
BOARDS = [(-2.25, 1.5), (23.15, 1.45)]                 # notice boards: d0, width
CALADO_BAY = (25.1, 28.3)


def school(mb, meta):
    N = "escuela"
    xw = FACADE
    hb = CURB_H
    Hw = ESC["h0"] - hb                                 # visible height of the ground floor wall
    eu = np.array([0.0, -1.0, 0.0]); ev = np.array([0.0, 0.0, 1.0])
    holes_all = {}
    for da, db in ((-4.2, S1), (S1, D_N)):
        mb.set(node=N, lm=lm_for((da + db) / 2))
        U = lambda d: db - d
        regs = []
        if da < MURAL[0] < db:
            regs.append(dict(rect=(U(MURAL[1]), 0.42, MURAL[1] - MURAL[0], 2.72), kind="solid", mat="mosaico", proud=0.06, col=BLANCO, name="mural"))
            regs.append(dict(rect=(U(MURAL[1] + 0.06), 0.0, MURAL[1] - MURAL[0] + 0.12, 0.42), kind="solid", mat="concreto", proud=0.10, col=(0.9, 0.9, 0.9)))
        for name, d0, w, h, _ in DOORS:
            if da <= d0 and d0 + w <= db:
                regs.append(dict(rect=(U(d0 + w), 0.0, w, h), kind="hole", depth=0.2, name=name, reveal_mat="concreto", reveal_col=(0.9, 0.9, 0.9)))
        if da <= CALADO_BAY[0] and CALADO_BAY[1] <= db:
            regs.append(dict(rect=(U(CALADO_BAY[1]), 1.0, CALADO_BAY[1] - CALADO_BAY[0], 2.0), kind="hole", depth=0.16, name="calado",
                             reveal_mat="concreto", reveal_col=(0.9, 0.9, 0.9)))
        regs.append(dict(rect=(0.0, Hw - 0.20, db - da, 0.20), kind="solid", mat="friso", proud=0.07, col=BLANCO))     # string course under the first floor
        for c in COLS_D:
            lo, hi = max(c - ESC["col_w"] / 2, da), min(c + ESC["col_w"] / 2, db)
            if hi - lo > 0.05:
                regs.append(dict(rect=(U(hi), 0.0, hi - lo, Hw), kind="solid", mat="friso", proud=ESC["proud"], col=BLANCO))
        ch, holes = SB.wall(mb, (xw, db, hb), eu, ev, db - da, Hw, regions=regs, bands=[(0.95, ZOCALO)], mat="friso", col=CREMA,
                            dens=1.0, name="escuela_pb")
        for hinfo in holes:
            holes_all[hinfo["r"]["name"]] = hinfo
        meta.anchors["escuela_pb_%d" % lm_for((da + db) / 2)] = dict(chart=ch, d1=db, x=xw, hb=hb)
    # ---- doors
    for name, d0, w, h, _ in DOORS:
        hi = holes_all[name]
        mb.set(node=N, lm=lm_for(d0))
        SB.hole_back(mb, hi, "metal_pintado", col=PUERTA)
    # perforated blocks of the lab (a dark room shows through)
    hi = holes_all["calado"]
    mb.set(node=N, lm=lm_for(CALADO_BAY[0]))
    SB.hole_back(mb, hi, "interior", col=(1, 1, 1), t_extra=0.35)
    M(mb, "calado", col=(1, 1, 1))
    P = hi["P"]
    u0, v0, w, h = hi["u0"], hi["v0"], hi["w"], hi["h"]
    a0, b0, a1, b1 = hi["inner"]
    s = matlib.uvs("calado")
    mb.quad(P(u0, v0, -0.03), P(u0 + w, v0, -0.03), P(u0 + w, v0 + h, -0.03), P(u0, v0 + h, -0.03), chart=hi["chart"],
            st=[[a0, b0], [a1, b0], [a1, b1], [a0, b1]], uv=np.array([[0, 0], [w, 0], [w, h], [0, h]]) * s)
    A0 = ESC["alto_d0"]                                  # the upper floors start here; south of it the ground floor has a roof terrace
    ztop = ESC["h0"] + ESC["floor"] * ESC["floors"]
    hc = ztop + ESC["cornisa"]                           # top of the cornice
    meta.box((xw, -4.2, 0.0), (17.0, A0, ESC["h0"] + 0.45), "wall", "escuela_sur")
    meta.box((xw, A0, 0.0), (17.0, D_N, hc), "wall", "escuela")
    for c in COLS_D:
        meta.box((xw - ESC["proud"], c - ESC["col_w"] / 2, 0.0), (xw, c + ESC["col_w"] / 2, hc - 0.02 if c > A0 else ESC["h0"]), "wall", "columna")
    school_upper(mb, meta, A0, ztop, hc)
    z0 = ESC["h0"]
    # ---- roof terrace of the south wing: weathered slab, a low parapet, a plastic water tank and a condenser
    lm = lm_for(-4.2)
    pt = z0 + 0.45
    M(mb, "concreto", node=N, lm=lm, dens=0.45, col=(0.80, 0.79, 0.74))
    flat(mb, xw + 0.2, 17.0, -4.0, A0, z0, nx=3, nd=2, colfn=lambda x, d: np.array([0.80, 0.79, 0.74]) * (0.82 + 0.3 * vnoise(x, d, 2.2, 41))[..., None])
    M(mb, "concreto", node=N, lm=lm, dens=0.7, col=(0.97, 0.96, 0.93))
    ch = mb.new_chart()                                  # parapet along the street: outer face, top, inner face
    Lp = A0 + 4.2
    K.fquad(mb, (xw, -4.2, z0), (xw, A0, z0), (xw, A0, pt), (xw, -4.2, pt), (-1, 0, 0), chart=ch, st=[[0, 0], [Lp, 0], [Lp, 0.45], [0, 0.45]])
    meta.anchors["escuela_terraza"] = dict(chart=ch, da=-4.2, db=A0, zs=z0, x=xw)       # st = (d - da, h - zs)
    K.fquad(mb, (xw, -4.2, pt), (xw, A0, pt), (xw + 0.2, A0, pt), (xw + 0.2, -4.2, pt), (0, 0, 1), chart=ch, st=[[0, 0.5], [Lp, 0.5], [Lp, 0.7], [0, 0.7]])
    K.fquad(mb, (xw + 0.2, -4.2, z0), (xw + 0.2, A0, z0), (xw + 0.2, A0, pt), (xw + 0.2, -4.2, pt), (1, 0, 0), chart=ch, st=[[0, 0.75], [Lp, 0.75], [Lp, 1.2], [0, 1.2]])
    ch = mb.new_chart()                                  # parapet over the south end wall
    K.fquad(mb, (xw, -4.2, z0), (17.0, -4.2, z0), (17.0, -4.2, pt), (xw, -4.2, pt), (0, -1, 0), chart=ch, st=[[0, 0], [13.1, 0], [13.1, 0.45], [0, 0.45]])
    K.fquad(mb, (xw, -4.2, pt), (17.0, -4.2, pt), (17.0, -4.0, pt), (xw, -4.0, pt), (0, 0, 1), chart=ch, st=[[0, 0.5], [13.1, 0.5], [13.1, 0.7], [0, 0.7]])
    K.fquad(mb, (xw + 0.2, -4.0, z0), (17.0, -4.0, z0), (17.0, -4.0, pt), (xw + 0.2, -4.0, pt), (0, 1, 0), chart=ch, st=[[0, 0.75], [12.9, 0.75], [12.9, 1.2], [0, 1.2]])
    # water tank on a block base, against the end wall of the upper floors
    tx, td = 5.3, A0 - 1.15
    M(mb, "concreto", node=N, lm=lm, dens=0.5, col=(0.9, 0.9, 0.87))
    mb.box((tx - 0.62, td - 0.62, z0), (tx + 0.62, td + 0.62, z0 + 0.3), faces="xXyYZ")
    M(mb, "metal_pintado", node=N, lm=lm, dens=0.5, col=(0.10, 0.25, 0.62))
    prof = [(0.0, 1.50), (0.16, 1.50), (0.18, 1.42), (0.50, 1.30), (0.56, 1.16), (0.56, 0.96), (0.535, 0.92), (0.56, 0.88), (0.56, 0.56), (0.535, 0.52), (0.56, 0.48), (0.56, 0.06), (0.50, 0.0)][::-1]
    cols = ([(0.06, 0.06, 0.07)] * 3 + [(0.10, 0.25, 0.62)] * 10)[::-1]
    K.lathe(mb, (tx, td, z0 + 0.3), prof, n=14, cols=cols)
    M(mb, "metal_pintado", node=N, lm=lm, dens=0.5, col=(0.70, 0.70, 0.68))
    mb.box((7.4, A0 - 0.55, z0 + 0.12), (8.3, A0 - 0.2, z0 + 0.82), faces="xXyZ")                 # condenser of the air conditioning
    mb.box((7.45, A0 - 0.5, z0), (7.55, A0 - 0.25, z0 + 0.12), faces="xXyY")
    mb.box((8.15, A0 - 0.5, z0), (8.25, A0 - 0.25, z0 + 0.12), faces="xXyY")
    M(mb, "metal_pintado", node=N, lm=lm, dens=0.5, col=(0.05, 0.05, 0.055))
    K.fquad(mb, (7.5, A0 - 0.555, z0 + 0.2), (8.2, A0 - 0.555, z0 + 0.2), (8.2, A0 - 0.555, z0 + 0.74), (7.5, A0 - 0.555, z0 + 0.74), (0, -1, 0))
    return holes_all


def school_upper(mb, meta, A0, ztop, hc):
    """The two upper floors: per bay a railing of mosaic, a window set back behind four upright blades, a plain lintel."""
    N = "escuela"
    xw = FACADE
    xf = xw - ESC["proud"]                               # face of the columns, of the blades and of the frames
    xr = xw + ESC["hondo"]                               # glass
    z0, fh, cw = ESC["h0"], ESC["floor"], ESC["col_w"]
    va, vb = 1.02, 2.56                                  # window opening above each floor
    cols = [c for c in COLS_D if c > A0]
    for da, db in ((A0, S1), (S1, D_N)):
        lm = lm_for((da + db) / 2)
        L = db - da
        mb.set(node=N, lm=lm)
        for f in range(ESC["floors"]):
            zs = z0 + fh * f
            # ---- railing: one strip, the tesserae change colour at every column
            ch = mb.new_chart(dens=0.7)
            M(mb, "mosaico", col=(1, 1, 1))
            s = mb.uvs
            for k, c in enumerate(cols):
                a, b = c, (cols[k + 1] if k + 1 < len(cols) else D_N)
                if k == 0:
                    a = A0
                if not (da - 1e-6 <= a and b <= db + 1e-6):
                    a, b = max(a, da), min(b, db)
                if b - a < 0.1:
                    continue
                q = OCRE if (k + f) % 2 == 0 else GRISMOS
                K.fquad(mb, (xw, a, zs), (xw, b, zs), (xw, b, zs + va), (xw, a, zs + va), (-1, 0, 0), chart=ch, col=q,
                        st=[[a - da, 0], [b - da, 0], [b - da, va], [a - da, va]], uv=np.array([[a, zs], [b, zs], [b, zs + va], [a, zs + va]]) * s)
            meta.anchors["escuela_baranda_%d_%d" % (lm, f)] = dict(chart=ch, da=da, db=db, zs=zs, x=xw)         # st = (d - da, h - zs)
            # ---- lintel and the plain band up to the next floor
            M(mb, "friso", dens=0.7, col=BLANCO)
            ch = mb.new_chart()
            K.fquad(mb, (xw, da, zs + vb), (xw, db, zs + vb), (xw, db, zs + fh), (xw, da, zs + fh), (-1, 0, 0), chart=ch, st=[[0, 0], [L, 0], [L, fh - vb], [0, fh - vb]])
            meta.anchors["escuela_dintel_%d_%d" % (lm, f)] = dict(chart=ch, da=da, db=db, zs=zs + vb, x=xw)
            # ---- the opening: sill, soffit and the glass at the back
            M(mb, "friso", dens=0.45, col=BLANCO)
            ch = mb.new_chart()
            w = xr - xw
            K.fquad(mb, (xw, da, zs + va), (xw, db, zs + va), (xr, db, zs + va), (xr, da, zs + va), (0, 0, 1), chart=ch, st=[[0, 0], [L, 0], [L, w], [0, w]])
            K.fquad(mb, (xw, da, zs + vb), (xw, db, zs + vb), (xr, db, zs + vb), (xr, da, zs + vb), (0, 0, -1), chart=ch, st=[[0, w + .05], [L, w + .05], [L, 2 * w + .05], [0, 2 * w + .05]])
            M(mb, "ventana", dens=0.4, col=(1, 1, 1))
            ua, ub = (da + 3.9) / 2.4, (db + 3.9) / 2.4
            K.fquad(mb, (xr, da, zs + va), (xr, db, zs + va), (xr, db, zs + vb), (xr, da, zs + vb), (-1, 0, 0), uv=[[ua, 0.02], [ub, 0.02], [ub, 0.98], [ua, 0.98]])
            # ---- thin lips above and below the blades: a line of shade on the mosaic
            M(mb, "friso", dens=0.6, col=BLANCO)
            for h in (va - 0.07, vb):
                K.slab(mb, (xw - 0.09, da, zs + h), (xw, db, zs + h + 0.07), faces="xzZ")
        # ---- columns, blades
        for k, c in enumerate(cols):
            if not (da <= c < db):
                continue
            a, b = c - cw / 2, c + cw / 2
            if k == 0:
                a = A0                                   # the corner piers are wider: they close the end walls
            if k == len(cols) - 1:
                b = D_N
            M(mb, "friso", dens=0.6, col=BLANCO)
            mb.box((xf, a, z0), (xw, b, ztop), faces="xyY", one_chart=True)
            c2 = cols[k + 1] if k + 1 < len(cols) else None
            if c2 is None:
                continue
            for f in range(ESC["floors"]):
                zs = z0 + fh * f
                for j in range(4):
                    dj = b + (c2 - cw / 2 - b) * (j + 1) / 5
                    mb.set(dens=0.4)
                    mb.box((xw - 0.05, dj - 0.04, zs + va), (xr, dj + 0.04, zs + vb), faces="xyY", one_chart=True)
        # ---- the cornice: one long white eave
        M(mb, "friso", dens=0.6, col=BLANCO)
        xc = xf - 0.22
        ch = mb.new_chart()
        ht = ESC["cornisa"]
        K.fquad(mb, (xc, da, ztop), (xc, db, ztop), (xc, db, hc), (xc, da, hc), (-1, 0, 0), chart=ch, st=[[0, 0], [L, 0], [L, ht], [0, ht]])
        meta.anchors["escuela_cornisa_%d" % lm] = dict(chart=ch, da=da, db=db, zs=ztop, x=xc)
        K.fquad(mb, (xc, da, ztop), (xc, db, ztop), (xr, db, ztop), (xr, da, ztop), (0, 0, -1), chart=ch, st=[[0, .5], [L, .5], [L, .5 + xr - xc], [0, .5 + xr - xc]])
    # ---- end walls
    xc = xf - 0.22
    for dd, nrm, h0 in ((A0, -1, z0), (D_N, 1, CURB_H)):
        lm = lm_for(dd)
        M(mb, "friso", node=N, lm=lm, dens=0.55 if nrm < 0 else 0.3, col=BLANCO)
        ch = mb.new_chart()
        W = 17.0 - xf
        K.fquad(mb, (xf, dd, h0), (17.0, dd, h0), (17.0, dd, ztop), (xf, dd, ztop), (0, nrm, 0), chart=ch, st=[[0, 0], [W, 0], [W, ztop - h0], [0, ztop - h0]])
        if nrm < 0:
            meta.anchors["escuela_testero"] = dict(chart=ch, x0=xf, d=dd, z0=h0)          # st = (x - x0, h - z0); it faces the plaza
        # the eave turns the corner
        dq = dd + 0.22 * nrm
        ch = mb.new_chart()
        Wc = 17.0 - xc
        K.fquad(mb, (xc, dq, ztop), (17.0, dq, ztop), (17.0, dq, hc), (xc, dq, hc), (0, nrm, 0), chart=ch, st=[[0, 0], [Wc, 0], [Wc, hc - ztop], [0, hc - ztop]])
        K.fquad(mb, (xc, dq, ztop), (17.0, dq, ztop), (17.0, dd, ztop), (xc, dd, ztop), (0, 0, -1), chart=ch, st=[[0, .5], [Wc, .5], [Wc, .72], [0, .72]])
        lo, hi = sorted((dd, dq))
        K.fquad(mb, (xc, lo, ztop), (xc, hi, ztop), (xc, hi, hc), (xc, lo, hc), (-1, 0, 0), chart=ch, st=[[0, .8], [.22, .8], [.22, .8 + hc - ztop], [0, .8 + hc - ztop]])
    # ---- the two perforated screens and the small windows of the end wall, as in the real one: they air the stairs
    lm = lm_for(A0)
    for f in range(ESC["floors"]):
        zs = z0 + fh * f
        calado(mb, meta, "y", A0, (6.3, 11.6), (zs + (0.55 if f == 0 else 0.42), zs + (3.0 if f == 0 else 2.98)), lm)
        for x0 in (12.7, 14.6):
            ventanita(mb, x0, A0, zs + 1.15, 1.35, 1.05, lm)
    # ---- roof
    M(mb, "concreto", node=N, lm=1, dens=0.08, col=(0.9, 0.9, 0.88))
    K.fquad(mb, (17.0, -4.2, 0.15), (17.0, D_N, 0.15), (17.0, D_N, hc), (17.0, -4.2, hc), (1, 0, 0))
    K.fquad(mb, (xc, A0 - 0.22, hc), (17.0, A0 - 0.22, hc), (17.0, D_N + 0.22, hc), (xc, D_N + 0.22, hc), (0, 0, 1))
    meta.roof((xc, A0 - 0.22, ztop + 0.05), (17.0, D_N + 0.22, hc), "escuela", "slab")
    meta.roof((xw, -4.2, z0 - 0.2), (17.0, A0, z0 + 0.45), "escuela", "terraza")
    # ---- south wing: its end wall
    M(mb, "friso", node=N, lm=lm_for(-4.2), dens=0.35, col=CREMA)
    ch = mb.new_chart()
    K.fquad(mb, (xw, -4.2, CURB_H), (17.0, -4.2, CURB_H), (17.0, -4.2, z0), (xw, -4.2, z0), (0, -1, 0), chart=ch, st=[[0, 0], [13.1, 0], [13.1, z0 - CURB_H], [0, z0 - CURB_H]])


def calado(mb, meta, eje, plano, a, h, lm, node="escuela", dens=0.5, marco=BLANCO):
    """A screen of perforated blocks in a white frame that stands proud of a wall which faces south.  a = range along x, h = heights."""
    a0, a1 = a; h0, h1 = h
    t = 0.10
    M(mb, "friso", node=node, lm=lm, nolm=False, dens=dens, col=marco)
    for lo, hi in (((a0 - 0.12, plano - t, h0 - 0.12), (a1 + 0.12, plano, h0)), ((a0 - 0.12, plano - t, h1), (a1 + 0.12, plano, h1 + 0.12)),
                   ((a0 - 0.12, plano - t, h0), (a0, plano, h1)), ((a1, plano - t, h0), (a1 + 0.12, plano, h1))):
        K.slab(mb, lo, hi, faces="yxXzZ")
    M(mb, "interior", col=(1, 1, 1), dens=0.2)
    K.fquad(mb, (a0, plano - 0.005, h0), (a1, plano - 0.005, h0), (a1, plano - 0.005, h1), (a0, plano - 0.005, h1), (0, -1, 0))
    M(mb, "calado", col=(1, 1, 1), dens=dens)
    s = matlib.uvs("calado")
    n, m = round((a1 - a0) * s * 4) / 4, round((h1 - h0) * s * 4) / 4                    # whole blocks
    K.fquad(mb, (a0, plano - 0.06, h0), (a1, plano - 0.06, h0), (a1, plano - 0.06, h1), (a0, plano - 0.06, h1), (0, -1, 0), uv=[[0, 0], [n, 0], [n, m], [0, m]])


def ventanita(mb, x0, d, h0, w, hh, lm, node="escuela", dens=0.5):
    """A small window with its white frame on a wall that faces south."""
    M(mb, "friso", node=node, lm=lm, nolm=False, dens=dens, col=BLANCO)
    for lo, hi in (((x0 - 0.07, d - 0.06, h0 - 0.07), (x0 + w + 0.07, d, h0)), ((x0 - 0.07, d - 0.06, h0 + hh), (x0 + w + 0.07, d, h0 + hh + 0.07)),
                   ((x0 - 0.07, d - 0.06, h0), (x0, d, h0 + hh)), ((x0 + w, d - 0.06, h0), (x0 + w + 0.07, d, h0 + hh))):
        K.slab(mb, lo, hi, faces="yxXzZ")
    M(mb, "ventana", col=(1, 1, 1))
    K.fquad(mb, (x0, d - 0.01, h0), (x0 + w, d - 0.01, h0), (x0 + w, d - 0.01, h0 + hh), (x0, d - 0.01, h0 + hh), (0, -1, 0), uv=[[0, 0.02], [0.5, 0.02], [0.5, 0.98], [0, 0.98]])


# =====================================================================================================================
# covered walkway (-x): planter with hedge, thin wavy shell on slanted frames
# =====================================================================================================================
FRAMES_D = [-2.2 + 3.6 * k for k in range(11)]
SHELL = dict(x0=-9.0, x1=-5.5, d0=-4.0, d1=35.6, low=2.78, rise=0.62, t=0.08, wing=0.15)   # x1: the edge of its shade stays west of the batter (x -1.06)


def arc_h(s, chord, rise):
    """Height of a round vault above its springing, s metres from its centre."""
    R = (chord * chord / 4 + rise * rise) / (2 * rise)
    return np.sqrt(np.maximum(R * R - np.asarray(s, float) ** 2, 0.0)) - (R - rise)


def shell_h(d):
    """Underside of the canopy: a round vault from frame to frame."""
    q = (np.asarray(d, float) - FRAMES_D[0]) / 3.6
    return SHELL["low"] + arc_h((q - np.floor(q) - 0.5) * 3.6, 3.6, SHELL["rise"])


def walkway(mb, meta):
    N = "pasillo"
    # ---- planter along the sidewalk
    px0, px1 = PAS["plant_x0"], -FACADE
    for d0, d1 in ((-4.0, S1), (S1, D_N)):
        lm = lm_for((d0 + d1) / 2)
        L = d1 - d0
        M(mb, "concreto", node=N, lm=lm, dens=0.9, col=(0.98, 0.97, 0.94))
        ch = mb.new_chart()
        K.fquad(mb, (px1, d0, CURB_H), (px1, d1, CURB_H), (px1, d1, 0.62), (px1, d0, 0.62), (1, 0, 0), chart=ch, st=[[0, 0], [L, 0], [L, 0.47], [0, 0.47]])
        meta.anchors["jardinera_%d" % lm] = dict(chart=ch, d0=d0, d1=d1, x=px1)                         # st = (d - d0, h - CURB_H)
        K.fquad(mb, (px1, d0, 0.62), (px1, d1, 0.62), (px1 - 0.14, d1, 0.62), (px1 - 0.14, d0, 0.62), (0, 0, 1), chart=ch, st=[[0, 0.5], [L, 0.5], [L, 0.64], [0, 0.64]])
        K.fquad(mb, (px0, d0, CURB_H), (px0, d1, CURB_H), (px0, d1, 0.62), (px0, d0, 0.62), (-1, 0, 0), chart=ch, st=[[0, 0.7], [L, 0.7], [L, 1.17], [0, 1.17]])
        K.fquad(mb, (px0, d0, 0.62), (px0, d1, 0.62), (px0 + 0.14, d1, 0.62), (px0 + 0.14, d0, 0.62), (0, 0, 1), chart=ch, st=[[0, 1.2], [L, 1.2], [L, 1.34], [0, 1.34]])
        K.fquad(mb, (px1 - 0.14, d0, 0.54), (px1 - 0.14, d1, 0.54), (px1 - 0.14, d1, 0.62), (px1 - 0.14, d0, 0.62), (-1, 0, 0), chart=ch, st=[[0, 1.38], [L, 1.38], [L, 1.46], [0, 1.46]])
        K.fquad(mb, (px0 + 0.14, d0, 0.54), (px0 + 0.14, d1, 0.54), (px0 + 0.14, d1, 0.62), (px0 + 0.14, d0, 0.62), (1, 0, 0), chart=ch, st=[[0, 1.5], [L, 1.5], [L, 1.58], [0, 1.58]])
        M(mb, "tierra", dens=0.5, col=(1, 1, 1))
        flat(mb, px0 + 0.14, px1 - 0.14, d0, d1, 0.56, nd=max(1, int(L / 4)))
        # walkway floor
        M(mb, "piso", dens=0.6, col=(1, 1, 1))
        flat(mb, PAS["floor_x0"], px0, d0, d1, CURB_H, nx=2, nd=max(1, int(L / 3)))
    for dd, nrm in ((-4.0, -1), (D_N, 1)):                                       # planter ends
        M(mb, "concreto", node=N, lm=lm_for(dd), dens=0.9, col=(0.98, 0.97, 0.94))
        K.fquad(mb, (px0, dd, CURB_H), (px1, dd, CURB_H), (px1, dd, 0.62), (px0, dd, 0.62), (0, nrm, 0))
    meta.box((px0, -4.0, 0.0), (px1, D_N, 1.05), "wall", "jardinera")
    meta.box((PAS["floor_x0"], -4.0, 0.0), (px0, D_N, CURB_H), "ground", "pasillo")
    # ---- frames: a leaning tapered column and a beam that cantilevers both ways
    t = 0.24
    for dk in FRAMES_D:
        M(mb, "concreto", node=N, lm=lm_for(dk), dens=0.7, col=(1, 1, 1))
        col_poly = [(-7.80, CURB_H), (-7.44, CURB_H), (-5.95, 2.40), (-6.95, 2.40)]
        K.extrude(mb, col_poly, (0, dk, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), t, caps="ab", skip=(0, 2))
        beam = [(-9.0, 2.66), (-6.95, 2.36), (-5.95, 2.36), (SHELL["x1"], 2.58), (SHELL["x1"], SHELL["low"] + 0.01), (-9.0, SHELL["low"] + 0.01)]
        K.extrude(mb, beam, (0, dk, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), t * 0.9, caps="ab")
    # ---- the shell: one patch per vault, so the valley over every frame stays a crease
    X0, X1 = SHELL["x0"], SHELL["x1"]
    xs = np.array([X0, X0 + 0.7, (X0 + X1) / 2, X1 - 0.7, X1])
    lip = np.array([1.0, 0.24, 0.0, 0.24, 1.0]) * SHELL["wing"]                  # both long edges turn up: gull wings on their row of columns
    cuts = [SHELL["d0"]] + [c for c in FRAMES_D if SHELL["d0"] < c < SHELL["d1"]] + [SHELL["d1"]]
    for d0, d1 in zip(cuts[:-1], cuts[1:]):
        lm = lm_for((d0 + d1) / 2)
        n = 8 if d1 - d0 > 2 else 4
        ds = np.linspace(d0, d1, n + 1)
        hu = shell_h(np.clip(ds, d0 + 1e-6, d1 - 1e-6)); ht = hu + SHELL["t"]
        M(mb, "concreto", node=N, lm=lm, dens=0.55, col=(1, 1, 1))
        for top in (True, False):
            P = np.zeros((n + 1, len(xs), 3))
            P[..., 0] = xs[None, :]; P[..., 1] = ds[:, None]
            P[..., 2] = (ht if top else hu)[:, None] + lip[None, :]
            mb.set(col=(0.80, 0.79, 0.75) if top else (1, 1, 1))                 # weathered top
            K.patch(mb, P, uv=P[..., :2] * mb.uvs, st=P[..., :2].copy(), hint=(0, 0, 1 if top else -1))
        mb.set(col=(1, 1, 1))
        for xe, sgn in ((X1, 1), (X0, -1)):                                      # the thin edges
            P = np.zeros((2, n + 1, 3))
            P[..., 0] = xe; P[..., 1] = ds[None, :]
            P[0, :, 2] = hu + SHELL["wing"]; P[1, :, 2] = ht + SHELL["wing"]
            K.patch(mb, P, hint=(sgn, 0, 0))
    for dd, sgn in ((SHELL["d0"], -1), (SHELL["d1"], 1)):                        # end faces
        M(mb, "concreto", node=N, lm=lm_for(dd), dens=0.55, col=(1, 1, 1))
        h = float(shell_h(dd))
        P = np.zeros((2, len(xs), 3))
        P[..., 0] = xs[None, :]; P[..., 1] = dd
        P[0, :, 2] = h + lip; P[1, :, 2] = h + SHELL["t"] + lip
        K.patch(mb, P, hint=(0, sgn, 0))
    meta.roof((SHELL["x0"], SHELL["d0"], SHELL["low"]), (SHELL["x1"], SHELL["d1"], SHELL["low"] + SHELL["rise"] + 0.2), "pasillo", "shell")


# =====================================================================================================================
# the end of the street (north): a covered corridor of round vaults across the court; behind it a white building with the name of the
# school, and to its right a screen of perforated blocks with the garden and the mountain above it
# =====================================================================================================================
def corridor(mb, meta):
    N = "remate"
    c = COR
    x0, x1, d0, d1, g = c["x0"], c["x1"], c["d0"], c["d1"], c["floor"]
    dc = (d0 + d1) / 2
    W = x1 - x0
    # ---- its floor
    M(mb, "piso", node=N, lm=1, dens=0.3, col=(0.96, 0.96, 0.95))
    ch = mb.new_chart()
    K.fquad(mb, (x0, d0 - 0.4, 0), (x1, d0 - 0.4, 0), (x1, d0 - 0.4, g), (x0, d0 - 0.4, g), (0, -1, 0), chart=ch, st=[[0, 0], [W, 0], [W, g], [0, g]])
    K.fquad(mb, (x0, d0 - 0.4, g), (x1, d0 - 0.4, g), (x1, FONDO["d"], g), (x0, FONDO["d"], g), (0, 0, 1), chart=ch,
            st=[[0, 0.2], [W, 0.2], [W, 0.6 + FONDO["d"] - d0], [0, 0.6 + FONDO["d"] - d0]])
    meta.box((x0, d0 - 0.4, 0.0), (x1, FONDO["d"], g), "ground", "anden_remate")
    # ---- the vaults: round from column to column, both long edges turned up
    ds = np.array([d0, d0 + 0.6, dc, d1 - 0.6, d1])
    lift = np.array([1.0, 0.30, 0.0, 0.30, 1.0]) * c["wing"]
    cols = np.arange(x0 + c["x_col"], x1, c["bay"])
    cuts = [x0] + list(cols) + [x1]
    for a, b in zip(cuts[:-1], cuts[1:]):
        xm = (a + b) / 2 if b - a > 3 else (a if a == x0 else b)                 # the last ones are half a vault
        n = 12 if b - a > 3 else 6
        xs = np.linspace(a, b, n + 1)
        hu = c["spring"] + arc_h(xs - xm, c["bay"], c["rise"])
        M(mb, "friso", dens=0.42, col=BLANCO)
        for top in (True, False):
            P = np.zeros((len(ds), n + 1, 3))
            P[..., 0] = xs[None, :]; P[..., 1] = ds[:, None]
            P[..., 2] = hu[None, :] + lift[:, None] + (c["t"] if top else 0)
            mb.set(col=(0.74, 0.73, 0.69) if top else BLANCO)
            K.patch(mb, P, uv=P[..., :2] * mb.uvs, st=P[..., :2].copy(), hint=(0, 0, 1 if top else -1))
        mb.set(col=BLANCO)
        for dd, sgn in ((d0, -1), (d1, 1)):
            P = np.zeros((2, n + 1, 3))
            P[..., 0] = xs[None, :]; P[..., 1] = dd
            P[0, :, 2] = hu + c["wing"]; P[1, :, 2] = hu + c["wing"] + c["t"]
            K.patch(mb, P, hint=(0, sgn, 0))
    for xc in cols:                                                              # slim columns that open like a Y to hold both wings
        M(mb, "friso", dens=0.5, col=BLANCO)
        K.extrude(mb, [(-0.15, g), (0.15, g), (0.15, 2.30), (-0.15, 2.30)], (xc, dc, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), 0.24, skip=(0, 2))
        K.extrude(mb, [(-0.15, 2.30), (0.15, 2.30), (1.30, c["spring"] + 0.03), (-1.30, c["spring"] + 0.03)], (xc, dc, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), 0.20, skip=(0, 2))
        meta.box((xc - 0.12, dc - 0.15, 0.0), (xc + 0.12, dc + 0.15, c["spring"]), "pole", "poste")
    meta.roof((x0, d0, c["spring"]), (x1, d1, c["spring"] + c["rise"] + c["wing"]), "corredor", "shell")


def fondo(mb, meta):
    N = "remate"
    R = FONDO
    x0, x1, d0, d1, h = R["x0"], R["x1"], R["d"], R["d1"], R["h"]
    g = COR["floor"]
    W = x1 - x0
    # ---- the white building: plain walls, one eave
    mb.set(node=N, lm=1)
    M(mb, "friso", dens=0.5, col=BLANCO)
    ch = mb.new_chart(name="remate_alto")
    zoc = g + 0.95
    K.fquad(mb, (x0, d0, zoc), (x1, d0, zoc), (x1, d0, h), (x0, d0, h), (0, -1, 0), chart=ch, st=[[0, zoc - g], [W, zoc - g], [W, h - g], [0, h - g]],
            uv=np.array([[x0, zoc], [x1, zoc], [x1, h], [x0, h]]) * mb.uvs)
    K.fquad(mb, (x0, d0, g), (x1, d0, g), (x1, d0, zoc), (x0, d0, zoc), (0, -1, 0), chart=ch, col=ZOCALO, st=[[0, 0], [W, 0], [W, zoc - g], [0, zoc - g]])
    meta.anchors["remate_alto"] = dict(chart=ch, x0=x0, d=d0, h0=g)
    mb.set(dens=0.3)
    K.fquad(mb, (x1, d0, g), (x1, d1, g), (x1, d1, h), (x1, d0, h), (1, 0, 0))
    K.fquad(mb, (x0, d0, g), (x0, d1, g), (x0, d1, h), (x0, d0, h), (-1, 0, 0))
    M(mb, "concreto", dens=0.12, col=(0.85, 0.84, 0.80))
    K.fquad(mb, (x0 - 0.22, d0 - 0.22, h), (x1 + 0.22, d0 - 0.22, h), (x1 + 0.22, d1, h), (x0 - 0.22, d1, h), (0, 0, 1))
    M(mb, "friso", dens=0.5, col=BLANCO)
    K.slab(mb, (x0 - 0.22, d0 - 0.22, h - 0.26), (x1 + 0.22, d0, h), faces="yxXz")
    K.slab(mb, (x1, d0, h - 0.26), (x1 + 0.22, d1, h), faces="Xz")
    # ---- the entrance under the vaults: a double door between two perforated panels, windows to the left; a big screen above
    M(mb, "metal_pintado", dens=0.6, col=PUERTA)
    for a in (-6.05, -5.18):
        K.slab(mb, (a, d0 - 0.05, g), (a + 0.83, d0, g + 2.2), faces="yxXZ")
    calado(mb, meta, "y", d0, (-7.45, -6.25), (g, g + 2.1), 1, node=N, dens=0.3)
    calado(mb, meta, "y", d0, (-4.15, -2.95), (g, g + 2.1), 1, node=N, dens=0.3)
    for a in (-9.9, -12.3):
        ventanita(mb, a, d0, g + 1.1, 1.5, 0.95, 1, node=N, dens=0.3)
    calado(mb, meta, "y", d0, (-13.2, -9.6), (4.5, 7.2), 1, node=N, dens=0.4)
    meta.box((x0, d0, 0.0), (x1, d1, h), "wall", "remate_alto")
    meta.roof((x0 - 0.22, d0 - 0.22, h - 0.2), (x1 + 0.22, d1, h), "remate", "slab")
    # ---- the screen to its right: up to the vault in the middle of the street, breast wall with the garden above it in the others
    c = COR
    dw = d0 + 0.02
    s = matlib.uvs("calado")
    M(mb, "calado", dens=0.45, col=(1, 1, 1))
    for a, b, full in ((x1, 2.5, True), (2.5, 7.5, False), (7.5, 12.5, False), (12.5, 15.0, False)):
        n = 10 if full else 1
        xs = np.linspace(a, b, n + 1)
        top = c["spring"] + arc_h(xs, c["bay"], c["rise"]) + 0.22 if full else np.full(n + 1, g + 2.1)
        P = np.zeros((2, n + 1, 3))
        P[..., 0] = xs[None, :]; P[..., 1] = dw
        P[0, :, 2] = g; P[1, :, 2] = top
        K.patch(mb, P, uv=np.stack([P[..., 0], P[..., 2] - g], -1) * s, st=np.stack([P[..., 0], P[..., 2]], -1), hint=(0, -1, 0))
    M(mb, "interior", dens=0.1, col=(1, 1, 1))                                   # hedges in the shade behind the blocks
    K.fquad(mb, (x1, dw + 0.25, g), (15.0, dw + 0.25, g), (15.0, dw + 0.25, g + 2.08), (x1, dw + 0.25, g + 2.08), (0, -1, 0))
    K.fquad(mb, (x1, dw + 0.26, g + 2.0), (2.5, dw + 0.26, g + 2.0), (2.5, dw + 0.26, 3.9), (x1, dw + 0.26, 3.9), (0, -1, 0))
    M(mb, "friso", dens=0.4, col=BLANCO)
    K.slab(mb, (2.5, dw - 0.10, g + 2.1), (15.0, dw + 0.27, g + 2.22), faces="yzZY")
    K.slab(mb, (2.38, dw - 0.10, g), (2.62, dw + 0.27, 3.05), faces="yxXZ")
    meta.box((x1, d0, 0.0), (2.6, d0 + 0.3, 3.9), "wall", "calado")
    meta.box((2.6, d0, 0.0), (15.0, d0 + 0.3, g + 2.22), "wall", "calado")
    meta.mark("letras_escuela", (-5.05, d0, 5.9), text="ESCUELA DE INGENIERÍA DE PETRÓLEO")


# =====================================================================================================================
# far buildings: modern blocks behind the plaza and to the west, the clock tower
# =====================================================================================================================
def block(mb, x0, x1, d0, d1, floors, pilotis=3.2, fh=3.3, col=CREMA, faces="yYxX", dens=0.1, name="bloque", strip=CELESTE):
    """A slab block on pilotis: banded facades (sill wall + ribbon of windows per floor) and visible floor edges."""
    N = "bloques"
    mb.set(node=N, lm=1, dens=dens)
    top = pilotis + fh * floors
    sides = dict(y=((x0, d0), (x1, d0), (0, -1, 0)), Y=((x0, d1), (x1, d1), (0, 1, 0)), x=((x0, d0), (x0, d1), (-1, 0, 0)), X=((x1, d0), (x1, d1), (1, 0, 0)))
    for f_, (a, b, nrm) in sides.items():
        if f_ not in faces:
            continue
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        ch = mb.new_chart()
        blind = (f_ in "xX") == (x1 - x0 > d1 - d0)                              # the short sides are blind walls
        for f in range(floors):
            zs = pilotis + fh * f
            bands = [(zs, zs + 0.3, "concreto", (0.95, 0.94, 0.9), None)]
            if blind:
                bands.append((zs + 0.3, zs + fh, "friso", col, None))
            else:
                bands += [(zs + 0.3, zs + 1.25, "friso", col if f % 2 == 0 else strip, None),
                          (zs + 1.25, zs + 2.75, "ventana", (1, 1, 1), 1),
                          (zs + 2.75, zs + fh, "concreto", (0.95, 0.94, 0.9), None)]
            for za, zb, mat, c, win in bands:
                M(mb, mat, col=c)
                s = mb.uvs
                uv = [[0, 0.02], [L / 2.4, 0.02], [L / 2.4, 0.98], [0, 0.98]] if win else [[0, za * s], [L * s, za * s], [L * s, zb * s], [0, zb * s]]
                K.fquad(mb, (a[0], a[1], za), (b[0], b[1], za), (b[0], b[1], zb), (a[0], a[1], zb), nrm, chart=ch, st=[[0, za], [L, za], [L, zb], [0, zb]], uv=uv)
        M(mb, "concreto", col=(0.95, 0.94, 0.9))
        K.fquad(mb, (a[0], a[1], top), (b[0], b[1], top), (b[0], b[1], top + 0.7), (a[0], a[1], top + 0.7), nrm, chart=ch, st=[[0, top], [L, top], [L, top + 0.7], [0, top + 0.7]])
    # underside over the pilotis and the columns
    M(mb, "concreto", col=(0.9, 0.9, 0.88))
    K.fquad(mb, (x0, d0, pilotis), (x1, d0, pilotis), (x1, d1, pilotis), (x0, d1, pilotis), (0, 0, -1))
    long_x = x1 - x0 > d1 - d0
    n = max(2, int(round((x1 - x0 if long_x else d1 - d0) / 4.8)))
    for i in range(n + 1):
        t = i / n
        for s_ in (0.12, 0.88):
            cx = x0 + (x1 - x0) * (t if long_x else s_); cd = d0 + (d1 - d0) * (s_ if long_x else t)
            mb.box((cx - 0.2, cd - 0.3, 0.0), (cx + 0.2, cd + 0.3, pilotis), faces="xXyY", one_chart=True)
    # core that reaches the ground (stairs)
    M(mb, "friso", col=tuple(np.array(col) * 0.8))
    cx = (x0 + x1) / 2; cd = (d0 + d1) / 2
    mb.box((cx - 2.2, cd - 2.0, 0.0), (cx + 2.2, cd + 2.0, pilotis), faces="xXyY", one_chart=True)


def far_buildings(mb, meta):
    block(mb, -25.0, -3.5, -40.0, -27.0, 4, col=CREMA, strip=CELESTE, faces="yYX")          # south west of the plaza
    block(mb, 8.0, 32.0, -52.0, -39.0, 5, col=BLANCO, strip=AMARILLO, faces="yYx")           # south east, further back
    block(mb, -46.0, -37.0, -22.0, 52.0, 3, col=BLANCO, strip=CREMA, faces="XyY", dens=0.06)  # long block beyond the lawn
    meta.box((-25.0, -40.0, 0.0), (-3.5, -27.0, 17.1), "wall", "bloque_sur")
    # ---- clock tower in the distance: two thin concrete blades, a ring with the clock between them near the top
    N = "bloques"
    tx, td, th = 3.4, -150.0, 19.4
    zc = PLAZA_H - 0.3 + th - 2.25                                               # centre of the clock
    M(mb, "concreto", node=N, lm=1, dens=0.04, col=(1, 1, 1))
    for sx in (-1, 1):
        poly = [(sx * 1.9, 0.0), (sx * 1.25, 0.0), (sx * 0.62, th), (sx * 0.95, th)]
        K.extrude(mb, poly, (tx, td, PLAZA_H - 0.3), (1, 0, 0), (0, 0, 1), (0, 1, 0), 1.5, caps="ab")
    for hz in (5.0, 9.5, 13.6):
        mb.box((tx - 1.5, td - 0.3, hz), (tx + 1.5, td + 0.3, hz + 0.35), faces="xXyYzZ", one_chart=True)
    # the clock: a white drum that stands proud of the two blades, one face to the street
    M(mb, "friso", col=BLANCO)
    ang = np.linspace(0, 2 * np.pi, 21)
    rc, dc = 1.3, 0.88
    ring = np.stack([tx + rc * np.cos(ang), np.zeros(21), zc + rc * np.sin(ang)], 1)
    for sgn in (1, -1):
        Pc = np.concatenate([[[tx, td + dc * sgn, zc]], ring + [0, td + dc * sgn, 0]])
        T = [[0, 1 + i, 2 + i] if sgn < 0 else [0, 2 + i, 1 + i] for i in range(20)]
        ch = mb.raw(Pc, T, np.zeros((len(Pc), 2)), np.column_stack([Pc[:, 0] - tx, Pc[:, 2] - zc]) + [0, 3.0 * (sgn > 0)], "new", BLANCO)
        if sgn > 0:
            meta.anchors["reloj"] = dict(chart=ch, c=(tx, td + dc, zc), r=rc)                   # st = (x - tx, h - zc + 3.0)
    M(mb, "concreto", col=(0.9, 0.9, 0.88))
    P = np.stack([ring + [0, td - dc, 0], ring + [0, td + dc, 0]], 0)
    K.patch(mb, P, flip=True)                                                    # the rim of the drum
    meta.mark("torre_reloj", (tx, td, PLAZA_H - 0.3 + th), note="clock tower of the stage's own design, far south")


# =====================================================================================================================
# backdrop shells (unlit): El Avila window toward the north and a ring for the rest
# =====================================================================================================================
BACK = dict(R=150.0, center=CAMS["bateador"]["pos"], az=(-26.0, 26.0), el=(-1.5, 14.5), ring_el=(-2.0, 9.25))


def backdrop(mb, meta):
    """az 0 = north (toward -Z of the game, where the batter looks), positive toward +X (east)."""
    R = BACK["R"]
    c = g2b(BACK["center"])

    def shell(az, el, r=R):
        a, e = np.radians(az), np.radians(el)
        return np.stack([c[0] + r * np.cos(e) * np.sin(a), c[1] + r * np.cos(e) * np.cos(a), c[2] + r * np.sin(e)], -1)

    mb.set(node="backdrop", nolm=True, col=(1, 1, 1))
    # ring (drawn first)
    mb.set(mat="backdrop_fondo")
    azs = np.linspace(-180, 180, 73); els = np.linspace(*BACK["ring_el"], 4)
    A, E = np.meshgrid(azs, els)
    P = shell(A, E, R * 1.02)
    UV = np.stack([(A + 180) / 360.0, (E - els[0]) / (els[-1] - els[0])], -1)
    K.patch(mb, P, uv=UV, st=UV, hint=None, flip=False, chart=None)
    mb.set(mat="backdrop_avila")
    azs = np.linspace(*BACK["az"], 27); els = np.linspace(*BACK["el"], 9)
    A, E = np.meshgrid(azs, els)
    P = shell(A, E, R)
    UV = np.stack([(A - azs[0]) / (azs[-1] - azs[0]), (E - els[0]) / (els[-1] - els[0])], -1)
    K.patch(mb, P, uv=UV, st=UV, hint=None, flip=False, chart=None)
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


# =====================================================================================================================
def finish_meta(mb, meta):
    meta.mark("home", (0, 0, 0))
    meta.mark("pitcher", (0, 10.0, 0))
    # spots: 0-4 on the left sidewalk, 5-9 on the right one; they look at the play
    target = np.array([0.0, 3.5])                                                # (x, d)
    spots = [(-3.45, -2.4, False), (-3.50, -0.3, True), (-3.45, 2.1, False), (-3.5, 4.6, False), (-3.45, 7.1, False),
             (3.45, -2.4, False), (3.50, 0.6, True), (3.45, 2.62, False), (3.50, 6.1, True), (3.45, 8.0, False)]      # nobody stands against a column
    for i, (x, d, sit) in enumerate(spots):
        to = target - (x, d)
        if sit:                                                                   # seated people sit square to the wall, turned a little
            to = np.array([-np.sign(x), 0.45 * np.sign(to[1])])
        facing = math.atan2(to[0], -to[1])                                        # game: dir = (sin f, cos f) in (x, z), z = -d
        kw = dict(facing=round(facing, 4), sit=sit)
        if sit:
            kw["asiento"] = "propio"
        meta.mark("spot_%d" % i, (x, d, CURB_H), **kw)
    meta.spots = spots
    meta.bounds = dict(min=[-46.0, -1.0, -72.0], max=[46.0, 26.0, 200.0])


STATIC = ("calle", "escuela", "pasillo", "remate", "bloques", "kiosco", "mobiliario", "arboles")


def merge_nodes(mb, names, into):
    """Put the groups of several nodes under one node: what never moves is drawn per (material, lightmap) and not per
    building.  The builders keep their own node names, which is handy while authoring (build(merge=False))."""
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


def build(detail=1, merge=True):
    import jack, veg, props, pipotes
    import detail as DT
    mb = MB()
    meta = Meta()
    meta.pivots = {}
    meta.parent_pivots = {}
    meta.animados = {}
    ground(mb, meta)
    plaza(mb, meta)
    holes = school(mb, meta)
    walkway(mb, meta)
    corridor(mb, meta)
    fondo(mb, meta)
    far_buildings(mb, meta)
    finish_meta(mb, meta)
    jack.build(mb, meta)
    pipotes.build(mb, meta)
    props.build(mb, meta, holes, detail)
    DT.build(mb, meta, holes, detail)
    veg.build(mb, meta, detail)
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
        c[node] += sum(len(t) for t in g.T)
    print(dict(c))
    print(len(mb.groups), "draw calls;", len(meta.colliders), "colliders")
