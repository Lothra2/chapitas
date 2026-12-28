"""Life of the street: hand painted signs, posters and murals, the sneakers on the cable, plants in cans and the
trinitaria spilling over the yard wall.

Everything here is appended after the rest of the build and creates no lightmap charts of its own: decals reuse the
lightmap of the wall they are painted on (same chart, same (s, t)), the rest is small and has no lightmap.  So the
baked lightmaps stay valid when this file changes (bake.py check verifies it).
"""
import os, math, random
import numpy as np
from common import *
import matlib
import layout as LY
from meshkit import unit

V = lambda *a: np.array(a, float)
CURB_H = LY.CURB_H
FACADE = LY.FACADE


def _json(name):
    p = os.path.join(WORK, name)
    return load_json(p) if os.path.exists(p) else None


def _uvq(r):
    return [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]]


# ----------------------------------------------------------------------------------------------------------------------
# decals
# ----------------------------------------------------------------------------------------------------------------------
def front(mb, R, infos, lot, fi, name, u0, v0, w=None, h=None, eps=0.007):
    """Sign painted on the street facade of a house: (u0, v0) = lower left corner on floor fi, metres."""
    if name not in R or lot not in infos or infos[lot].get("yard"):
        return
    info = infos[lot]; f = info["floors"][fi]
    sz = R[name]["size"]; w = w or sz[0]; h = h or sz[1] * (w / sz[0])
    ch = f["chart"]
    mb.xf = info["M"]
    mb.set(node="casas", mat="rotulos", lm=mb.charts[ch].lm, col=(1, 1, 1), nolm=False)
    P = lambda u, v: (u, f["wf"] - eps, f["z0"] + v)
    st = [[u0, v0], [u0 + w, v0], [u0 + w, v0 + h], [u0, v0 + h]]
    mb.quad(P(u0, v0), P(u0 + w, v0), P(u0 + w, v0 + h), P(u0, v0 + h), chart=ch, st=st, uv=_uvq(R[name]["uv"]))
    mb.xf = None


def side(mb, R, infos, lot, sd, name, w0, z0, eps=0.008):
    """Sign painted on an exposed side wall (sd 0: the u = 0 side, 1: the u = W side); (w0, z0) = corner nearest the street, local metres."""
    info = infos.get(lot)
    if name not in R or info is None or info.get("side_chart", {}).get(sd) is None:
        return
    ch = info["side_chart"][sd]
    wd, h = R[name]["size"]
    mb.xf = info["M"]
    mb.set(node="casas", mat="rotulos", lm=mb.charts[ch].lm, col=(1, 1, 1), nolm=False)
    if sd == 0:
        uu = -eps
        pts = [(uu, w0 + wd, z0), (uu, w0, z0), (uu, w0, z0 + h), (uu, w0 + wd, z0 + h)]
    else:
        uu = info["W"] + eps
        pts = [(uu, w0, z0), (uu, w0 + wd, z0), (uu, w0 + wd, z0 + h), (uu, w0, z0 + h)]
    st = [[p[1], p[2]] for p in pts]
    mb.quad(*pts, chart=ch, st=st, uv=_uvq(R[name]["uv"]))
    mb.xf = None


def signs(mb, meta, infos, pb):
    J = _json("rotulos.json")
    if not J:
        return
    R = J["rects"]
    # --- the bodega (left of the batter, on the pitcher's right)
    front(mb, R, infos, "L0_bodega", 0, "bodega", 1.0, 2.48)
    front(mb, R, infos, "L0_bodega", 0, "bodega_sub", 3.45, 0.69)
    front(mb, R, infos, "L0_bodega", 0, "teticas", 3.40, 1.36)
    front(mb, R, infos, "L0_bodega", 0, "afiche_torneo", 5.56, 1.22)
    front(mb, R, infos, "L0_bodega", 0, "llamadas", 4.52, 2.13, w=0.5)
    # --- the ice house across the street
    front(mb, R, infos, "R0_casa_hielo", 0, "hielo", 2.06, 1.30)
    front(mb, R, infos, "R0_casa_hielo", 0, "afiche_bingo", 4.03, 1.16)
    front(mb, R, infos, "R0_casa_hielo", 0, "num_0", 3.23, 2.12)
    side(mb, R, infos, "R0_casa_hielo", 0, "mural_guacamaya", 0.06, 0.95)
    # --- the smithy
    front(mb, R, infos, "R2_herreria", 0, "herreria", 5.68, 1.25)
    front(mb, R, infos, "R2_herreria", 0, "num_3", 5.03, 2.12)
    # --- the block building next to the parked car, and its side wall that faces the batter
    front(mb, R, infos, "L3_edificio_bloque", 0, "prohibido", 0.55, 2.34)
    front(mb, R, infos, "L3_edificio_bloque", 0, "num_2", 4.03, 2.12)
    side(mb, R, infos, "L3_edificio_bloque", 0, "abasto_pared", 0.05, 1.05)
    # --- further down the street
    front(mb, R, infos, "L1_casa_turquesa", 0, "afiche_clases", 1.83, 1.16)
    front(mb, R, infos, "L1_casa_turquesa", 0, "num_1", 1.03, 2.12)
    front(mb, R, infos, "L4_casa_balcon", 0, "abasto", 3.95, 2.30)
    front(mb, R, infos, "R7_casa_turquesa", 0, "garaje", 1.25, 2.37)
    front(mb, R, infos, "L6_casa_amarilla", 0, "num_4", 3.03, 2.12)
    front(mb, R, infos, "R5_casa_rosada", 0, "num_5", 3.13, 2.12)
    # --- mural along the top of the look-out wall (the face toward the street)
    if pb.get("wall_chart") is not None and "mural_mirador" in R:
        ch = pb["wall_chart"]; x0b, x1b, zb = pb["wall_box"]
        wd, h = R["mural_mirador"]["size"]
        zt = pb["hb"] + pb["wh"] - 0.015; z0 = zt - h
        d = pb["d0"] + 0.007
        off = (x1b - x0b) + 0.06                      # where the +d face starts in the unrolled chart of that box
        xa, xb = wd / 2, -wd / 2
        pts = [(xa, d, z0), (xb, d, z0), (xb, d, zt), (xa, d, zt)]
        st = [[off + (x1b - p[0]), p[2] - zb] for p in pts]
        mb.set(node="mirador", mat="rotulos", lm=mb.charts[ch].lm, col=(1, 1, 1), nolm=False)
        mb.quad(*pts, chart=ch, st=st, uv=_uvq(R["mural_mirador"]["uv"]))
    # --- hanging board of the smithy (readable down the street from the plate), on an iron bracket
    if "herreria_tabla" in R and "R2_herreria" in infos:
        L = next(l for l in LY.LOTS if l["name"] == "R2_herreria")
        d = L["d1"] - 4.3
        x1 = FACADE - 0.07; x0 = x1 - 0.84; z0 = 2.74; z1 = z0 + 0.5
        r = R["herreria_tabla"]["uv"]
        mb.set(node="casas", mat="rotulos", col=(1, 1, 1), nolm=True)
        for sgn in (-1, 1):
            dd = d + sgn * 0.016
            if sgn < 0:     # seen from the plate (looking toward +d): left edge at smaller x
                pts = [(x0, dd, z0), (x1, dd, z0), (x1, dd, z1), (x0, dd, z1)]
            else:
                pts = [(x1, dd, z0), (x0, dd, z0), (x0, dd, z1), (x1, dd, z1)]
            mb.quad(*pts, chart=None, uv=_uvq(r))
        mb.set(mat="negro")
        mb.box((x0, d - 0.015, z0), (x1, d + 0.015, z1), faces="xXzZ")
        mb.bar(V(FACADE, d, z1 + 0.16), V(x0 - 0.04, d, z1 + 0.16), 0.03, 0.03)
        mb.bar(V(FACADE, d, z1 - 0.2), V(FACADE - 0.42, d, z1 + 0.16), 0.022, 0.022)
        for xx in (x0 + 0.1, x1 - 0.1):
            mb.bar(V(xx, d, z1), V(xx, d, z1 + 0.15), 0.012, 0.012)
    mb.set(nolm=False)


# ----------------------------------------------------------------------------------------------------------------------
# the sneakers on the cable (gameplay landmark)
# ----------------------------------------------------------------------------------------------------------------------
def _sneaker(M, upper, sole, toe, inner, lace):
    xs = [-0.135, -0.11, -0.05, 0.02, 0.085, 0.125, 0.142]
    hw = [0.022, 0.037, 0.042, 0.047, 0.045, 0.034, 0.014]
    hu = [0.092, 0.108, 0.088, 0.062, 0.044, 0.032, 0.014]
    ts = 0.022
    rings = []
    for x, w, h in zip(xs, hw, hu):
        rings.append([(x, -w, 0.0), (x, -w * 1.05, ts), (x, -w * 0.96, ts + 0.55 * h), (x, -w * 0.5, ts + h),
                      (x, w * 0.5, ts + h), (x, w * 0.96, ts + 0.55 * h), (x, w * 1.05, ts), (x, w, 0.0)])
    P, C, T = [], [], []

    def quad(a, b, c, d, col):
        k = len(P)
        P.extend([a, b, c, d]); C.extend([col] * 4); T.extend([[k, k + 1, k + 2], [k, k + 2, k + 3]])
    for i in range(len(xs) - 1):
        A, B = rings[i], rings[i + 1]
        for j in range(8):
            j2 = (j + 1) % 8
            if j in (0, 6):
                col = sole
            elif j == 7:
                col = tuple(c * 0.55 for c in sole)
            elif j == 3:
                col = inner if i < 2 else lace
            else:
                col = toe if i >= 4 else upper
            quad(A[j], A[j2], B[j2], B[j], col)
    for ring, flip, col in ((rings[0], False, upper), (rings[-1], True, toe)):
        c = tuple(np.mean(np.array(ring), 0))
        for j in range(8):
            j2 = (j + 1) % 8
            k = len(P)
            P.extend([c, ring[j], ring[j2]]); C.extend([col if 0 < j < 6 else sole] * 3)
            T.append([k, k + 2, k + 1] if not flip else [k, k + 1, k + 2])
    P = np.array(P, float)
    P = P @ M[:3, :3].T + M[:3, 3]
    return P, np.array(C, float), np.array(T)


def _rot(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]); Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]); Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def sneakers(mb, meta):
    """A pair of old canvas sneakers hanging by their laces from the cable over the street."""
    zx, zd, zh = LY.ZAPATOS
    cab = meta.anchors.get("zapatos_cable")
    if cab is None:
        return
    cab = np.asarray(cab, float)
    # point of the cable above the landmark (the cable crosses the street: interpolate in x)
    o = np.argsort(cab[:, 0])
    c = np.array([zx, np.interp(zx, cab[o, 0], cab[o, 1]), np.interp(zx, cab[o, 0], cab[o, 2])])
    drop = max(0.22, c[2] - zh - 0.098)                 # length of the laces so that the pair hangs at the landmark height
    mb.set(node="zapatos", mat="tela", col=(1, 1, 1), nolm=True)
    upper = (0.42, 0.07, 0.06); sole = (0.78, 0.74, 0.66); toe = (0.8, 0.77, 0.7); inner = (0.06, 0.05, 0.05); lace = (0.82, 0.8, 0.74)
    along = unit(cab[o[-1]] - cab[o[0]]); along[2] = 0; along = unit(along)
    cen = []
    for k, (da, dz, yaw, pitch, roll) in enumerate(((-0.07, 0.0, 0.5, 1.15, 0.25), (0.08, -0.11, 2.4, 1.3, -0.3))):
        tie = c + along * da * 0.3 + V(0, 0, -0.012)
        heel = c + along * da + V(0, 0, -drop + 0.09 + dz)          # where the lace meets the collar of the shoe
        Rm = _rot(yaw, pitch, roll)
        M = np.eye(4); M[:3, :3] = Rm
        M[:3, 3] = heel - Rm @ np.array([-0.1, 0.0, 0.13])          # collar (top, near the heel) of the shoe goes to `heel`
        P, C, T = _sneaker(M, upper, sole, toe, inner, lace)
        s = matlib.uvs("tela")
        UV = np.stack([P[:, 0] + P[:, 1], P[:, 2]], 1) * s
        mb.g().add(P, UV, np.concatenate([C, np.ones((len(C), 1))], 1), None, np.zeros((len(P), 2)), T, False)
        cen.append(P.mean(0))
        # laces: from the collar up to the knot on the cable (two strands)
        for off in (-0.012, 0.012):
            a = heel + Rm @ np.array([0.0, off, 0.0])
            mid = (a + tie) / 2 + along * off * 2 + V(0, 0, 0.0)
            mb.tube([a, mid, tie + along * off], 0.0035, n=3, smooth=False, col=lace)
    # the knot over the cable
    mb.tube([c + along * -0.035 + V(0, 0, -0.012), c + V(0, 0, 0.014), c + along * 0.035 + V(0, 0, -0.012)], 0.006, n=4, smooth=False, col=lace)
    centre = np.mean(cen, 0)
    g = lambda v: [round(float(v[0]), 3), round(float(v[2]), 3), round(float(-v[1]), 3)]
    meta.landmarks["zapatos_cable"] = dict(p=g(centre), r=0.3, pivot=g(c), mesh="zapatos_tela",
                                           note="pair of sneakers hanging from the cable; the mesh origin is the knot on the cable, so rotating the mesh swings them")
    if not hasattr(meta, "pivots"):
        meta.pivots = {}
    meta.pivots["zapatos"] = g(c)
    mb.set(nolm=False)


# ----------------------------------------------------------------------------------------------------------------------
# plants
# ----------------------------------------------------------------------------------------------------------------------
def _card(mb, cell, c, right, up, w, h, col=(1, 1, 1), anchor_bottom=True):
    c = np.asarray(c, float); right = unit(np.asarray(right, float)); up = unit(np.asarray(up, float))
    o = c - right * w / 2 - (0 if anchor_bottom else up * h / 2)
    pts = [o, o + right * w, o + right * w + up * h, o + up * h]
    mb.quad(*pts, chart=None, uv=_uvq(cell), col=np.append(np.asarray(col, float)[:3], 1.0))


def can_plant(mb, F, p, rng, kind=None, r=None, hgt=None):
    """A plant in a paint can / oil tin standing at p (bottom centre)."""
    p = np.asarray(p, float)
    r = r or rng.uniform(0.09, 0.14); ch = rng.uniform(0.18, 0.3)
    paint = [(0.75, 0.2, 0.15), (0.2, 0.35, 0.6), (0.85, 0.8, 0.7), (0.3, 0.5, 0.3), (0.8, 0.6, 0.15), (0.45, 0.28, 0.2), (0.55, 0.55, 0.57)]
    col = np.array(paint[rng.randrange(len(paint))]) * rng.uniform(0.7, 1.0)
    mb.set(node="casas", mat="metal_pintado", col=col, nolm=True)
    mb.cyl(p, p + V(0, 0, ch), r, r * 1.04, n=8, caps=(False, False), uvs=1.0)
    mb.set(col=(0.2, 0.14, 0.1))
    mb.cyl(p + V(0, 0, ch - 0.03), p + V(0, 0, ch - 0.029), r * 0.98, r * 0.98, n=8, caps=(False, True), uvs=1.0)
    kind = kind or rng.choice(["mata_larga", "mata_larga", "mata_flor"])
    hgt = hgt or (rng.uniform(0.55, 0.95) if kind == "mata_larga" else rng.uniform(0.45, 0.7))
    wdt = hgt * (0.5 if kind == "mata_larga" else 0.5) * 2 * 0.5
    mb.set(node="matas", mat="follaje", col=(1, 1, 1))
    a0 = rng.uniform(0, math.pi)
    for k in range(3):
        a = a0 + k * math.pi / 3 + rng.uniform(-0.15, 0.15)
        tint = rng.uniform(0.8, 1.08)
        _card(mb, F[kind], p + V(0, 0, ch - 0.04), (math.cos(a), math.sin(a), 0), (rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), 1), wdt * 2 * rng.uniform(0.9, 1.1), hgt * rng.uniform(0.9, 1.1), (tint, tint, tint * 0.97))


def plants(mb, meta, infos):
    J = _json("follaje.json")
    if not J:
        return
    F = J["cells"]
    rng = random.Random(41)
    # by the doors, against the wall (clear of the spectator spots)
    for (x, d) in ((-FACADE + 0.17, 1.62), (-FACADE + 0.19, 3.55), (FACADE - 0.18, -1.55), (FACADE - 0.17, 0.35), (-FACADE + 0.18, 16.05), (-FACADE + 0.2, 21.2),
                   (FACADE - 0.18, 14.35), (FACADE - 0.2, 24.45), (-FACADE + 0.18, 29.6), (FACADE - 0.18, 31.2), (-FACADE + 0.17, 37.0), (FACADE - 0.19, 44.0)):
        can_plant(mb, F, (x, d, CURB_H), rng)
        if rng.random() < 0.45:
            can_plant(mb, F, (x, d + rng.choice([-1, 1]) * rng.uniform(0.3, 0.38), CURB_H), rng, r=rng.uniform(0.07, 0.1), hgt=rng.uniform(0.35, 0.5))
    # along the top of the porch walls of the set-back houses
    for name, info in infos.items():
        po = info.get("porch") if isinstance(info, dict) else None
        if not po:
            continue
        M = info["M"]
        clear = {"R1_casa_lima": (4.0, 9.9), "L2_casita_rosada": (3.2, 9.9)}.get(name, (9.9, 9.9))
        for (a, b) in po["segs"]:
            n = int((b - a) / 0.75)
            for k in range(n):
                if rng.random() < 0.35:
                    continue
                u = a + 0.3 + (b - a - 0.6) * (k + rng.uniform(0.2, 0.8)) / max(n, 1)
                if clear[0] < u < clear[1]:
                    continue
                pw = (M @ np.array([u, 0.07, CURB_H + po["hwall"], 1.0]))[:3]
                can_plant(mb, F, pw, rng, r=rng.uniform(0.06, 0.075), hgt=rng.uniform(0.32, 0.55))
    # ---- the trinitaria that spills over the yard wall
    yard = next((l for l in LY.LOTS if l.get("yard")), None)
    if yard is not None and yard["name"] in infos:
        info = infos[yard["name"]]; M = info["M"]; W = info["W"]; hw = info["hw"]
        rng2 = np.random.default_rng(9)
        mb.set(node="follaje", mat="follaje", col=(1, 1, 1), nolm=True)
        cen = np.array([W * 0.55, 0.55, CURB_H + hw + 0.25]); rad = np.array([W * 0.62, 0.95, 0.75])
        cell = F["trinitaria"]
        for i in range(120):
            v = rng2.normal(0, 1, 3); v /= np.linalg.norm(v)
            if v[2] < -0.35:
                v[2] = -v[2] * 0.5
            rr = rng2.uniform(0.55, 1.0)
            pl = cen + v * rad * rr
            if pl[1] < 0.02 and pl[2] < CURB_H + hw:        # do not poke through the wall below its top
                pl[1] = -rng2.uniform(0.04, 0.16)
            nrm = unit(v * np.array([1.0, 1.0, 0.7]) + rng2.normal(0, 0.45, 3))
            t = np.array([0, 0, 1.0]) if abs(nrm[2]) < 0.85 else np.array([1.0, 0, 0])
            ex = unit(np.cross(t, nrm)); ey = np.cross(nrm, ex)
            a = rng2.uniform(0, 2 * math.pi)
            right = ex * math.cos(a) + ey * math.sin(a); up = -ex * math.sin(a) + ey * math.cos(a)
            s = rng2.uniform(0.55, 0.95)
            tint = rng2.uniform(0.78, 1.1)
            pw = (M @ np.append(pl, 1.0))[:3]
            Rm = M[:3, :3]
            _card(mb, cell, pw, Rm @ right, Rm @ up, s, s * 1.15, (tint, tint * rng2.uniform(0.9, 1.0), tint), anchor_bottom=False)
        # strands hanging down the street face of the wall
        cellc = F["colgante"]
        for i in range(11):
            u = rng2.uniform(0.15, W - 0.1); ln = rng2.uniform(0.6, 1.35)
            top = (M @ np.array([u, -rng2.uniform(0.05, 0.14), CURB_H + hw + rng2.uniform(0.0, 0.25), 1.0]))[:3]
            a = rng2.uniform(-0.5, 0.5)
            right = M[:3, :3] @ np.array([math.cos(a), math.sin(a), 0.0])
            o = top - np.array([0, 0, ln])
            tint = rng2.uniform(0.8, 1.05)
            _card(mb, cellc, o, right, (0, 0, 1), ln * 0.24, ln, (tint, tint, tint))
        # the trunk climbing behind the wall
        mb.set(node="casas", mat="metal_pintado", col=(0.3, 0.22, 0.16))
        base = (M @ np.array([W * 0.6, 0.5, CURB_H - 0.05, 1.0]))[:3]
        topp = (M @ np.array([W * 0.55, 0.45, CURB_H + hw + 0.2, 1.0]))[:3]
        mb.tube([base, (base + topp) / 2 + V(0.08, 0.05, 0), topp], [0.05, 0.04, 0.025], n=5)
    mb.set(nolm=False)


# ----------------------------------------------------------------------------------------------------------------------
# street dressing: decals on the asphalt and the sidewalks (they reuse the lightmap of the surface under them)
# ----------------------------------------------------------------------------------------------------------------------
def ground_decal(mb, D, charts, name, x, d, rot=0.0, scale=1.0, z=0.0, xlim=(-2.98, 2.98), node="calle", flipu=False):
    c = D[name]
    w, l = c["size"][0] * scale, c["size"][1] * scale
    ca, sa = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    loc = [(-w / 2, -l / 2), (w / 2, -l / 2), (w / 2, l / 2), (-w / 2, l / 2)]
    pts = [(x + ca * a - sa * b, d + sa * a + ca * b) for a, b in loc]
    dmin, dmax = min(p[1] for p in pts), max(p[1] for p in pts)
    ch = next((cc for cc in charts if cc[-2] <= dmin and dmax <= cc[-1]), None)
    if ch is None or min(p[0] for p in pts) < xlim[0] or max(p[0] for p in pts) > xlim[1] or dmin < LY.FLAT0 + 0.3 or dmax > LY.FLAT1 - 0.3:
        print("   (street decal %s at %.1f, %.1f skipped: outside one flat chart)" % (name, x, d))
        return
    r = c["uv"]
    uv = _uvq(r) if not flipu else [[r[2], r[1]], [r[0], r[1]], [r[0], r[3]], [r[2], r[3]]]
    mb.set(node=node, mat="decals", lm=mb.charts[ch[0]].lm, col=(1, 1, 1), nolm=False)
    P = [(p[0], p[1], z + 0.003) for p in pts]
    mb.quad(*P, chart=ch[0], st=[[p[0], p[1]] for p in pts], uv=uv)


def road(mb, meta):
    J = _json("decals.json")
    rc = meta.anchors.get("road_charts")
    if not J or not rc:
        return
    D = J["cells"]
    # (name, x, d, rotation in degrees, scale).  Order = drawing order.  The plate (d 0) and the pitcher's line (d 10) stay clean.
    for it in (
        ("zanja", 0.0, 22.3, 2.0, 1.0), ("zanja", 0.0, -3.7, -3.0, 1.0), ("zanja", 0.0, 43.6, 1.0, 1.0),
        ("parche", -0.7, 13.1, 7.0, 1.0), ("parche", 1.55, 3.3, -5.0, 0.9), ("parche", 1.1, 31.5, 94.0, 1.0), ("parche_2", -1.4, 6.3, 88.0, 1.0),
        ("parche_2", 1.5, 18.6, 3.0, 0.9), ("parche_2", -1.3, 38.4, -4.0, 1.0),
        ("alcantarilla", 1.3, 6.4, 8.0, 1.0), ("alcantarilla", -0.9, 33.0, -15.0, 1.0),
        ("grieta", -0.9, 8.4, 28.0, 0.8), ("grieta", 0.7, 16.6, -18.0, 1.0), ("grieta", 0.9, -2.2, 62.0, 0.7), ("grieta", -0.4, 27.0, 12.0, 1.0),
        ("grieta", 0.3, 40.5, -40.0, 0.9), ("grieta", -1.2, 47.0, 80.0, 0.6),
        ("aceite_1", -2.1, 14.2, 20.0, 1.0), ("aceite_2", -2.25, 20.6, 0.0, 1.0), ("aceite_3", -2.0, 12.4, 45.0, 1.0), ("aceite_3", -2.2, 22.4, 200.0, 0.9),
        ("aceite_2", 2.15, 9.0, 130.0, 0.9), ("aceite_1", 2.1, 26.6, 250.0, 0.9), ("aceite_3", 2.2, 28.2, 0.0, 1.0), ("aceite_2", -2.2, 35.2, 80.0, 1.0),
        ("aceite_3", 1.0, 1.9, 0.0, 0.7), ("aceite_1", 2.0, 41.2, 100.0, 1.0), ("aceite_3", -2.1, 6.9, 300.0, 0.8),
        ("cemento", 2.35, 14.6, 30.0, 1.0), ("cemento", -2.3, 29.3, 200.0, 0.9), ("cemento", 2.2, -1.6, 110.0, 0.8),
        ("agua", -2.66, 7.2, 0.0, 1.0), ("agua", -2.66, 5.45, 1.0, 1.0), ("agua", -2.67, 3.7, -1.0, 1.0), ("agua", -2.66, 1.95, 0.0, 1.0), ("agua", -2.65, 0.2, 2.0, 1.0),
        ("agua", -2.66, -1.55, -1.0, 1.0), ("agua", -2.67, -3.3, 0.0, 1.0), ("agua", 2.65, 17.3, 180.0, 1.0), ("agua", 2.64, 15.6, 181.0, 1.0), ("agua", 2.65, 13.9, 179.0, 0.9),
    ):
        ground_decal(mb, D, rc, *it)
    ac = meta.anchors.get("acera_charts") or []
    for (x, d, rot) in ((-3.3, 3.45, 2.0), (3.32, -0.95, -3.0), (3.28, 12.25, 1.0), (-3.3, 18.3, 0.0), (3.3, 26.0, 2.0), (-3.32, 31.1, -2.0), (3.3, 37.4, 0.0)):
        side_ = 1 if x > 0 else -1
        chs = [(c[0], c[2], c[3]) for c in ac if c[1] == side_]
        ground_decal(mb, D, chs, "tapa", x, d, rot, 1.0, z=CURB_H, xlim=(3.02, 3.88) if side_ > 0 else (-3.88, -3.02), node="aceras")
    mb.set(nolm=False)


def colgada(mb, a, b, ht, col, out=1, n=3):
    """One garment hanging from the segment a-b (current frame), its own piece of mesh in node "ropa"."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    wd = float(np.linalg.norm(b - a)); s = matlib.uvs("tela")
    side = np.array([float(out), 0.0, 0.0])
    Pn, UV, T = [], [], []
    for j in range(n + 1):
        for i in range(n + 1):
            f, fv = i / n, j / n
            Pn.append(a * (1 - f) + b * f + V(0, 0, -ht * fv) + side * (0.012 + 0.03 * fv * fv + 0.02 * math.sin(f * math.pi) * fv))
            UV.append([wd * f * s, ht * fv * s])
    for j in range(n):
        for i in range(n):
            p0 = j * (n + 1) + i
            T += [[p0, p0 + n + 1, p0 + n + 2], [p0, p0 + n + 2, p0 + 1]]
    mb.set(node="ropa", mat="tela", col=(1, 1, 1), nolm=True)
    mb.g().add(mb._xf(np.array(Pn)), np.array(UV), np.append(np.asarray(col, float), 1.0), None, np.zeros((len(Pn), 2)), T, False)


def tendederos(mb, meta, infos):
    """Clothes lines on the low slab roofs that the batter sees down the street (node "ropa": the game moves each garment in the wind)."""
    import stage_detail as SD
    rng = random.Random(77)
    for name, back, ua, ub in (("L5_casa_platabanda", 0.85, 0.45, None), ("R6_casa_bloque", 0.95, 0.5, None)):
        info = infos.get(name)
        rf = info.get("roof") if isinstance(info, dict) else None
        if not rf or rf.get("type") == "zinc":
            continue
        W = info["W"]; wf = info["floors"][-1]["wf"]; z = rf["z"]
        ub = W - ua if ub is None else ub
        mb.xf = info["M"]
        mb.set(node="casas", mat="galvanizado", col=(0.8, 0.8, 0.8), nolm=True)
        for uu in (ua, ub):
            mb.tube([(uu, wf + back, z), (uu, wf + back, z + 1.95)], 0.02, n=4)
            mb.tube([(uu - 0.22, wf + back, z + 1.9), (uu + 0.22, wf + back, z + 1.9)], 0.012, n=3, smooth=False)
        SD.laundry(mb, (ua, wf + back, z + 1.9), (ub, wf + back, z + 1.9), rng, sag=0.1)
        mb.xf = None
    # porch line of the pink house (left of the batter), nailed to the neighbours' walls.
    # Garments only where they hide neither the door nor the painted ad at the end of the porch.
    for name, w, x0, x1 in (("L2_casita_rosada", 0.62, 1.5, 2.9),):
        info = infos.get(name)
        if not isinstance(info, dict):
            continue
        W = info["W"]
        mb.xf = info["M"]
        mb.set(node="casas", mat="galvanizado", col=(0.8, 0.8, 0.8), nolm=True)
        SD.laundry(mb, (0.02, w, CURB_H + 2.02), (W - 0.02, w, CURB_H + 2.02), rng, sag=0.07, x0=x0, x1=x1, hmax=0.85,
                   cols=[(0.13, 0.27, 0.56), (0.86, 0.84, 0.8), (0.88, 0.72, 0.2)])
        mb.xf = None
    # balcony lines: two sticks tied to the rail and a line between them.  R0 is the balcony the pitcher sees, R3 / R5 / L4 the batter.
    lots = {l["name"]: l for l in LY.LOTS}
    # where people stand on them (tools/gente/puestos.py): no sheet in front of a face
    gente = dict(R0_casa_hielo=(-1.65, -0.85), R3_edificio_mango=(15.0, 15.95), L4_casa_balcon=(22.6, 23.4), R7_casa_turquesa=(35.7, 36.5))
    for name in ("R0_casa_hielo", "R3_edificio_mango", "L4_casa_balcon", "R7_casa_turquesa"):
        info = infos.get(name); L = lots.get(name)
        if not isinstance(info, dict) or L is None:
            continue
        for fi, F in enumerate(L.get("floors", [])):
            for op in F.get("op", []):
                if op[0] != "bdoor" or fi >= len(info["floors"]):
                    continue
                fl = info["floors"][fi]
                ua, ub = op[1] - 0.35 + 0.07, op[1] + op[2] + 0.35 - 0.07
                w = fl["wf"] - 0.44; z = fl["z0"]
                mb.xf = info["M"]
                mb.set(node="casas", mat="galvanizado", col=(0.8, 0.8, 0.8), nolm=True)
                for uu in (ua, ub):
                    mb.tube([(uu, w, z + 0.9), (uu, w, z + 1.97)], 0.011, n=4)
                SD.laundry(mb, (ua, w, z + 1.94), (ub, w, z + 1.94), rng, sag=0.05, x0=0.1, x1=(ub - ua) - 0.45, hmax=0.8, libre=gente[name])
                # a towel over the side rail that faces the camera (the line above is seen edge-on from the street axis)
                us = dict(R0_casa_hielo=ua - 0.08, L4_casa_balcon=ua - 0.08).get(name, ub + 0.08)
                t0 = rng.uniform(0.07, 0.14); tw = rng.uniform(0.38, 0.46)
                colgada(mb, (us, fl["wf"] - t0, z + 0.945), (us, fl["wf"] - t0 - tw, z + 0.945), rng.uniform(0.55, 0.72),
                        np.array(dict(R0_casa_hielo=(0.55, 0.75, 0.85), R3_edificio_mango=(0.9, 0.45, 0.15), L4_casa_balcon=(0.85, 0.84, 0.8)).get(name, (0.75, 0.15, 0.13)))
                        * rng.uniform(0.85, 1.0), out=(-1 if us < ua else 1))
                mb.xf = None


def build_life(mb, meta, infos, pb):
    old = (mb.node, mb.mat, mb.col.copy(), mb.nolm, mb.lm, mb.xf)
    road(mb, meta)
    signs(mb, meta, infos, pb)
    sneakers(mb, meta)
    plants(mb, meta, infos)
    tendederos(mb, meta, infos)
    mb.set(node=old[0], mat=old[1], col=old[2], nolm=old[3], lm=old[4]); mb.xf = old[5]
