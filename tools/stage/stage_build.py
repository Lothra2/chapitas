"""Procedural construction of the Las Minas stage geometry (numpy only, no bpy).

build() returns (mb, meta) where mb is a meshkit.MB holding every static mesh grouped by
(node, material, lightmap atlas) and meta holds colliders / roofs / landmarks / lights for stage.json.
"""
import math, sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
from common import *
from meshkit import MB, V, unit
import matlib, zlib
import stage_detail as SD
import layout as LY
from layout import PAL, FACADE, ROAD_HALF, WALK_W, CURB_H, road_h

LM_SPLIT_D = 25.0


def seed_of(name):
    return zlib.crc32(name.encode()) & 0xffffff
          # geometry with d below this goes to lightmap atlas 0 (gameplay zone), the rest to atlas 1


class Meta:
    def __init__(self):
        self.colliders, self.roofs, self.landmarks, self.lights = [], [], {}, []
        self.anchors = {}

    def box(self, lo, hi, tag, name=None, rotz=0.0):
        """Collider from Blender-space axis aligned bounds (x, d, h)."""
        lo = np.asarray(lo, float); hi = np.asarray(hi, float)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        c = (lo + hi) / 2; s = hi - lo
        e = dict(type="box", center=[round(c[0], 3), round(c[2], 3), round(-c[1], 3)], size=[round(s[0], 3), round(s[2], 3), round(s[1], 3)],
                 rotY=round(rotz, 4), tag=tag)
        if name: e["name"] = name
        self.colliders.append(e)
        return e

    def roof(self, lo, hi, house, kind):
        e = self.box(lo, hi, "roof", house)
        self.roofs.append(dict(center=e["center"], size=e["size"], rotY=0.0, house=house, kind=kind))

    def mark(self, name, p, **kw):
        """Landmark from a Blender-space point."""
        self.landmarks[name] = dict(p=[round(p[0], 3), round(p[2], 3), round(-p[1], 3)], **kw)


def frame(O, eu, into):
    M = np.eye(4)
    M[:3, 0] = eu; M[:3, 1] = into; M[:3, 2] = (0, 0, 1); M[:3, 3] = O
    return M


def lm_for(d):
    return 0 if d < LM_SPLIT_D else 1


# =================================================================================================
# Walls with openings
# =================================================================================================
def wall(mb, o, eu, ev, W, H, regions=(), bands=None, mat=None, col=None, uvo=(0, 0), reveal=0.12, dens=None, name=""):
    """Rectangular wall in the plane (o, eu, ev), front normal n = eu x ev.

    regions: list of dicts  rect=(u0, v0, w, h), kind='hole' | 'solid', and for solids mat, proud, col.
    bands  : [(v_top, colour)] painted horizontal bands from the bottom.
    All faces share one lightmap chart whose (s, t) are the wall's (u, v) metres; hole reveals unfold
    picture-frame style into the hole area so the chart stays a clean rectangle.
    Returns (chart id, list of hole infos).
    """
    o = np.asarray(o, float); eu = np.asarray(eu, float); ev = np.asarray(ev, float)
    n = np.cross(eu, ev)
    mat = mat or mb.mat
    base_col = mb.col if col is None else np.append(np.asarray(col, float)[:3], 1.0)
    old_mat, old_dens = mb.mat, mb.dens
    if dens is not None:
        mb.dens = dens
    ch = mb.new_chart(name=name)
    us = {0.0, W}; vs = {0.0, H}
    for r in regions:
        u0, v0, w, h = r["rect"]
        us |= {max(0.0, u0), min(W, u0 + w)}; vs |= {max(0.0, v0), min(H, v0 + h)}
    for b in (bands or []):
        if 0 < b[0] < H:
            vs.add(b[0])
    us = sorted(us); vs = sorted(vs)
    nu, nv = len(us) - 1, len(vs) - 1

    def kind_at(uc, vc):
        k = -1
        for i, r in enumerate(regions):
            u0, v0, w, h = r["rect"]
            if u0 < uc < u0 + w and v0 < vc < v0 + h:
                k = i
        if k >= 0:
            return ("r", k)
        bi = 0
        for i, b in enumerate(bands or []):
            if vc < b[0]:
                bi = i + 1
                break
        return ("b", bi)

    grid = [[kind_at((us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2) for i in range(nu)] for j in range(nv)]
    # greedy merge: horizontal runs, then vertical
    rects = []
    open_runs = {}
    for j in range(nv):
        runs = []
        i = 0
        while i < nu:
            k = grid[j][i]; i0 = i
            while i < nu and grid[j][i] == k:
                i += 1
            runs.append((i0, i, k))
        new_open = {}
        for (i0, i1, k) in runs:
            key = (i0, i1, k)
            if key in open_runs:
                new_open[key] = open_runs[key]
            else:
                new_open[key] = j
        for key, j0 in open_runs.items():
            if key not in new_open:
                rects.append((key[0], key[1], j0, j, key[2]))
        open_runs = new_open
    for key, j0 in open_runs.items():
        rects.append((key[0], key[1], j0, nv, key[2]))

    P = lambda u, v, t=0.0: o + eu * u + ev * v + n * t
    s_w = matlib.uvs(mat)
    for (i0, i1, j0, j1, k) in rects:
        u0, u1, v0, v1 = us[i0], us[i1], vs[j0], vs[j1]
        st = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]
        if k[0] == "r":
            r = regions[k[1]]
            if r["kind"] == "hole":
                continue
            pr = r.get("proud", 0.03)
            m2 = r.get("mat", "concreto")
            mb.mat = m2
            s2 = matlib.uvs(m2)
            c2 = r.get("col", (1, 1, 1))
            mb.quad(P(u0, v0, pr), P(u1, v0, pr), P(u1, v1, pr), P(u0, v1, pr), chart=ch, st=st, uv=np.array(st) * s2 + uvo, col=np.append(np.asarray(c2, float)[:3], 1.0))
            continue
        c = base_col
        if k[1] > 0 or (bands and k[1] == 0 and False):
            pass
        if bands:
            bi = k[1]
            if bi > 0:
                c = np.append(np.asarray(bands[bi - 1][1], float)[:3], 1.0)
        mb.mat = mat
        mb.quad(P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1), chart=ch, st=st, uv=np.array(st) * s_w + uvo, col=c)
    # side faces of proud solids + reveals of holes
    holes = []
    for r in regions:
        u0, v0, w, h = r["rect"]
        u1, v1 = u0 + w, v0 + h
        if r["kind"] == "solid":
            pr = r.get("proud", 0.03)
            if pr <= 0.004:
                continue
            m2 = r.get("mat", "concreto"); mb.mat = m2; s2 = matlib.uvs(m2)
            c2 = np.append(np.asarray(r.get("col", (1, 1, 1)), float)[:3], 1.0)
            sides = r.get("sides", "lrtb")
            # thin faces; lightmap collapses onto the boundary line (zero area in the atlas)
            if "l" in sides: mb.quad(P(u0, v0, 0), P(u0, v0, pr), P(u0, v1, pr), P(u0, v1, 0), chart=ch, st=[[u0, v0], [u0, v0], [u0, v1], [u0, v1]], uv=np.array([[u0, v0], [u0 + pr, v0], [u0 + pr, v1], [u0, v1]]) * s2, col=c2)
            if "r" in sides: mb.quad(P(u1, v0, pr), P(u1, v0, 0), P(u1, v1, 0), P(u1, v1, pr), chart=ch, st=[[u1, v0], [u1, v0], [u1, v1], [u1, v1]], uv=np.array([[u1, v0], [u1 + pr, v0], [u1 + pr, v1], [u1, v1]]) * s2, col=c2)
            if "b" in sides: mb.quad(P(u0, v0, 0), P(u1, v0, 0), P(u1, v0, pr), P(u0, v0, pr), chart=ch, st=[[u0, v0], [u1, v0], [u1, v0], [u0, v0]], uv=np.array([[u0, v0], [u1, v0], [u1, v0 + pr], [u0, v0 + pr]]) * s2, col=c2)
            if "t" in sides: mb.quad(P(u0, v1, pr), P(u1, v1, pr), P(u1, v1, 0), P(u0, v1, 0), chart=ch, st=[[u0, v1], [u1, v1], [u1, v1], [u0, v1]], uv=np.array([[u0, v1], [u1, v1], [u1, v1 + pr], [u0, v1 + pr]]) * s2, col=c2)
            continue
        dp = r.get("depth", reveal)
        rm = r.get("reveal_mat", mat); mb.mat = rm; s2 = matlib.uvs(rm)
        rc = np.append(np.asarray(r.get("reveal_col", base_col[:3]), float)[:3], 1.0)
        floor_level = v0 <= 1e-6
        b0 = 0.0 if floor_level else dp
        q = lambda pts, st: mb.quad(*pts, chart=ch, st=st, uv=np.array(st) * s2 + uvo, col=rc)
        # left (normal +eu), right (normal -eu), top (normal -ev), bottom (normal +ev)
        q([P(u0, v0), P(u0, v0, -dp), P(u0, v1, -dp), P(u0, v1)], [[u0, v0], [u0 + dp, v0 + b0], [u0 + dp, v1 - dp], [u0, v1]])
        q([P(u1, v0, -dp), P(u1, v0), P(u1, v1), P(u1, v1, -dp)], [[u1 - dp, v0 + b0], [u1, v0], [u1, v1], [u1 - dp, v1 - dp]])
        q([P(u0, v1, -dp), P(u1, v1, -dp), P(u1, v1), P(u0, v1)], [[u0 + dp, v1 - dp], [u1 - dp, v1 - dp], [u1, v1], [u0, v1]])
        if not floor_level:
            q([P(u0, v0), P(u1, v0), P(u1, v0, -dp), P(u0, v0, -dp)], [[u0, v0], [u1, v0], [u1 - dp, v0 + dp], [u0 + dp, v0 + dp]])
        holes.append(dict(r=r, u0=u0, v0=v0, w=w, h=h, depth=dp, chart=ch, P=P,
                          inner=(u0 + dp, v0 + b0, u1 - dp, v1 - dp)))
    mb.mat, mb.dens = old_mat, old_dens
    return ch, holes


def hole_back(mb, hinfo, mat, col=(1, 1, 1), t_extra=0.0, uvs=None, part=None):
    """Fill the back plane of an opening (optionally only part=(fu0, fv0, fu1, fv1) fractions)."""
    P = hinfo["P"]; u0, v0, w, h, dp = hinfo["u0"], hinfo["v0"], hinfo["w"], hinfo["h"], hinfo["depth"] + t_extra
    a0, b0, a1, b1 = hinfo["inner"]
    f = part or (0, 0, 1, 1)
    U0, U1 = u0 + w * f[0], u0 + w * f[2]; V0, V1 = v0 + h * f[1], v0 + h * f[3]
    S0, S1 = a0 + (a1 - a0) * f[0], a0 + (a1 - a0) * f[2]; T0, T1 = b0 + (b1 - b0) * f[1], b0 + (b1 - b0) * f[3]
    old = mb.mat; mb.mat = mat
    s = matlib.uvs(mat) if uvs is None else uvs
    mb.quad(P(U0, V0, -dp), P(U1, V0, -dp), P(U1, V1, -dp), P(U0, V1, -dp), chart=hinfo["chart"],
            st=[[S0, T0], [S1, T0], [S1, T1], [S0, T1]], uv=np.array([[U0, V0], [U1, V0], [U1, V1], [U0, V1]]) * s, col=np.append(np.asarray(col, float)[:3], 1.0))
    mb.mat = old


# =================================================================================================
# Houses
# =================================================================================================
def col_positions(W, ops=(), max_bay=3.6):
    """Frame column centres: both ends plus intermediates, nudged so they never cross an opening."""
    nb = max(1, int(math.ceil((W - 0.25) / max_bay)))
    out = [0.125]
    for i in range(1, nb):
        uc = 0.125 + i * (W - 0.25) / nb
        for _ in range(3):
            hit = [o for o in ops if o[1] - 0.2 < uc < o[1] + o[2] + 0.2]
            if not hit:
                break
            o = hit[0]
            left, right = o[1] - 0.22, o[1] + o[2] + 0.22
            uc = left if abs(uc - left) < abs(uc - right) else right
        if 0.5 < uc < W - 0.5 and not any(o[1] - 0.18 < uc < o[1] + o[2] + 0.18 for o in ops) and all(abs(uc - c) > 0.8 for c in out):
            out.append(uc)
    out.append(W - 0.125)
    return sorted(out)


def house(mb, L, meta, M, nbr=(0.0, 0.0), rng=None):
    """Build one house in its local frame: u along the facade (left->right seen from the street), w into the lot, z up.
    nbr = heights of the neighbours on the u=0 side and the u=W side (side walls are only built above them)."""
    rng = rng or random.Random(seed_of(L["name"]))
    W = L["d1"] - L["d0"] if "W" not in L else L["W"]
    depth = L.get("depth", 7.5); sb = L.get("setback", 0.0)
    z = L.get("base", CURB_H)
    mb.xf = M
    name = L["name"]
    mb.set(node="casas", lm=L.get("lm", 0), dens=L.get("dens", 1.0))
    all_ops = [o for fl in L["floors"] for o in fl["op"]]
    cols = col_positions(W, all_ops)
    info = dict(floors=[], cols=cols, W=W)
    zc = z
    top_front = sb
    for fi, fl in enumerate(L["floors"]):
        h = fl["h"]; z0, z1 = zc, zc + h
        wf = sb - fl.get("vol", 0.0)
        regions = []
        framed = fl.get("frame", False)
        beam_h = 0.28
        if framed:
            for uc in cols:
                regions.append(dict(rect=(uc - 0.125, 0, 0.25, h - beam_h), kind="solid", mat="concreto", proud=0.025, sides="lr", col=(0.92, 0.9, 0.88)))
            regions.append(dict(rect=(0, h - beam_h, W, beam_h), kind="solid", mat="concreto", proud=0.04, sides="b", col=(0.9, 0.88, 0.86)))
        else:
            # plastered floors still show the slab edge as a slightly proud band
            regions.append(dict(rect=(0, h - 0.2, W, 0.2), kind="solid", mat=fl["wall"], proud=0.02, sides="b", col=tuple(np.asarray(fl["col"]) * 0.93)))
        for op in fl["op"]:
            kind, u0, w, hh, sill, ex = op
            dp = dict(win=0.13, door=0.10, gar=0.16, gate=0.08, open=0.16, bdoor=0.10, taller=0.2).get(kind, 0.12)
            regions.append(dict(rect=(u0, sill, w, hh), kind="hole", depth=dp, op=op,
                                reveal_mat="concreto" if framed else fl["wall"], reveal_col=(0.85, 0.83, 0.8) if framed else tuple(np.asarray(fl["col"]) * 0.9)))
        bands = [(fl["zoc"][0], fl["zoc"][1])] if fl.get("zoc") else None
        ch, holes = wall(mb, (0, wf, z0), (1, 0, 0), (0, 0, 1), W, h, regions, bands, mat=fl["wall"], col=fl["col"], name=f"{name}_f{fi}",
                         uvo=(rng.random(), 0.0))
        for hi in holes:
            fill_opening(mb, hi, L, fl, meta, M, rng)
        # cantilever soffit + cheeks
        if fi > 0 and wf < top_front - 1e-6:
            mb.set(mat="concreto", col=(0.8, 0.78, 0.76))
            mb.quad((0, wf, z0), (0, top_front, z0), (W, top_front, z0), (W, wf, z0), uvs=matlib.uvs("concreto"))
            for uu, flip in ((0.0, False), (W, True)):
                p = [(uu, top_front, z0), (uu, wf, z0), (uu, wf, z1), (uu, top_front, z1)]
                mb.set(mat="bloque", col=(1, 1, 1))
                mb.quad(*(p if not flip else p[::-1]), uvs=matlib.uvs("bloque"))
        info["floors"].append(dict(z0=z0, z1=z1, wf=wf, chart=ch, fl=fl, holes=holes))
        top_front = min(top_front, wf) if fi > 0 else wf
        zc = z1
    ztop = zc
    info["ztop"] = ztop
    wf_top = info["floors"][-1]["wf"] if info["floors"] else sb
    # side + back walls (bare block), only where exposed
    mb.set(mat="bloque", col=(0.97, 0.95, 0.93))
    for side, uu in ((0, 0.0), (1, W)):
        zb = max(z, nbr[side])
        if ztop - zb > 0.3:
            d0 = min(sb, wf_top)
            p = [(uu, depth, zb), (uu, d0, zb), (uu, d0, ztop), (uu, depth, ztop)]
            old = mb.dens; mb.dens = old * (0.7 if zb > z else 1.0)
            mb.quad(*(p if side == 0 else [p[1], p[0], p[3], p[2]]), uvs=matlib.uvs("bloque"), uvo=(rng.random(), 0))
            mb.dens = old
    old = mb.dens; mb.dens = old * 0.35
    mb.quad((W, depth, z), (0, depth, z), (0, depth, ztop), (W, depth, ztop), uvs=matlib.uvs("bloque"))
    mb.dens = old
    # roof
    roof(mb, L, info, meta, M, rng)
    # porch (low wall + fence) for set-back houses
    if L.get("porch") and sb > 0.5:
        porch(mb, L, info, meta, M, rng)
    mb.xf = None
    # colliders (world space AABB of the lot volume) + landmark
    lo = (M @ np.array([0, min(0.0, wf_top), 0, 1]))[:3]; hi = (M @ np.array([W, depth, ztop, 1]))[:3]
    meta.box(lo, hi, "wall", name)
    return info


def fill_opening(mb, hi, L, fl, meta, M, rng):
    kind, u0, w, hh, sill, ex = hi["r"]["op"]
    col = ex.get("col", PAL["negro"])
    lod = 0 if L.get("lm", 0) == 0 else 1
    if kind == "win":
        SD.window(mb, hi, ex, rng, lod, meta, M)
        SD.reja(mb, hi, ex.get("reja", "flat"), col, rng, lod)
    elif kind == "open":
        SD.back_quad(mb, hi, "interior")
    elif kind == "door":
        SD.door(mb, hi, ex, rng, lod)
    elif kind == "bdoor":
        if rng.random() < 0.4:
            SD.back_quad(mb, hi, "interior")
        else:
            SD.door(mb, hi, dict(ex, reja=False, col=ex.get("door_col", PAL["crema"])), rng, 1)
        info_b = SD.balcony(mb, hi, L, col, rng, meta, M, lod)
    elif kind == "gate":
        SD.gate(mb, hi, ex, rng, lod)
    elif kind == "taller":
        taller_opening(mb, hi, L, meta, M)
    elif kind == "gar":
        op = ex.get("open", 0.0)
        SD.shutter(mb, hi, ex, op)
        if op > 0.02:
            interior_box(mb, hi, op, L, ex, meta, M)


def interior_box(mb, hi, op, L, ex, meta, M):
    """Room visible through a partially open roll-up door (bodega)."""
    P = hi["P"]; u0, v0, w, h, dp = hi["u0"], hi["v0"], hi["w"], hi["h"], hi["depth"]
    hh = h * op
    D = 3.2
    old = (mb.mat, mb.dens)
    mb.set(mat="interior", dens=mb.dens * 0.6)
    c = (1, 1, 1)
    # floor, ceiling(under shutter line), left, right, back
    mb.quad(P(u0, v0, -dp), P(u0 + w, v0, -dp), P(u0 + w, v0, -D), P(u0, v0, -D))
    mb.quad(P(u0, v0 + hh, -D), P(u0 + w, v0 + hh, -D), P(u0 + w, v0 + hh, -dp), P(u0, v0 + hh, -dp))
    mb.quad(P(u0, v0, -dp), P(u0, v0, -D), P(u0, v0 + hh, -D), P(u0, v0 + hh, -dp))
    mb.quad(P(u0 + w, v0, -D), P(u0 + w, v0, -dp), P(u0 + w, v0 + hh, -dp), P(u0 + w, v0 + hh, -D))
    mb.quad(P(u0, v0, -D), P(u0 + w, v0, -D), P(u0 + w, v0 + hh, -D), P(u0, v0 + hh, -D))
    mb.set(mat=old[0], dens=old[1])
    if ex.get("bodega"):
        pl = P(u0 + w * 0.5, v0 + hh - 0.25, -1.3)
        pw = (M @ np.append(pl, 1.0))[:3]
        meta.anchors["bodega_bulb"] = pw
        meta.anchors["bodega_door"] = (M @ np.append(P(u0 + w * 0.5, 0, 0.3), 1.0))[:3]


def porch(mb, L, info, meta, M, rng):
    W = info["W"]; sb = L["setback"]; z = CURB_H
    mb.set(mat="friso_rustico", col=(1, 1, 1))
    hwall = 0.85
    gate_u = L["floors"][0]["op"][0][1] if L["floors"][0]["op"] else 1.0
    for kind, u0, w, hh, sill, ex in L["floors"][0]["op"]:
        if kind == "door":
            gate_u = u0
    segs = [(0.0, max(0.0, gate_u - 0.05)), (min(W, gate_u + 1.0), W)]
    for a, b in segs:
        if b - a < 0.15:
            continue
        mb.box((a, 0.0, z), (b, 0.14, z + hwall), faces="yYZ" + ("x" if a > 0 else "") + ("X" if b < W else ""), one_chart=True, uvs=matlib.uvs("friso_rustico"))
    # porch floor
    mb.set(mat="concreto", col=(0.9, 0.86, 0.8))
    mb.quad((0, 0.14, z + 0.02), (W, 0.14, z + 0.02), (W, sb, z + 0.02), (0, sb, z + 0.02), uvs=matlib.uvs("concreto"))
    info["porch"] = dict(hwall=hwall, segs=segs, gate_u=gate_u)


def roof(mb, L, info, meta, M, rng):
    R = L.get("roof")
    if not R:
        return
    W = info["W"]; depth = L.get("depth", 7.5); ztop = info["ztop"]
    wf = info["floors"][-1]["wf"]
    name = L["name"]
    old_d = mb.dens
    mb.dens = old_d * 0.6
    if R["type"] == "zinc":
        over = R.get("over", 0.35); slope = R.get("slope", 0.1)
        w0 = wf - over; w1 = depth + 0.1
        z0 = ztop + 0.06; z1 = z0 + slope * (w1 - w0)
        if R.get("back_low"):
            z0, z1 = z1, z0
        lod = 0 if L.get("lm", 0) == 0 else 1
        ch = SD.zinc_roof(mb, W, w0, w1, z0, z1, rng, eave_under=True, rust=R.get("rust", 0.35))
        if not R.get("back_low"):
            SD.eave_beams(mb, W, wf, w0, z0, slope, rng, chart=ch)
        info["roof"] = dict(type="zinc", w0=w0, w1=w1, z0=z0, z1=z1, chart=ch)
        # triangular gable fill on the sides (block)
        mb.set(mat="bloque", col=(0.97, 0.95, 0.93))
        for uu, flip in ((0.0, False), (W, True)):
            a, b, c = (uu, wf, ztop), (uu, depth, ztop), (uu, depth, ztop + slope * (depth - w0) + 0.04)
            dd = (uu, wf, ztop + slope * (wf - w0) + 0.04)
            p = [b, a, dd, c]
            mb.quad(*(p if not flip else [a, b, c, dd]), uvs=matlib.uvs("bloque"))
        lo = (M @ np.array([0, w0, min(z0, z1) - 0.05, 1]))[:3]; hi = (M @ np.array([W, w1, max(z0, z1), 1]))[:3]
        zm = (z0 + z1) / 2
        lo2 = np.minimum(lo, hi); hi2 = np.maximum(lo, hi)
        lo2[2] = zm - 0.06; hi2[2] = zm + 0.06
        meta.roof(lo2, hi2, name, "zinc")
    else:
        par = R.get("parapet", 0.0)
        mb.set(mat="concreto", col=(0.82, 0.8, 0.78))
        s = matlib.uvs("concreto")
        ov = 0.06
        ch = mb.quad((-ov, wf - ov, ztop), (W + ov, wf - ov, ztop), (W + ov, depth, ztop), (-ov, depth, ztop), uvs=s)
        info["roof"] = dict(type="slab", chart=ch, z=ztop)
        if par > 0.05:
            mb.set(mat="bloque", col=(1, 1, 1))
            t = 0.14
            mb.box((0, wf, ztop), (W, wf + t, ztop + par), faces="yYZ", one_chart=True, uvs=matlib.uvs("bloque"))
            mb.box((0, wf + t, ztop), (t, depth, ztop + par), faces="xXZ", one_chart=True, uvs=matlib.uvs("bloque"))
            mb.box((W - t, wf + t, ztop), (W, depth, ztop + par), faces="xXZ", one_chart=True, uvs=matlib.uvs("bloque"))
        stubs = R.get("stubs", 0.0)
        if stubs > 0:
            mb.set(mat="concreto", col=(0.9, 0.88, 0.86))
            for uc in info["cols"]:
                for wc in (wf + 0.14, min(depth - 0.2, wf + 4.2)):
                    hs = stubs * rng.uniform(0.75, 1.1)
                    mb.box((uc - 0.125, wc - 0.125, ztop), (uc + 0.125, wc + 0.125, ztop + hs), faces="xXyYZ", one_chart=True, uvs=s)
                    info.setdefault("stubs", []).append((uc, wc, ztop + hs))
        lo = (M @ np.array([0, wf, ztop - 0.1, 1]))[:3]; hi = (M @ np.array([W, depth, ztop + 0.02, 1]))[:3]
        meta.roof(np.minimum(lo, hi), np.maximum(lo, hi), name, "slab")
    mb.dens = old_d
    SD.roof_items(mb, L, info, rng, 0 if L.get("lm", 0) == 0 else 1)


# =================================================================================================
# Street, sidewalks, back plaza, terrain
# =================================================================================================
def terrain_h(x, d):
    """Hillside: uphill to the left (-x) and ahead (+d), downhill to the right and behind."""
    if d < LY.MIRADOR_D:
        base = road_h(LY.MIRADOR_D) - 0.6 - 0.42 * (LY.MIRADOR_D - d)
    elif d > 62:
        base = 0.35 + 0.24 * (d - 62)
    else:
        base = road_h(d)
    lat = 0.0
    if x < -11.5:
        lat = 0.58 * (-11.5 - x)
    elif x > 12.5:
        lat = -0.40 * (x - 12.5)
    return base + lat


def street(mb, meta):
    s = matlib.uvs("road")
    # ---- roadway: 1 m grid, split into the two lightmap zones
    xs = np.linspace(-ROAD_HALF, ROAD_HALF, 7)
    for (da, db, lm) in ((LY.MIRADOR_D, LM_SPLIT_D, 0), (LM_SPLIT_D, LY.JUNCTION["d1"], 1)):
        ds = np.arange(math.floor(da), math.ceil(db) + 1e-6, 1.0)
        ds[0], ds[-1] = da, db
        mb.set(node="calle", mat="road", lm=lm, col=(1, 1, 1), dens=1.6 if lm == 0 else 1.0)
        X, Dg = np.meshgrid(xs, ds)
        Hh = np.vectorize(road_h)(Dg)
        Pn = np.stack([X, Dg, Hh], -1).reshape(-1, 3)
        nx, nd = len(xs), len(ds)
        tris = []
        for j in range(nd - 1):
            for i in range(nx - 1):
                a = j * nx + i; b = a + 1; c = a + nx + 1; e = a + nx
                tris += [[a, b, c], [a, c, e]]
        st = Pn[:, :2].copy()
        mb.raw(Pn, tris, UV=st * s, ST=st)
    meta.box((-ROAD_HALF, LY.FLAT0, -0.5), (ROAD_HALF, LY.JUNCTION["d1"], 0.0), "ground", "calle")
    # ---- sidewalks + curbs (both sides) from FLAT0 to the junction
    sc = matlib.uvs("acera")
    for side in (-1, 1):
        d_end = LY.JUNCTION["d0"] if side < 0 else LY.JUNCTION["d1"]
        for (da, db, lm) in ((LY.FLAT0, LM_SPLIT_D, 0), (LM_SPLIT_D, d_end, 1)):
            mb.set(node="aceras", mat="acera", lm=lm, col=(1, 1, 1), dens=1.4 if lm == 0 else 0.9)
            xa, xb = (ROAD_HALF, FACADE) if side > 0 else (-FACADE, -ROAD_HALF)
            ch = mb.new_chart(name="acera")
            # top
            st = [[xa, da], [xb, da], [xb, db], [xa, db]]
            mb.quad((xa, da, CURB_H), (xb, da, CURB_H), (xb, db, CURB_H), (xa, db, CURB_H), chart=ch, st=st, uv=np.array(st) * sc)
            # curb face (unfolded beside the top in chart space)
            xc = ROAD_HALF * side
            off = (xb + 0.05) if side > 0 else (xa - 0.05 - CURB_H)
            p = [(xc, db, 0), (xc, da, 0), (xc, da, CURB_H), (xc, db, CURB_H)] if side > 0 else [(xc, da, 0), (xc, db, 0), (xc, db, CURB_H), (xc, da, CURB_H)]
            stc = [[off, p[0][1]], [off, p[1][1]], [off + CURB_H, p[2][1]], [off + CURB_H, p[3][1]]]
            mb.quad(*p, chart=ch, st=stc, uv=np.array([[p[0][1], 0], [p[1][1], 0], [p[2][1], CURB_H], [p[3][1], CURB_H]]) * sc)
        # end cap at the batter end
        xa, xb = (ROAD_HALF, FACADE) if side > 0 else (-FACADE, -ROAD_HALF)
        mb.set(lm=0)
        mb.quad((xa, LY.FLAT0, -0.3), (xb, LY.FLAT0, -0.3), (xb, LY.FLAT0, CURB_H), (xa, LY.FLAT0, CURB_H), uvs=sc)
        meta.box((xa, LY.FLAT0, -0.3), (xb, d_end, CURB_H), "ground", "acera_izq" if side < 0 else "acera_der")


def plaza_back(mb, meta):
    """Area behind the batter: the street drops to a small look-out closed by a low wall, valley beyond."""
    s = matlib.uvs("road"); sc = matlib.uvs("concreto")
    d0, d1 = LY.MIRADOR_D, LY.FLAT0
    xl, xr = -8.5, 10.5
    mb.set(node="calle", mat="road", lm=0, col=(0.95, 0.94, 0.92), dens=0.9)
    ds = np.linspace(d0, d1, 9)
    for (xa, xb) in ((xl, -ROAD_HALF), (ROAD_HALF, xr)):
        xs = np.linspace(xa, xb, 4)
        X, Dg = np.meshgrid(xs, ds)
        Hh = np.vectorize(road_h)(Dg)
        # side street: the right flank also falls away toward +x
        if xa > 0:
            Hh = Hh - 0.10 * np.clip(X - FACADE, 0, None) * np.clip((d1 - 0.4 - Dg) / 1.5, 0, 1)
        Pn = np.stack([X, Dg, Hh], -1).reshape(-1, 3)
        nx, nd = len(xs), len(ds)
        tris = []
        for j in range(nd - 1):
            for i in range(nx - 1):
                a = j * nx + i; b = a + 1; c = a + nx + 1; e = a + nx
                tris += [[a, b, c], [a, c, e]]
        st = Pn[:, :2].copy()
        mb.raw(Pn, tris, UV=st * s, ST=st)
    hb = road_h(d0)
    meta.box((xl, d0, hb - 0.6), (xr, d1, 0.0), "ground", "mirador_piso")
    # low block wall with a concrete cap along the valley edge and the left edge
    wh = 0.78
    mb.set(node="mirador", mat="friso_rustico", lm=0, col=(0.95, 0.93, 0.9), dens=1.0)
    zb = hb - 0.9
    mb.box((xl - 0.2, d0 - 0.2, zb), (xr - 2.6, d0, hb + wh), faces="yYxX", one_chart=True, uvs=matlib.uvs("friso_rustico"))
    mb.box((xl - 0.2, d0, zb), (xl, d1 - 0.6, hb + wh + 0.35), faces="xXY", one_chart=True, uvs=matlib.uvs("friso_rustico"))
    mb.set(mat="concreto", col=(0.9, 0.88, 0.85))
    mb.box((xl - 0.26, d0 - 0.26, hb + wh), (xr - 2.6, d0 + 0.06, hb + wh + 0.07), faces="xXyYZz", one_chart=True, uvs=sc)
    meta.box((xl - 0.2, d0 - 0.2, zb), (xr - 2.6, d0, hb + wh + 0.07), "wall", "mirador_muro")
    meta.box((xl - 0.2, d0, zb), (xl, d1 - 0.6, hb + wh + 0.35), "wall", "mirador_muro_izq")
    meta.mark("mirador", (0.0, d0, hb + wh))
    return dict(xl=xl, xr=xr, d0=d0, hb=hb, wh=wh)


def terrain(mb, meta):
    """Coarse hillside around the street (mostly hidden; catches the eye only at the valley edge and between houses)."""
    mb.set(node="terreno", mat="tierra", lm=1, col=(1, 1, 1), dens=0.12)
    s = matlib.uvs("tierra")
    xs = np.arange(-72, 72.01, 6.0); ds = np.arange(-84, 132.01, 6.0)
    X, Dg = np.meshgrid(xs, ds)
    Hh = np.vectorize(terrain_h)(X, Dg) - 0.25
    # keep the terrain below the built street corridor so it never pokes through floors
    inside = (np.abs(X) < 14) & (Dg > LY.MIRADOR_D - 1) & (Dg < 66)
    Hh = np.where(inside, np.minimum(Hh, -0.6), Hh)
    Pn = np.stack([X, Dg, Hh], -1).reshape(-1, 3)
    nx, nd = len(xs), len(ds)
    tris = []
    for j in range(nd - 1):
        for i in range(nx - 1):
            a = j * nx + i; b = a + 1; c = a + nx + 1; e = a + nx
            tris += [[a, b, c], [a, c, e]]
    st = Pn[:, :2].copy()
    mb.raw(Pn, tris, UV=st * s, ST=st)


def escalinata(mb, meta):
    E = LY.ESCALINATA
    d0, d1 = E["d0"] + 0.02, E["d1"] - 0.02
    n = 25
    rise = E["rise"] / n; tread = E["run"] / n
    mb.set(node="escalinata", mat="concreto", lm=0, col=(0.9, 0.88, 0.85), dens=1.0)
    sc = matlib.uvs("concreto")
    ch = mb.new_chart(name="escalinata")
    x = E["x0"]; z = CURB_H; s = 0.0
    # short landing from the sidewalk edge
    for i in range(n):
        # riser (faces +x) then tread
        mb.quad((x, d0, z), (x, d1, z), (x, d1, z + rise), (x, d0, z + rise), chart=ch, st=[[s, 0], [s, d1 - d0], [s + rise, d1 - d0], [s + rise, 0]],
                uv=np.array([[d0, z], [d1, z], [d1, z + rise], [d0, z + rise]]) * sc)
        s += rise; z += rise
        mb.quad((x, d0, z), (x, d1, z), (x - tread, d1, z), (x - tread, d0, z), chart=ch, st=[[s, 0], [s, d1 - d0], [s + tread, d1 - d0], [s + tread, 0]],
                uv=np.array([[x, d0], [x, d1], [x - tread, d1], [x - tread, d0]]) * sc)
        s += tread; x -= tread
    # top landing
    mb.quad((x, d0 - 1.2, z), (x, d1 + 1.2, z), (x - 2.2, d1 + 1.2, z), (x - 2.2, d0 - 1.2, z), uvs=sc)
    meta.mark("escalinata", (E["x0"], (d0 + d1) / 2, CURB_H), top=[round(x, 3), round(z, 3), round(-(d0 + d1) / 2, 3)])
    # stepped colliders (4 blocks) + back wall at the far end
    for k in range(5):
        xa = E["x0"] - E["run"] * k / 5; xb = E["x0"] - E["run"] * (k + 1) / 5
        meta.box((xb, d0, 0), (xa, d1, CURB_H + E["rise"] * (k + 0.5) / 5), "ground", f"escalinata_{k}")
    meta.box((x - 2.6, d0 - 1.4, z), (x - 2.2, d1 + 1.4, z + 7.0), "wall", "escalinata_fondo")
    return dict(x_top=x, z_top=z)


def junction(mb, meta):
    """Far end: the road swings up to the left on a ramp, a workshop house closes the view."""
    J = LY.JUNCTION
    s = matlib.uvs("road"); sc = matlib.uvs("concreto")
    mb.set(node="calle", mat="road", lm=1, col=(0.97, 0.96, 0.95), dens=0.6)
    # ramp surface: x from -3 to ramp_x1, d from d0 to d1, rising toward -x
    xs = np.linspace(-ROAD_HALF, J["ramp_x1"], 8); ds = np.linspace(J["d0"], J["d1"], 5)
    X, Dg = np.meshgrid(xs, ds)
    Hh = np.vectorize(road_h)(Dg) + LY.RAMP_SLOPE * np.clip(-ROAD_HALF - X, 0, None) * np.clip((-ROAD_HALF - X) / 2.0, 0, 1)
    Pn = np.stack([X, Dg, Hh], -1).reshape(-1, 3)
    nx, nd = len(xs), len(ds)
    tris = []
    for j in range(nd - 1):
        for i in range(nx - 1):
            a = j * nx + i; b = a + 1; c = a + nx + 1; e = a + nx
            tris += [[a, c, b], [a, e, c]]
    st = Pn[:, :2].copy()
    mb.raw(Pn, tris, UV=st * s, ST=st)
    meta.box((J["ramp_x1"], J["d0"], 0.0), (-ROAD_HALF, J["d1"], 0.35 + LY.RAMP_SLOPE * 6), "ground", "rampa")


def closing_house(mb, meta):
    C = LY.CLOSING
    W = C["x1"] - C["x0"]
    base = road_h(C["d0"])
    L = dict(name=C["name"], W=W, depth=C["depth"], base=base + 0.02, lm=1, dens=0.9,
             floors=[LY.F(4.3, "friso_rustico", (1, 1, 1),
                          op=[("open", 0.8, 1.2, 1.1, 1.0, {}),
                              ("taller", 6.0, 7.0, 3.95, 0.0, {}),
                              ("door", 13.6, 0.9, 2.05, 0.0, dict(col=PAL["rojo"], reja=True))]),
                     LY.F(2.8, "friso", PAL["turq"], zoc=None,
                          op=[("win", 1.5, 1.4, 1.1, 0.95, dict(reja="flat", col=PAL["blanco_reja"])),
                              ("win", 6.0, 1.4, 1.1, 0.95, dict(reja="flat", col=PAL["blanco_reja"])),
                              ("bdoor", 9.4, 1.5, 2.05, 0.0, dict(col=PAL["blanco_reja"])),
                              ("win", 12.8, 1.4, 1.1, 0.95, dict(reja="flat", col=PAL["blanco_reja"]))], vol=0.5),
                     LY.F(2.7, "bloque", op=[("open", 2.0, 1.3, 1.1, 0.95, {}), ("open", 8.5, 1.3, 1.1, 0.95, {})], vol=0.5, partial=(0.0, 0.62))],
             roof=dict(type="slab", parapet=0.0, stubs=1.0, items=["tank", "laundry"]))
    M = frame((C["x0"], C["d0"], 0.0), (1, 0, 0), (0, 1, 0))
    return L, M


def taller_opening(mb, hi, L, meta, M):
    """Deep, dark open garage at the vanishing point of the street (keeps the background behind the pitcher calm)."""
    P = hi["P"]; u0, v0, w, h, dp = hi["u0"], hi["v0"], hi["w"], hi["h"], hi["depth"]
    D = 6.5
    old = (mb.mat, mb.dens)
    mb.set(mat="interior", dens=old[1] * 0.4)
    mb.quad(P(u0, v0, -dp), P(u0 + w, v0, -dp), P(u0 + w, v0, -D), P(u0, v0, -D))
    mb.quad(P(u0, v0 + h, -D), P(u0 + w, v0 + h, -D), P(u0 + w, v0 + h, -dp), P(u0, v0 + h, -dp))
    mb.quad(P(u0, v0, -dp), P(u0, v0, -D), P(u0, v0 + h, -D), P(u0, v0 + h, -dp))
    mb.quad(P(u0 + w, v0, -D), P(u0 + w, v0, -dp), P(u0 + w, v0 + h, -dp), P(u0 + w, v0 + h, -D))
    mb.quad(P(u0, v0, -D), P(u0 + w, v0, -D), P(u0 + w, v0 + h, -D), P(u0, v0 + h, -D))
    mb.set(mat=old[0], dens=old[1])


# =================================================================================================
# Simple far / back-row houses (low detail)
# =================================================================================================
def simple_house(mb, meta, name, x0, d0, w, dp, base, floors, cols, roofkind="zinc", lm=1, dens=0.3, rng=None, wins=True, node="casas_fondo"):
    """Axis aligned low-detail house: plastered or block boxes per floor, dark window quads, zinc or slab roof."""
    rng = rng or random.Random(seed_of(name))
    mb.set(node=node, lm=lm, dens=dens)
    z = base
    for fi, (h, mat, col) in enumerate(floors):
        mb.set(mat=mat, col=col)
        s = matlib.uvs(mat)
        mb.box((x0, d0, z), (x0 + w, d0 + dp, z + h), faces="xXyY", one_chart=True, uvs=s)
        # slab edge band
        mb.set(mat="concreto", col=(0.85, 0.83, 0.8))
        mb.box((x0 - 0.04, d0 - 0.04, z + h - 0.22), (x0 + w + 0.04, d0 + dp + 0.04, z + h), faces="xXyY", one_chart=True, uvs=matlib.uvs("concreto"))
        if wins:
            mb.set(mat="interior", col=(1, 1, 1))
            # windows on the -d (toward batter), +x and -x faces
            for face in ("y", "X", "x"):
                L = w if face == "y" else dp
                nwin = max(1, int(L / 2.6))
                for k in range(nwin):
                    if rng.random() < 0.25:
                        continue
                    u = (k + 0.5) * L / nwin + rng.uniform(-0.3, 0.3)
                    ww, hh = rng.choice([(1.0, 1.0), (1.3, 1.1), (0.8, 2.0)])
                    zs = z + (0.0 if hh > 1.5 else 1.0)
                    e = 0.012
                    if face == "y":
                        mb.quad((x0 + u - ww / 2, d0 - e, zs), (x0 + u + ww / 2, d0 - e, zs), (x0 + u + ww / 2, d0 - e, zs + hh), (x0 + u - ww / 2, d0 - e, zs + hh), chart=None)
                    elif face == "X":
                        mb.quad((x0 + w + e, d0 + u - ww / 2, zs), (x0 + w + e, d0 + u + ww / 2, zs), (x0 + w + e, d0 + u + ww / 2, zs + hh), (x0 + w + e, d0 + u - ww / 2, zs + hh), chart=None)
                    else:
                        mb.quad((x0 - e, d0 + u + ww / 2, zs), (x0 - e, d0 + u - ww / 2, zs), (x0 - e, d0 + u - ww / 2, zs + hh), (x0 - e, d0 + u + ww / 2, zs + hh), chart=None)
        z += h
    if roofkind == "zinc":
        mb.set(mat="zinc", col=(rng.uniform(0.8, 1.0),) * 3)
        sl = rng.uniform(0.06, 0.14); ov = 0.3
        s = matlib.uvs("zinc")
        mb.quad((x0 - ov, d0 - ov, z + 0.05), (x0 + w + ov, d0 - ov, z + 0.05), (x0 + w + ov, d0 + dp + ov, z + 0.05 + sl * dp), (x0 - ov, d0 + dp + ov, z + 0.05 + sl * dp), uvs=s)
    else:
        mb.set(mat="concreto", col=(0.82, 0.8, 0.78))
        mb.quad((x0, d0, z), (x0 + w, d0, z), (x0 + w, d0 + dp, z), (x0, d0 + dp, z), uvs=matlib.uvs("concreto"))
    meta.box((x0, d0, base - 3), (x0 + w, d0 + dp, z), "wall", name)
    meta.roof((x0, d0, z - 0.1), (x0 + w, d0 + dp, z + 0.05), name, roofkind)
    return z


def far_houses(mb, meta, esc):
    rng = random.Random(77)
    walls = [("bloque", (1, 1, 1)), ("bloque", (0.96, 0.94, 0.92)), ("friso", PAL["crema"]), ("friso", PAL["cielo"]), ("friso", PAL["salmon"]),
             ("friso_rustico", (1, 1, 1)), ("friso", PAL["lima"]), ("friso", PAL["rosa"]), ("friso", PAL["turq"]), ("friso", PAL["mango"])]

    def fl(n):
        out = []
        for i in range(n):
            m, c = rng.choice(walls) if i == 0 else rng.choice(walls[:2] + [rng.choice(walls)])
            out.append((rng.uniform(2.6, 2.9), m, c))
        return out
    # ---- uphill back row behind the left lots (ground about +4.4 at x = -11.5 rising)
    zt = esc["z_top"]; xt = esc["x_top"] - 2.2
    d = -5.0
    while d < 50:
        w = rng.uniform(5.0, 7.5)
        if d < LY.ESCALINATA["d0"] - 1.4 and d + w > LY.ESCALINATA["d0"] - 1.4 and d < LY.ESCALINATA["d1"]:
            pass
        n = rng.choice([1, 2, 2, 3])
        base = zt + rng.uniform(-0.3, 0.5)
        simple_house(mb, meta, f"U1_{int(d)}", xt - rng.uniform(6.0, 7.5), d, 7.0, w - 0.1, base, fl(n), None, rng.choice(["zinc", "zinc", "slab"]), rng=rng)
        simple_house(mb, meta, f"U2_{int(d)}", xt - rng.uniform(15.0, 17.0), d + rng.uniform(-1, 1), 7.5, w - 0.1, base + rng.uniform(4.2, 5.4), fl(rng.choice([1, 2, 2])), None, rng.choice(["zinc", "slab"]), rng=rng)
        d += w
    # ---- houses stepping up the hill behind the closing house
    C = LY.CLOSING
    rows = [(C["d0"] + C["depth"] + 1.0, 3.2), (C["d0"] + C["depth"] + 9.0, 6.4), (C["d0"] + C["depth"] + 17.5, 9.8)]
    for ri, (dr, hb) in enumerate(rows):
        x = -26.0 + rng.uniform(-2, 2)
        while x < 22:
            w = rng.uniform(5.5, 8.5)
            bz = hb + 0.58 * max(0.0, -11.5 - (x + w / 2)) * 0.6 - 0.25 * max(0.0, (x + w / 2) - 10)
            simple_house(mb, meta, f"H{ri}_{int(x)}", x, dr + rng.uniform(-0.8, 0.8), w - 0.15, rng.uniform(6.5, 8.0), bz, fl(rng.choice([1, 2, 2, 3])), None, rng.choice(["zinc", "zinc", "slab"]), rng=rng)
            x += w
    # ---- left of the ramp (uphill corner) and right of the closing house
    simple_house(mb, meta, "U_esq", -15.5, 57.0, 6.0, 8.0, 2.4, fl(2), None, "zinc", rng=rng)
    # ---- downhill behind the look-out: roofs and tanks just below street level
    hb = road_h(LY.MIRADOR_D)
    for (x, d, w, dp, top) in ((-9.0, -22.5, 7.5, 7.0, hb + 0.2), (-0.5, -21.0, 6.5, 6.0, hb - 0.9), (6.8, -23.5, 8.0, 7.5, hb - 0.1),
                               (-14.0, -33.0, 8.0, 7.0, hb - 2.6), (-4.0, -32.0, 7.0, 7.0, hb - 3.4), (5.0, -34.0, 8.5, 7.0, hb - 2.9), (15.5, -27.0, 7.0, 8.0, hb - 2.2)):
        n = rng.choice([2, 2, 3])
        fls = fl(n)
        base = top - sum(f[0] for f in fls)
        simple_house(mb, meta, f"D_{int(x)}_{int(-d)}", x, d, w, dp, base, fls, None, rng.choice(["zinc", "zinc", "slab"]), rng=rng, lm=1, dens=0.35)
    # ---- behind the right row (downhill side): roofs seen only from above
    d = -5.0
    while d < 55:
        w = rng.uniform(6.0, 9.0)
        fls = fl(rng.choice([1, 2]))
        simple_house(mb, meta, f"R2_{int(d)}", FACADE + 9.5, d, 7.0, w - 0.15, -2.6 - sum(f[0] for f in fls) * 0 - rng.uniform(0, 1.0), fls, None, rng.choice(["zinc", "slab"]), rng=rng, dens=0.2)
        d += w


# =================================================================================================
# Poles, cables, car placeholder
# =================================================================================================
def catenary(a, b, sag, n=10):
    a = np.asarray(a, float); b = np.asarray(b, float)
    t = np.linspace(0, 1, n + 1)
    P = a[None] * (1 - t)[:, None] + b[None] * t[:, None]
    P[:, 2] -= sag * 4 * t * (1 - t)
    return P


def poles_and_cables(mb, meta):
    tops = {}
    for pdef in LY.POLES:
        x, d, h = pdef["x"], pdef["d"], pdef["h"]
        lx, ld = pdef["lean"]
        base = np.array([x, d, CURB_H - 0.3]); top = base + np.array([math.tan(lx) * h, math.tan(ld) * h, h + 0.3])
        mb.set(node="postes", mat="concreto", lm=lm_for(d), col=(0.86, 0.85, 0.83), dens=0.5)
        mb.cyl(base, top, 0.15, 0.085, n=10, caps=(False, True), uvs=matlib.uvs("concreto"))
        ax = unit(top - base)
        # crossarm
        mb.set(mat="galvanizado", col=(1, 1, 1), nolm=True)
        ca = base + ax * (h - 0.25)
        mb.bar(ca + V(0, -0.75, 0), ca + V(0, 0.75, 0), 0.07, 0.07)
        mb.set(nolm=False)
        tops[pdef["name"]] = dict(top=top, arm=ca, mid=base + ax * (h - 1.6), low=base + ax * (h - 2.6))
        meta.box((x - 0.17, d - 0.17, 0), (x + 0.17, d + 0.17, h), "pole", pdef["name"])
        if pdef.get("lamp"):
            # cobra-head street lamp on a pipe arm reaching over the roadway
            sgn = -1 if x > 0 else 1
            a0 = base + ax * (h - 1.9); a1 = a0 + V(sgn * 1.7, 0, 0.55)
            mb.set(mat="galvanizado", nolm=True)
            mb.tube([a0, a0 + V(sgn * 0.5, 0, 0.35), a1], 0.03, n=6)
            mb.set(mat="metal_pintado", col=PAL["gris"])
            mb.obox(a1 + V(sgn * 0.28, 0, -0.03), (0.33, 0.13, 0.07))
            mb.set(mat="luz_poste", col=(1, 1, 1))
            lp = a1 + V(sgn * 0.3, 0, -0.105)
            mb.quad(lp + V(-0.2, -0.09, 0), lp + V(-0.2, 0.09, 0), lp + V(0.2, 0.09, 0), lp + V(0.2, -0.09, 0), chart=None)
            mb.set(nolm=False)
            meta.mark("poste_luz", (x, d, 0.0), lamp=[round(lp[0], 3), round(lp[2], 3), round(-lp[1], 3)])
            meta.lights.append(dict(name="farol", type="point", p=[round(lp[0], 3), round(lp[2] - 0.1, 3), round(-lp[1], 3)], color=[1.0, 0.72, 0.38], intensity=40.0, distance=14.0,
                                    note="sodium street lamp just turning on; emissive mesh material 'luz_poste'"))
    # ---- cables (no lightmap, matte black)
    mb.set(node="cables", mat="negro", col=(1, 1, 1), nolm=True)
    names = [p["name"] for p in LY.POLES]
    r = 0.011

    def cable(a, b, sag, rr=r):
        mb.tube(catenary(a, b, sag, 10), rr, n=3, smooth=False)
    # pole-to-pole runs zig-zagging across the street (primary on the crossarm, secondaries lower)
    for i in range(len(names) - 1):
        A, B = tops[names[i]], tops[names[i + 1]]
        for off in (-0.7, 0.0, 0.7):
            cable(A["arm"] + V(0, off, 0.06), B["arm"] + V(0, off, 0.06), 0.55)
        cable(A["mid"], B["mid"], 0.8, 0.016)
        cable(A["low"], B["low"], 1.0, 0.02)
        cable(A["low"] + V(0, 0, -0.25), B["low"] + V(0, 0, -0.2), 1.15, 0.013)
    # the cable that carries the hanging sneakers passes exactly above the landmark
    zx, zd, zh = LY.ZAPATOS
    P1 = tops["poste_luz"]["low"] + V(0, 0, -0.5)
    # choose the far anchor on the left facade so that the straight line passes over (zx, zd)
    t = (zx - P1[0]) / (-FACADE - P1[0])
    dl = P1[1] + (zd - P1[1]) / t
    P2 = V(-FACADE - 0.3, dl, 5.9)
    cab = catenary(P1, P2, 0.5, 14)
    mb.set(node="cables")
    mb.tube(cab, 0.012, n=3, smooth=False)
    # height of that cable above the landmark
    k = np.argmin(np.abs(cab[:, 0] - zx))
    meta.anchors["zapatos_cable_pt"] = cab[k]
    meta.anchors["pole_tops"] = tops
    # service drops from poles to nearby facades
    rng = random.Random(5)
    for pdef in LY.POLES:
        T = tops[pdef["name"]]
        for k in range(4):
            side = 1 if rng.random() < 0.5 else -1
            dd = pdef["d"] + rng.uniform(-9, 9)
            hh = rng.uniform(4.6, 6.2)
            cable(T["low"] + V(0, 0, rng.uniform(-0.3, 0.3)), V(side * (FACADE + 0.25), dd, hh), rng.uniform(0.3, 0.7), 0.009)
    mb.set(nolm=False)


def car_placeholder(mb, meta):
    C = LY.CAR
    mb.set(node="carro", mat="carro_pintura", lm=0, col=PAL["vino"], dens=1.0)
    x, d = C["x"], C["d"]
    hw, hl = C["width"] / 2, C["length"] / 2
    mb.box((x - hw, d - hl, 0.22), (x + hw, d + hl, 0.82), one_chart=True)
    mb.box((x - hw + 0.08, d - hl + 1.0, 0.82), (x + hw - 0.08, d + hl - 0.55, C["height"]), one_chart=True)
    meta.box((x - hw, d - hl, 0), (x + hw, d + hl, C["height"]), "car", "carro")
    meta.mark("carro", (x, d, 0.0), size=[C["width"], C["height"], C["length"]], facing=0.0)


# =================================================================================================
def build(detail=1):
    mb = MB()
    meta = Meta()
    street(mb, meta)
    pb = plaza_back(mb, meta)
    terrain(mb, meta)
    esc = escalinata(mb, meta)
    junction(mb, meta)
    # ---- houses along the street
    infos = {}
    for side in (-1, 1):
        lots = LY.lots_side(side)
        for i, L in enumerate(lots):
            hL = LY.lot_height(lots[i - 1]) if i > 0 and abs(lots[i - 1]["d1"] - L["d0"]) < 0.3 else 0.0
            hR = LY.lot_height(lots[i + 1]) if i + 1 < len(lots) and abs(lots[i + 1]["d0"] - L["d1"]) < 0.3 else 0.0
            L["lm"] = lm_for((L["d0"] + L["d1"]) / 2)
            L["dens"] = 1.0 if L["lm"] == 0 else 0.8
            if side < 0:
                M = frame((-FACADE, L["d0"], 0), (0, 1, 0), (-1, 0, 0)); nbr = (hL, hR)
            else:
                M = frame((FACADE, L["d1"], 0), (0, -1, 0), (1, 0, 0)); nbr = (hR, hL)
            if L.get("yard"):
                infos[L["name"]] = yard(mb, L, meta, M)
                continue
            infos[L["name"]] = house(mb, L, meta, M, nbr)
            infos[L["name"]]["M"] = M
    Lc, Mc = closing_house(mb, meta)
    infos[Lc["name"]] = house(mb, Lc, meta, Mc, (0.0, 0.0))
    infos[Lc["name"]]["M"] = Mc
    far_houses(mb, meta, esc)
    poles_and_cables(mb, meta)
    car_placeholder(mb, meta)
    finish_meta(mb, meta, infos, pb, esc)
    return mb, meta, infos


def yard(mb, L, meta, M):
    """Walled yard (R4): block wall with a metal gate; the bougainvillea spills over it (dressing pass)."""
    W = L["d1"] - L["d0"]; hw = L.get("wall_h", 2.3)
    mb.xf = M
    mb.set(node="casas", lm=L["lm"], dens=L["dens"], mat="bloque", col=(1, 1, 1))
    regions = [dict(rect=(0.75, 0.0, 1.0, 2.0), kind="hole", depth=0.08, op=("door", 0.75, 1.0, 2.0, 0.0, dict(col=PAL["verde"])), reveal_mat="concreto", reveal_col=(0.85, 0.83, 0.8)),
               dict(rect=(0, hw - 0.12, W, 0.12), kind="solid", mat="concreto", proud=0.03, sides="b")]
    ch, holes = wall(mb, (0, 0, CURB_H), (1, 0, 0), (0, 0, 1), W, hw, regions, mat="bloque", name=L["name"])
    for hi in holes:
        hole_back(mb, hi, "metal_pintado", PAL["verde"])
    # wall top + inner face
    mb.set(mat="concreto", col=(0.85, 0.83, 0.8))
    mb.quad((0, -0.03, CURB_H + hw), (W, -0.03, CURB_H + hw), (W, 0.15, CURB_H + hw), (0, 0.15, CURB_H + hw), uvs=matlib.uvs("concreto"))
    mb.set(mat="bloque", col=(1, 1, 1), dens=L["dens"] * 0.4)
    mb.quad((W, 0.15, CURB_H), (0, 0.15, CURB_H), (0, 0.15, CURB_H + hw), (W, 0.15, CURB_H + hw), uvs=matlib.uvs("bloque"))
    mb.set(mat="tierra")
    mb.quad((0, 0.15, CURB_H - 0.05), (W, 0.15, CURB_H - 0.05), (W, L["depth"], CURB_H - 0.05), (0, L["depth"], CURB_H - 0.05), uvs=matlib.uvs("tierra"))
    mb.xf = None
    lo = (M @ np.array([0, 0, 0, 1]))[:3]; hi = (M @ np.array([W, L["depth"], CURB_H + hw, 1]))[:3]
    meta.box(np.minimum(lo, hi), np.maximum(lo, hi), "wall", L["name"])
    lo2 = np.minimum(lo, hi); hi2 = np.maximum(lo, hi); lo2[2] = hi2[2] - 0.1
    meta.roof(lo2, hi2, L["name"], "patio")
    return dict(W=W, hw=hw, M=M, yard=True)


def finish_meta(mb, meta, infos, pb, esc):
    # landmarks
    zx, zd, zh = LY.ZAPATOS
    meta.mark("zapatos_cable", (zx, zd, zh))
    if "bodega_door" in meta.anchors:
        p = meta.anchors["bodega_door"]
        meta.mark("bodega", (p[0], p[1], CURB_H), bulb=[round(meta.anchors["bodega_bulb"][0], 3), round(meta.anchors["bodega_bulb"][2], 3), round(-meta.anchors["bodega_bulb"][1], 3)])
        b = meta.anchors["bodega_bulb"]
        meta.lights.append(dict(name="bombillo_bodega", type="point", p=[round(b[0], 3), round(b[2], 3), round(-b[1], 3)], color=[1.0, 0.62, 0.28], intensity=18.0, distance=7.0,
                                note="bare incandescent bulb inside the bodega; emissive mesh material 'luz_bombillo'"))
    meta.mark("home", (0, 0, 0)); meta.mark("pitcher", (0, 10, 0))
    # spectator spots on the sidewalks near the plate (facing the action around (0, d=4))
    spots = [(-3.45, -1.6, False), (-3.4, 0.4, True), (-3.5, 2.6, False), (-3.45, 4.9, False), (3.45, -2.4, False), (3.4, -0.3, True), (3.5, 2.2, False), (3.45, 4.6, True), (3.5, 6.6, False), (3.4, 7.9, False)]
    for i, (x, d, sit) in enumerate(spots):
        tx, td = 0.0, 3.5
        # facing angle as rotation about game +Y so that a character whose forward is +Z looks at the target
        gx, gz = tx - x, -(td - d)
        meta.mark(f"spot_{i}", (x, d, CURB_H), facing=round(math.atan2(gx, gz), 4), sit=sit)
    # ground / bounds colliders
    meta.box((-80, -90, -40), (80, 140, -0.6), "ground", "terreno_base")
    meta.bounds = dict(min=[-40.0, -15.0, -90.0], max=[40.0, 30.0, 30.0])


if __name__ == "__main__":
    mb, meta, infos = build()
    print(mb.stats())
    print(len(meta.colliders), "colliders", len(meta.roofs), "roofs", list(meta.landmarks))
