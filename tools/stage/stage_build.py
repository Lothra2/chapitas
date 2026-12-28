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
import stage_car
import stage_life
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
        b0 = dp
        q = lambda pts, st: mb.quad(*pts, chart=ch, st=st, uv=np.array(st) * s2 + uvo, col=rc)
        # left (normal +eu), right (normal -eu), top (normal -ev), bottom (normal +ev)
        q([P(u0, v0), P(u0, v0, -dp), P(u0, v1, -dp), P(u0, v1)], [[u0, v0], [u0 + dp, v0 + b0], [u0 + dp, v1 - dp], [u0, v1]])
        q([P(u1, v0, -dp), P(u1, v0), P(u1, v1), P(u1, v1, -dp)], [[u1 - dp, v0 + b0], [u1, v0], [u1, v1], [u1 - dp, v1 - dp]])
        q([P(u0, v1, -dp), P(u1, v1, -dp), P(u1, v1), P(u0, v1)], [[u0 + dp, v1 - dp], [u1 - dp, v1 - dp], [u1, v1], [u0, v1]])
        if floor_level:
            # threshold slab (otherwise the gap between the sidewalk / slab edge and the door leaf shows the void below)
            mb.mat = "concreto"; s2 = matlib.uvs("concreto"); rc = np.array([0.66, 0.64, 0.61, 1.0])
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


FOOT = 0.7      # how far the outer walls of the lots continue below the floor level


def house(mb, L, meta, M, nbr=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), rng=None):
    """Build one house in its local frame: u along the facade (left->right seen from the street), w into the lot, z up.
    nbr = (height, setback, depth) of the neighbours on the u=0 side and the u=W side (side walls are only built where exposed)."""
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
                regions.append(dict(rect=(uc - 0.125, 0, 0.25, h - beam_h), kind="solid", mat="concreto", proud=0.025, sides="lrb", col=(0.92, 0.9, 0.88)))
            regions.append(dict(rect=(0, h - beam_h, W, beam_h), kind="solid", mat="concreto", proud=0.04, sides="btlr", col=(0.9, 0.88, 0.86)))
        else:
            # plastered floors still show the slab edge as a slightly proud band
            regions.append(dict(rect=(0, h - 0.2, W, 0.2), kind="solid", mat=fl["wall"], proud=0.02, sides="btlr", col=tuple(np.asarray(fl["col"]) * 0.93)))
        for op in fl["op"]:
            kind, u0, w, hh, sill, ex = op
            dp = dict(win=0.13, door=0.10, gar=0.16, gate=0.08, open=0.16, bdoor=0.10, taller=0.2).get(kind, 0.12)
            regions.append(dict(rect=(u0, sill, w, hh), kind="hole", depth=dp, op=op,
                                reveal_mat="concreto" if framed else fl["wall"], reveal_col=(0.85, 0.83, 0.8) if framed else tuple(np.asarray(fl["col"]) * 0.9)))
        bands = [(fl["zoc"][0], fl["zoc"][1])] if fl.get("zoc") else None
        ch, holes = wall(mb, (0, wf, z0), (1, 0, 0), (0, 0, 1), W, h, regions, bands, mat=fl["wall"], col=fl["col"], name=f"{name}_f{fi}",
                         uvo=(rng.random(), 0.0))
        hs = sorted(holes, key=lambda q: q["u0"])
        for k, hq in enumerate(hs):
            hq["ulim"] = (0.14 if k == 0 else (hs[k - 1]["u0"] + hs[k - 1]["w"] + hq["u0"]) / 2 + 0.03,
                          W - 0.14 if k == len(hs) - 1 else (hq["u0"] + hq["w"] + hs[k + 1]["u0"]) / 2 - 0.03)
        for hi in holes:
            fill_opening(mb, hi, L, fl, meta, M, rng)
        # cantilever soffit + cheeks
        if fi > 0 and wf < top_front - 1e-6:
            mb.set(mat="concreto", col=(0.8, 0.78, 0.76))
            mb.quad((0, wf, z0), (0, top_front, z0), (W, top_front, z0), (W, wf, z0), uvs=matlib.uvs("concreto"))
        info["floors"].append(dict(z0=z0, z1=z1, wf=wf, chart=ch, fl=fl, holes=holes))
        top_front = min(top_front, wf) if fi > 0 else wf
        zc = z1
    ztop = zc
    info["ztop"] = ztop
    wf_top = info["floors"][-1]["wf"] if info["floors"] else sb
    # side walls (bare block): every storey from its own facade line to the back, minus the part the neighbour covers
    # (neighbour = (height, setback, depth); what is in front of a set-back neighbour or behind a shallow one is built)
    mb.set(mat="bloque", col=(0.97, 0.95, 0.93))
    tile = matlib.uvs("bloque")
    for side, uu in ((0, 0.0), (1, W)):
        nh, nsb, ndp = nbr[side]
        old = mb.dens; mb.dens = old * (0.7 if nh > z + 0.5 else 1.0)
        chs = [None]; uo = rng.random()

        def piece(wa, wb, za, zb_):
            if wb - wa < 0.02 or zb_ - za < 0.02:
                return
            if chs[0] is None:
                chs[0] = mb.new_chart(name=name + "_side")
            p = [(uu, wb, za), (uu, wa, za), (uu, wa, zb_), (uu, wb, zb_)]
            st = [[wb, za], [wa, za], [wa, zb_], [wb, zb_]]
            if side == 1:
                p = [p[1], p[0], p[3], p[2]]; st = [st[1], st[0], st[3], st[2]]
            mb.quad(*p, chart=chs[0], st=st, uv=[[q[0] * tile * (1 if side else -1) + uo, q[1] * tile] for q in st])
        for fi, f in enumerate(info["floors"]):
            za, zb_ = f["z0"], f["z1"]
            zc_ = min(max(nh, za), zb_)                   # the neighbour hides [za, zc_] between its facade and its back wall
            zlo = za - (FOOT if fi == 0 else 0.0)
            if zc_ - za < 0.02:
                piece(f["wf"], depth, zlo, zb_)
            else:
                piece(f["wf"], depth, zc_, zb_)
                piece(f["wf"], min(nsb, depth), zlo, zc_)
                piece(max(ndp, f["wf"]), depth, zlo, zc_)
        mb.dens = old
        info.setdefault("side_chart", {})[side] = chs[0]            # (s, t) of that chart = (w, z) in the house frame
    old = mb.dens; mb.dens = old * 0.35
    mb.quad((W, depth, z - FOOT), (0, depth, z - FOOT), (0, depth, ztop), (W, depth, ztop), uvs=matlib.uvs("bloque"))
    # floor strip right behind the facade line: closes the crack between the sidewalk edge and the base of the wall
    if info["floors"]:
        mb.set(mat="concreto", col=(0.55, 0.53, 0.5))
        mb.quad((0, sb, z), (W, sb, z), (W, sb + 0.5, z), (0, sb + 0.5, z), chart=info["floors"][0]["chart"], st=[[0, 0], [W, 0], [W, 0], [0, 0]], uvs=matlib.uvs("concreto"))
    mb.dens = old
    # roof
    roof(mb, L, info, meta, M, rng)
    # porch (low wall + fence) for set-back houses
    if L.get("porch") and sb > 0.5:
        porch(mb, L, info, meta, M, rng)
    mb.xf = None
    # colliders (world space AABB): one box per run of storeys with the same facade line, so that whatever happens under a cantilever
    # meets the wall that is drawn there and not the one of the floor above
    i = 0
    while i < len(info["floors"]):
        j = i
        while j + 1 < len(info["floors"]) and abs(info["floors"][j + 1]["wf"] - info["floors"][i]["wf"]) < 1e-6:
            j += 1
        lo = (M @ np.array([0, min(0.0, info["floors"][i]["wf"]), 0 if i == 0 else info["floors"][i]["z0"], 1]))[:3]            # a porch counts as wall
        hi = (M @ np.array([W, depth, info["floors"][j]["z1"], 1]))[:3]
        meta.box(lo, hi, "wall", name)
        i = j + 1
    if not info["floors"]:
        meta.box((M @ np.array([0, min(0.0, wf_top), 0, 1]))[:3], (M @ np.array([W, depth, ztop, 1]))[:3], "wall", name)
    return info


def fill_opening(mb, hi, L, fl, meta, M, rng):
    kind, u0, w, hh, sill, ex = hi["r"]["op"]
    col = ex.get("col", PAL["negro"])
    lod = 0 if L.get("lm", 0) == 0 else 1
    hi["lim"] = (L["W"] if "W" in L else L["d1"] - L["d0"], fl["h"])
    if kind == "win":
        SD.window(mb, hi, ex, rng, lod, meta, M)
        SD.reja(mb, hi, ex.get("reja", "flat"), col, rng, lod)
    elif kind == "open":
        # unfinished storey: bare block room, dim but readable
        SD.room(mb, hi, depth=2.4 + 0.5 * rng.random(), mu=(0.9, 0.9), mt=0.45, wall=("bloque", (0.86, 0.84, 0.82)), floor=("concreto", (0.6, 0.58, 0.55)))
    elif kind == "door":
        SD.door(mb, hi, ex, rng, lod)
    elif kind == "bdoor":
        if rng.random() < 0.4:
            SD.room(mb, hi, depth=2.2, mu=(0.5, 0.5), mt=0.25, wall=("friso", SD.ROOMC[int(rng.random() * len(SD.ROOMC))]), floor=("concreto", (0.55, 0.5, 0.46)),
                    ceil=("friso", (0.8, 0.8, 0.78)))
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
    """Shop visible under the rolled-up santamaria (bodega): plastered room, shelves with goods, counter, bare bulb."""
    P = hi["P"]; u0, v0, w, h, dp = hi["u0"], hi["v0"], hi["w"], hi["h"], hi["depth"]
    hh = h * op
    rng = random.Random(seed_of(L["name"] + "_shop"))
    old = (mb.mat, mb.dens, mb.col.copy(), mb.nolm)
    R = SD.room(mb, hi, depth=3.3, mu=(0.5, 1.6), mt=0.3, wall=("friso", (0.86, 0.80, 0.62)), floor=("concreto", (0.62, 0.56, 0.5)),
                ceil=("friso", (0.84, 0.83, 0.8)), dens=0.6)
    ua, ub, t1 = R["ua"], R["ub"], R["t1"]
    goods = [PAL["rojo"], PAL["mango"], PAL["azul"], PAL["blanco"], PAL["verde"], PAL["naranja"], PAL["crema"], PAL["rosa"], PAL["lima"], PAL["turq"], (0.5, 0.3, 0.12), (0.75, 0.7, 0.2)]
    # shelves on the back wall and on the far side wall
    for lv in range(5):
        vs = 0.34 + lv * 0.42
        mb.set(mat="madera", col=(0.7, 0.62, 0.5))
        SD.wbox(mb, P, ua + 0.05, ub - 0.05, vs - 0.03, vs, t1 + 0.01, t1 + 0.30, faces="FTB", chart=R["bk"](ua, vs)[0], st=R["bk"]((ua + ub) / 2, vs)[1])
        u = ua + 0.1
        mb.set(mat="plastico")
        while u < ub - 0.25:
            bw = rng.uniform(0.10, 0.26); bh = rng.uniform(0.12, 0.30); n = rng.randint(1, 4)
            c = np.array(rng.choice(goods)) * rng.uniform(0.75, 1.0)
            for k in range(n):
                if u + bw > ub - 0.1:
                    break
                SD.wbox(mb, P, u, u + bw - 0.012, vs, vs + bh, t1 + 0.03, t1 + 0.26, faces="FTLR", chart=R["bk"](u, vs)[0], st=R["bk"](u, vs + 0.1)[1], col=np.append(c, 1.0))
                u += bw
            u += rng.uniform(0.02, 0.10)
    # counter with a few things on it
    cu0, cu1, ct0, ct1 = u0 + 0.15, min(u0 + w + 1.0, ub - 0.3), -1.75, -1.25
    mb.set(mat="plastico", col=(0.42, 0.62, 0.70), dens=old[1] * 0.6)
    SD.wbox(mb, P, cu0, cu1, 0.02, 0.92, ct0, ct1, faces="FLRK", chart="new")
    mb.set(mat="madera", col=(0.75, 0.68, 0.56))
    SD.wbox(mb, P, cu0 - 0.04, cu1 + 0.04, 0.92, 0.96, ct0 - 0.04, ct1 + 0.06, faces="FTLRB", chart="new")
    fch, _ = R["fl"](cu0, ct1)
    for k in range(4):
        uu = cu0 + 0.25 + k * (cu1 - cu0 - 0.5) / 3.0
        mb.set(mat="plastico", col=np.array(rng.choice(goods)) * 0.9)
        SD.wbox(mb, P, uu - 0.08, uu + 0.08, 0.96, 0.96 + rng.uniform(0.14, 0.26), ct0 + 0.14, ct1 - 0.14, faces="FTLRK", chart=fch, st=R["fl"](uu, ct1)[1])
    # stacked crates of empties next to the counter
    mb.set(mat="plastico")
    for k in range(3):
        SD.wbox(mb, P, ub - 0.75, ub - 0.27, 0.02 + 0.265 * k, 0.28 + 0.265 * k, -1.2, -0.88, faces="FTLRK", chart=fch, st=R["fl"](ub - 0.5, -1.0)[1], col=(0.80, 0.42, 0.03, 1.0))
    # bare bulb hanging from the ceiling, visible under the shutter
    bu, bv, bt = u0 + w * 0.5, min(hh - 0.2, 1.9), -1.05
    mb.set(mat="negro", nolm=True)
    SD.rod(mb, P(bu, bv + 0.07, bt), P(bu, R["vb"], bt), 0.012, 0.012)
    SD.rod(mb, P(bu, bv + 0.03, bt), P(bu, bv + 0.09, bt), 0.03, 0.03)
    mb.set(mat="luz_bombillo", col=(1, 1, 1))
    SD.ball(mb, P(bu, bv, bt), 0.038)
    mb.set(mat=old[0], dens=old[1], col=old[2], nolm=old[3])
    if ex.get("bodega"):
        meta.anchors["bodega_bulb"] = (M @ np.append(P(bu, bv, bt), 1.0))[:3]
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
    mb.quad((0, 0.0, z), (W, 0.0, z), (W, sb, z), (0, sb, z), uvs=matlib.uvs("concreto"))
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
            a, b, c = (uu, wf, ztop), (uu, depth, ztop), (uu, depth, ztop + slope * (depth - w0) + 0.055)
            dd = (uu, wf, ztop + slope * (wf - w0) + 0.055)
            p = [b, a, dd, c]
            mb.quad(*(p if not flip else [a, b, c, dd]), uvs=matlib.uvs("bloque"))
        zr = ztop + slope * (depth - w0) + 0.055
        mb.quad((W, depth, ztop), (0, depth, ztop), (0, depth, zr), (W, depth, zr), uvs=matlib.uvs("bloque"))
        # strip between the top of the facade and the underside of the sheets (seen from the street under the eave)
        ftop = info["floors"][-1]["fl"]
        mb.set(mat=ftop["wall"], col=tuple(np.asarray(ftop["col"]) * 0.93))
        zf = ztop + slope * (wf - w0) + 0.05
        mb.quad((0, wf, ztop), (W, wf, ztop), (W, wf, zf), (0, wf, zf), uvs=matlib.uvs(ftop["wall"]))
        lo = (M @ np.array([0, w0, min(z0, z1) - 0.05, 1]))[:3]; hi = (M @ np.array([W, w1, max(z0, z1), 1]))[:3]
        zm = (z0 + z1) / 2
        lo2 = np.minimum(lo, hi); hi2 = np.maximum(lo, hi)
        lo2[2] = zm - 0.06; hi2[2] = zm + 0.06
        meta.roof(lo2, hi2, name, "zinc")
    else:
        par = R.get("parapet", 0.0)
        mb.set(mat="concreto", col=(0.82, 0.8, 0.78))
        s = matlib.uvs("concreto")
        ov = 0.0
        ch = mb.quad((-ov, wf - ov, ztop), (W + ov, wf - ov, ztop), (W + ov, depth, ztop), (-ov, depth, ztop), uvs=s)
        info["roof"] = dict(type="slab", chart=ch, z=ztop)
        if par > 0.05:
            mb.set(mat="bloque", col=(1, 1, 1))
            t = 0.14
            mb.box((0, wf, ztop), (W, wf + t, ztop + par), faces="xXyYZ", one_chart=True, uvs=matlib.uvs("bloque"))
            mb.box((0, wf + t, ztop), (t, depth, ztop + par), faces="xXYZ", one_chart=True, uvs=matlib.uvs("bloque"))
            mb.box((W - t, wf + t, ztop), (W, depth, ztop + par), faces="xXYZ", one_chart=True, uvs=matlib.uvs("bloque"))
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
        rch = mb.raw(Pn, tris, UV=st * s, ST=st)
        meta.anchors.setdefault("road_charts", []).append((rch, da, db))          # (s, t) of these charts = (x, d)
    meta.box((-ROAD_HALF, LY.FLAT0, -0.5), (ROAD_HALF, LY.JUNCTION["d1"], 0.0), "ground", "calle")
    # ---- sidewalks + curbs (both sides) from FLAT0 to the junction
    sc = matlib.uvs("acera")
    for side in (-1, 1):
        d_end = LY.JUNCTION["d0"] if side < 0 else LY.JUNCTION["d1"]
        for (da, db, lm) in ((LY.FLAT0, LM_SPLIT_D, 0), (LM_SPLIT_D, d_end, 1)):
            mb.set(node="aceras", mat="acera", lm=lm, col=(1, 1, 1), dens=1.4 if lm == 0 else 0.9)
            xa, xb = (ROAD_HALF, FACADE) if side > 0 else (-FACADE, -ROAD_HALF)
            ch = mb.new_chart(name="acera")
            meta.anchors.setdefault("acera_charts", []).append((ch, side, da, db))  # top face: (s, t) = (x, d)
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
    wall_ch = mb.box((xl - 0.2, d0 - 0.2, zb), (xr - 2.6, d0, hb + wh), faces="yYxX", one_chart=True, uvs=matlib.uvs("friso_rustico"))
    mb.box((xl - 0.2, d0, zb), (xl, d1 - 0.6, hb + wh + 0.35), faces="xXY", one_chart=True, uvs=matlib.uvs("friso_rustico"))
    mb.set(mat="concreto", col=(0.9, 0.88, 0.85))
    mb.box((xl - 0.26, d0 - 0.26, hb + wh), (xr - 2.6, d0 + 0.06, hb + wh + 0.07), faces="xXyYZz", one_chart=True, uvs=sc)
    meta.box((xl - 0.2, d0 - 0.2, zb), (xr - 2.6, d0, hb + wh + 0.07), "wall", "mirador_muro")
    meta.box((xl - 0.2, d0, zb), (xl, d1 - 0.6, hb + wh + 0.35), "wall", "mirador_muro_izq")
    meta.mark("mirador", (0.0, d0, hb + wh))
    return dict(xl=xl, xr=xr, d0=d0, hb=hb, wh=wh, wall_chart=wall_ch[0], wall_box=(xl - 0.2, xr - 2.6, zb))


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
    """Open workshop at the vanishing point of the street: a dim room with real surfaces and clutter along its sides.
    The middle of the back wall stays plain on purpose (it is the background of the pitcher's release point)."""
    P = hi["P"]; u0, v0, w, h, dp = hi["u0"], hi["v0"], hi["w"], hi["h"], hi["depth"]
    rng = random.Random(seed_of("taller"))
    old = (mb.mat, mb.dens, mb.col.copy(), mb.nolm)
    R = SD.room(mb, hi, depth=6.6, mu=(0.9, 0.9), mt=0.2, wall=("bloque", (0.80, 0.77, 0.74)), floor=("concreto", (0.50, 0.47, 0.44)),
                ceil=("concreto", (0.66, 0.64, 0.62)), dens=0.5)
    ua, ub, t1 = R["ua"], R["ub"], R["t1"]
    fl = R["fl"]
    mb.set(dens=old[1] * 0.5)
    # left: tyres, drums
    mb.set(mat="caucho", col=(1, 1, 1))
    for k in range(4):
        SD.torus(mb, P(ua + 0.5 + 0.02 * ((k * 7) % 3), 0.12 + 0.225 * k, -1.2), 0.21, 0.115, n=10, m=6, tilt=(math.pi / 2, 0), chart=fl(ua + 0.9, -1.2)[0], st=fl(ua + 0.9, -1.2)[1])
    for k in range(2):
        SD.torus(mb, P(ua + 0.55, 0.12 + 0.225 * k, -1.95), 0.21, 0.115, n=10, m=6, tilt=(math.pi / 2, 0), chart=fl(ua + 0.9, -1.9)[0], st=fl(ua + 0.9, -1.9)[1])
    for (uu, tt, c) in ((ua + 0.55, -3.0, (0.05, 0.12, 0.30)), (ua + 1.25, -3.25, (0.30, 0.10, 0.05)), (ua + 0.6, -3.75, (0.05, 0.12, 0.30))):
        mb.set(mat="hierro", col=c)
        mb.cyl(P(uu, 0.02, tt), P(uu, 0.90, tt), 0.29, n=10, caps=(False, True))
    # back wall, left part: shelving with boxes and cans
    su0, su1 = ua + 0.3, ua + 2.9
    for lv in range(4):
        vs = 0.45 + lv * 0.5
        mb.set(mat="madera", col=(0.6, 0.52, 0.42))
        SD.wbox(mb, P, su0, su1, vs - 0.04, vs, t1 + 0.01, t1 + 0.42, faces="FTB", chart=R["bk"](su0, vs)[0], st=R["bk"](su0 + 1.0, vs)[1])
        u = su0 + 0.08
        mb.set(mat="plastico")
        while u < su1 - 0.3:
            bw = rng.uniform(0.18, 0.42); bh = rng.uniform(0.14, 0.36)
            c = np.array(rng.choice([PAL["rojo"], PAL["azul_d"], PAL["mango_d"], PAL["gris"], PAL["verde"], (0.25, 0.2, 0.15), (0.55, 0.5, 0.42)])) * rng.uniform(0.6, 0.95)
            SD.wbox(mb, P, u, u + bw, vs, vs + bh, t1 + 0.04, t1 + 0.38, faces="FTLR", chart=R["bk"](u, vs)[0], st=R["bk"](u, vs + 0.1)[1], col=np.append(c, 1.0))
            u += bw + rng.uniform(0.03, 0.2)
    for uu in (su0, (su0 + su1) / 2, su1):
        mb.set(mat="madera", col=(0.55, 0.47, 0.38))
        SD.rod(mb, P(uu, 0.02, t1 + 0.40), P(uu, 2.1, t1 + 0.40), 0.05, 0.05, chart=R["bk"](uu, 1.0)[0], st=R["bk"](uu, 1.0)[1])
    # right: workbench along the side wall, gas bottle, crates
    bu0, bu1, bt0, bt1 = ub - 0.85, ub - 0.05, -4.6, -2.3
    mb.set(mat="madera", col=(0.62, 0.52, 0.40))
    SD.wbox(mb, P, bu0, bu1, 0.84, 0.90, bt0, bt1, faces="FTBLK", chart="new")
    for (uu, tt) in ((bu0 + 0.05, bt0 + 0.06), (bu0 + 0.05, bt1 - 0.06)):
        SD.rod(mb, P(uu, 0.02, tt), P(uu, 0.84, tt), 0.07, 0.07, chart=fl(bu0, tt)[0], st=fl(bu0 - 0.2, tt)[1])
    SD.wbox(mb, P, bu0 + 0.03, bu1, 0.28, 0.31, bt0 + 0.05, bt1 - 0.05, faces="FTL", chart=fl(bu0, -3.4)[0], st=fl(bu0 - 0.2, -3.4)[1])
    mb.set(mat="plastico")
    SD.wbox(mb, P, bu0 + 0.15, bu0 + 0.65, 0.90, 1.12, -3.2, -2.9, faces="FTLRK", chart=fl(bu0, -3.0)[0], st=fl(bu0 - 0.3, -3.0)[1], col=(0.55, 0.06, 0.04, 1))        # tool box
    SD.wbox(mb, P, bu0 + 0.2, bu0 + 0.5, 0.90, 1.05, -4.2, -3.8, faces="FTLRK", chart=fl(bu0, -4.0)[0], st=fl(bu0 - 0.3, -4.0)[1], col=(0.25, 0.26, 0.28, 1))        # vise block
    SD.wbox(mb, P, bu0 + 0.1, bu0 + 0.7, 0.31, 0.62, -4.3, -3.6, faces="FTLRK", chart=fl(bu0, -4.0)[0], st=fl(bu0 - 0.3, -4.0)[1], col=(0.30, 0.24, 0.16, 1))        # cardboard box below
    mb.set(mat="hierro", col=(0.32, 0.36, 0.38))
    mb.cyl(P(ub - 0.35, 0.02, -5.4), P(ub - 0.35, 1.30, -5.4), 0.115, n=8, caps=(False, True))
    mb.set(mat="plastico")
    for k, (du, n) in enumerate(((0.0, 3), (0.52, 2), (1.04, 1))):
        for j in range(n):
            SD.wbox(mb, P, ub - 0.60 - du, ub - 0.12 - du, 0.02 + 0.265 * j, 0.28 + 0.265 * j, -1.25, -0.93, faces="FTLRK", chart=fl(ub - 1.0, -1.0)[0], st=fl(ub - 1.2, -0.8)[1], col=(0.80, 0.42, 0.03, 1.0))
    # bare bulb, off to the left and deep inside (well away from the release point seen from the plate)
    bu, bv, bt = ua + 2.2, R["vb"] - 0.75, -3.6
    mb.set(mat="negro", nolm=True)
    SD.rod(mb, P(bu, bv + 0.07, bt), P(bu, R["vb"], bt), 0.012, 0.012)
    SD.rod(mb, P(bu, bv + 0.03, bt), P(bu, bv + 0.09, bt), 0.03, 0.03)
    mb.set(mat="luz_bombillo", col=(1, 1, 1))
    SD.ball(mb, P(bu, bv, bt), 0.04)
    pw = (M @ np.append(P(bu, bv, bt), 1.0))[:3]
    meta.lights.append(dict(name="bombillo_taller", type="point", p=[round(pw[0], 3), round(pw[2], 3), round(-pw[1], 3)], color=[1.0, 0.62, 0.28], intensity=3.0, range=8.0,
                            baked=True, note="bare bulb inside the workshop at the end of the street; emissive mesh material 'luz_bombillo'"))
    mb.set(mat=old[0], dens=old[1], col=old[2], nolm=old[3])


# =================================================================================================
# Simple far / back-row houses (low detail)
# =================================================================================================
def simple_house(mb, meta, name, x0, d0, w, dp, base, floors, cols, roofkind="zinc", lm=1, dens=0.3, rng=None, wins=True, node="casas_cerro"):
    """Axis aligned low-detail house: plastered or block boxes per floor, dark window quads, zinc or slab roof."""
    rng = rng or random.Random(seed_of(name))
    mb.set(node=node, lm=lm, dens=dens)
    z = base
    gmin = min(terrain_h(x, d) for x in (x0, x0 + w) for d in (d0, d0 + dp))
    if base - gmin > 0.05:
        mb.set(mat="bloque", col=(0.78, 0.76, 0.74))
        mb.box((x0 + 0.03, d0 + 0.03, gmin - 0.8), (x0 + w - 0.03, d0 + dp - 0.03, base), faces="xXyY", one_chart=True, uvs=matlib.uvs("bloque"))
    for fi, (h, mat, col) in enumerate(floors):
        mb.set(mat=mat, col=col)
        s = matlib.uvs(mat)
        mb.box((x0, d0, z), (x0 + w, d0 + dp, z + h), faces="xXyY", one_chart=True, uvs=s)
        # slab edge band
        mb.set(mat="concreto", col=(0.85, 0.83, 0.8))
        bch = mb.box((x0 - 0.04, d0 - 0.04, z + h - 0.22), (x0 + w + 0.04, d0 + dp + 0.04, z + h), faces="xXyY", one_chart=True, uvs=matlib.uvs("concreto"))[0]
        e = 0.04; zt_ = z + h
        for (qa, qb, qc, qd) in (((x0 - e, d0 - e), (x0 + w + e, d0 - e), (x0 + w, d0), (x0, d0)), ((x0 + w + e, d0 - e), (x0 + w + e, d0 + dp + e), (x0 + w, d0 + dp), (x0 + w, d0)),
                                 ((x0 + w + e, d0 + dp + e), (x0 - e, d0 + dp + e), (x0, d0 + dp), (x0 + w, d0 + dp)), ((x0 - e, d0 + dp + e), (x0 - e, d0 - e), (x0, d0), (x0, d0 + dp))):
            mb.quad((qa[0], qa[1], zt_), (qb[0], qb[1], zt_), (qc[0], qc[1], zt_), (qd[0], qd[1], zt_), chart=bch, st=[[0.3, 0.2]] * 4, uv=np.zeros((4, 2)))
        if wins:
            nolm0 = mb.nolm
            mb.set(mat="interior", col=(1, 1, 1), nolm=True)        # dark panes without a lightmap chart of their own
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
            mb.set(nolm=nolm0)
        z += h
    if roofkind == "zinc":
        mb.set(mat="zinc", col=(rng.uniform(0.8, 1.0),) * 3)
        sl = rng.uniform(0.06, 0.14); ov = 0.3
        s = matlib.uvs("zinc")
        mb.quad((x0 - ov, d0 - ov, z + 0.05), (x0 + w + ov, d0 - ov, z + 0.05), (x0 + w + ov, d0 + dp + ov, z + 0.05 + sl * dp), (x0 - ov, d0 + dp + ov, z + 0.05 + sl * dp), uvs=s)
        k = sl * dp / (dp + 2 * ov)
        za, zb = z + 0.045 + k * ov, z + 0.045 + k * (dp + ov)          # underside of the sheet above the front / back wall
        mb.set(mat=mat, col=col)
        sw = matlib.uvs(mat); ch = mb.new_chart()
        cc = np.array([x0 + w / 2, d0 + dp / 2, z])
        for (pa, pb, ha, hb_, s0) in (((x0 + w, d0 + dp), (x0, d0 + dp), zb, zb, 0.0), ((x0, d0 + dp), (x0, d0), zb, za, w + 0.1), ((x0 + w, d0), (x0 + w, d0 + dp), za, zb, w + dp + 0.2),
                                      ((x0, d0), (x0 + w, d0), za, za, w + 2 * dp + 0.3)):
            L_ = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            q = [(pa[0], pa[1], z), (pb[0], pb[1], z), (pb[0], pb[1], hb_), (pa[0], pa[1], ha)]
            mid = np.array([(pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, z])
            SD.fquad(mb, *q, mid + (mid - cc) * 4, chart=ch, st=[[s0, 0], [s0 + L_, 0], [s0 + L_, hb_ - z], [s0, ha - z]], uvs=sw)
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
            meta.lights.append(dict(name="farol", type="spot", p=[round(lp[0], 3), round(lp[2] - 0.1, 3), round(-lp[1], 3)], color=[1.0, 0.72, 0.38], intensity=9.0, range=14.0, baked=True, cone_deg=150.0,
                                    note="sodium street lamp just turning on, shining down; emissive mesh material 'luz_poste'"))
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

    def shoe_cable(off):
        P1 = tops["poste_luz"]["low"] + V(0, 0, off)
        # choose the far anchor on the left facade so that the straight line passes over (zx, zd)
        t = (zx - P1[0]) / (-FACADE - P1[0])
        dl = P1[1] + (zd - P1[1]) / t
        P2 = V(-FACADE - 0.3, dl, 5.9)
        c = catenary(P1, P2, 0.4, 14)
        o = np.argsort(c[:, 0])
        return c, float(np.interp(zx, c[o, 0], c[o, 2]))
    # hang it so that the pair of sneakers (0.43 m below the cable) ends up at the landmark height
    (_, h0), (_, h1) = shoe_cable(0.0), shoe_cable(1.0)
    cab, _ = shoe_cable((zh + 0.43 - h0) / (h1 - h0))
    mb.set(node="cables")
    mb.tube(cab, 0.012, n=3, smooth=False)
    # height of that cable above the landmark
    k = np.argmin(np.abs(cab[:, 0] - zx))
    meta.anchors["zapatos_cable_pt"] = cab[k]
    meta.anchors["zapatos_cable"] = cab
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
def backdrop(mb, meta):
    """The far view past the lookout (see backdrop.py): two unlit textures on a spherical shell centred on the pitcher camera.
    backdrop_fondo = the whole ring at low resolution with a skirt closing the view downward,
    backdrop_valle = the window straight ahead at high resolution, half a metre in front of the ring."""
    import backdrop as BK
    C, R = BK.CAMB, BK.R_SHELL

    def shell(az, el, r):
        a, e = np.radians(az), np.radians(el)
        return C + r * np.stack([-np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], -1)

    def grid(azs, els, V, r, hole=None, vclamp=True):
        A, E = np.meshgrid(np.array(azs, float), np.array(els, float), indexing="ij")
        P = shell(A, E, r).reshape(-1, 3)
        u = (A - V["az"][0]) / (V["az"][1] - V["az"][0]); v = np.clip((E - V["el"][0]) / (V["el"][1] - V["el"][0]), 0, 1)
        UV = np.stack([u, v], -1).reshape(-1, 2)
        na, ne = len(azs), len(els)
        tris = []
        for i in range(na - 1):
            for j in range(ne - 1):
                if hole and azs[i] >= hole[0] and azs[i + 1] <= hole[1] and els[j] >= hole[2] and els[j + 1] <= hole[3]:
                    continue
                a0 = i * ne + j; a1 = (i + 1) * ne + j
                tris += [[a0, a1, a1 + 1], [a0, a1 + 1, a0 + 1]]
        return P, np.array(tris), UV

    old = (mb.node, mb.mat, mb.nolm, mb.col)
    mb.set(node="backdrop", mat="backdrop_fondo", col=(1, 1, 1), nolm=True)
    V = BK.WIDE
    azs = [float(a) for a in np.arange(-180.0, 180.01, 3.0)]
    els = [-42.0, -16.0, -14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 7.5, V["el"][1]]
    P, T, UV = grid(azs, els, V, R, hole=(-21.0, 21.0, -4.0, 7.5))
    mb.raw(P, T, UV=UV, chart=None)
    mb.set(mat="backdrop_valle")
    V = BK.HERO
    azs = [float(a) for a in np.arange(V["az"][0], V["az"][1] + 0.01, 1.0)]
    els = [float(e) for e in np.arange(V["el"][0], V["el"][1] + 0.01, 0.75)]
    P, T, UV = grid(azs, els, V, R - 0.5)
    mb.raw(P, T, UV=UV, chart=None)
    mb.set(node=old[0], mat=old[1], nolm=old[2], col=old[3])
    g = lambda v: [round(float(v[0]), 3), round(float(v[2]), 3), round(float(-v[1]), 3)]
    meta.backdrop = dict(
        center=g(C), radius=R, unlit=True, fog=False,
        meshes=dict(backdrop_fondo=dict(az_deg=list(BK.WIDE["az"]), el_deg=[-42.0, BK.WIDE["el"][1]], origin=g(C + np.array([0.0, -140.0, 0.0]))),
                    backdrop_valle=dict(az_deg=list(BK.HERO["az"]), el_deg=list(BK.HERO["el"]), origin=g(C + np.array([0.0, -100.0, 0.0])))),
        angles="az 0 = +Z seen from the pitcher camera, positive toward -X; el = elevation",
        note="Unlit shell around the pitcher camera. The textures hold scene radiance (sRGB) consistent with sky.hdr and already contain the "
             "aerial perspective of the valley, so draw them without scene fog (extras.fog = false), without shadows, tone mapped like the sky. "
             "Alpha blended, no depth write; node origins are placed so that three.js sorts fondo before valle and both before everything else.")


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
            def nb(j, adj):
                if j < 0 or j >= len(lots) or not adj or lots[j].get("yard"):
                    return (0.0, 0.0, 0.0)
                return (LY.lot_height(lots[j]), lots[j].get("setback", 0.0), lots[j].get("depth", 7.5))
            hL = nb(i - 1, i > 0 and abs(lots[i - 1]["d1"] - L["d0"]) < 0.3)
            hR = nb(i + 1, i + 1 < len(lots) and abs(lots[i + 1]["d0"] - L["d1"]) < 0.3)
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
    infos[Lc["name"]] = house(mb, Lc, meta, Mc)
    infos[Lc["name"]]["M"] = Mc
    far_houses(mb, meta, esc)
    poles_and_cables(mb, meta)
    stage_car.build_car(mb, meta)
    backdrop(mb, meta)
    finish_meta(mb, meta, infos, pb, esc)
    # last: signs, sneakers, plants (appended after everything else; they add no lightmap charts)
    if os.environ.get("STAGE_NO_LIFE") != "1":
        stage_life.build_life(mb, meta, infos, pb)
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
        meta.lights.append(dict(name="bombillo_bodega", type="point", p=[round(b[0], 3), round(b[2], 3), round(-b[1], 3)], color=[1.0, 0.62, 0.28], intensity=2.2, range=7.0,
                                baked=True, note="bare incandescent bulb inside the bodega; emissive mesh material 'luz_bombillo'"))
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
