"""Hero prop toolkit: explicit-normal mesh builder with texture charts, atlas packing, UV-space rasteriser,
AO bake (Cycles) and GLB output."""
import math, os
import numpy as np
import cv2
from meshkit import Chart, unit
import lmpack, glbio
from common import *


class Prop:
    """Single-material mesh with explicit vertex normals.  Blender space (Z up)."""

    def __init__(self, name):
        self.name = name
        self.P, self.N, self.T, self.CH, self.ST, self.AUX = [], [], [], [], [], []
        self.charts = []
        self.n = 0
        self.lm = 0
        self.groups = {("prop", name, 0): self}
        self.UV = None

    # ------------------------------------------------------------ low level
    def new_chart(self, dens=1.0, name=""):
        c = Chart(len(self.charts), 0, dens, name)
        self.charts.append(c)
        return c.id

    def add(self, P, N, tris, chart, ST, reg=True, aux=None):
        P = np.asarray(P, float).reshape(-1, 3); N = np.asarray(N, float).reshape(-1, 3)
        ST = np.asarray(ST, float).reshape(-1, 2)
        k = len(P)
        if reg:
            c = self.charts[chart]
            c.smin = min(c.smin, ST[:, 0].min()); c.smax = max(c.smax, ST[:, 0].max())
            c.tmin = min(c.tmin, ST[:, 1].min()); c.tmax = max(c.tmax, ST[:, 1].max())
        self.P.append(P); self.N.append(N); self.ST.append(ST)
        self.CH.append(np.full(k, chart, np.int64))
        self.AUX.append(np.zeros((k, 4)) if aux is None else np.asarray(aux, float).reshape(k, -1))
        self.T.append(np.asarray(tris, np.int64).reshape(-1, 3) + self.n)
        self.n += k
        return self.n - k

    def arrays(self):
        P = np.concatenate(self.P); k = len(P)
        return (P, np.zeros((k, 2)), np.ones((k, 4)), np.concatenate(self.CH), np.concatenate(self.ST), np.zeros(k, bool), np.concatenate(self.T))

    def final(self):
        N = np.concatenate(self.N)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        return np.concatenate(self.P), N, np.concatenate(self.T)

    def pack(self, size=1024, pad=3):
        uv, info = lmpack.pack(self, size, pad=pad, dmax=40000.0, verbose=False)
        self.UV = uv[("prop", self.name, 0)]
        self.size = size; self.pad = pad
        return info[0]

    # ------------------------------------------------------------ primitives
    def quad(self, p, n, chart=None, st=None, dens=1.0, name=""):
        p = np.asarray(p, float)
        if chart is None:
            chart = self.new_chart(dens, name)
        if st is None:
            e1 = p[1] - p[0]; L1 = np.linalg.norm(e1); u1 = e1 / L1
            e2 = p[3] - p[0]; v1 = unit(e2 - u1 * (e2 @ u1))
            st = [[(q - p[0]) @ u1, (q - p[0]) @ v1] for q in p]
        n = np.asarray(n, float)
        self.add(p, np.tile(n, (4, 1)) if n.ndim == 1 else n, [[0, 1, 2], [0, 2, 3]], chart, st)
        return chart

    def cbox(self, lo, hi, c=0.002, faces="xXyYzZ", dens=1.0, name="", dens_face=None):
        """Chamfered box with face-weighted normals (reads as rounded edges). Returns {face letter: chart id}."""
        lo = np.asarray(lo, float); hi = np.asarray(hi, float)
        c = min(c, 0.49 * float((hi - lo).min()))
        fdef = {"x": (0, -1), "X": (0, 1), "y": (1, -1), "Y": (1, 1), "z": (2, -1), "Z": (2, 1)}
        st_axes = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
        out = {}; fv = {}

        def corner(axis, sgn, sb, sc):
            """Vertex of face (axis, sgn) at the corner (sb, sc) of its two in-plane axes."""
            b, cc = st_axes[axis]
            p = np.zeros(3)
            p[axis] = hi[axis] if sgn > 0 else lo[axis]
            p[b] = (hi[b] - c) if sb > 0 else (lo[b] + c)
            p[cc] = (hi[cc] - c) if sc > 0 else (lo[cc] + c)
            return p
        for f in faces:
            a, sg = fdef[f]
            b, cc = st_axes[a]
            n = np.zeros(3); n[a] = sg
            pts = [corner(a, sg, -1, -1), corner(a, sg, 1, -1), corner(a, sg, 1, 1), corner(a, sg, -1, 1)]
            st = [[p[b] - lo[b], p[cc] - lo[cc]] for p in pts]
            g = np.cross(pts[1] - pts[0], pts[3] - pts[0])
            tr = [[0, 1, 2], [0, 2, 3]] if g @ n > 0 else [[0, 2, 1], [0, 3, 2]]
            ch = self.new_chart((dens_face or {}).get(f, dens), f"{name}:{f}")
            self.add(pts, np.tile(n, (4, 1)), tr, ch, st)
            out[f] = ch
            fv[f] = (a, sg, ch, lo[b], lo[cc], b, cc, n)
        if c <= 1e-7:
            return out
        fl = list(fv.keys())
        # edges
        for i in range(len(fl)):
            for j in range(i + 1, len(fl)):
                a1, s1, ch1, lb, lc, b1, c1, n1 = fv[fl[i]]; a2, s2, ch2, _, _, _, _, n2 = fv[fl[j]]
                if a1 == a2:
                    continue
                a3 = 3 - a1 - a2
                pts = []; nr = []; st = []
                for s3 in (-1, 1):
                    pa = np.zeros(3); pa[a1] = hi[a1] if s1 > 0 else lo[a1]; pa[a2] = (hi[a2] - c) if s2 > 0 else (lo[a2] + c); pa[a3] = (hi[a3] - c) if s3 > 0 else (lo[a3] + c)
                    pb = np.zeros(3); pb[a2] = hi[a2] if s2 > 0 else lo[a2]; pb[a1] = (hi[a1] - c) if s1 > 0 else (lo[a1] + c); pb[a3] = pa[a3]
                    pts += [pa, pb]; nr += [n1, n2]
                    sta = [pa[b1] - lb, pa[c1] - lc]
                    st += [sta, sta]
                # order: pa(-), pb(-), pb(+), pa(+)
                q = [pts[0], pts[1], pts[3], pts[2]]; qn = [nr[0], nr[1], nr[3], nr[2]]; qs = [st[0], st[1], st[3], st[2]]
                g = np.cross(q[1] - q[0], q[3] - q[0])
                tr = [[0, 1, 2], [0, 2, 3]] if g @ (n1 + n2) > 0 else [[0, 2, 1], [0, 3, 2]]
                self.add(q, qn, tr, ch1, qs, reg=False)
        # corners
        for i in range(len(fl)):
            for j in range(i + 1, len(fl)):
                for k in range(j + 1, len(fl)):
                    F = [fv[fl[i]], fv[fl[j]], fv[fl[k]]]
                    if len({F[0][0], F[1][0], F[2][0]}) < 3:
                        continue
                    sg = {f[0]: f[1] for f in F}
                    pts = []
                    for f in F:
                        p = np.zeros(3)
                        for ax in range(3):
                            if ax == f[0]:
                                p[ax] = hi[ax] if sg[ax] > 0 else lo[ax]
                            else:
                                p[ax] = (hi[ax] - c) if sg[ax] > 0 else (lo[ax] + c)
                        pts.append(p)
                    f0 = F[0]
                    st0 = [pts[0][f0[5]] - f0[3], pts[0][f0[6]] - f0[4]]
                    g = np.cross(pts[1] - pts[0], pts[2] - pts[0])
                    nsum = F[0][7] + F[1][7] + F[2][7]
                    tr = [[0, 1, 2]] if g @ nsum > 0 else [[0, 2, 1]]
                    self.add(pts, [F[0][7], F[1][7], F[2][7]], tr, f0[2], [st0] * 3, reg=False)
        return out

    def revolve(self, prof, n=24, dens=1.0, name="", flip=False, cap0=False, cap1=False, split=None, u_tile=1):
        """Surface of revolution about Z.  prof: list of (r, z).  One chart: s = angle * mean radius, t = arc length.
        split: optional list of profile indices where the chart is cut (new chart starts there)."""
        prof = np.asarray(prof, float)
        m = len(prof)
        seg = np.linalg.norm(np.diff(prof, axis=0), axis=1)
        arc = np.concatenate([[0], np.cumsum(seg)])
        # profile normals (pointing outward for increasing arc going "down the outside")
        tng = np.gradient(prof, axis=0)
        tng = tng / np.maximum(np.linalg.norm(tng, axis=1, keepdims=True), 1e-12)
        nr, nz = tng[:, 1], -tng[:, 0]
        if flip:
            nr, nz = -nr, -nz
        ang = np.linspace(0, 2 * np.pi, n + 1)
        rm = float(np.max(prof[:, 0]))
        cuts = [0] + sorted(split or []) + [m - 1]
        charts = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            ch = self.new_chart(dens, f"{name}:{a}")
            charts.append(ch)
            idx = np.arange(a, b + 1)
            P = []; N = []; ST = []
            for i in idx:
                r, z = prof[i]
                P.append(np.stack([r * np.cos(ang), r * np.sin(ang), np.full(n + 1, z)], 1))
                N.append(np.stack([nr[i] * np.cos(ang), nr[i] * np.sin(ang), np.full(n + 1, nz[i])], 1))
                ST.append(np.stack([ang * rm, np.full(n + 1, arc[i] - arc[a])], 1))
            P = np.concatenate(P); N = np.concatenate(N); ST = np.concatenate(ST)
            T = []
            for k in range(len(idx) - 1):
                for j in range(n):
                    p0 = k * (n + 1) + j; p1 = p0 + 1; p2 = p0 + n + 2; p3 = p0 + n + 1
                    T += [[p0, p1, p2], [p0, p2, p3]] if not flip else [[p0, p2, p1], [p0, p3, p2]]
            # make sure the winding agrees with the normals
            T = np.asarray(T)
            g = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
            if np.sum(np.einsum("ij,ij->i", g, N[T[:, 0]])) < 0:
                T = T[:, [0, 2, 1]]
            self.add(P, N, T, ch, ST)
        return charts

    def disc(self, r, z, n=24, up=True, dens=1.0, name="", r_in=0.0):
        ch = self.new_chart(dens, name)
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([r * np.cos(ang), r * np.sin(ang), np.full(n, z)], 1)
        P = np.concatenate([[[0, 0, z]], ring])
        nz = 1.0 if up else -1.0
        ST = np.concatenate([[[r, r]], np.stack([r + r * np.cos(ang), r + r * np.sin(ang)], 1)])
        T = [[0, 1 + i, 1 + (i + 1) % n] if up else [0, 1 + (i + 1) % n, 1 + i] for i in range(n)]
        self.add(P, np.tile([0, 0, nz], (n + 1, 1)), T, ch, ST)
        return ch


# ====================================================================================================
def tangents(P, N, UV, T):
    """Per-vertex tangents (xyz, w) for v-up UVs (Blender / OpenGL normal map convention)."""
    P = np.asarray(P, float); UV = np.asarray(UV, float)
    tan = np.zeros_like(P); bit = np.zeros_like(P)
    p0, p1, p2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    u0, u1, u2 = UV[T[:, 0]], UV[T[:, 1]], UV[T[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = u1 - u0, u2 - u0
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det = np.where(np.abs(det) < 1e-20, 1e-20, det)
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det[:, None]
    b = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det[:, None]
    for k in range(3):
        np.add.at(tan, T[:, k], t); np.add.at(bit, T[:, k], b)
    tan = tan - N * np.einsum("ij,ij->i", tan, N)[:, None]
    ln = np.linalg.norm(tan, axis=1, keepdims=True)
    bad = ln[:, 0] < 1e-12
    tan = tan / np.maximum(ln, 1e-12)
    if bad.any():
        alt = np.cross(N[bad], [0, 0, 1.0]); alt2 = np.cross(N[bad], [1.0, 0, 0])
        alt = np.where(np.linalg.norm(alt, axis=1, keepdims=True) > 1e-6, alt, alt2)
        tan[bad] = alt / np.linalg.norm(alt, axis=1, keepdims=True)
    w = np.where(np.einsum("ij,ij->i", np.cross(N, tan), bit) < 0, -1.0, 1.0)
    return np.concatenate([tan, w[:, None]], 1)


def raster(UV, T, attrs, size, tri_ids=None):
    """Rasterise per-vertex attributes into UV space (v-up UVs; image row 0 = top).
    attrs: {name: (n, k) array}.  Returns ({name: (size, size, k) float32}, mask, tri index map)."""
    UV = np.asarray(UV, float)
    X = UV[:, 0] * size - 0.5
    Y = (1.0 - UV[:, 1]) * size - 0.5
    out = {k: np.zeros((size, size, np.asarray(v).reshape(len(UV), -1).shape[1]), np.float32) for k, v in attrs.items()}
    A = {k: np.asarray(v, float).reshape(len(UV), -1) for k, v in attrs.items()}
    mask = np.zeros((size, size), bool)
    tid = np.full((size, size), -1, np.int32)
    for ti, (a, b, c) in enumerate(np.asarray(T)):
        xa, ya, xb, yb, xc, yc = X[a], Y[a], X[b], Y[b], X[c], Y[c]
        det = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if abs(det) < 1e-12:
            continue
        x0 = max(int(math.floor(min(xa, xb, xc))) - 1, 0); x1 = min(int(math.ceil(max(xa, xb, xc))) + 1, size - 1)
        y0 = max(int(math.floor(min(ya, yb, yc))) - 1, 0); y1 = min(int(math.ceil(max(ya, yb, yc))) + 1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        l0 = ((yb - yc) * (gx - xc) + (xc - xb) * (gy - yc)) / det
        l1 = ((yc - ya) * (gx - xc) + (xa - xc) * (gy - yc)) / det
        l2 = 1 - l0 - l1
        e = 0.6 / max(1.0, math.sqrt(abs(det)))          # slightly conservative coverage
        ins = (l0 >= -e) & (l1 >= -e) & (l2 >= -e)
        if not ins.any():
            continue
        yy, xx = gy[ins], gx[ins]
        new = ~mask[yy, xx] | ((l0[ins] >= 0) & (l1[ins] >= 0) & (l2[ins] >= 0))
        yy, xx = yy[new], xx[new]
        w0, w1, w2 = l0[ins][new], l1[ins][new], l2[ins][new]
        for k in A:
            out[k][yy, xx] = (A[k][a][None] * w0[:, None] + A[k][b][None] * w1[:, None] + A[k][c][None] * w2[:, None])
        mask[yy, xx] = True
        tid[yy, xx] = ti if tri_ids is None else tri_ids[ti]
    return out, mask, tid


def dilate(img, mask, px=8):
    """Fill pixels outside mask with the nearest covered pixel (edge padding)."""
    from scipy import ndimage
    d, idx = ndimage.distance_transform_edt(~mask, return_indices=True)
    out = img[idx[0], idx[1]]
    if px is not None:
        far = d > px
        if img.ndim == 3:
            out = np.where(far[:, :, None], img, out)
        else:
            out = np.where(far, img, out)
    return out


def bake_ao(P, T, UV, size=1024, samples=48, distance=0.25, margin=6, extra=None):
    """Ambient occlusion baked with Cycles into the prop's UV layout. Returns (size, size) float32 (row 0 = top)."""
    import bpy, bl
    sc = bl.reset()
    bl.cycles(sc, samples=samples, denoise=False, threads=3)
    sc.cycles.use_adaptive_sampling = False
    w = bpy.data.worlds.new("w"); sc.world = w
    try:
        w.light_settings.distance = distance
    except Exception:
        pass
    mat = bpy.data.materials.new("bake"); mat.use_nodes = True
    nt = mat.node_tree
    img = bpy.data.images.new("ao", size, size, alpha=False, float_buffer=True)
    node = nt.nodes.new("ShaderNodeTexImage"); node.image = img
    nt.nodes.active = node
    ob = bl.mesh_object("prop", P, T, UV=UV, mat=mat, smooth=False)
    for e in (extra or []):
        bl.mesh_object("occluder", e[0], e[1], mat=mat, smooth=False)
    bpy.context.view_layer.objects.active = ob
    for o in sc.objects:
        o.select_set(o is ob)
    sc.render.bake.margin = margin
    sc.render.bake.use_clear = True
    bpy.ops.object.bake(type="AO")
    a = np.empty(size * size * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(size, size, 4)[::-1, :, 0].copy()


def write_glb(path, meshes, generator="chapitas props pipeline"):
    """meshes: list of dicts name, P, N, T, UV, mat (matlib-style dict with absolute texture paths), mat_name, TAN (optional), extras."""
    g = glbio.GLB(generator)
    stats = {}
    for m in meshes:
        mi = g.material(m["mat_name"], m["mat"])
        g.add_mesh(m["name"], m["P"], m["T"], N=m["N"], UV=m["UV"], material=mi, TAN=m.get("TAN"), extras=m.get("extras"), quant_normals=False)
        Pg = np.stack([m["P"][:, 0], m["P"][:, 2], -m["P"][:, 1]], 1)
        stats[m["name"]] = dict(tris=int(len(m["T"])), verts=int(len(m["P"])), bbox=[[round(float(x), 4) for x in Pg.min(0)], [round(float(x), 4) for x in Pg.max(0)]])
    tmp = path + ".tmp"
    size = g.save(tmp)
    os.replace(tmp, path)
    return size, stats
