"""Tiny numpy mesh assembly kit.

Everything is authored directly in Blender space (x lateral, y = d down the street, z = h up) and
accumulated into groups keyed by (node name, material name, lightmap atlas index).

Every vertex carries:
    P    position
    UV   texture coordinate (v up convention; the GLB writer flips v)
    COL  linear RGBA tint (COLOR_0)
    chart id + chart-local (s, t) in metres  -> lightmap UV after packing (TEXCOORD_1)

Lightmap charts are created explicitly by the primitives (one per planar wall / strip / shell) so that the
packer never has to rediscover them.  Thin geometry (bars, cables, rebar...) can "borrow" a point of an
existing chart instead of owning texels.
"""
import math
import numpy as np


def V(*a):
    return np.array(a, dtype=np.float64)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class Chart:
    __slots__ = ("id", "lm", "dens", "smin", "smax", "tmin", "tmax", "x", "y", "w", "h", "rot", "scale", "name", "fixed_px")

    def __init__(self, cid, lm, dens, name=""):
        self.id, self.lm, self.dens, self.name = cid, lm, dens, name
        self.smin = self.tmin = 1e30
        self.smax = self.tmax = -1e30
        self.x = self.y = self.w = self.h = 0
        self.rot = False
        self.scale = 1.0
        self.fixed_px = None


class Group:
    def __init__(self, node, mat, lm):
        self.node, self.mat, self.lm = node, mat, lm
        self.P, self.UV, self.COL, self.CH, self.ST, self.BORROW = [], [], [], [], [], []
        self.T = []
        self.n = 0
        self.extras = {}

    def add(self, P, UV, COL, chart, ST, tris, borrow=False):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        k = len(P)
        UV = np.zeros((k, 2)) if UV is None else np.asarray(UV, dtype=np.float64).reshape(-1, 2)
        COL = np.asarray(COL, dtype=np.float64)
        if COL.ndim == 1:
            COL = np.tile(COL if len(COL) == 4 else np.append(COL, 1.0), (k, 1))
        elif COL.shape[1] == 3:
            COL = np.concatenate([COL, np.ones((k, 1))], axis=1)
        ST = np.zeros((k, 2)) if ST is None else np.asarray(ST, dtype=np.float64).reshape(-1, 2)
        self.P.append(P); self.UV.append(UV); self.COL.append(COL); self.ST.append(ST)
        self.CH.append(np.full(k, -1 if chart is None else chart, dtype=np.int64))
        self.BORROW.append(np.full(k, borrow, dtype=bool))
        self.T.append(np.asarray(tris, dtype=np.int64).reshape(-1, 3) + self.n)
        self.n += k

    def arrays(self):
        if not self.P:
            z = np.zeros
            return z((0, 3)), z((0, 2)), z((0, 4)), z(0, np.int64), z((0, 2)), z(0, bool), z((0, 3), np.int64)
        return (np.concatenate(self.P), np.concatenate(self.UV), np.concatenate(self.COL), np.concatenate(self.CH),
                np.concatenate(self.ST), np.concatenate(self.BORROW), np.concatenate(self.T))


class MB:
    """Mesh builder with a current (node, material, lm, colour) state."""

    def __init__(self):
        self.groups = {}
        self.charts = []
        self.node = "stage"
        self.mat = "default"
        self.lm = 0
        self.col = np.array([1.0, 1, 1, 1])
        self.dens = 1.0
        self.uvs = 1.0          # texture tiles per metre for the current material
        self.uvo = np.zeros(2)
        self.xf = None          # optional 4x4 transform applied to positions
        self.cur_chart = None
        self.nolm = False

    # ---------------------------------------------------------------- state
    def set(self, node=None, mat=None, lm=None, col=None, dens=None, uvs=None, nolm=None):
        if node is not None: self.node = node
        if mat is not None: self.mat = mat
        if lm is not None: self.lm = lm
        if col is not None:
            c = np.asarray(col, dtype=np.float64)
            self.col = c if len(c) == 4 else np.append(c, 1.0)
        if dens is not None: self.dens = dens
        if uvs is not None: self.uvs = uvs
        if nolm is not None: self.nolm = nolm
        return self

    def g(self):
        lm = -1 if self.nolm else self.lm
        k = (self.node, self.mat, lm)
        if k not in self.groups:
            self.groups[k] = Group(self.node, self.mat, lm)
        return self.groups[k]

    def new_chart(self, dens=None, name=""):
        if self.nolm:
            return None
        c = Chart(len(self.charts), self.lm, self.dens if dens is None else dens, name)
        self.charts.append(c)
        return c.id

    def _reg(self, chart, ST, borrow=False):
        if chart is None or borrow:
            return
        c = self.charts[chart]
        ST = np.asarray(ST).reshape(-1, 2)
        c.smin = min(c.smin, ST[:, 0].min()); c.smax = max(c.smax, ST[:, 0].max())
        c.tmin = min(c.tmin, ST[:, 1].min()); c.tmax = max(c.tmax, ST[:, 1].max())

    def _xf(self, P):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        if self.xf is not None:
            P = P @ self.xf[:3, :3].T + self.xf[:3, 3]
        return P

    def raw(self, P, tris, UV=None, ST=None, chart="new", col=None, borrow=False):
        """Add raw geometry. chart: 'new' -> a fresh chart using ST (or UV if ST is None), int -> existing, None -> no lightmap."""
        P = self._xf(P)
        if chart == "new":
            chart = self.new_chart()
        if self.nolm:
            chart = None
        if ST is None:
            ST = UV if UV is not None else np.zeros((len(P), 2))
        self._reg(chart, ST, borrow)
        self.g().add(P, UV, self.col if col is None else col, chart, ST, tris, borrow)
        return chart

    # ---------------------------------------------------------------- primitives
    def quad(self, p0, p1, p2, p3, chart="new", st=None, uv=None, col=None, uvs=None, uvo=None, flip=False):
        """Planar quad p0..p3 (counter clockwise seen from the front). UVs follow the edge p0->p1 (u) and p0->p3 (v) in metres * uvs."""
        P = np.array([p0, p1, p2, p3], dtype=np.float64)
        e1, e2 = P[1] - P[0], P[3] - P[0]
        L1, L2 = np.linalg.norm(e1), np.linalg.norm(e2)
        if st is None:
            # chart-local metres, using true lengths (handles non-rectangular quads approximately)
            u1 = e1 / max(L1, 1e-9)
            vv = e2 - u1 * (e2 @ u1)
            v1 = vv / max(np.linalg.norm(vv), 1e-9)
            st = np.array([[(p - P[0]) @ u1, (p - P[0]) @ v1] for p in P])
        if uv is None:
            s = self.uvs if uvs is None else uvs
            o = self.uvo if uvo is None else np.asarray(uvo)
            uv = np.asarray(st) * s + o
        tris = [[0, 1, 2], [0, 2, 3]] if not flip else [[0, 2, 1], [0, 3, 2]]
        return self.raw(P, tris, uv, st, chart, col)

    def rect(self, origin, eu, ev, w, h, **kw):
        """Rectangle from origin spanning w along unit eu and h along unit ev; front face normal = eu x ev."""
        o = np.asarray(origin, dtype=np.float64); eu = np.asarray(eu, dtype=np.float64); ev = np.asarray(ev, dtype=np.float64)
        return self.quad(o, o + eu * w, o + eu * w + ev * h, o + ev * h, **kw)

    def box(self, lo, hi, faces="xXyYzZ", one_chart=False, uvs=None, col=None, chart=None):
        """Axis aligned box. faces: which sides to emit (x = -X side, X = +X side, ...). Each side is its own chart
        unless one_chart (then sides are unrolled next to each other)."""
        x0, y0, z0 = lo; x1, y1, z1 = hi
        ch = self.new_chart() if (one_chart and chart is None) else chart
        off = 0.0
        out = []
        defs = {
            "x": ((x0, y1, z0), (0, -1, 0), (0, 0, 1), y1 - y0, z1 - z0),
            "X": ((x1, y0, z0), (0, 1, 0), (0, 0, 1), y1 - y0, z1 - z0),
            "y": ((x0, y0, z0), (1, 0, 0), (0, 0, 1), x1 - x0, z1 - z0),
            "Y": ((x1, y1, z0), (-1, 0, 0), (0, 0, 1), x1 - x0, z1 - z0),
            "z": ((x0, y1, z0), (1, 0, 0), (0, -1, 0), x1 - x0, y1 - y0),
            "Z": ((x0, y0, z1), (1, 0, 0), (0, 1, 0), x1 - x0, y1 - y0),
        }
        for f in faces:
            o, eu, ev, w, h = defs[f]
            if w <= 1e-6 or h <= 1e-6:
                continue
            o = np.array(o, float); eu = np.array(eu, float); ev = np.array(ev, float)
            P = [o, o + eu * w, o + eu * w + ev * h, o + ev * h]
            # world aligned texture uv so that neighbouring boxes tile continuously
            s = self.uvs if uvs is None else uvs
            if f in "zZ":
                uv = [[p[0] * s, p[1] * s] for p in P]
            elif f in "xX":
                uv = [[p[1] * s * (1 if f == "X" else -1), p[2] * s] for p in P]
            else:
                uv = [[p[0] * s * (1 if f == "y" else -1), p[2] * s] for p in P]
            if ch is not None:
                st = [[off, 0], [off + w, 0], [off + w, h], [off, h]]
                off += w + 0.06
                out.append(self.quad(*P, chart=ch, st=st, uv=uv, col=col))
            else:
                out.append(self.quad(*P, uv=uv, col=col))
        return out

    def obox(self, c, half, rotz=0.0, **kw):
        """Box centred at c with half sizes, rotated about Z (uses a temporary transform)."""
        old = self.xf
        M = np.eye(4)
        cz, sz = math.cos(rotz), math.sin(rotz)
        M[:3, :3] = [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]
        M[:3, 3] = c
        self.xf = M if old is None else old @ M
        r = self.box((-half[0], -half[1], -half[2]), (half[0], half[1], half[2]), **kw)
        self.xf = old
        return r

    def cyl(self, p0, p1, r0, r1=None, n=12, caps=(True, True), smooth=True, uvs=None, col=None, chart="new", u_wrap=None):
        """Cylinder / cone frustum from p0 to p1. One chart (unrolled side); caps are added to the same chart beside it."""
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
        r1 = r0 if r1 is None else r1
        ax = p1 - p0; L = np.linalg.norm(ax); az = ax / L
        t = np.array([1.0, 0, 0]) if abs(az[0]) < 0.9 else np.array([0, 1.0, 0])
        ex = unit(np.cross(az, t)); ey = np.cross(az, ex)
        s = self.uvs if uvs is None else uvs
        ang = np.linspace(0, 2 * np.pi, n + 1)
        ring = np.cos(ang)[:, None] * ex + np.sin(ang)[:, None] * ey
        P = np.concatenate([p0 + ring * r0, p1 + ring * r1])
        circ = 2 * np.pi * max(r0, r1)
        uw = circ * s if u_wrap is None else u_wrap
        UV = np.concatenate([np.stack([ang / (2 * np.pi) * uw, np.zeros(n + 1)], 1), np.stack([ang / (2 * np.pi) * uw, np.full(n + 1, L * s)], 1)])
        ST = np.concatenate([np.stack([ang / (2 * np.pi) * circ, np.zeros(n + 1)], 1), np.stack([ang / (2 * np.pi) * circ, np.full(n + 1, L)], 1)])
        tris = []
        for i in range(n):
            a, b, c, d = i, i + 1, n + 1 + i + 1, n + 1 + i
            tris += [[a, b, c], [a, c, d]]
        if chart == "new":
            chart = self.new_chart()
        if not smooth:
            # unshare vertices per face
            Pn, UVn, STn, tn = [], [], [], []
            for i in range(n):
                idx = [i, i + 1, n + 1 + i + 1, n + 1 + i]
                b = len(Pn)
                Pn += [P[j] for j in idx]; UVn += [UV[j] for j in idx]; STn += [ST[j] for j in idx]
                tn += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
            self.raw(Pn, tn, UVn, STn, chart, col)
        else:
            self.raw(P, tris, UV, ST, chart, col)
        for k, (cap, pc, rr, sgn) in enumerate(((caps[0], p0, r0, -1), (caps[1], p1, r1, 1))):
            if not cap or rr <= 1e-6:
                continue
            Pc = np.concatenate([[pc], pc + ring[:-1] * rr])
            cuv = np.concatenate([[[0, 0]], np.stack([np.cos(ang[:-1]), np.sin(ang[:-1])], 1) * rr])
            STc = cuv + [circ + 0.05 + rr + k * (2 * rr + 0.05), rr]
            tr = [[0, 1 + i, 1 + (i + 1) % n] if sgn > 0 else [0, 1 + (i + 1) % n, 1 + i] for i in range(n)]
            self.raw(Pc, tr, cuv * s, STc, chart, col)
        return chart

    def tube(self, pts, r, n=6, col=None, chart=None, st=(0, 0), caps=False, smooth=True):
        """Swept tube along a polyline (thin stuff: cables, bars). By default borrows one lightmap point."""
        pts = np.asarray(pts, float)
        m = len(pts)
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        P = []
        prev_ex = None
        for i in range(m):
            a = pts[min(i + 1, m - 1)] - pts[max(i - 1, 0)]
            a = unit(a)
            if prev_ex is None:
                t = np.array([0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
                ex = unit(np.cross(t, a))
            else:
                ex = unit(prev_ex - a * (prev_ex @ a))
            ey = np.cross(a, ex)
            prev_ex = ex
            rr = r[i] if hasattr(r, "__len__") else r
            P.append(pts[i] + (np.cos(ang)[:, None] * ex + np.sin(ang)[:, None] * ey) * rr)
        P = np.concatenate(P)
        tris = []
        for i in range(m - 1):
            for j in range(n):
                a, b = i * n + j, i * n + (j + 1) % n
                c, d = a + n, b + n
                tris += [[a, b, d], [a, d, c]]
        if caps:
            b0 = len(P)
            P = np.concatenate([P, [pts[0]], [pts[-1]]])
            for j in range(n):
                tris.append([b0, (j + 1) % n, j])
                tris.append([b0 + 1, (m - 1) * n + j, (m - 1) * n + (j + 1) % n])
        k = len(P)
        if not smooth:
            T = np.asarray(tris)
            P = P[T.reshape(-1)]
            tris = np.arange(len(P)).reshape(-1, 3)
            k = len(P)
        borrow = chart is not None
        ST = np.tile(np.asarray(st, float), (k, 1))
        P = self._xf(P)
        if self.nolm:
            chart = None
        self.g().add(P, np.zeros((k, 2)), self.col if col is None else col, chart, ST, tris, borrow)

    def bar(self, a, b, w, d=None, col=None, chart=None, st=(0, 0), up=None):
        """Rectangular bar from a to b with cross section w x d. Borrowed lightmap point if chart given."""
        a = np.asarray(a, float); b = np.asarray(b, float)
        d = w if d is None else d
        ax = unit(b - a)
        if up is None:
            up = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.95 else np.array([0, 1.0, 0])
        ex = unit(np.cross(ax, up)); ey = np.cross(ex, ax)
        P = []; tris = []
        cs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        corners = [a + ex * (cx * w / 2) + ey * (cy * d / 2) for cx, cy in cs] + [b + ex * (cx * w / 2) + ey * (cy * d / 2) for cx, cy in cs]
        for i in range(4):
            j = (i + 1) % 4
            base = len(P)
            P += [corners[i], corners[j], corners[4 + j], corners[4 + i]]
            tris += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
        base = len(P); P += [corners[3], corners[2], corners[1], corners[0]]; tris += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
        base = len(P); P += [corners[4], corners[5], corners[6], corners[7]]; tris += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
        k = len(P)
        borrow = chart is not None
        P = self._xf(P)
        if self.nolm:
            chart = None
        tris = [[t[0], t[2], t[1]] for t in tris]          # outward facing
        self.g().add(P, np.zeros((k, 2)), self.col if col is None else col, chart, np.tile(np.asarray(st, float), (k, 1)), tris, borrow)

    def mesh(self, P, tris, UV=None, col=None, chart="new", ST=None, dens=None):
        """Arbitrary mesh (e.g. an imported model). ST = lightmap parameterisation in metres (own chart)."""
        if chart == "new":
            chart = self.new_chart(dens=dens)
        return self.raw(P, tris, UV, ST, chart, col)

    # ---------------------------------------------------------------- queries
    def stats(self):
        tris = sum(sum(len(t) for t in g.T) for g in self.groups.values())
        verts = sum(g.n for g in self.groups.values())
        return dict(groups=len(self.groups), tris=tris, verts=verts, charts=len(self.charts))


def compute_normals(P, T):
    """Area weighted vertex normals (shared vertices -> smooth, unshared -> flat)."""
    N = np.zeros_like(P)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    l = np.linalg.norm(N, axis=1, keepdims=True)
    return N / np.maximum(l, 1e-20)
