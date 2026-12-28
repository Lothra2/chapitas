"""Small geometry helpers on top of lib/meshkit.MB used by the builders of La Parroquia (the same ones as the UCV stage)."""
import math
from contextlib import contextmanager
import numpy as np

TAU = 2 * math.pi


def rgb(h, k=1.0):
    """sRGB hex -> linear rgb tuple."""
    h = h.lstrip("#")
    c = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(float(x) * k for x in c)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4); M[:2, :2] = [[c, -s], [s, c]]
    return M


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4); M[1:3, 1:3] = [[c, -s], [s, c]]
    return M


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4); M[0, 0] = c; M[0, 2] = s; M[2, 0] = -s; M[2, 2] = c
    return M


def trans(x, y=None, z=None):
    M = np.eye(4)
    M[:3, 3] = x if y is None else (x, y, z)
    return M


def scale(sx, sy=None, sz=None):
    M = np.eye(4)
    M[0, 0] = sx; M[1, 1] = sx if sy is None else sy; M[2, 2] = sx if sz is None else sz
    return M


def basis(o, ex, ey, ez=None):
    """4x4 from an origin and axes (columns)."""
    ex = np.asarray(ex, float); ey = np.asarray(ey, float)
    ez = np.cross(ex, ey) if ez is None else np.asarray(ez, float)
    M = np.eye(4); M[:3, 0] = ex; M[:3, 1] = ey; M[:3, 2] = ez; M[:3, 3] = o
    return M


@contextmanager
def xf(mb, M):
    """Temporarily compose a transform (applied to everything added inside the block)."""
    old = mb.xf
    mb.xf = M if old is None else old @ M
    try:
        yield
    finally:
        mb.xf = old


@contextmanager
def state(mb, **kw):
    """Temporarily change node / mat / lm / col / dens / uvs / nolm."""
    old = (mb.node, mb.mat, mb.lm, mb.col.copy(), mb.dens, mb.uvs, mb.nolm)
    mb.set(**kw)
    try:
        yield
    finally:
        mb.node, mb.mat, mb.lm, mb.col, mb.dens, mb.uvs, mb.nolm = old


def grid_tris(m, n, wrap=False, flip=False):
    T = []
    for i in range(m - 1):
        for j in range(n - (0 if wrap else 1)):
            a = i * n + j; b = i * n + (j + 1) % n; c = (i + 1) * n + (j + 1) % n; d = (i + 1) * n + j
            T += [[a, c, b], [a, d, c]] if flip else [[a, b, c], [a, c, d]]
    return np.asarray(T, np.int64)


def patch(mb, P, uv=None, st=None, flip=False, col=None, chart="new", uvs=None, flat=False, hint=None):
    """Grid patch from points P[m, n, 3].  Rows are i (v direction), columns j (u direction); the front face is
    d/dj x d/di unless flip.  hint: optional outward direction used to pick the winding automatically.
    uv: (m, n, 2) texture coordinates; default = arc length in metres * uvs.  st: lightmap parameterisation in metres."""
    P = np.asarray(P, float)
    m, n = P.shape[:2]
    V = P.reshape(-1, 3)
    if st is None or uv is None:
        ds = np.linalg.norm(np.diff(P, axis=1), axis=2).mean(0) if n > 1 else np.zeros(0)
        dt = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1) if m > 1 else np.zeros(0)
        s = np.concatenate([[0], np.cumsum(ds)]); t = np.concatenate([[0], np.cumsum(dt)])
        arc = np.stack(np.meshgrid(s, t), -1)
        if st is None:
            st = arc
        if uv is None:
            uv = arc * (mb.uvs if uvs is None else uvs)
    T = grid_tris(m, n, flip=flip)
    if hint is not None:
        fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        if np.sum(fn @ np.asarray(hint, float)) < 0:
            T = T[:, [0, 2, 1]]
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    T = T[np.linalg.norm(fn, axis=1) > 1e-12]
    UV = np.asarray(uv, float).reshape(-1, 2); ST = np.asarray(st, float).reshape(-1, 2)
    C = None
    if col is not None:
        C = np.asarray(col, float)
        if C.ndim == 3:
            C = C.reshape(-1, C.shape[-1])
    if flat:
        idx = T.reshape(-1)
        V, UV, ST = V[idx], UV[idx], ST[idx]
        if C is not None and C.ndim == 2:
            C = C[idx]
        T = np.arange(len(idx)).reshape(-1, 3)
    return mb.raw(V, T, UV, ST, chart, C)


def disc(mb, c, r0, r1, n=32, a0=0.0, a1=TAU, hfun=None, up=True, uvs=None, chart="new", nr=1, col=None, clamp=None):
    """Flat (or domed, via hfun(r) -> extra height) annulus around c = (x, d, h). World planar texture mapping.
    clamp = (x0, x1, d0, d1): vertices are clamped into this rectangle (cheap clipping against the court)."""
    rs = np.linspace(r0, r1, nr + 1)
    an = np.linspace(a0, a1, n + 1)
    P = np.zeros((nr + 1, n + 1, 3))
    for i, r in enumerate(rs):
        P[i, :, 0] = c[0] + r * np.cos(an); P[i, :, 1] = c[1] + r * np.sin(an)
        P[i, :, 2] = c[2] + (hfun(r) if hfun else 0.0)
    if clamp is not None:
        P[..., 0] = np.clip(P[..., 0], clamp[0], clamp[1]); P[..., 1] = np.clip(P[..., 1], clamp[2], clamp[3])
    s = mb.uvs if uvs is None else uvs
    uv = P[..., :2] * s
    return patch(mb, P, uv=uv, st=P[..., :2].copy(), hint=(0, 0, 1 if up else -1), col=col, chart=chart)


def band(mb, c, r, h0, h1, n=32, a0=0.0, a1=TAU, out=True, uvs=None, chart="new", col=None, r1=None, sel=None):
    """Vertical (or conical when r1 differs) strip around c from height h0 to h1. sel(x, d) -> bool keeps a segment."""
    an = np.linspace(a0, a1, n + 1)
    r1 = r if r1 is None else r1
    s = mb.uvs if uvs is None else uvs
    ch = mb.new_chart() if chart == "new" else chart
    for k in range(n):
        a, b = an[k], an[k + 1]
        p = lambda ang, rr, h: np.array([c[0] + rr * math.cos(ang), c[1] + rr * math.sin(ang), h])
        if sel is not None and not sel(*p((a + b) / 2, r, 0)[:2]):
            continue
        q = [p(a, r, h0), p(b, r, h0), p(b, r1, h1), p(a, r1, h1)]
        u0, u1 = a * r, b * r
        st = [[u0, 0], [u1, 0], [u1, h1 - h0], [u0, h1 - h0]]
        mb.quad(*q, chart=ch, st=st, uv=np.array(st) * s, col=col, flip=not out)
    return ch


def lathe(mb, o, prof, n=12, uvs=None, chart="new", col=None, a0=0.0, a1=TAU, cols=None, axis=None, u_wrap=None):
    """Surface of revolution: prof = [(r, h)] from bottom to top around the vertical through o (or around `axis`,
    a 3x3 basis whose third column is the axis).  Smooth, one chart (unrolled).  cols: per ring colours."""
    prof = np.asarray(prof, float)
    an = np.linspace(a0, a1, n + 1)
    m = len(prof)
    P = np.zeros((m, n + 1, 3))
    for i, (r, h) in enumerate(prof):
        P[i, :, 0] = r * np.cos(an); P[i, :, 1] = r * np.sin(an); P[i, :, 2] = h
    if axis is not None:
        P = P @ np.asarray(axis, float).T
    P = P + np.asarray(o, float)
    seg = np.concatenate([[0], np.cumsum(np.hypot(np.diff(prof[:, 0]), np.diff(prof[:, 1])))])
    rmax = prof[:, 0].max()
    s = mb.uvs if uvs is None else uvs
    uw = (a1 - a0) * rmax * s if u_wrap is None else u_wrap
    uv = np.zeros((m, n + 1, 2)); st = np.zeros((m, n + 1, 2))
    uv[..., 0] = np.linspace(0, uw, n + 1)[None, :]; uv[..., 1] = (seg * s)[:, None]
    st[..., 0] = (np.linspace(0, 1, n + 1) * (a1 - a0) * rmax)[None, :]; st[..., 1] = seg[:, None]
    C = None
    if cols is not None:
        C = np.repeat(np.asarray(cols, float)[:, None, :], n + 1, axis=1)
    elif col is not None:
        C = col
    return patch(mb, P, uv=uv, st=st, col=C, chart=chart)


def prism(mb, poly, h0, h1, top=True, bottom=False, uvs=None, col=None, one_chart=True, sides=True, skip=(), top_col=None):
    """Extrude a counter clockwise (seen from above) polygon [(x, d)] from h0 to h1."""
    poly = np.asarray(poly, float)
    n = len(poly)
    s = mb.uvs if uvs is None else uvs
    ch = mb.new_chart() if one_chart else None
    off = 0.0
    if sides:
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            L = float(np.linalg.norm(b - a))
            if L < 1e-6 or i in skip:
                continue
            q = [(a[0], a[1], h0), (b[0], b[1], h0), (b[0], b[1], h1), (a[0], a[1], h1)]
            st = [[off, 0], [off + L, 0], [off + L, h1 - h0], [off, h1 - h0]]
            mb.quad(*q, chart=ch if one_chart else "new", st=st, uv=np.array(st) * s, col=col)
            off += L + 0.05
    for (on, h, up) in ((top, h1, True), (bottom, h0, False)):
        if not on:
            continue
        c = poly.mean(0)
        P = np.concatenate([[[c[0], c[1], h]], np.column_stack([poly, np.full(n, h)])])
        T = [[0, 1 + i, 1 + (i + 1) % n] if up else [0, 1 + (i + 1) % n, 1 + i] for i in range(n)]
        ST = P[:, :2] - poly.min(0) + [0, (h1 - h0) + 0.08 + (0 if up else np.ptp(poly[:, 1]) + 0.08)]
        mb.raw(P, T, P[:, :2] * s, ST, ch if one_chart else "new", col if top_col is None else top_col)
    return ch


def slab(mb, lo, hi, col=None, faces="xXyYzZ", uvs=None):
    """Axis aligned box in one chart (thin things: slabs, beams, benches)."""
    return mb.box(lo, hi, faces=faces, one_chart=True, uvs=uvs, col=col)


def obox(mb, o, ex, ey, ez, size, col=None, faces="xXyYzZ", uvs=None):
    """Box with its minimum corner at o and edges size[0] * ex, size[1] * ey, size[2] * ez (unit vectors)."""
    with xf(mb, basis(o, ex, ey, ez)):
        return mb.box((0, 0, 0), size, faces=faces, one_chart=True, uvs=uvs, col=col)


def beam(mb, a, b, w, h, col=None, up=(0, 0, 1), uvs=None, faces="xXyYzZ"):
    """Rectangular member from a to b (centre line), width w (sideways) and height h (along `up`), own lightmap chart."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    ax = b - a; L = np.linalg.norm(ax); ax = ax / L
    up = np.asarray(up, float)
    if abs(ax @ up) > 0.97:
        up = np.array([1.0, 0, 0])
    ex = np.cross(ax, up); ex /= np.linalg.norm(ex)
    ez = np.cross(ex, ax)
    with xf(mb, basis(a - ex * w / 2 - ez * h / 2, ex, ax, ez)):
        return mb.box((0, 0, 0), (w, L, h), faces=faces, one_chart=True, uvs=uvs, col=col)


def card(mb, c, ex, ey, w, h, uvrect, col=None, chart=None, st=(0, 0), two=False):
    """Textured quad centred at c spanning w along ex and h along ey, uv rect (u0, v0, u1, v1) (v up)."""
    c = np.asarray(c, float); ex = np.asarray(ex, float); ey = np.asarray(ey, float)
    P = [c - ex * w / 2 - ey * h / 2, c + ex * w / 2 - ey * h / 2, c + ex * w / 2 + ey * h / 2, c - ex * w / 2 + ey * h / 2]
    u0, v0, u1, v1 = uvrect
    UV = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]
    k = 4
    borrow = chart is not None
    mb.g().add(mb._xf(P), UV, mb.col if col is None else col, None if mb.nolm else chart, np.tile(np.asarray(st, float), (k, 1)), [[0, 1, 2], [0, 2, 3]], borrow)
    if two:
        mb.g().add(mb._xf(P), UV, mb.col if col is None else col, None if mb.nolm else chart, np.tile(np.asarray(st, float), (k, 1)), [[0, 2, 1], [0, 3, 2]], borrow)


def fquad(mb, p0, p1, p2, p3, toward, **kw):
    """Quad whose front faces the direction `toward` (the winding is chosen for you)."""
    P = np.array([p0, p1, p2, p3], float)
    n = np.cross(P[1] - P[0], P[3] - P[0])
    if n @ np.asarray(toward, float) < 0:
        for k in ("st", "uv"):
            if kw.get(k) is not None:
                kw[k] = np.asarray(kw[k], float)[[1, 0, 3, 2]]
        return mb.quad(P[1], P[0], P[3], P[2], **kw)
    return mb.quad(*P, **kw)


def face(mb, pts, toward, uvs=None, col=None, chart="new", st0=(0.0, 0.0), world_uv=None):
    """Planar convex polygon (triangle fan) facing `toward`.  Lightmap st = metres in the polygon's own plane (+ st0).
    world_uv = (a, b): texture uv from the world axes a and b (0 = x, 1 = d, 2 = h) instead of the polygon axes."""
    P = np.asarray(pts, float)
    n = np.zeros(3)
    for i in range(len(P)):                                  # Newell
        a, b = P[i], P[(i + 1) % len(P)]
        n += np.cross(a, b)
    if n @ np.asarray(toward, float) < 0:
        P = P[::-1].copy(); n = -n
    n /= np.linalg.norm(n)
    e1 = P[1] - P[0]; e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    ST = np.stack([(P - P[0]) @ e1, (P - P[0]) @ e2], 1)
    ST = ST - ST.min(0) + np.asarray(st0, float)
    s = mb.uvs if uvs is None else uvs
    UV = ST * s if world_uv is None else P[:, list(world_uv)] * s
    T = [[0, i, i + 1] for i in range(1, len(P) - 1)]
    return mb.raw(P, T, UV, ST, chart, col)


def extrude(mb, poly, o, ea, eb, en, t, col=None, caps="ab", skip=(), uvs=None, one_chart=True, cols=None):
    """Extrude a convex polygon given in the plane (ea, eb) through o by thickness t along en (centred).
    caps: 'a' = the -en side, 'b' = the +en side.  cols: optional dict edge index -> colour, 'a'/'b' -> colour."""
    o = np.asarray(o, float); ea = np.asarray(ea, float); eb = np.asarray(eb, float); en = np.asarray(en, float)
    poly = np.asarray(poly, float)
    A = o + poly[:, :1] * ea + poly[:, 1:2] * eb - en * t / 2
    B = A + en * t
    cols = cols or {}
    ch = mb.new_chart() if one_chart else "new"
    w = float(np.ptp(poly[:, 0])) + 0.06
    if "a" in caps:
        face(mb, A, -en, uvs=uvs, col=cols.get("a", col), chart=ch)
    if "b" in caps:
        face(mb, B, en, uvs=uvs, col=cols.get("b", col), chart=ch, st0=(w, 0.0))
    c = poly.mean(0)
    off = 2 * w
    s = mb.uvs if uvs is None else uvs
    for i in range(len(poly)):
        if i in skip:
            continue
        j = (i + 1) % len(poly)
        L = float(np.linalg.norm(poly[j] - poly[i]))
        if L < 1e-6:
            continue
        mid = (poly[i] + poly[j]) / 2 - c
        out = ea * mid[0] + eb * mid[1]
        st = [[off, 0], [off + L, 0], [off + L, t], [off, t]]
        P4 = np.array([A[i], A[j], B[j], B[i]])
        nn = np.cross(P4[1] - P4[0], P4[3] - P4[0])
        if nn @ out < 0:
            P4 = P4[[1, 0, 3, 2]]
        mb.quad(*P4, chart=ch, st=st, uv=np.array(st) * s, col=cols.get(i, col))
        off += L + 0.05
    return ch


def M(mb, mat, **kw):
    """Select a material together with its texel scale."""
    import matlib
    mb.set(mat=mat, uvs=matlib.uvs(mat), **kw)
    return mb


def smooth_normals(g, angle=80.0, tol=1e-4):
    """Authored shading normals for a whole group (call it after its last piece): vertices that share a position, also
    across patches, get the area weighted normals of the faces around that position which lie within `angle` of their
    own face normal.  With a narrow row of faces next to an edge this reads as a rounded edge."""
    P = np.concatenate(g.P); T = np.concatenate(g.T)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    base = np.zeros_like(P)
    for k in range(3):
        np.add.at(base, T[:, k], fn)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-20)
    _, inv = np.unique(np.round(P / tol).astype(np.int64), axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    faces = {}
    for f in range(len(T)):
        for k in range(3):
            faces.setdefault(int(inv[T[f, k]]), set()).add(f)
    fnu = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    c = math.cos(math.radians(angle))
    N = base.copy()
    for v in range(len(P)):
        fs = np.fromiter(faces.get(int(inv[v]), ()), dtype=np.int64)
        if len(fs):
            m = fnu[fs] @ base[v] > c
            if m.any():
                N[v] = fn[fs][m].sum(0)
    g.extras["N"] = [N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)]
