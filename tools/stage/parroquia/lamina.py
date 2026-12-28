"""Smooth parametric sheets that can be cut with drawn outlines: what the car bodies are made of.

A `Malla` is a triangle mesh in the parameter plane (u, v) of a sheet.  `corta` splits it along the zero line of any signed
distance function written on the surface (a window, a wheel arch, a lamp, the lid of the trunk), so the edge of a cut is exact
and both sides share their vertices.  Positions and normals always come from the analytic sheet, never from the triangles.
"""
import math
import numpy as np


def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def curva(xs, ys):
    """Monotone cubic through the points (xs may go up or down)."""
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    if xs[0] > xs[-1]:
        xs, ys = xs[::-1], ys[::-1]
    h = np.diff(xs); s = np.diff(ys) / h
    m = np.zeros(len(xs)); m[0], m[-1] = s[0], s[-1]
    for i in range(1, len(xs) - 1):
        if s[i - 1] * s[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / s[i - 1] + w2 / s[i])

    def f(x):
        x = np.clip(np.asarray(x, float), xs[0], xs[-1])
        k = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 2)
        t = (x - xs[k]) / h[k]
        return ((1 + 2 * t) * (1 - t) ** 2 * ys[k] + t * (1 - t) ** 2 * h[k] * m[k] + t * t * (3 - 2 * t) * ys[k + 1] + t * t * (t - 1) * h[k] * m[k + 1])
    return f


class Planta:
    """Half outline of a car seen from above, from the middle of the nose (u = 0) to the middle of the tail (u = m): a uniform cubic
    B-spline mirrored about x = 0, so it is smooth all around."""

    def __init__(self, pts):
        self.c = np.asarray(pts, float); self.m = len(self.c) - 1

    def _ctrl(self, i):
        i = np.asarray(i); m = self.m
        j = np.where(i < 0, -i, np.where(i > m, 2 * m - i, i))
        s = np.where((i < 0) | (i > m), -1.0, 1.0)
        c = self.c[j]
        return np.stack([c[..., 0] * s, c[..., 1]], -1)

    def __call__(self, u):
        u = np.asarray(u, float); i = np.clip(np.floor(u).astype(int), 0, self.m - 1); t = u - i
        b = ((1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t ** 2 + 4) / 6, (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6, t ** 3 / 6)
        return sum(b[k][..., None] * self._ctrl(i + k - 1) for k in range(4))

    def d(self, u):
        e = 1e-3
        a = self(np.clip(np.asarray(u, float) - e, 0, self.m)); b = self(np.clip(np.asarray(u, float) + e, 0, self.m))
        return b - a

    def n(self, u):
        """Outward normal."""
        d = self.d(u)
        d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
        # from the nose to the tail along +x: the outside is on the left of the direction of travel turned clockwise
        return np.stack([-d[..., 1], d[..., 0]], -1)


def base_bs(t, K, deg=3):
    """Clamped uniform B-spline basis, (n, K)."""
    t = np.clip(np.asarray(t, float), 0, 1 - 1e-9)
    kn = np.concatenate([np.zeros(deg), np.linspace(0, 1, K - deg + 1), np.ones(deg)])
    B = np.zeros((len(t), len(kn) - 1))
    for i in range(len(kn) - 1):
        B[:, i] = (t >= kn[i]) & (t < kn[i + 1])
    for d in range(1, deg + 1):
        N = np.zeros((len(t), len(kn) - 1 - d))
        for i in range(len(kn) - 1 - d):
            a = kn[i + d] - kn[i]; b = kn[i + d + 1] - kn[i + 1]
            if a > 0:
                N[:, i] += (t - kn[i]) / a * B[:, i]
            if b > 0:
                N[:, i] += (kn[i + d + 1] - t) / b * B[:, i + 1]
        B = N
    return B


# ------------------------------------------------------------------ outlines
def sd_poli(px, py, poly):
    """Signed distance to a closed polygon (negative inside)."""
    p = np.stack([np.asarray(px, float), np.asarray(py, float)], -1); v = np.asarray(poly, float)
    d = np.full(p.shape[:-1], 1e30); s = np.ones(p.shape[:-1])
    n = len(v); j = n - 1
    for i in range(n):
        e = v[j] - v[i]; w = p - v[i]
        t = np.clip((w @ e) / max(e @ e, 1e-30), 0, 1)
        b = w - e * t[..., None]
        d = np.minimum(d, (b * b).sum(-1))
        c1 = p[..., 1] >= v[i][1]; c2 = p[..., 1] < v[j][1]; c3 = e[0] * w[..., 1] > e[1] * w[..., 0]
        s = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -s, s)
        j = i
    return s * np.sqrt(d)


def redondo(poly, r, n=5):
    """Convex or concave polygon with every corner replaced by an arc of radius r (or a list with one radius per corner)."""
    v = np.asarray(poly, float); k = len(v); out = []
    rr = r if hasattr(r, "__len__") else [r] * k
    for i in range(k):
        a, b, c = v[i - 1], v[i], v[(i + 1) % k]
        u, w = a - b, c - b; lu, lw = np.linalg.norm(u), np.linalg.norm(w); u, w = u / lu, w / lw
        ang = math.acos(np.clip(u @ w, -1, 1))
        if rr[i] <= 0 or ang > math.pi - 0.03:
            out.append(b); continue
        t = min(rr[i] / math.tan(ang / 2), 0.48 * lu, 0.48 * lw)
        p, q = b + u * t, b + w * t
        for f in np.linspace(0, 1, n):
            out.append((1 - f) ** 2 * p + 2 * f * (1 - f) * (0.62 * b + 0.38 * (p + q) / 2) + f * f * q)
    return np.array(out)


# ------------------------------------------------------------------ the mesh
class Malla:
    def __init__(self, ev, S, T, fija=None):
        self.ev = ev                      # ev(S) -> positions
        self.S = np.asarray(S, float); self.T = np.asarray(T, np.int64)
        self.fija = np.zeros(len(self.S), bool) if fija is None else np.asarray(fija, bool)
        self.et = {}                      # label -> bool per triangle

    def tag(self, k):
        return self.et.get(k, np.zeros(len(self.T), bool))

    def P(self, S=None):
        return self.ev(self.S if S is None else S)

    def _metrica(self, S, eu, ev):
        a = np.linalg.norm(self.ev(S + [eu, 0]) - self.ev(S - [eu, 0]), axis=1) / (2 * eu)
        b = np.linalg.norm(self.ev(S + [0, ev]) - self.ev(S - [0, ev]), axis=1) / (2 * ev)
        return np.maximum(a, 1e-6), np.maximum(b, 1e-6)

    def corta(self, nombre, f, pega=0.30, donde=None):
        """Label `nombre` = the triangles inside f(P, S) < 0, splitting those the outline crosses.  donde: only triangles with this mask."""
        g = lambda S: f(self.ev(S), S)
        F = g(self.S)
        # ---- vertices that are nearly on the outline move onto it: no slivers
        P = self.P(); T = self.T
        L = np.full(len(P), 1e30)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            l = np.linalg.norm(P[T[:, a]] - P[T[:, b]], axis=1)
            np.minimum.at(L, T[:, a], l); np.minimum.at(L, T[:, b], l)
        c = np.where((np.abs(F) < pega * L) & ~self.fija)[0]
        if len(c):
            S = self.S[c].copy(); eu, ev = 1e-3, 1e-3
            mu, mv = self._metrica(S, eu, ev)
            for _ in range(5):
                f0 = g(S)
                gu = (g(S + [eu, 0]) - g(S - [eu, 0])) / (2 * eu) / mu; gv = (g(S + [0, ev]) - g(S - [0, ev])) / (2 * ev) / mv
                q = np.maximum(gu * gu + gv * gv, 1e-4)
                S = S - np.stack([f0 * gu / q / mu, f0 * gv / q / mv], 1)
            S[:, 1] = np.clip(S[:, 1], self.S[:, 1].min() + 1e-4, self.S[:, 1].max() - 1e-4)
            ok = (np.abs(g(S)) < 2e-4) & (np.linalg.norm(self.ev(S) - P[c], axis=1) < 0.75 * L[c])
            self.S[c[ok]] = S[ok]
            F = g(self.S); F[c[ok]] = 0.0
        sg = np.where(F < -1e-6, -1, np.where(F > 1e-6, 1, 0))
        Snew = [self.S]; n0 = len(self.S); cache = {}; nuevos = []

        def cruce(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                cache[k] = n0 + len(nuevos); nuevos.append(k)
            return cache[k]
        Tn, dentro, de = [], [], []
        vale = np.ones(len(T), bool) if donde is None else donde
        for i, (a, b, c3) in enumerate(T):
            s = (sg[a], sg[b], sg[c3])
            if not vale[i]:
                Tn.append((a, b, c3)); dentro.append(False); de.append(i); continue
            lo, hi = min(s), max(s)
            if lo >= 0 or hi <= 0:
                Tn.append((a, b, c3)); dentro.append(hi <= 0 and lo < 0); de.append(i); continue
            v = [a, b, c3]
            cero = [k for k in range(3) if s[k] == 0]
            if cero:                                    # one corner on the line: two triangles
                k = cero[0]; o, p, q = v[k], v[(k + 1) % 3], v[(k + 2) % 3]
                m = cruce(p, q)
                Tn += [(o, p, m), (o, m, q)]; dentro += [sg[p] < 0, sg[q] < 0]; de += [i, i]
                continue
            k = [k for k in range(3) if s[k] != s[(k + 1) % 3] and s[k] != s[(k + 2) % 3]][0]
            o, p, q = v[k], v[(k + 1) % 3], v[(k + 2) % 3]
            m1, m2 = cruce(o, p), cruce(q, o)
            Tn.append((o, m1, m2)); dentro.append(sg[o] < 0); de.append(i)
            Tn += [("q", m1, p, q, m2)]; dentro.append(sg[p] < 0); de.append(i)
        if nuevos:
            E = np.array(nuevos); A, B = self.S[E[:, 0]], self.S[E[:, 1]]
            lo, hi = np.zeros(len(E)), np.ones(len(E)); fa = sg[E[:, 0]]
            for _ in range(22):
                mid = (lo + hi) / 2; fm = g(A + (B - A) * mid[:, None])
                igual = np.sign(fm) == fa
                lo = np.where(igual, mid, lo); hi = np.where(igual, hi, mid)
            Snew.append(A + (B - A) * ((lo + hi) / 2)[:, None])
            self.fija = np.concatenate([self.fija, self.fija[E[:, 0]] & self.fija[E[:, 1]]])
        self.S = np.concatenate(Snew)
        P = self.P()
        T2, d2, e2 = [], [], []
        for t, d, e in zip(Tn, dentro, de):
            if t[0] == "q":                             # the four sided rest: cut along its short diagonal
                _, m1, p, q, m2 = t
                if np.linalg.norm(P[m1] - P[q]) <= np.linalg.norm(P[p] - P[m2]):
                    T2 += [(m1, p, q), (m1, q, m2)]
                else:
                    T2 += [(m1, p, m2), (p, q, m2)]
                d2 += [d, d]; e2 += [e, e]
            else:
                T2.append(t); d2.append(d); e2.append(e)
        self.T = np.asarray(T2, np.int64); e2 = np.asarray(e2)
        self.et = {k: v[e2] for k, v in self.et.items()}
        self.et[nombre] = np.asarray(d2, bool)
        return self

    def refina(self, dist, lmin=.045, k=.75, veces=3):
        """Splits the edges longer than max(lmin, k * distance to the nearest corner of a drawing), so that its corners come out round."""
        for _ in range(veces):
            P = self.P(); T = self.T; d = dist(P, self.S)
            E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); Es = np.sort(E, 1)
            u, inv = np.unique(Es, axis=0, return_inverse=True); inv = np.asarray(inv).ravel()
            L = np.linalg.norm(P[u[:, 0]] - P[u[:, 1]], axis=1); dm = np.minimum(d[u[:, 0]], d[u[:, 1]])
            parte = (L > np.maximum(lmin, k * np.maximum(dm - .3 * L, 0)) * 1.35) & (dm < 1.2 * L) & (dm < .5)
            if not parte.any():
                break
            idx = np.full(len(u), -1); idx[parte] = len(self.S) + np.arange(parte.sum())
            self.S = np.concatenate([self.S, (self.S[u[parte, 0]] + self.S[u[parte, 1]]) / 2])
            self.fija = np.concatenate([self.fija, self.fija[u[parte, 0]] & self.fija[u[parte, 1]]])
            m = len(T); h = np.stack([idx[inv[:m]], idx[inv[m:2 * m]], idx[inv[2 * m:]]], 1); out, de = [], []
            for i in range(m):
                a, b, c = T[i]; x, y, z = (int(q) for q in h[i]); n = (x >= 0) + (y >= 0) + (z >= 0)
                if n == 0:
                    r = [(a, b, c)]
                elif n == 3:
                    r = [(a, x, z), (x, b, y), (z, y, c), (x, y, z)]
                elif n == 1:
                    r = [(a, x, c), (x, b, c)] if x >= 0 else [(a, b, y), (a, y, c)] if y >= 0 else [(a, b, z), (z, b, c)]
                else:
                    r = [(a, b, y), (a, y, z), (z, y, c)] if x < 0 else [(a, x, z), (x, b, z), (z, b, c)] if y < 0 else [(a, x, y), (x, b, y), (a, y, c)]
                out += r; de += [i] * len(r)
            self.T = np.asarray(out, np.int64); de = np.asarray(de); self.et = {q: v[de] for q, v in self.et.items()}

    def quita(self, sel):
        self.T = self.T[~sel]; self.et = {k: v[~sel] for k, v in self.et.items()}

    def limpia(self):
        """Drops triangles without area."""
        P = self.P(); T = self.T
        a = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
        self.quita(a < 2e-8)

    def normales(self, S=None, eu=2e-3, ev=2e-3):
        S = self.S if S is None else S
        lo, hi = self.S.min(0), self.S.max(0)
        a = np.minimum(S + [eu, 0], [hi[0], 1e9]); b = np.maximum(S - [eu, 0], [lo[0], -1e9])
        c = np.minimum(S + [0, ev], [1e9, hi[1]]); d = np.maximum(S - [0, ev], [-1e9, lo[1]])
        du = self.ev(a) - self.ev(b); dv = self.ev(c) - self.ev(d)
        n = np.cross(du, dv)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    def borde(self, sel):
        """Directed edges (a, b) of the triangles outside `sel` whose neighbour is inside it: the rim of a cut."""
        d = {}
        for i, t in enumerate(self.T):
            for k in range(3):
                d.setdefault((min(t[k], t[(k + 1) % 3]), max(t[k], t[(k + 1) % 3])), []).append(i)
        out = []
        for i, t in enumerate(self.T):
            if sel[i]:
                continue
            for k in range(3):
                a, b = t[k], t[(k + 1) % 3]
                o = [j for j in d[(min(a, b), max(a, b))] if j != i]
                if o and any(sel[j] for j in o):
                    out.append((a, b))
        return np.asarray(out, np.int64).reshape(-1, 2)


def rejilla(us, vs):
    """Vertices and triangles of a grid in (u, v); front face = d/du x d/dv."""
    us, vs = np.asarray(us, float), np.asarray(vs, float); m, n = len(vs), len(us)
    S = np.stack(np.meshgrid(us, vs), -1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing="ij"); a = (i * n + j).ravel()
    alt = ((i + j) % 2).ravel().astype(bool)
    q = np.stack([a, a + 1, a + n + 1, a + n], 1)
    T1 = np.concatenate([q[~alt][:, [0, 1, 2]], q[~alt][:, [0, 2, 3]]]); T2 = np.concatenate([q[alt][:, [0, 1, 3]], q[alt][:, [1, 2, 3]]])
    return S, np.concatenate([T1, T2])
