"""Step: the far backdrop - what the pitcher sees past the lookout.

The ravine below the street, the hill across covered in ranchos, the valley with the city in warm haze and the Avila
ridge behind.  Everything here is authored as real geometry at real distances (hundreds of metres to 14 km) in a
separate Blender scene, lit by the same sun and the same graded sky as the stage, rendered from the pitcher camera with
an equirectangular camera and composited with analytic aerial perspective.  The game shows the result as two unlit
textures on a spherical shell of radius R_SHELL centred on the pitcher camera:

    backdrop_valle   the hero window straight ahead (az +-22 deg), high resolution
    backdrop_fondo   the whole ring (360 deg), low resolution, with a skirt that closes the view downward

Angles: az = 0 looks along game +Z (from the pitcher to home plate and on to the valley), positive toward game -X
(image right in the pitcher view); el = elevation above the horizon.

    python3 backdrop.py            full quality
    python3 backdrop.py preview    third resolution, few samples (composition checks)
    python3 backdrop.py comp       re-run only the haze composite from the cached renders
"""
import os, sys, math, json, time
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np, cv2
from scipy.interpolate import PchipInterpolator
from scipy import ndimage
from common import *

CAMB = g2b(CAM_PITCHER["pos"])                      # shell centre, Blender space
R_SHELL = 150.0
HERO = dict(name="backdrop_valle", az=(-22.0, 22.0), el=(-6.0, 7.5), res=(3072, 768))
WIDE = dict(name="backdrop_fondo", az=(-180.0, 180.0), el=(-16.0, 9.6), res=(4096, 256))
VALLEY_H = -172.0                                    # floor of the main valley relative to the street
RAVINE_H = -80.0
BD = os.path.join(WORK, "backdrop")
os.makedirs(BD, exist_ok=True)

# aerial perspective: two exponential layers (extinction at the reference height [1/m], scale height [m], reference height [m])
HAZE = dict(
    high=dict(beta=7.5e-5, H=1100.0, h0=0.0),        # large scale haze, cooler airlight
    low=dict(beta=2.6e-4, H=95.0, h0=VALLEY_H),      # dust and smoke lying in the valley, golden airlight
)
NEAR_HAZE = dict(beta=1.1e-4, dmax=600.0)            # smoke hanging in the ravine between the lookout and the hill across

# ----------------------------------------------------------------------------------------------------------------------
# noise
# ----------------------------------------------------------------------------------------------------------------------
_TAB = np.random.default_rng(20241).random(16384).astype(np.float32)


def _hash1(i, seed):
    return _TAB[(i * 73856093 ^ (seed + 11) * 83492791) & 16383]


def _hash2(i, j, seed):
    return _TAB[(i * 73856093 ^ j * 19349663 ^ (seed + 11) * 83492791) & 16383]


def vnoise1(x, seed=0):
    x = np.asarray(x, np.float64)
    xi = np.floor(x).astype(np.int64); f = x - xi; f = f * f * (3 - 2 * f)
    return _hash1(xi, seed) * (1 - f) + _hash1(xi + 1, seed) * f


def fbm1(x, seed=0, octaves=5, gain=0.5, lac=2.03):
    x = np.asarray(x, np.float64)
    s = 0.0; a = 1.0; tot = 0.0
    for o in range(octaves):
        s = s + a * (vnoise1(x * lac ** o + 17.3 * o, seed + o * 31) * 2 - 1); tot += a; a *= gain
    return s / tot


def vnoise2(x, y, seed=0):
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    xi = np.floor(x).astype(np.int64); yi = np.floor(y).astype(np.int64)
    fx = x - xi; fy = y - yi
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)
    a = _hash2(xi, yi, seed); b = _hash2(xi + 1, yi, seed); c = _hash2(xi, yi + 1, seed); d = _hash2(xi + 1, yi + 1, seed)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm2(x, y, seed=0, octaves=5, gain=0.5, lac=2.03):
    s = 0.0; a = 1.0; tot = 0.0
    for o in range(octaves):
        k = lac ** o
        s = s + a * (vnoise2(np.asarray(x) * k + 13.7 * o, np.asarray(y) * k - 7.1 * o, seed + o * 31) * 2 - 1); tot += a; a *= gain
    return s / tot


def sstep(a, b, x):
    t = np.clip((np.asarray(x, np.float64) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ctrl(pts):
    """Smooth monotone interpolation through (az, value) control points."""
    p = np.array(pts, float)
    return PchipInterpolator(p[:, 0], p[:, 1], extrapolate=True)


# ----------------------------------------------------------------------------------------------------------------------
# geometry soup
# ----------------------------------------------------------------------------------------------------------------------
class Soup:
    def __init__(self):
        self.P = []; self.T = []; self.C = []; self.n = 0

    def quads(self, Q, col):
        Q = np.asarray(Q, np.float32).reshape(-1, 4, 3); n = len(Q)
        if n == 0:
            return
        col = np.asarray(col, np.float32)
        if col.ndim == 1:
            col = np.broadcast_to(col, (n, 3))
        if col.ndim == 2:
            col = np.repeat(col[:, None, :], 4, 1)
        base = self.n + np.arange(n, dtype=np.int64)[:, None] * 4
        self.P.append(Q.reshape(-1, 3)); self.C.append(col.reshape(-1, 3))
        self.T.append(np.concatenate([base + np.array([0, 1, 2]), base + np.array([0, 2, 3])], 0))
        self.n += n * 4

    def grid(self, P, col):
        a, b = P.shape[:2]
        idx = self.n + np.arange(a * b, dtype=np.int64).reshape(a, b)
        t1 = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:]], -1).reshape(-1, 3)
        t2 = np.stack([idx[:-1, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 3)
        self.P.append(np.asarray(P, np.float32).reshape(-1, 3)); self.C.append(np.asarray(col, np.float32).reshape(-1, 3))
        self.T.append(np.concatenate([t1, t2], 0)); self.n += a * b

    def tris(self, P, T, col):
        P = np.asarray(P, np.float32).reshape(-1, 3)
        self.P.append(P); self.C.append(np.asarray(col, np.float32).reshape(-1, 3)); self.T.append(np.asarray(T, np.int64) + self.n)
        self.n += len(P)

    def arrays(self):
        if not self.P:
            return None
        C = np.concatenate(self.C)
        return np.concatenate(self.P), np.concatenate(self.T), np.concatenate([C, np.ones((len(C), 1), np.float32)], 1)


def pol(az, r, h):
    a = np.radians(az)
    x, y, h = np.broadcast_arrays(CAMB[0] - np.sin(a) * r, CAMB[1] - np.cos(a) * r, np.asarray(h, np.float64))
    return np.stack([x, y, h], -1).astype(np.float64)


class Layer:
    """A hill seen from the camera: a ruled surface from its crest line (distance rc, elevation angle ec as functions of
    azimuth) down toward the viewer to its base line (distance rb, height hb)."""

    def __init__(self, ec, rc, rb, hb, prof=1.0, namp=0.0, nfreq=(0.2, 3.0), seed=0):
        self.ec, self.rc, self.rb, self.hb, self.prof, self.namp, self.nfreq, self.seed = ec, rc, rb, hb, prof, namp, nfreq, seed

    def point(self, az, t):
        az = np.asarray(az, np.float64); t = np.asarray(t, np.float64)
        rc = self.rc(az); hc = CAMB[2] + rc * np.tan(np.radians(self.ec(az)))
        rb = self.rb(az); hb = self.hb(az)
        r = rc + (rb - rc) * t
        h = hc + (hb - hc) * t ** self.prof
        if self.namp:
            h = h + self.namp * fbm2(az * self.nfreq[0], t * self.nfreq[1], self.seed, 4) * np.minimum(t * 5, 1.0) * np.minimum((1 - t) * 8, 1.0)
        return pol(az, r, h)

    def grid(self, az, nt):
        t = np.linspace(0, 1, nt)
        return self.point(az[:, None], t[None, :])


def az_list(fine, coarse, lo=-180.0, hi=180.0, f0=-30.0, f1=45.0):
    parts = []
    if lo < f0:
        parts.append(np.arange(lo, min(f0, hi), coarse))
    a0, a1 = max(lo, f0), min(hi, f1)
    if a1 > a0:
        parts.append(np.arange(a0, a1, fine))
    if hi > f1:
        parts.append(np.arange(max(f1, lo), hi, coarse))
    return np.concatenate(parts + [np.array([hi])])


# ----------------------------------------------------------------------------------------------------------------------
# the world
# ----------------------------------------------------------------------------------------------------------------------
def plane_el(az):
    """Elevation angle at which our own hillside (the plane the stage terrain follows on the uphill side) is seen."""
    a = np.radians(az)
    return np.degrees(np.arctan(0.58 * np.sin(a) - 0.42 * np.cos(a)))


def layers():
    L = {}
    # ---- the hill across the ravine ("el cerro de enfrente"): high on the left of the pitcher's window, its shoulder
    #      drops away to the right and opens the view of the valley
    e2 = ctrl([(-180, 2.0), (-150, 3.0), (-120, 4.5), (-100, 5.2), (-70, 5.8), (-45, 4.6), (-30, 4.3), (-22, 4.0), (-15, 3.2), (-11.5, 2.5), (-7, 1.0),
               (-4.5, -0.4), (-2, -2.0), (0.5, -3.5), (3, -4.8), (6, -6.2), (12, -9.5), (18, -14.0), (26, -19.0)])
    r2 = ctrl([(-180, 300), (-120, 380), (-70, 430), (-30, 500), (0, 540), (26, 500)])
    L["cerro"] = Layer(lambda a: e2(a) + 0.20 * fbm1(a / 6.0, 3, 4) + 0.07 * fbm1(a / 0.9, 4, 3), r2, lambda a: r2(a) - 215.0, lambda a: RAVINE_H + 0 * a,
                       prof=0.92, namp=5.0, nfreq=(0.12, 2.2), seed=5)
    # ---- our own hillside continuing past the stage terrain on the uphill side (seen almost edge on)
    L["ladera"] = Layer(lambda a: np.minimum(plane_el(a) + 0.5, 8.4), lambda a: 330.0 + 0 * a, lambda a: 106.0 + 0 * a,
                        lambda a: CAMB[2] + 106.0 * np.tan(np.radians(np.minimum(plane_el(a), 8.0))) - 1.2, prof=1.0, namp=1.5, nfreq=(0.3, 3.0), seed=9)
    # ---- hills on the far side of the valley, at the foot of the big ridge
    e3 = ctrl([(-180, 1.2), (-120, 1.5), (-60, 1.35), (-30, 1.15), (-15, 0.95), (-4, 0.8), (4, 1.0), (12, 1.45), (22, 1.7), (40, 1.8), (90, 2.0), (180, 1.2)])
    r3 = lambda a: 6400.0 + 900.0 * fbm1(a / 25.0, 21, 3)
    L["colinas"] = Layer(lambda a: e3(a) + 0.26 * fbm1(a / 5.0, 22, 5) + 0.06 * fbm1(a / 0.5, 23, 3), r3, lambda a: r3(a) - 1300.0, lambda a: VALLEY_H - 3 + 0 * a,
                         prof=0.8, namp=40.0, nfreq=(0.25, 2.0), seed=24)
    # ---- foothill spurs of the ridge
    e4 = ctrl([(-180, 1.2), (-60, 1.3), (-30, 1.7), (-11, 2.1), (0, 2.7), (8, 3.4), (20, 3.7), (40, 3.8), (70, 3.5), (100, 2.5), (140, 1.4), (180, 1.2)])
    r4 = lambda a: 8800.0 + 600.0 * fbm1(a / 18.0, 31, 3)
    L["estribos"] = Layer(lambda a: e4(a) + 0.42 * fbm1(a / 7.0, 32, 5, gain=0.55) + 0.05 * fbm1(a / 0.45, 33, 3), r4, lambda a: r4(a) - 2600.0, lambda a: VALLEY_H - 3 + 0 * a,
                          prof=1.15, namp=120.0, nfreq=(0.22, 1.6), seed=34)
    # ---- the ridge: highest to the right of the window (the nearer end, under the sun), a saddle, then falling to the left
    e5 = ctrl([(-180, 1.3), (-140, 1.4), (-100, 1.5), (-60, 1.9), (-40, 2.3), (-22, 2.9), (-11.5, 3.5), (-5, 4.3), (-1, 5.0), (1.5, 5.5), (3.5, 5.2), (5.5, 4.9),
               (9, 6.2), (13, 5.8), (18, 6.4), (25, 6.0), (40, 5.5), (70, 4.5), (100, 3.0), (140, 1.5), (180, 1.3)])
    r5 = lambda a: 12200.0 + 500.0 * fbm1(a / 30.0, 41, 2)
    L["serrania"] = Layer(lambda a: e5(a) + 0.16 * fbm1(a / 3.2, 42, 5, gain=0.55) + 0.22 * (0.5 - np.abs(fbm1(a / 2.1, 45, 4))) + 0.035 * fbm1(a / 0.3, 43, 3), r5, lambda a: r5(a) - 3400.0, lambda a: VALLEY_H + 120 + 0 * a,
                          prof=1.25, namp=220.0, nfreq=(0.25, 1.4), seed=44)
    return L


def valley_h(x, y):
    return VALLEY_H + 5.0 * fbm2(np.asarray(x) / 520.0, np.asarray(y) / 520.0, 61, 3)


def lin(hexs, k=1.0):
    v = np.array([int(hexs[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])
    return srgb_eotf(v) * k


WALLS_BLOCK = np.array([0.40, 0.17, 0.10])
WALLS_CEM = np.array([0.36, 0.34, 0.31])
PAINT = np.array([lin("e9e4d8"), lin("e3d3a4"), lin("3fb7ae"), lin("e79aa0"), lin("f0c13c"), lin("86c05a"), lin("7fb4e6"), lin("ef9a72"), lin("b79be0"), lin("f4f1ea"),
                  lin("d9c7a3"), lin("5aa7d8")])


def boxes(c, a, f, ha, hf, z0, z1):
    """(n,2) centres, unit axes a and f, half sizes, heights -> wall quads (n,4,4,3) [front(+f), right(+a), back, left] and top quads (n,4,3)."""
    n = len(c)
    c00 = c - a * ha[:, None] - f * hf[:, None]; c10 = c + a * ha[:, None] - f * hf[:, None]
    c11 = c + a * ha[:, None] + f * hf[:, None]; c01 = c - a * ha[:, None] + f * hf[:, None]

    def wq(p, q):
        return np.stack([np.concatenate([p, z0[:, None]], 1), np.concatenate([q, z0[:, None]], 1), np.concatenate([q, z1[:, None]], 1), np.concatenate([p, z1[:, None]], 1)], 1)
    W = np.stack([wq(c01, c11), wq(c11, c10), wq(c10, c00), wq(c00, c01)], 1)
    top = np.stack([np.concatenate([p, z1[:, None]], 1) for p in (c00, c10, c11, c01)], 1)
    return W, top


def face_windows(rng, p0, e, nrm, L, zb, hs, glass, lit, pwin=0.78, plit=0.04):
    """Dark window / door quads on a wall face (p0 origin, e unit direction, nrm outward unit normal, L length)."""
    n = len(p0)
    nw = np.clip((L / 2.5).astype(int), 1, 3)
    for k in range(3):
        m = (k < nw) & (rng.random(n) < pwin)
        if not m.any():
            continue
        i = np.nonzero(m)[0]
        u = (k + 0.5) / nw[i] * L[i] + rng.uniform(-0.25, 0.25, len(i))
        kind = rng.random(len(i))
        ww = np.where(kind < 0.55, 1.0, np.where(kind < 0.8, 1.35, 0.85)); hh = np.where(kind < 0.8, 1.05, 1.95)
        zs = zb[i] + np.where(kind < 0.8, 1.0, 0.05)
        hh = np.minimum(hh, hs[i] - (zs - zb[i]) - 0.2)
        a0 = p0[i] + e[i] * (u - ww / 2)[:, None] + nrm[i] * 0.04
        a1 = p0[i] + e[i] * (u + ww / 2)[:, None] + nrm[i] * 0.04
        Q = np.stack([np.concatenate([a0, zs[:, None]], 1), np.concatenate([a1, zs[:, None]], 1), np.concatenate([a1, (zs + hh)[:, None]], 1), np.concatenate([a0, (zs + hh)[:, None]], 1)], 1)
        on = rng.random(len(i)) < plit
        glass.quads(Q[~on], np.array([0.02, 0.02, 0.022]))
        if on.any():
            lit.quads(Q[on], np.array([1.0, 0.56, 0.22])[None, :] * rng.uniform(1.0, 2.2, int(on.sum()))[:, None])


def make_houses(rng, P0, f, tanS, S, wide=(4.6, 8.4), deep=(4.6, 7.4), pst=(0.27, 0.45, 0.22, 0.06)):
    """Self-built houses: one to four storeys of bare block or plaster, zinc sheets or a slab with a water tank."""
    n = len(P0)
    if n == 0:
        return
    a = np.stack([-f[:, 1], f[:, 0]], 1)
    w = rng.uniform(*wide, n); d = rng.uniform(*deep, n)
    ns = rng.choice([1, 2, 3, 4], n, p=pst)
    hs = rng.uniform(2.55, 2.9, n)
    zf = P0[:, 2] + 0.25
    zfound = P0[:, 2] - 0.5 * d * tanS - 1.0
    kind = rng.random(n)
    col0 = np.where((kind < 0.52)[:, None], WALLS_BLOCK * rng.uniform(0.78, 1.18, (n, 1)) * np.array([1.0, 1.0, 1.0]) + rng.uniform(-0.02, 0.02, (n, 3)),
                    np.where((kind < 0.64)[:, None], WALLS_CEM * rng.uniform(0.8, 1.15, (n, 1)), PAINT[rng.integers(0, len(PAINT), n)] * rng.uniform(0.62, 0.9, (n, 1))))
    col = col0.copy()
    c = P0[:, :2].copy()
    zinc = rng.random(n) < 0.66
    for s in range(4):
        i = np.nonzero(ns > s)[0]
        if len(i) == 0:
            break
        if s > 0:
            # upper storeys are often still bare block; sometimes a little smaller or shifted
            bare = rng.random(len(i)) < 0.5
            col[i] = np.where(bare[:, None], WALLS_BLOCK * rng.uniform(0.8, 1.15, (len(i), 1)), col[i] * rng.uniform(0.9, 1.08, (len(i), 1)))
            c[i] += a[i] * rng.uniform(-0.25, 0.25, (len(i), 1)) + f[i] * rng.uniform(-0.2, 0.3, (len(i), 1))
        z0 = np.where(s == 0, zfound[i], zf[i] + s * hs[i]); z1 = zf[i] + (s + 1) * hs[i]
        ha = w[i] / 2; hf = d[i] / 2
        W, top = boxes(c[i], a[i], f[i], ha, hf, z0, z1)
        shade = np.array([1.0, 0.93, 0.88, 0.95])                  # tiny per-face variation so that flat boxes do not merge
        S["wall"].quads(W.reshape(-1, 4, 3), (col[i][:, None, :] * shade[None, :, None]).reshape(-1, 3))
        last = ns[i] == s + 1
        # roof of the top storey
        j = i[last]
        if len(j):
            zt = z1[last]
            zi = zinc[j]
            if (~zi).any():
                S["wall"].quads(top[last][~zi], np.array([0.31, 0.30, 0.28])[None, :] * rng.uniform(0.8, 1.12, (int((~zi).sum()), 1)))
                # water tank
                jj = j[~zi]; tk = rng.random(len(jj)) < 0.5
                if tk.any():
                    q = jj[tk]
                    tc = c[q] + a[q] * (w[q] / 2 - 0.9)[:, None] * rng.choice([-1, 1], (len(q), 1)) + f[q] * (-(d[q] / 2 - 0.9))[:, None]
                    zt2 = zf[q] + ns[q] * hs[q]
                    Wt, tt = boxes(tc, a[q], f[q], np.full(len(q), 0.55), np.full(len(q), 0.55), zt2, zt2 + rng.uniform(1.0, 1.4, len(q)))
                    tcol = np.where((rng.random(len(q)) < 0.6)[:, None], np.array([0.035, 0.12, 0.40]), np.array([0.03, 0.03, 0.035]))
                    S["wall"].quads(Wt.reshape(-1, 4, 3), np.repeat(tcol, 4, 0)); S["wall"].quads(tt, tcol * 1.1)
            if zi.any():
                S["wall"].quads(top[last][zi], col[j][zi] * 0.5)
                q = j[zi]; ov = 0.35
                sl = rng.uniform(0.05, 0.16, len(q)) * d[q]
                back = rng.random(len(q)) < 0.5                    # which edge is the high one
                zF = zt[zi] + 0.06 + np.where(back, 0.0, sl); zB = zt[zi] + 0.06 + np.where(back, sl, 0.0)
                cq = c[q]; aq = a[q] * (w[q] / 2 + ov)[:, None]; fq = f[q] * (d[q] / 2 + ov)[:, None]
                Q = np.stack([np.concatenate([cq - aq + fq, zF[:, None]], 1), np.concatenate([cq + aq + fq, zF[:, None]], 1),
                              np.concatenate([cq + aq - fq, zB[:, None]], 1), np.concatenate([cq - aq - fq, zB[:, None]], 1)], 1)
                rust = rng.random(len(q)) < 0.32
                zc = np.where(rust[:, None], np.array([0.30, 0.15, 0.085]) * rng.uniform(0.7, 1.2, (len(q), 1)), np.array([0.42, 0.43, 0.44]) * rng.uniform(0.5, 1.0, (len(q), 1)))
                S["zinc"].quads(Q[~rust], zc[~rust]); S["wall"].quads(Q[rust], zc[rust])
        # windows: front face and both sides
        zb = zf[i] + s * hs[i]
        c00 = c[i] - a[i] * ha[:, None] - f[i] * hf[:, None]; c10 = c[i] + a[i] * ha[:, None] - f[i] * hf[:, None]
        c11 = c[i] + a[i] * ha[:, None] + f[i] * hf[:, None]; c01 = c[i] - a[i] * ha[:, None] + f[i] * hf[:, None]
        face_windows(rng, c01, a[i], f[i], w[i], zb, hs[i], S["glass"], S["lit"])
        face_windows(rng, c11, -f[i], a[i], d[i], zb, hs[i], S["glass"], S["lit"], pwin=0.6)
        face_windows(rng, c00, f[i], -a[i], d[i], zb, hs[i], S["glass"], S["lit"], pwin=0.6)


_ICO = None


def ico():
    global _ICO
    if _ICO is None:
        t = (1 + 5 ** 0.5) / 2
        V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                      [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
        _ICO = (V, F)
    return _ICO


def make_trees(rng, P0, rad, soup, col=(0.045, 0.085, 0.028)):
    n = len(P0)
    if n == 0:
        return
    V, F = ico()
    jit = rng.uniform(0.72, 1.22, (n, 12, 1))
    P = P0[:, None, :] + V[None] * jit * rad[:, None, None] * np.array([1.0, 1.0, 0.85]) + np.array([0, 0, 1.0]) * (rad * 0.8)[:, None, None]
    c = np.array(col)[None, None, :] * rng.uniform(0.6, 1.5, (n, 1, 1)) * rng.uniform(0.85, 1.15, (n, 12, 1)) + np.array([0.02, 0.01, 0.0]) * rng.uniform(0, 1, (n, 1, 1))
    T = (F[None] + (np.arange(n) * 12)[:, None, None]).reshape(-1, 3)
    soup.tris(P.reshape(-1, 3), T, c.reshape(-1, 3))


def build_world(seed=7, quality=1.0):
    """All backdrop source geometry as soups keyed by material."""
    rng = np.random.default_rng(seed)
    S = {k: Soup() for k in ("ground", "wall", "zinc", "glass", "lit", "tree", "city")}
    L = layers()
    t0 = time.time()
    # ------------------------------------------------------------------ the hill across: terrain, houses, trees
    cer = L["cerro"]
    az = az_list(0.25, 1.0, -180.0, 26.0, -32.0, 26.0)
    G = cer.grid(az, 44)
    veg = sstep(-0.1, 0.35, fbm2(G[..., 0] / 60.0, G[..., 1] / 60.0, 71, 4))
    earth = np.array([0.20, 0.115, 0.065]); green = np.array([0.05, 0.085, 0.03])
    S["ground"].grid(G, earth * (1 - veg[..., None]) + green * veg[..., None])
    # skirt down to the valley floor so that nothing floats
    Gb = np.stack([G[:, -1], pol(az, cer.rb(az) - 70.0, VALLEY_H - 6.0)], 1)
    S["ground"].grid(Gb, np.broadcast_to(earth * 0.8, Gb.shape))
    rows = 34
    Hs, Ht, Hr = [], [], []
    for j in range(rows):
        tj = 0.045 + (j + 0.5) / rows * 0.925
        # walk along the contour: pitch in metres -> degrees
        pitch = rng.uniform(6.2, 9.2, 4000)
        a_s = np.linspace(-180, 26, 400)
        r_at = cer.rc(a_s) + (cer.rb(a_s) - cer.rc(a_s)) * tj
        acc = -180.0 + rng.uniform(0, 1.0)
        out = []
        k = 0
        while acc < 25.5 and k < len(pitch):
            out.append(acc)
            acc += math.degrees(pitch[k] / np.interp(acc, a_s, r_at)); k += 1
        azs = np.array(out)
        Hs.append(azs); Ht.append(np.full(len(azs), tj) + rng.uniform(-0.35, 0.35, len(azs)) / rows)
    ha = np.concatenate(Hs); ht = np.clip(np.concatenate(Ht), 0.02, 0.985)
    P0 = cer.point(ha, ht)
    dP = cer.point(ha, np.minimum(ht + 0.02, 1.0)) - cer.point(ha, np.maximum(ht - 0.02, 0.0))
    g = dP[:, :2] / np.maximum(np.linalg.norm(dP[:, :2], axis=1, keepdims=True), 1e-6)         # downhill = toward the base
    tanS = np.abs(dP[:, 2]) / np.maximum(np.linalg.norm(dP[:, :2], axis=1), 1e-6)
    dens = fbm2(P0[:, 0] / 75.0, P0[:, 1] / 75.0, 73, 4)
    keep = (dens > -0.30) & (ht > 0.05) & (rng.random(len(ha)) < 0.93)
    # thin out near the crest: the top of the hill keeps its trees
    keep &= rng.random(len(ha)) < sstep(0.03, 0.16, ht) * 0.98 + 0.02
    jit = np.radians(rng.normal(0, 13.0, len(ha)))
    f = np.stack([g[:, 0] * np.cos(jit) - g[:, 1] * np.sin(jit), g[:, 0] * np.sin(jit) + g[:, 1] * np.cos(jit)], 1)
    make_houses(rng, P0[keep], f[keep], tanS[keep], S)
    nh = int(keep.sum())
    # trees: the crest, the gaps and a few among the houses
    nt_ = int(4200 * quality)
    ta = rng.uniform(-180, 26, nt_); tt = np.where(rng.random(nt_) < 0.33, rng.uniform(0.0, 0.09, nt_), rng.uniform(0.0, 1.0, nt_))
    Pt = cer.point(ta, tt)
    dt_ = fbm2(Pt[:, 0] / 75.0, Pt[:, 1] / 75.0, 73, 4)
    kt = (tt < 0.09) | (dt_ < -0.22) | (rng.random(nt_) < 0.10)
    make_trees(rng, Pt[kt], rng.uniform(2.2, 5.2, int(kt.sum())), S["tree"])
    print("cerro: %d houses, %d trees  (%.1f s)" % (nh, int(kt.sum()), time.time() - t0))

    # ------------------------------------------------------------------ our own hillside past the stage terrain
    lad = L["ladera"]
    az = np.arange(11.0, 76.01, 0.5)
    G = lad.grid(az, 30)
    veg = sstep(-0.1, 0.35, fbm2(G[..., 0] / 50.0, G[..., 1] / 50.0, 75, 4))
    S["ground"].grid(G, earth * (1 - veg[..., None]) + green * veg[..., None])
    Gb = np.stack([G[:, -1], pol(az, np.full(len(az), 101.0), np.full(len(az), -70.0))], 1)
    S["ground"].grid(Gb, np.broadcast_to(earth * 0.8, Gb.shape))
    hl_a, hl_t = [], []
    for j in range(30):
        tj = (j + 0.5) / 30
        rr = 330.0 + (106.0 - 330.0) * tj
        acc = 12.0 + rng.uniform(0, 1.0)
        while acc < 75.0:
            hl_a.append(acc); hl_t.append(tj + rng.uniform(-0.3, 0.3) / 30)
            acc += math.degrees(rng.uniform(6.4, 9.5) / rr)
    hl_a = np.array(hl_a); hl_t = np.clip(np.array(hl_t), 0.01, 0.99)
    P0 = lad.point(hl_a, hl_t)
    keep = (fbm2(P0[:, 0] / 60.0, P0[:, 1] / 60.0, 77, 4) > -0.35) & (rng.random(len(hl_a)) < 0.9)
    gdir = np.array([0.58, -0.42]); gdir /= np.linalg.norm(gdir)
    jit = np.radians(rng.normal(0, 12.0, len(hl_a)))
    f = np.stack([gdir[0] * np.cos(jit) - gdir[1] * np.sin(jit), gdir[0] * np.sin(jit) + gdir[1] * np.cos(jit)], 1)
    make_houses(rng, P0[keep], f[keep], np.full(int(keep.sum()), 0.716), S)
    nt_ = int(500 * quality)
    Pt = lad.point(rng.uniform(12, 75, nt_), rng.uniform(0, 1, nt_))
    make_trees(rng, Pt, rng.uniform(2.2, 5.0, nt_), S["tree"])
    print("ladera: %d houses  (%.1f s)" % (int(keep.sum()), time.time() - t0))

    # ------------------------------------------------------------------ valley floor (a disc around us, far below)
    az = az_list(0.1, 1.0, -180.0, 180.0, -32.0, 48.0)
    rr = np.geomspace(240.0, 9800.0, 150)
    P = pol(az[:, None], rr[None, :], 0.0)
    P[..., 2] = valley_h(P[..., 0], P[..., 1])
    n1 = fbm2(P[..., 0] / 420.0, P[..., 1] / 420.0, 81, 4); n2 = vnoise2(P[..., 0] / 38.0, P[..., 1] / 38.0, 82); n3 = vnoise2(P[..., 0] / 11.0, P[..., 1] / 11.0, 83)
    gcol = np.array([0.05, 0.088, 0.034]); roof = np.array([0.27, 0.25, 0.23]); tile = np.array([0.30, 0.15, 0.085]); pale = np.array([0.40, 0.38, 0.34]); road = np.array([0.13, 0.13, 0.135])
    w_g = sstep(0.05, 0.4, n1)[..., None]
    fab = np.where((n2 < 0.3)[..., None], tile, np.where((n2 < 0.62)[..., None], roof, np.where((n2 < 0.85)[..., None], pale, road))) * (0.75 + 0.5 * n3[..., None])
    S["ground"].grid(P, gcol * w_g + fab * (1 - w_g))

    # ------------------------------------------------------------------ the city in the valley
    nb = int(30000 * quality)
    az_c = np.where(rng.random(nb) < 0.8, rng.uniform(-32, 50, nb), rng.uniform(-110, 110, nb))
    r_c = np.sqrt(rng.uniform(560.0 ** 2, 7900.0 ** 2, nb))
    Pc = pol(az_c, r_c, 0.0)
    dist = fbm2(Pc[:, 0] / 900.0, Pc[:, 1] / 900.0, 85, 3)                # districts
    gre = sstep(0.05, 0.4, fbm2(Pc[:, 0] / 420.0, Pc[:, 1] / 420.0, 81, 4))
    keep = rng.random(nb) > gre * 0.92
    Pc = Pc[keep]; dist = dist[keep]; nb = len(Pc)
    tower = (rng.random(nb) < sstep(-0.05, 0.45, dist) * 0.55 + 0.03)
    hgt = np.where(tower, rng.uniform(32, 82, nb), np.exp(rng.normal(2.25, 0.4, nb)))
    fw = np.where(tower, rng.uniform(16, 28, nb), rng.uniform(9, 26, nb)); fd = np.where(tower, rng.uniform(14, 22, nb), rng.uniform(9, 22, nb))
    gridang = np.radians(18.0 + 40.0 * np.round(fbm2(Pc[:, 0] / 1500.0, Pc[:, 1] / 1500.0, 86, 2) * 2) + rng.choice([0, 90], nb))
    a = np.stack([np.cos(gridang), np.sin(gridang)], 1); f = np.stack([-a[:, 1], a[:, 0]], 1)
    z0 = valley_h(Pc[:, 0], Pc[:, 1]) - 1.5
    W, top = boxes(Pc[:, :2], a, f, fw / 2, fd / 2, z0, z0 + hgt)
    pal = np.array([lin("efeae0"), lin("e4dccb"), lin("d9cdb8"), lin("cfd3d6"), lin("e7c9b4"), lin("c9b8a2"), lin("b9c4cc"), lin("d8a98f"), lin("f3f1ec")])
    cc = pal[rng.integers(0, len(pal), nb)] * rng.uniform(0.6, 0.95, (nb, 1))
    cc = np.where(tower[:, None], cc, cc * np.array([1.0, 0.93, 0.86]))
    shade = np.array([1.0, 0.94, 0.9, 0.96])
    # alpha channel of the colour = 1 for towers (window bands), 0 for low buildings
    S["city"].quads(W.reshape(-1, 4, 3), (cc[:, None, :] * shade[None, :, None]).reshape(-1, 3))
    rc_ = np.where((rng.random(nb) < 0.35)[:, None], np.array([0.30, 0.15, 0.09]), np.array([0.34, 0.33, 0.31])) * rng.uniform(0.75, 1.2, (nb, 1))
    S["city"].quads(top, rc_)
    # trees of the valley: parks, avenues, the green hills inside the city
    nt_ = int(15000 * quality)
    az_t = np.where(rng.random(nt_) < 0.8, rng.uniform(-32, 50, nt_), rng.uniform(-110, 110, nt_)); r_t = np.sqrt(rng.uniform(560.0 ** 2, 7900.0 ** 2, nt_))
    Pt = pol(az_t, r_t, 0.0); Pt[:, 2] = valley_h(Pt[:, 0], Pt[:, 1]) - 1.0
    gt = sstep(0.05, 0.4, fbm2(Pt[:, 0] / 420.0, Pt[:, 1] / 420.0, 81, 4))
    kt = rng.random(nt_) < 0.25 + 0.75 * gt
    make_trees(rng, Pt[kt], rng.uniform(5.0, 11.0, int(kt.sum())), S["tree"], col=(0.04, 0.075, 0.03))
    print("city: %d buildings (%d towers), %d trees  (%.1f s)" % (nb, int(tower.sum()), int(kt.sum()), time.time() - t0))

    # ------------------------------------------------------------------ far hills and the ridge
    for name, nt, fine in (("colinas", 28, 0.05), ("estribos", 30, 0.05), ("serrania", 36, 0.05)):
        ly = L[name]
        az = az_list(fine, 0.5, -180.0, 180.0, -32.0, 48.0)
        G = ly.grid(az, nt)
        tt = np.linspace(0, 1, nt)[None, :] * np.ones((len(az), 1))
        if name == "colinas":
            v1 = fbm2(G[..., 0] / 500.0, G[..., 1] / 500.0, 91, 4)
            sp = vnoise2(az[:, None] * 31.0, tt * 55.0, 92)            # speckle: barrios climbing the lower slopes
            barrio = (sstep(0.25, 0.6, tt) * sstep(-0.3, 0.2, v1))[..., None]
            dots = np.where((sp < 0.45)[..., None], np.array([0.33, 0.15, 0.09]), np.where((sp < 0.75)[..., None], np.array([0.36, 0.35, 0.33]), np.array([0.55, 0.53, 0.5])))
            col = np.array([0.055, 0.09, 0.035]) * (1 - barrio) + dots * barrio
        else:
            v1 = fbm2(az[:, None] * 0.35, tt * 3.0, 95 if name == "estribos" else 96, 5)
            forest = np.array([0.04, 0.066, 0.034]); grass = np.array([0.115, 0.125, 0.06]); scar = np.array([0.20, 0.17, 0.14])
            up = (sstep(0.55, 0.05, tt) * (0.55 + 0.45 * v1))[..., None] if name == "serrania" else (0.25 * sstep(0.4, 0.0, tt) * (0.5 + 0.5 * v1))[..., None]
            col = forest * (1 - up) + grass * up
            sc_ = (sstep(0.55, 0.8, fbm2(az[:, None] * 1.3, tt * 2.0, 97, 4) * 0.5 + 0.5) * 0.5)[..., None]
            col = col * (1 - sc_) + scar * sc_
        S["ground"].grid(G, col)
    print("world built  (%.1f s)" % (time.time() - t0))
    return S


# ----------------------------------------------------------------------------------------------------------------------
# render
# ----------------------------------------------------------------------------------------------------------------------
def _mat(name, kind):
    import bpy
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
    if kind == "lit":
        em = nt.nodes.new("ShaderNodeEmission"); nt.links.new(vc.outputs["Color"], em.inputs["Color"]); em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        return m
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    col = vc.outputs["Color"]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    if kind in ("wall", "ground", "city"):
        # a little large scale dirt so that flat colours do not look like plastic
        nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 0.35 if kind != "ground" else 0.05; nz.inputs["Detail"].default_value = 3.0
        nt.links.new(geo.outputs["Position"], nz.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs["To Min"].default_value = 0.72; mr.inputs["To Max"].default_value = 1.18
        nt.links.new(nz.outputs[0], mr.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs[0].default_value = 1.0
        nt.links.new(col, mul.inputs[6]); nt.links.new(mr.outputs[0], mul.inputs[7])
        col = mul.outputs[2]
    if kind == "city":
        # window bands on the vertical faces: darker stripes every storey
        sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(geo.outputs["Position"], sep.inputs[0])
        fr = nt.nodes.new("ShaderNodeMath"); fr.operation = "MULTIPLY"; fr.inputs[1].default_value = 1 / 3.1; nt.links.new(sep.outputs["Z"], fr.inputs[0])
        fr2 = nt.nodes.new("ShaderNodeMath"); fr2.operation = "FRACT"; nt.links.new(fr.outputs[0], fr2.inputs[0])
        st = nt.nodes.new("ShaderNodeMath"); st.operation = "GREATER_THAN"; st.inputs[1].default_value = 0.56; nt.links.new(fr2.outputs[0], st.inputs[0])
        sn = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(geo.outputs["Normal"], sn.inputs[0])
        ab = nt.nodes.new("ShaderNodeMath"); ab.operation = "ABSOLUTE"; nt.links.new(sn.outputs["Z"], ab.inputs[0])
        vt = nt.nodes.new("ShaderNodeMath"); vt.operation = "LESS_THAN"; vt.inputs[1].default_value = 0.5; nt.links.new(ab.outputs[0], vt.inputs[0])
        mm = nt.nodes.new("ShaderNodeMath"); mm.operation = "MULTIPLY"; nt.links.new(st.outputs[0], mm.inputs[0]); nt.links.new(vt.outputs[0], mm.inputs[1])
        dk = nt.nodes.new("ShaderNodeMix"); dk.data_type = "RGBA"; dk.blend_type = "MULTIPLY"
        nt.links.new(mm.outputs[0], dk.inputs[0]); nt.links.new(col, dk.inputs[6]); dk.inputs[7].default_value = (0.32, 0.34, 0.38, 1)
        col = dk.outputs[2]
    nt.links.new(col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = dict(wall=0.9, ground=1.0, city=0.8, zinc=0.52, glass=0.12, tree=0.7)[kind]
    b.inputs["Metallic"].default_value = 0.85 if kind == "zinc" else 0.0
    if kind == "tree":
        tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
        tm = nt.nodes.new("ShaderNodeMix"); tm.data_type = "RGBA"; tm.blend_type = "MULTIPLY"; tm.inputs[0].default_value = 1.0
        nt.links.new(vc.outputs["Color"], tm.inputs[6]); tm.inputs[7].default_value = (2.2, 2.6, 0.9, 1)
        nt.links.new(tm.outputs[2], tr.inputs["Color"])
        mx = nt.nodes.new("ShaderNodeMixShader"); mx.inputs[0].default_value = 0.35
        nt.links.new(b.outputs[0], mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs["Surface"])
    else:
        nt.links.new(b.outputs[0], out.inputs["Surface"])
    return m


def _posmat():
    """Emission of (P - camera) / 40000 + 0.5: a position pass that survives any Blender version."""
    import bpy
    m = bpy.data.materials.new("bd_pos"); m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial"); geo = nt.nodes.new("ShaderNodeNewGeometry")
    sub = nt.nodes.new("ShaderNodeVectorMath"); sub.operation = "SUBTRACT"; sub.inputs[1].default_value = tuple(CAMB)
    nt.links.new(geo.outputs["Position"], sub.inputs[0])
    scl = nt.nodes.new("ShaderNodeVectorMath"); scl.operation = "SCALE"; scl.inputs["Scale"].default_value = 1 / 40000.0
    nt.links.new(sub.outputs["Vector"], scl.inputs[0])
    add = nt.nodes.new("ShaderNodeVectorMath"); add.operation = "ADD"; add.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(scl.outputs["Vector"], add.inputs[0])
    em = nt.nodes.new("ShaderNodeEmission"); nt.links.new(add.outputs["Vector"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def render(scale=1.0, samples=40, which=("hero", "wide")):
    import bpy, bl
    S = build_world(quality=1.0)
    sc = bl.reset()
    bl.cycles(sc, samples=samples, denoise=True, bounces=4, threads=3)
    sc.cycles.adaptive_threshold = 0.03
    sc.cycles.sample_clamp_indirect = 4.0
    smooth = dict(ground=True, tree=True)
    for k, s in S.items():
        arr = s.arrays()
        if arr is None:
            continue
        P, T, C = arr
        bl.mesh_object("bd_" + k, P, T, COL=C, mat=_mat("bd_" + k, k), smooth=smooth.get(k, False))
        print("  %-7s %8d tris" % (k, len(T)))
    skyj = load_json(os.path.join(WORK, "sky.json"))
    bl.setup_world(sc, os.path.join(OUT_STAGE, "sky.hdr"), 1.0)
    bl.setup_sun(sc, skyj["sun_color"])
    sc.render.film_transparent = True
    cam = bpy.data.cameras.new("pano"); ob = bpy.data.objects.new("pano", cam); sc.collection.objects.link(ob); sc.camera = ob
    cam.type = "PANO"; cam.panorama_type = "EQUIRECTANGULAR"; cam.clip_start = 20.0; cam.clip_end = 60000.0
    ob.location = tuple(CAMB); ob.rotation_euler = (math.pi / 2, 0, math.pi)             # looks along -Y (= game +Z), up +Z
    sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"; sc.render.image_settings.color_mode = "RGBA"
    pos = _posmat()
    for w in which:
        V = HERO if w == "hero" else WIDE
        cam.longitude_min, cam.longitude_max = math.radians(V["az"][0]), math.radians(V["az"][1])
        cam.latitude_min, cam.latitude_max = math.radians(V["el"][0]), math.radians(V["el"][1])
        sc.render.resolution_x, sc.render.resolution_y = int(V["res"][0] * scale), int(V["res"][1] * scale)
        sc.render.resolution_percentage = 100
        t = time.time()
        sc.view_layers[0].material_override = None
        sc.cycles.samples = samples if w == "hero" else max(8, samples // 2); sc.cycles.use_denoising = True; sc.cycles.use_adaptive_sampling = True
        sc.cycles.pixel_filter_type = "BLACKMAN_HARRIS"; sc.cycles.filter_width = 1.5
        sc.render.filepath = os.path.join(BD, w + "_rgb.exr"); bpy.ops.render.render(write_still=True)
        t1 = time.time()
        sc.view_layers[0].material_override = pos
        sc.cycles.samples = 1; sc.cycles.use_denoising = False; sc.cycles.use_adaptive_sampling = False
        sc.cycles.pixel_filter_type = "BOX"; sc.cycles.filter_width = 0.01
        sc.render.filepath = os.path.join(BD, w + "_pos.exr"); bpy.ops.render.render(write_still=True)
        print("rendered %s %dx%d: beauty %.1f s, position %.1f s" % (w, sc.render.resolution_x, sc.render.resolution_y, t1 - t, time.time() - t1))


# ----------------------------------------------------------------------------------------------------------------------
# haze composite
# ----------------------------------------------------------------------------------------------------------------------
def _exr(path):
    import bl
    return bl.read_image(path)


def sky_sampler():
    sky = np.ascontiguousarray(np.load(os.path.join(WORK, "sky_full.npy")).astype(np.float32))
    hs, ws, _ = sky.shape

    def at(az, el):
        """Sky radiance toward (az, el) in the backdrop's angle convention (three.js equirect in the file)."""
        a = np.radians(az); e = np.radians(el)
        dx, dy, dz = -np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)
        u = np.arctan2(dz, dx) / (2 * np.pi) + 0.5; v = np.arcsin(np.clip(dy, -1, 1)) / np.pi + 0.5
        mx = (u % 1.0 * ws - 0.5).astype(np.float32); my = ((1 - v) * hs - 0.5).astype(np.float32)
        return cv2.remap(sky, np.atleast_2d(mx), np.atleast_2d(my), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return at


def airlight(az, sky_at):
    """Airlight colours per azimuth: 'low' = dust in the valley lit by the low sun (the colour of the horizon on that side),
    'high' = the cooler, bluer light scattered by the cleaner air above."""
    az_s = np.arange(-180.0, 180.0, 1.0)
    hor = np.mean([sky_at(az_s, np.full_like(az_s, e))[0] for e in (1.5, 2.5, 3.5, 5.0)], 0)                 # (360, 3)
    up = np.mean([sky_at(az_s, np.full_like(az_s, e))[0] for e in (20.0, 30.0, 40.0)], 0)
    k = np.exp(-0.5 * (np.arange(-30, 31) / 9.0) ** 2); k /= k.sum()
    blur = lambda A: np.stack([np.convolve(np.concatenate([A[-30:, c], A[:, c], A[:30, c]]), k, mode="valid") for c in range(3)], 1)
    hor, up = blur(hor), blur(up)
    yh = (hor @ np.array([0.2126, 0.7152, 0.0722]))[:, None]
    low = hor * 0.96
    high = 0.55 * hor + 0.45 * yh * np.array([0.72, 0.86, 1.32])
    f = lambda A: np.stack([np.interp(az, az_s, A[:, c], period=360.0) for c in range(3)], -1)
    return f(low), f(high)


def composite(scale=1.0):
    sky_at = sky_sampler()
    info = {}
    for w, V in (("hero", HERO), ("wide", WIDE)):
        rgb = _exr(os.path.join(BD, w + "_rgb.exr")); pos = _exr(os.path.join(BD, w + "_pos.exr"))
        Hh, Ww = rgb.shape[:2]
        az = V["az"][0] + (np.arange(Ww) + 0.5) / Ww * (V["az"][1] - V["az"][0])
        el = V["el"][1] - (np.arange(Hh) + 0.5) / Hh * (V["el"][1] - V["el"][0])
        alpha = np.clip(rgb[..., 3], 0, 1)
        valid = pos[..., 3] > 0.5
        Vv = (pos[..., :3] - 0.5) * 40000.0
        # edge pixels whose single position sample missed: take the nearest valid one
        if not valid.all():
            idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
            Vv = Vv[idx[0], idx[1]]
        d = np.linalg.norm(Vv, axis=-1); dh = Vv[..., 2]
        tau = {}
        for name, hz in HAZE.items():
            k = np.clip(dh / hz["H"], -12.0, 60.0)
            f = np.where(np.abs(k) < 1e-3, 1.0 - 0.5 * k, (1.0 - np.exp(-k)) / np.where(np.abs(k) < 1e-3, 1.0, k))
            tau[name] = hz["beta"] * math.exp(-(CAMB[2] - hz["h0"]) / hz["H"]) * f * d
        tau["low"] = tau["low"] + NEAR_HAZE["beta"] * np.minimum(d, NEAR_HAZE["dmax"])
        tt = tau["high"] + tau["low"]
        T = np.exp(-tt)
        Al, Ah = airlight(az, sky_at)                                                   # (W, 3)
        wl = (tau["low"] / np.maximum(tt, 1e-9))[..., None]
        A = Al[None] * wl + Ah[None] * (1 - wl)
        out = rgb[..., :3] * T[..., None] + A * (1 - T)[..., None] * alpha[..., None]     # premultiplied
        # straight colour, bled into the transparent area so that filtering never shows a dark fringe
        col = out / np.maximum(alpha[..., None], 1e-4)
        solid = alpha > 0.6
        if not solid.all():
            idx = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
            col = np.where(solid[..., None], col, col[idx[0], idx[1]])
        # soft shoulder to 1.0 (the texture is 8 bit sRGB holding scene radiance directly)
        knee = 0.82
        col = np.where(col > knee, knee + (1 - knee) * (1 - np.exp(-(col - knee) / (1 - knee))), col)
        if w == "wide":
            # the lowest rows feed the skirt that closes the view downward: keep them calm
            nb = max(2, Hh // 16)
            low = cv2.GaussianBlur(col, (0, 0), 6.0 * Ww / 4096.0)
            wgt = np.clip((np.arange(Hh) - (Hh - 1 - nb)) / nb, 0, 1)[:, None, None]
            col = col * (1 - wgt) + low * wgt
            alpha = np.maximum(alpha, wgt[..., 0])
        rgba = np.concatenate([srgb_oetf(np.clip(col, 0, 1)), alpha[..., None]], -1)
        img = (rgba * 255.0 + 0.5).astype(np.uint8)
        if scale == 1.0 and (Ww, Hh) != tuple(V["res"]):
            img = cv2.resize(img, tuple(V["res"]), interpolation=cv2.INTER_AREA)
        dst = os.path.join(WORK, "tex", V["name"] + "_base.webp")
        tmp = dst + ".tmp.webp"
        cv2.imwrite(tmp, np.ascontiguousarray(img[:, :, [2, 1, 0, 3]]), [cv2.IMWRITE_WEBP_QUALITY, 93])
        os.replace(tmp, dst)
        np.save(os.path.join(BD, w + "_lin.npy"), np.concatenate([col, alpha[..., None]], -1).astype(np.float32))
        info[w] = dict(file=os.path.basename(dst), bytes=os.path.getsize(dst), res=[int(img.shape[1]), int(img.shape[0])], az=list(V["az"]), el=list(V["el"]),
                       T_min=float(T[valid].min()) if valid.any() else None)
        print("composite %s -> %s  %d bytes   alpha coverage %.3f" % (w, dst, info[w]["bytes"], float(alpha.mean())))
    save_json(os.path.join(BD, "backdrop.json"), dict(shell_radius=R_SHELL, center_blender=[float(x) for x in CAMB], haze=HAZE, **info))
    return info


def look(cam=CAM_PITCHER, res=(960, 443), expo=1.0, name="backdrop_pitcher.png"):
    """Numpy preview: sky + backdrop as the game camera sees them (no stage), same filmic curve as the sky checks."""
    sky_at = sky_sampler()
    W, H = res
    pos, lk = np.array(cam["pos"], float), np.array(cam["look"], float)
    f = lk - pos; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    t = math.tan(math.radians(cam["vfov"]) / 2)
    X, Y = np.meshgrid(((np.arange(W) + 0.5) / W * 2 - 1) * t * W / H, (1 - (np.arange(H) + 0.5) / H * 2) * t)
    d = f[None, None] + X[..., None] * r + Y[..., None] * u
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    az = np.degrees(np.arctan2(-d[..., 0], d[..., 2])); el = np.degrees(np.arcsin(np.clip(d[..., 1], -1, 1)))
    img = sky_at(az, el).copy()
    for w, V in (("wide", WIDE), ("hero", HERO)):
        p = os.path.join(BD, w + "_lin.npy")
        if not os.path.exists(p):
            continue
        L = np.load(p); Hh, Ww = L.shape[:2]
        mx = ((az - V["az"][0]) / (V["az"][1] - V["az"][0]) * Ww - 0.5).astype(np.float32)
        my = ((V["el"][1] - el) / (V["el"][1] - V["el"][0]) * Hh - 0.5).astype(np.float32)
        s = cv2.remap(L, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        inside = (mx >= -0.5) & (mx <= Ww - 0.5) & (my >= -0.5) & (my <= Hh - 0.5)
        a = (s[..., 3] * inside)[..., None]
        img = img * (1 - a) + s[..., :3] * a
    c = img * expo
    c = c / (1 + c) * 1.25
    out = (np.clip(c, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[:, :, ::-1]
    cv2.imwrite(os.path.join(PREV, name), out)
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "preview":
        render(scale=1 / 3, samples=10)
        composite(scale=1 / 3)
    elif mode == "comp":
        composite(scale=float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
    else:
        render(scale=1.0, samples=int(os.environ.get("BD_SAMPLES", "40")))
        composite()
    look()
    look(dict(pos=(0.0, 9.0, -14.0), look=(0.0, 4.0, 10.0), vfov=45.0), name="backdrop_high.png")
