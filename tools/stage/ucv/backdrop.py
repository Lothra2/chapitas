"""Step: the painted far backdrop of the UCV stage.

  backdrop_avila  hero window toward the north (what the long lens of the batter looks at): the mountain with its folds,
                  the cloud belt on the crest, generic towers of the city at its foot, the trees of the campus
  backdrop_fondo  ring for the rest of the horizon: the same mountain running east and west, the hills of the south

Everything is rendered here from a procedural height field (column marching in polar coordinates around the batting
camera) and shaded with the stage sun and sky; the sky behind comes from the 16k HDRI through sky.Sky, so the window
continues the dome exactly.  Clouds of the belt are real cloud pixels of that HDRI, keyed and laid over the crest.

The textures store radiance / K (sRGB encoded); K goes into work/backdrop.json and becomes the base colour factor of
the two unlit materials.

    python3 backdrop.py [--quick]      --quick: quarter resolution, previews only
"""
import cfg
from cfg import *
import sys, math
import numpy as np, cv2
import sky as SKY

K = 2.0                                   # radiance stored in the textures is divided by this
AVILA = dict(az=(-26.0, 26.0), el=(-1.5, 14.5), size=(4096, 1024))
FONDO = dict(az=(-180.0, 180.0), el=(-2.0, 9.25), size=(4096, 256))
SUN = None                                # to-sun in (east, north, up), set in main()
YC, Y0 = 8500.0, 3300.0                   # crest line and foot of the massif (metres north of the camera)
EYE = 1.55

_tabs = {}


def vn(x, y, seed):
    """Smooth value noise in [0, 1] on arbitrary points (period 256 lattice cells)."""
    if seed not in _tabs:
        _tabs[seed] = np.random.RandomState(seed).rand(257, 257).astype(np.float32)
        _tabs[seed][256] = _tabs[seed][0]; _tabs[seed][:, 256] = _tabs[seed][:, 0]
    g = _tabs[seed]
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    fx0 = np.floor(x); fy0 = np.floor(y)
    ix = fx0.astype(np.int64) & 255; iy = fy0.astype(np.int64) & 255
    tx = (x - fx0).astype(np.float32); ty = (y - fy0).astype(np.float32)
    tx = tx * tx * (3 - 2 * tx); ty = ty * ty * (3 - 2 * ty)
    a = g[iy, ix]; b = g[iy, ix + 1]; c = g[iy + 1, ix]; d = g[iy + 1, ix + 1]
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty


def fbm(x, y, seed, octaves=4, gain=0.5):
    out = 0.0; amp = 1.0; tot = 0.0
    for o in range(octaves):
        out = out + amp * vn(x * (2 ** o) + 17.3 * o, y * (2 ** o) - 9.1 * o, seed + o)
        tot += amp; amp *= gain
    return out / tot


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------------------------------------ the land
CREST_K = 0.9          # the summit stands 7.8 degrees above the batter's horizon: the phone frame ends at 9.3, so the sky shows over it


def crest(x):
    """Height of the crest of the massif above the street, by the bearing of the crest point (metres)."""
    az = np.degrees(np.arctan2(x, YC))
    h = (1140.0 + 135 * np.exp(-((az + 3.5) / 4.2) ** 2) - 120 * np.exp(-((az - 6.5) / 4.0) ** 2) + 70 * np.exp(-((az + 12.0) / 2.6) ** 2)
         + 300 * sstep(9, 33, az) + 130 * np.exp(-((az - 35) / 6.0) ** 2) + 200 * np.exp(-((az - 49) / 7.0) ** 2) - 160 * np.exp(-((az - 42) / 3.0) ** 2)
         - 150 * sstep(-8, -42, az) + 60 * np.exp(-((az + 19) / 4.0) ** 2))
    h = h + 90 * (vn(x / 2600.0, 3.3, 5) - 0.5) + 60 * (vn(x / 640.0, 7.7, 6) - 0.5) + 30 * (vn(x / 210.0, 1.7, 7) - 0.5) + 9 * (vn(x / 60.0, 4.1, 8) - 0.5)
    return CREST_K * h


def spurs(x, y):
    """Spurs and ravines of the south face: 1 on the back of a spur, 0 in the bed of a ravine."""
    xx = x + 380 * (vn(y / 1500.0, x / 5200.0, 11) - 0.5) + 0.12 * (y - Y0) * (vn(x / 3600.0, 0.5, 12) - 0.5)
    r1 = 1 - np.abs(2 * vn(xx / 1150.0, y / 6000.0, 13) - 1)
    r2 = 1 - np.abs(2 * vn(xx / 470.0, y / 2300.0, 14) - 1)
    r3 = 1 - np.abs(2 * vn(xx / 190.0, y / 900.0, 15) - 1)
    v2 = np.abs(2 * vn(xx / 520.0 + 31.0, y / 2600.0, 18) - 1) ** 0.7                       # sharp beds of the ravines
    return 0.40 * r1 ** 1.3 + 0.22 * r2 + 0.14 * r3 + 0.24 * v2


def south_hills(x, y):
    yy = -y
    band = np.exp(-((yy - 2350) / 900.0) ** 2)
    n = fbm(x / 1500.0, y / 1500.0, 21, 4)
    h = band * (60 + 250 * np.clip(n - 0.22, 0, 1)) + 26 * sstep(900, 1800, yy) * vn(x / 420.0, y / 420.0, 25)
    return h * sstep(700, 1500, yy)


def terrain(x, y):
    """Height above the street (metres) at x east, y north of the batting camera."""
    t = (y - Y0) / (YC - Y0)
    tc = np.clip(t, 0, 1)
    hc = crest(x)
    up = 0.62 * tc + 0.38 * tc ** 3                                      # gentle foot, steep top
    sp = spurs(x, y)
    amp = 520.0 * np.clip(np.sin(np.pi * tc), 0, 1) ** 0.6 * (1 - 0.45 * tc) + 60.0 * tc
    massif = hc * up + amp * (sp - 0.58) * np.clip(tc * 6, 0, 1) + (16 * (vn(x / 75.0, y / 75.0, 16) - 0.5) + 7 * (vn(x / 28.0, y / 28.0, 17) - 0.5)) * np.clip(tc * 4, 0, 1)
    north = hc * np.clip(1 - (y - YC) / 2600.0, 0, 1)
    massif = np.where(t <= 1, np.minimum(massif, hc + 0.0), north)
    lomas = 130 * np.exp(-((y - 2550) / 520.0) ** 2) * np.clip(fbm(x / 900.0, y / 900.0, 31, 3) * 1.9 - 0.52, 0, 1) * (1 + 0.5 * (vn(x / 140.0, y / 140.0, 33) - 0.5))
    floor = 10 * (vn(x / 800.0, y / 800.0, 41) - 0.5) + 4.0
    return np.maximum(np.maximum(np.where(y > Y0, massif, 0.0), lomas), 0.0) + floor + south_hills(x, y)


def cloud_shadow(x, y):
    """Shadows of the cumulus drifting over the land: 1 in the sun, about 0.3 under a cloud."""
    n = fbm(x / 2600.0 + 3.0, y / 1900.0 + 11.0, 91, 3)
    return 1 - 0.72 * sstep(0.54, 0.66, n)


def shade_land(X, Y, H, sky_h):
    """Radiance of terrain samples (..., 3) before the aerial perspective."""
    d = 7.0
    gx = (terrain(X + d, Y) - H) / d * RELIEF                           # the relief is exaggerated a little for the light
    gy = (terrain(X, Y + d) - H) / d
    nz = 1.0 / np.sqrt(1 + gx * gx + gy * gy)
    nx, ny = -gx * nz, -gy * nz
    ndl = np.clip(nx * SUN[0] + ny * SUN[1] + nz * SUN[2], 0, 1)
    # cast shadows: march toward the sun on a coarser grid
    step = (slice(None, None, 3), slice(None, None, 2))
    Xs, Ys, Hs = X[step], Y[step], H[step]
    occ = np.zeros_like(Hs)
    hz = math.hypot(SUN[0], SUN[1])
    for dd in (50, 120, 220, 360, 560, 820, 1200):
        ht = terrain(Xs + SUN[0] / hz * dd, Ys + SUN[1] / hz * dd) - (Hs + dd * SUN[2] / hz)
        occ = np.maximum(occ, np.clip(ht / (0.03 * dd + 6.0), 0, 1))
    sh = cv2.resize((1 - occ).astype(np.float32), (H.shape[1], H.shape[0]), interpolation=cv2.INTER_LINEAR)
    sh = sh * cloud_shadow(X, Y)
    slope = np.sqrt(gx * gx + gy * gy)
    # ---- what grows where
    sp = spurs(X, Y)
    t = np.clip((Y - Y0) / (YC - Y0), 0, 1)
    on_massif = (Y > Y0) & (H > 40)
    n_big = fbm(X / 900.0, Y / 900.0, 51, 3)
    rr_ = np.sqrt(X * X + Y * Y) / 8000.0                                 # the grain of the canopy keeps its size on the screen
    n_can = vn(X / (22.0 * rr_ + 3.0), Y / (22.0 * rr_ + 3.0), 55) * 0.6 + vn(X / (9.0 * rr_ + 1.2), Y / (9.0 * rr_ + 1.2), 56) * 0.4
    forest = np.array([0.030, 0.055, 0.022], np.float32); forest2 = np.array([0.046, 0.078, 0.026], np.float32)
    grass = np.array([0.165, 0.150, 0.060], np.float32); high = np.array([0.085, 0.105, 0.055], np.float32)
    rock = np.array([0.21, 0.18, 0.15], np.float32)
    alb = forest[None, None] + (forest2 - forest)[None, None] * n_big[..., None]
    g = sstep(0.56, 0.80, sp + 0.3 * (n_big - 0.5)) * sstep(0.02, 0.22, t) * (1 - sstep(0.42, 0.74, t + 0.2 * (n_big - 0.5)))     # dry grass on the backs of the lower spurs
    alb = alb * (1 - g[..., None]) + grass[None, None] * g[..., None]
    hi = sstep(0.80, 0.98, t + 0.08 * (n_big - 0.5))[..., None]
    alb = alb * (1 - 0.5 * hi) + high[None, None] * 0.5 * hi
    scar = (sstep(0.85, 1.15, slope) * sstep(0.60, 0.70, vn(X / 130.0, Y / 130.0, 57)))[..., None] * on_massif[..., None] * SCARS
    alb = alb * (1 - scar) + rock[None, None] * scar
    alb = alb * (0.78 + 0.44 * n_can[..., None] * (1 - 0.6 * g[..., None]))
    town = (~on_massif)[..., None]
    roofs = sstep(0.60, 0.70, vn(X / 16.0, Y / 16.0, 58))[..., None] * (H < 60)[..., None]
    low = np.array([0.036, 0.062, 0.024], np.float32)[None, None] * (0.6 + 0.8 * n_can[..., None])
    low = low * (1 - 0.7 * roofs) + np.array([0.30, 0.27, 0.24], np.float32)[None, None] * 0.7 * roofs
    alb = np.where(town, low, alb)
    ao = np.clip(0.30 + 0.5 * nz + 0.9 * (sp - 0.5), 0.15, 1.0)
    bump = 0.84 + 0.32 * n_can                                             # crowns catch or lose the sun
    E = (4.0 * np.array(SKYINFO["sun_color"], np.float32))[None, None] * (ndl * sh * bump)[..., None] + sky_h[None, None] * ao[..., None]
    return alb * E / np.pi


TAU = np.array([70000.0, 52000.0, 36000.0], np.float32)
INSCATTER = np.array([0.21, 0.29, 0.41], np.float32)
RELIEF = 1.5
SCARS = 1.0


def aerial(L, dist, haze_col=None):
    T = np.exp(-dist[..., None] / TAU)
    return L * T + INSCATTER * (1 - T)


# ------------------------------------------------------------------------------------------------ the city
def buildings(rng, n, az_rng, dist_rng, h_rng, w_rng, tall=()):
    out = []
    for i in range(n):
        az = rng.uniform(*az_rng); d = rng.uniform(*dist_rng)
        h = rng.uniform(*h_rng) * (0.6 + 0.8 * rng.random() ** 2); w = rng.uniform(*w_rng)
        out.append(dict(az=az, d=d, h=h, w=w, dep=rng.uniform(12, 26), kind=int(rng.integers(0, 4)), tone=rng.uniform(0.75, 1.15), pal=int(rng.integers(0, 6))))
    for (az, d, h, w) in tall:
        out.append(dict(az=az, d=d, h=h, w=w, dep=24.0, kind=int(rng.integers(0, 4)), tone=rng.uniform(0.9, 1.1), pal=int(rng.integers(0, 6))))
    return out


PAL = [(0.36, 0.35, 0.32), (0.40, 0.38, 0.32), (0.30, 0.31, 0.32), (0.38, 0.30, 0.24), (0.26, 0.30, 0.33), (0.43, 0.42, 0.39)]


def draw_buildings(img, zbuf, az_deg, el_deg, blds, sky_h, haze_col, sky_v):
    """Boxes seen from the camera: the south face plus the east or west one, ribbon windows, a roof line."""
    Hh, W = img.shape[:2]
    az0, az1 = az_deg[0], az_deg[-1]; el_top, el_bot = el_deg[0], el_deg[-1]
    px_az = (W - 1) / (az1 - az0); px_el = (Hh - 1) / (el_top - el_bot)
    sunc = 4.0 * np.array(SKYINFO["sun_color"], np.float32)
    for b in sorted(blds, key=lambda b: -b["d"]):
        d = b["d"]; a = math.radians(b["az"])
        x, y = d * math.sin(a), d * math.cos(a)
        base = float(terrain(np.array([x]), np.array([y]))[0])
        if base > 260:
            continue
        wdeg = math.degrees(b["w"] / d); ddeg = math.degrees(b["dep"] / d) * abs(math.sin(a)) * 1.0 + math.degrees(b["dep"] / d) * 0.25
        e0 = math.degrees(math.atan2(base - EYE - 3, d)); e1 = math.degrees(math.atan2(base + b["h"] - EYE, d))
        west_side = b["az"] > 0                      # we see the west face of what stands east of us, and the other way round
        ca0 = b["az"] - wdeg / 2; ca1 = b["az"] + wdeg / 2
        sa0, sa1 = (ca0 - ddeg, ca0) if west_side else (ca1, ca1 + ddeg)
        col = np.array(PAL[b["pal"]], np.float32) * b["tone"]
        floors = max(3, int(b["h"] / 3.1))
        for (fa0, fa1, ndl, side) in ((ca0, ca1, max(0.0, -SUN[1]), False), (sa0, sa1, max(0.0, -SUN[0]) if west_side else max(0.0, SUN[0]), True)):
            j0 = int(round((fa0 - az0) * px_az)); j1 = int(round((fa1 - az0) * px_az))
            i0 = int(round((el_top - e1) * px_el)); i1 = int(round((el_top - e0) * px_el))
            if j1 <= j0:
                j1 = j0 + 1
            j0c, j1c, i0c, i1c = max(j0, 0), min(j1, W), max(i0, 0), min(i1, Hh)
            if j1c <= j0c or i1c <= i0c:
                continue
            ii = np.arange(i0c, i1c)[:, None]; jj = np.arange(j0c, j1c)[None, :]
            fv = (i1 - ii) / max(1, i1 - i0) * floors                  # floors from the ground
            fu = (jj - j0) / max(1, j1 - j0)
            E = sunc * ndl + sky_v
            wall = col[None, None] * E[None, None] / np.pi
            frac = fv - np.floor(fv)
            if b["kind"] == 0:                                           # ribbon windows
                win = (frac > 0.38) & (frac < 0.86)
            elif b["kind"] == 1:                                         # punched windows
                nb = max(2, int(b["w"] / 3.4))
                win = (frac > 0.3) & (frac < 0.82) & (np.mod(fu * nb, 1.0) > 0.22) & (np.mod(fu * nb, 1.0) < 0.78)
            elif b["kind"] == 2:                                         # balconies: deep shadow under each slab
                win = frac > 0.52
            else:                                                        # curtain wall
                win = (frac > 0.12) & (np.mod(fu * max(3, int(b["w"] / 1.6)), 1.0) > 0.1)
            win = win & (fv < floors - 0.25) & (fv > 0.6)
            glass = np.array([0.06, 0.075, 0.085], np.float32)[None, None] * (0.5 + 1.6 * (ndl > 0.4)) + haze_col[None, None] * (0.10 if b["kind"] != 3 else 0.28)
            rowv = 0.82 + 0.36 * vn(np.floor(fv) * 0.731 + b["az"] * 3.0, np.floor(fu * max(2, int(b["w"] / 3.4))) * 0.577 + b["d"] * 0.01, 62)
            lit_room = (vn(np.floor(fv) * 1.31 + b["d"] * 0.07, np.floor(fu * max(2, int(b["w"] / 3.4))) * 1.77 + b["az"], 63) > 0.72)
            glass = glass * rowv[..., None] + lit_room[..., None] * wall * 0.55        # curtains and blinds behind some windows
            c = np.where(win[..., None], glass, wall)
            c = c * np.where(fv > floors - 0.25, 0.72, 1.0)[..., None]              # parapet line
            c = c * np.where(fv < 1.0, 0.62, 1.0)[..., None]                        # the ground floor is in the shade of trees and awnings
            c = c * (0.86 + 0.14 * np.clip(fv / floors, 0, 1))[..., None]            # grime toward the street
            c = c * (0.94 + 0.12 * vn(ii * 0.37 + b["az"] * 7, jj * 0.11, 61)[..., None])
            c = aerial(c, np.full(c.shape[:2], d * 3.0, np.float32))
            vis = zbuf[i0c:i1c, j0c:j1c] > d
            sub = img[i0c:i1c, j0c:j1c]
            sub[vis] = c[vis]
            zb = zbuf[i0c:i1c, j0c:j1c]; zb[vis] = d
        # roof box (tank or lift room)
        j0 = int(round((b["az"] - wdeg * 0.18 - az0) * px_az)); j1 = int(round((b["az"] + wdeg * 0.2 - az0) * px_az))
        e2 = math.degrees(math.atan2(base + b["h"] + 3.5 - EYE, d))
        i0 = int(round((el_top - e2) * px_el)); i1 = int(round((el_top - e1) * px_el))
        j0c, j1c, i0c, i1c = max(j0, 0), min(j1, W), max(i0, 0), min(i1, Hh)
        if j1c > j0c and i1c > i0c:
            c = aerial((col * 0.8 * (sunc * 0.3 + sky_v) / np.pi)[None, None] * np.ones((i1c - i0c, j1c - j0c, 1), np.float32), np.full((i1c - i0c, j1c - j0c), d, np.float32), haze_col)
            vis = zbuf[i0c:i1c, j0c:j1c] > d
            img[i0c:i1c, j0c:j1c][vis] = c[vis]


def draw_trees(img, az_deg, el_deg, rng, n, el_rng, size_rng, haze_col, sky_h, dist=600.0, az_rng=None, mask=None):
    """Crowns of nearby trees along the bottom: lit from the west and from above."""
    Hh, W = img.shape[:2]
    az0, az1 = az_deg[0], az_deg[-1]; el_top, el_bot = el_deg[0], el_deg[-1]
    px_az = (W - 1) / (az1 - az0); px_el = (Hh - 1) / (el_top - el_bot)
    sunc = 4.0 * np.array(SKYINFO["sun_color"], np.float32)
    items = []
    for i in range(n):
        a = rng.uniform(*(az_rng or (az0, az1)))
        e = rng.uniform(*el_rng) ** 1.0
        items.append((e, a, rng.uniform(*size_rng)))
    for e, a, sz in sorted(items, key=lambda t: -t[0]):                 # the lower ones are nearer: draw them last
        rx = sz * rng.uniform(0.8, 1.4); ry = sz * rng.uniform(0.5, 0.8)
        j0 = int((a - rx - az0) * px_az); j1 = int((a + rx - az0) * px_az) + 1
        i0 = int((el_top - e - ry) * px_el); i1 = int((el_top - e + ry) * px_el) + 1
        j0c, j1c, i0c, i1c = max(j0, 0), min(j1, W), max(i0, 0), min(i1, Hh)
        if j1c <= j0c or i1c <= i0c:
            continue
        ii = np.arange(i0c, i1c)[:, None]; jj = np.arange(j0c, j1c)[None, :]
        u = ((jj / px_az + az0) - a) / rx; v = ((el_top - ii / px_el) - e) / ry
        kx = 6.0 / max(2.0, rx * px_az); ky = 6.0 / max(2.0, ry * px_el)      # lumps of foliage scale with the crown
        lump = (vn(jj * kx * 0.33 + a * 3.1, ii * ky * 0.33 + e * 5.3, 71) * 0.45 + vn(jj * kx + a, ii * ky + e * 3.0, 72) * 0.35
                + vn(jj * kx * 2.7, ii * ky * 2.7 + a, 73) * 0.20)
        rr = u * u + v * v + (lump - 0.5) * 1.5
        inside = rr < 1.0
        rad = np.sqrt(np.clip(u * u + v * v, 0, 1))
        nxs = u / np.maximum(rad, 1e-3); nys = v / np.maximum(rad, 1e-3)
        lit = np.clip(0.30 + 0.38 * (-0.72 * nxs + 0.69 * nys) * rad + 0.85 * (lump - 0.42), 0.03, 1)
        alb = np.array([0.036, 0.066, 0.020], np.float32) * rng.uniform(0.75, 1.25) * np.array([rng.uniform(0.85, 1.3), 1.0, rng.uniform(0.7, 1.2)], np.float32)
        c = alb[None, None] * (sunc[None, None] * lit[..., None] * 0.85 + sky_h[None, None] * 0.45) / np.pi
        c = aerial(c, np.full(c.shape[:2], dist * (1.0 + 2.0 * max(0.0, (e - el_rng[0]) / max(1e-3, el_rng[1] - el_rng[0]))), np.float32), haze_col)
        sub = img[i0c:i1c, j0c:j1c]
        sub[inside] = c[inside]
        if mask is not None:
            mask[i0c:i1c, j0c:j1c][inside] = 1.0


# ------------------------------------------------------------------------------------------------ one panorama
def render(spec, scale=1.0, hero=True, tag=""):
    global SCARS
    SCARS = 1.0 if hero else 0.0
    W = int(spec["size"][0] * scale); Hh = int(spec["size"][1] * scale)
    az_deg = spec["az"][0] + (spec["az"][1] - spec["az"][0]) * (np.arange(W) + 0.5) / W
    el_deg = spec["el"][1] - (spec["el"][1] - spec["el"][0]) * (np.arange(Hh) + 0.5) / Hh
    sk = SKY.Sky()
    A, E = np.meshgrid(np.radians(az_deg), np.radians(el_deg))
    az3 = np.arctan2(-np.cos(A), np.sin(A))                              # three.js azimuth atan2(z, x) of the direction (sin a, ., -cos a)
    sky = sk.sample16(np.maximum(E, math.radians(0.3)), az3) if hero else sk.sample(np.maximum(E, math.radians(0.3)), az3)
    sky = np.asarray(sky, np.float32)
    sky_h = np.array(SKYINFO["E_sky_h"], np.float32)
    sky_v = sky_h * 0.55
    # haze colour per column: the sky just above the horizon in that direction (smooth)
    hz = sk.sample(np.full(W, math.radians(2.5)), az3[0], blur=6.0)
    hz = cv2.GaussianBlur(np.asarray(hz, np.float32).reshape(1, W, 3), (0, 0), max(2.0, W / 40.0)).reshape(W, 3)
    haze_col = hz.mean(0) * np.array([0.92, 0.97, 1.04], np.float32)
    # ---- the land: column marching in blocks
    if hero:
        r = np.concatenate([np.geomspace(260.0, 3300.0, 260, endpoint=False), np.linspace(3300.0, 9300.0, int(1500 * max(scale, 0.3)), endpoint=False),
                            np.geomspace(9300.0, 16000.0, 60)])
    else:
        r = np.concatenate([np.geomspace(260.0, 3300.0, 260, endpoint=False), np.linspace(3300.0, 9300.0, 420, endpoint=False), np.geomspace(9300.0, 30000.0, 120)])
    N = len(r)
    img = sky.copy()
    zbuf = np.full((Hh, W), 1e9, np.float32)
    land = np.zeros((Hh, W), bool)
    order = el_deg[::-1]                                                 # ascending elevations
    B = 256
    for j0 in range(0, W, B):
        azb = az_deg[j0:j0 + B]
        a = np.radians(azb)[None, :]
        X = (r[:, None] * np.sin(a)).astype(np.float32); Y = (r[:, None] * np.cos(a)).astype(np.float32)
        Ht = terrain(X, Y)
        L = shade_land(X, Y, Ht, sky_h)
        L = aerial(L, np.broadcast_to(r[:, None], Ht.shape).astype(np.float32))
        Eang = np.degrees(np.arctan2(Ht - EYE, r[:, None]))
        Emax = np.maximum.accumulate(Eang, axis=0)
        for jj in range(len(azb)):
            j = j0 + jj
            k = np.searchsorted(Emax[:, jj], order, side="left")[::-1]
            hit = k < N
            kk = np.minimum(k, N - 1)
            img[hit, j] = L[kk[hit], jj]
            zbuf[hit, j] = r[kk[hit]]
            land[hit, j] = True
    # ---- the belt of cumulus on the crest: cloud pixels of the dome, taken a few degrees higher and keyed by whiteness
    if hero:
        crest_el = np.degrees(np.arctan2(crest(YC * np.tan(np.radians(az_deg))) - EYE, YC / np.cos(np.radians(az_deg))))
        drop = 2.3                                                        # the row of small cumulus of the horizon, brought up to the crest
        e_src = E - math.radians(drop)
        src = np.asarray(sk.sample16(np.maximum(e_src, math.radians(0.3)), az3), np.float32)
        mx = src.max(-1); mn = src.min(-1)
        white = mn / np.maximum(mx, 1e-4)
        key = sstep(0.58, 0.80, white) * sstep(math.radians(2.6), math.radians(3.4), e_src)
        band = np.exp(-(np.clip(el_deg[:, None] - (crest_el[None, :] - 0.5), None, 0) / 1.5) ** 2) * np.exp(-(np.clip(el_deg[:, None] - (crest_el[None, :] - 0.5), 0, None) / 1.0) ** 2)
        gaps = sstep(0.34, 0.60, fbm((az_deg[None, :] + 80) / 8.0, el_deg[:, None] / 7.0 + 3.0, 81, 3))
        gaps = gaps * (1 - 0.95 * np.exp(-((az_deg[None, :] + 3.5) / 3.0) ** 2))          # the summit in the middle stays clear
        a = np.clip(key * band * gaps * 1.3, 0, 1)[..., None]
        img = img * (1 - a) + src * a
        zbuf = np.where(a[..., 0] > 0.5, 7000.0, zbuf)
    # ---- a small tower on the middle summit (a nub, as every city has on its mountain)
    az_t = -3.5
    x_t = YC * math.tan(math.radians(az_t)); d_t = YC / math.cos(math.radians(az_t))
    e_b = math.degrees(math.atan2(float(crest(np.array([x_t]))[0]) - EYE - 6, d_t)); e_t = math.degrees(math.atan2(float(crest(np.array([x_t]))[0]) - EYE + 38, d_t))
    if az_deg[0] < az_t < az_deg[-1]:
        px_az = (W - 1) / (az_deg[-1] - az_deg[0]); px_el = (Hh - 1) / (el_deg[0] - el_deg[-1])
        jc = (az_t - az_deg[0]) * px_az; hw = max(0.5, math.degrees(4.5 / d_t) * px_az)
        i0 = int((el_deg[0] - e_t) * px_el); i1 = int((el_deg[0] - e_b) * px_el) + 1
        j0 = int(jc - hw); j1 = int(jc + hw) + 1
        c = aerial(np.array([[0.42, 0.42, 0.42]], np.float32) * (4.0 * 0.3 + sky_v) / np.pi, np.array([d_t], np.float32), haze_col)[0]
        img[max(i0, 0):i1, max(j0, 0):j1] = c
    # ---- the city at the foot, then the trees of the campus
    rng = np.random.default_rng(7 if hero else 9)
    if hero:
        blds = buildings(rng, 150, (az_deg[0] - 1, az_deg[-1] + 1), (1100, 3100), (22, 70), (16, 44),
                         tall=((-14.5, 2100, 128, 30), (-11.8, 2500, 98, 34), (4.2, 1900, 104, 28), (9.5, 2700, 138, 32), (17.0, 2300, 92, 40),
                               (-21.0, 1700, 86, 36), (22.5, 2900, 120, 30), (-5.5, 2850, 82, 44), (13.0, 1500, 70, 30)))
    else:
        blds = buildings(rng, 520, (-180, 180), (900, 3200), (14, 60), (14, 40),
                         tall=((-14.5, 2100, 128, 30), (-11.8, 2500, 98, 34), (4.2, 1900, 104, 28), (9.5, 2700, 138, 32), (17.0, 2300, 92, 40),
                               (-21.0, 1700, 86, 36), (22.5, 2900, 120, 30), (-5.5, 2850, 82, 44), (13.0, 1500, 70, 30),
                               (150.0, 1900, 80, 30), (171.0, 2300, 96, 34), (-158.0, 2100, 88, 30), (-140.0, 1700, 70, 36), (128.0, 2500, 90, 30), (-172.0, 2600, 76, 40)))
    draw_buildings(img, zbuf, az_deg, el_deg, blds, sky_h, haze_col, sky_v)
    near = np.zeros((Hh, W), np.float32)
    draw_trees(img, az_deg, el_deg, rng, int(1100 if hero else 5200), (-2.2, 1.1), (0.3, 0.8) if hero else (0.5, 1.3), haze_col, sky_h, mask=near)
    alpha = np.ones((Hh, W), np.float32)
    if hero:                                                             # fade into the dome at the top and at both sides
        alpha *= sstep(spec["el"][1], spec["el"][1] - 1.6, el_deg)[:, None]
        alpha *= (sstep(spec["az"][0], spec["az"][0] + 2.2, az_deg) * sstep(spec["az"][1], spec["az"][1] - 2.2, az_deg))[None, :]
    else:                                                                # the ring only carries the land: sky pixels are transparent
        solid = land | (near > 0) | (zbuf < 1e8)
        soft = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 0.7)
        alpha = np.clip(soft * 2 - 0.5, 0, 1) * 1.0
        alpha = np.maximum(alpha, solid.astype(np.float32) * 0.999)
    return img, alpha, dict(az=az_deg, el=el_deg)


def encode(img, alpha, path, q=90):
    v = np.clip(img / K, 0, None)
    v = np.where(v > 0.8, 0.8 + (1 - np.exp(-(v - 0.8) / 0.2)) * 0.2, v)   # soft shoulder: the brightest cloud tops roll off
    rgba = np.dstack([srgb_oetf(np.clip(v, 0, 1)), alpha])
    if alpha.min() < 0.999:
        from scipy import ndimage
        idx = ndimage.distance_transform_edt(alpha < 0.02, return_distances=False, return_indices=True)
        rgba[..., :3] = rgba[..., :3][idx[0], idx[1]]
    from PIL import Image
    tmp = path + ".tmp.webp"
    Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(tmp, "WEBP", quality=q, method=6, exact=True)
    os.replace(tmp, path)
    return os.path.getsize(path)


def tonemap(img, expo=1.3):
    c = np.clip(img * expo, 0, None)
    c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14)             # ACES fit, what a game would do
    return (np.clip(c, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[:, :, ::-1]


def main():
    global SUN, SKYINFO
    quick = "--quick" in sys.argv
    SKYINFO = load_json(os.path.join(WORK, "sky.json"))
    sd = SKYINFO["sun_dir_game"]
    SUN = np.array([sd[0], -sd[2], sd[1]])                                # (east, north, up)
    sc = (0.5 if "--half" in sys.argv else 0.25) if quick else 1.0
    img, alpha, info = render(AVILA, sc, hero=True)
    cv2.imwrite(os.path.join(PREV, "backdrop_avila%s.jpg" % ("_q" if quick else "")), tonemap(img) if quick else cv2.resize(tonemap(img), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    Wc = img.shape[1]; Hc = img.shape[0]
    crop = img[int(Hc * (14.5 - 10.5) / 16):int(Hc * (14.5 - 1.5) / 16), int(Wc * (26 - 13) / 52):int(Wc * (26 + 9) / 52)]
    cv2.imwrite(os.path.join(PREV, "backdrop_avila_centro%s.jpg" % ("_q" if quick else "")), tonemap(crop), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not quick:
        n = encode(img, alpha, os.path.join(WORK, "tex", "backdrop_avila_base.webp"), q=92)
        print("backdrop_avila", img.shape, n, "bytes; radiance p50 %.3f p99 %.3f max %.2f" % (np.percentile(img, 50), np.percentile(img, 99), img.max()))
    img2, alpha2, info2 = render(FONDO, 0.5 if quick else 1.0, hero=False)
    cv2.imwrite(os.path.join(PREV, "backdrop_fondo%s.jpg" % ("_q" if quick else "")), tonemap(img2 * alpha2[..., None] + 0.5 * (1 - alpha2[..., None])), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not quick:
        n2 = encode(img2, alpha2, os.path.join(WORK, "tex", "backdrop_fondo_base.webp"), q=86)
        print("backdrop_fondo", img2.shape, n2, "bytes")
        save_json(os.path.join(WORK, "backdrop.json"), dict(K=K, avila=dict(az=AVILA["az"], el=AVILA["el"], size=AVILA["size"]), fondo=dict(az=FONDO["az"], el=FONDO["el"], size=FONDO["size"])))


if __name__ == "__main__":
    main()
