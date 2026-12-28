"""Step: the painted far backdrop of the Cancha de Honor stage, at nightfall.

  backdrop_avila  window toward the north (what the batter looks at): El Avila with its folds, the lit Christmas cross and the small round
                  hotel on the ridge, the lights of the city at its foot, dark trees of the campus
  backdrop_fondo  ring for the rest of the horizon: hills with ranchos lit, buildings, trees, and in the south-west and south-east the
                  light towers of the baseball stadium, lit because there is a game tonight

Rendered from a procedural height field (column marching in polar coordinates around the batting camera) and shaded with the dusk sky:
no sun, a last glow from the west.  The sky behind is the dome itself (sky.Cielo), so the window continues it.
Textures store radiance / K (sRGB encoded); K goes into work/backdrop.json and becomes the base colour factor of the two unlit materials.

    python3 backdrop.py [--quick]      --quick: quarter resolution, previews only
"""
import cfg
from cfg import *
import sys, math
import numpy as np, cv2
import sky as SKY
import vista

K = 1.6
AVILA = dict(az=(-30.0, 30.0), el=(-1.5, 13.5), size=(4096, 1024))
FONDO = dict(az=(-180.0, 180.0), el=(-2.0, 9.5), size=(4096, 256))
YC, Y0 = 8500.0, 3300.0                   # crest line and foot of the massif (metres north of the camera)
EYE = 1.55
CRUZ = dict(az=11.2, el=6.15, alto=0.62)  # bearing, elevation of its centre, height of the drawing in degrees
HOTEL = dict(az=-9.3)

U = SKY.generic_ucv_sky                   # (numeric helpers of the UCV sky step)


def _ucv():
    """Noise and terrain helpers of the UCV backdrop."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ucv_backdrop", os.path.join(STAGE_TOOLS, "ucv", "backdrop.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


B = _ucv()
vn, fbm, sstep = B.vn, B.fbm, B.sstep


def crest(x):
    """Height of the crest above the street by the bearing of the crest point: a rounded shoulder at the left, a saddle in the middle where the
    Olympic tribune stands, a higher broad double summit at the right that falls away in soft steps."""
    az = np.degrees(np.arctan2(x, YC))
    pts = np.array([[-180, 2.4], [-60, 3.2], [-44, 4.6], [-34, 5.7], [-26, 5.9], [-19, 6.35], [-14, 6.15], [-9.5, 5.75], [-5, 5.0], [-1.5, 4.75], [2.0, 5.15], [6.0, 6.35], [9.5, 7.35],
                    [12.5, 7.75], [15.5, 7.35], [18.5, 7.65], [22, 7.0], [27, 6.0], [33, 5.3], [44, 4.1], [60, 3.0], [180, 2.4]])
    a = np.interp(az, pts[:, 0], pts[:, 1])
    fino = np.linspace(-190, 190, 3801); s = np.interp(fino, pts[:, 0], pts[:, 1])
    s = cv2.GaussianBlur(s.astype(np.float32)[None], (0, 0), 14)[0]
    a = np.interp(az, fino, s)
    h = np.tan(np.radians(a)) * YC / np.maximum(np.cos(np.radians(az)), 0.25) + EYE
    h = h + 80 * (vn(x / 2300.0, 3.3, 5) - 0.5) + 62 * (vn(x / 640.0, 7.7, 6) - 0.5) + 30 * (vn(x / 210.0, 1.7, 7) - 0.5) + 10 * (vn(x / 60.0, 4.1, 8) - 0.5)
    return h


B.crest = crest
TAU = np.array([15000.0, 12500.0, 10500.0], np.float32)          # the air of the valley at nightfall


def shade_land(X, Y, H, skyc):
    """Radiance of terrain samples: forest under the dusk sky, a warm rim on what faces the west, the glow of the city on the lower slopes."""
    d = 9.0
    gx = (B.terrain(X + d, Y) - H) / d * 1.7
    gy = (B.terrain(X, Y + d) - H) / d
    nz = 1.0 / np.sqrt(1 + gx * gx + gy * gy)
    nx, ny = -gx * nz, -gy * nz
    sp = B.spurs(X, Y)
    t = np.clip((Y - Y0) / (YC - Y0), 0, 1)
    n_big = fbm(X / 900.0, Y / 900.0, 51, 3)
    r = np.sqrt(X * X + Y * Y) / 8000.0
    n_can = vn(X / (24.0 * r + 3.0), Y / (24.0 * r + 3.0), 55) * 0.6 + vn(X / (10.0 * r + 1.2), Y / (10.0 * r + 1.2), 56) * 0.4
    alb = np.array([0.040, 0.062, 0.034], np.float32) * (0.8 + 0.5 * n_big[..., None])
    g = sstep(0.55, 0.80, sp + 0.3 * (n_big - 0.5)) * sstep(0.02, 0.25, t) * (1 - sstep(0.5, 0.85, t))
    alb = alb * (1 - g[..., None]) + np.array([0.115, 0.098, 0.052], np.float32) * g[..., None]
    alb = alb * (0.70 + 0.60 * n_can[..., None])
    oeste = np.clip(nx * -0.80 + ny * 0.10 + nz * 0.28, 0, 1)                 # facing the last light
    ao = np.clip(0.25 + 0.55 * nz + 0.8 * (sp - 0.5), 0.12, 1.0)
    E = skyc["cielo"][None, None] * ao[..., None] + skyc["oeste"][None, None] * (oeste ** 1.3)[..., None]
    ciudad = np.exp(-np.maximum(H, 0) / 260.0) * np.clip(1.2 - Y / 14000.0, 0.2, 1)
    E = E + np.array([0.30, 0.17, 0.085], np.float32) * ciudad[..., None]
    return alb * E / np.pi


def luces(img, az_deg, el_deg, items):
    """Points of light: items = (az, el, r px, (r, g, b) radiance).  Drawn with sub pixel positions and a soft skirt."""
    Hh, W = img.shape[:2]
    kx = (W - 1) / (az_deg[-1] - az_deg[0]); ky = (Hh - 1) / (el_deg[0] - el_deg[-1])
    for a, e, r, c in items:
        x = (a - az_deg[0]) * kx; y = (el_deg[0] - e) * ky
        R = int(max(2, math.ceil(r * 4)))
        x0, y0 = int(math.floor(x)) - R, int(math.floor(y)) - R
        xs = np.arange(max(0, x0), min(W, x0 + 2 * R + 2)); ys = np.arange(max(0, y0), min(Hh, y0 + 2 * R + 2))
        if not len(xs) or not len(ys):
            continue
        d2 = (xs[None, :] - x) ** 2 + (ys[:, None] - y) ** 2
        g = np.exp(-d2 / (2 * (r * 0.55) ** 2)) + 0.05 * np.exp(-d2 / (2 * (r * 1.7) ** 2))
        img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] += (g[..., None] * np.asarray(c, np.float32)).astype(np.float32)


def torre_beisbol(img, az_deg, el_deg, az, e_top, alto, ancho, brillo=1.0):
    """A light tower of the baseball stadium: a square lattice mast with a rectangular panel of eight rows of lamps, seen from far."""
    Hh, W = img.shape[:2]
    kx = (W - 1) / (az_deg[-1] - az_deg[0]); ky = (Hh - 1) / (el_deg[0] - el_deg[-1])
    x = (az - az_deg[0]) * kx; y0 = (el_deg[0] - e_top) * ky; y1 = (el_deg[0] - 0.0) * ky
    X = np.arange(int(x - 3 * ancho * kx) - 6, int(x + 3 * ancho * kx) + 7); X = X[(X >= 0) & (X < W)]
    m = np.arange(max(0, int(y0)), min(Hh, int(y1)))
    w = max(0.8, 0.055 * kx)
    a = np.clip(w - np.abs(X - x), 0, 1)[None, :, None]
    img[m[0]:m[-1] + 1, X[0]:X[-1] + 1] = img[m[0]:m[-1] + 1, X[0]:X[-1] + 1] * (1 - 0.75 * a) + np.array([0.05, 0.05, 0.055], np.float32) * 0.75 * a
    pts = []
    for i in range(8):
        for j in range(5):
            pts.append((az + ancho * ((j + 0.5) / 5 - 0.5), e_top - alto * (i + 0.5) / 8, 0.75, np.array([1.0, 0.96, 0.86]) * 2.6 * brillo))
    luces(img, az_deg, el_deg, pts)
    # its glow on the air
    yy, xx = np.mgrid[0:Hh, 0:W]
    d = np.hypot((xx - x) / kx, (yy - (el_deg[0] - e_top + alto / 2) * ky) / ky)
    img += (np.exp(-d / 0.55) * 0.55 * brillo + np.exp(-d / 2.2) * 0.075 * brillo)[..., None].astype(np.float32) * np.array([1.0, 0.95, 0.84], np.float32)


def render(spec, scale, hero):
    W = int(spec["size"][0] * scale); Hh = int(spec["size"][1] * scale)
    az_deg = spec["az"][0] + (spec["az"][1] - spec["az"][0]) * (np.arange(W) + 0.5) / W
    el_deg = spec["el"][1] - (spec["el"][1] - spec["el"][0]) * (np.arange(Hh) + 0.5) / Hh
    S = SKY.Cielo()
    A, E = np.meshgrid(az_deg, el_deg)
    sky = np.asarray(S.sample(np.maximum(E, 0.3), A, blur=0.0 if hero else 1.2), np.float32)
    J = load_json(os.path.join(WORK, "sky.json"))
    Eh = np.array(J["E_sky_h"], np.float32)
    oeste = np.asarray(S.sample(np.array([[2.5]]), np.array([[SKY.SOL_JUEGO]]), blur=4.0), np.float32)[0, 0]
    luz = dict(cielo=Eh * 0.9, oeste=oeste * 0.55)
    haze = cv2.GaussianBlur(np.asarray(S.sample(np.full((1, W), 5.0), az_deg[None], blur=6.0), np.float32), (0, 0), W / 60.0)[0] * np.array([0.40, 0.44, 0.50], np.float32)
    haze = haze + np.array([0.018, 0.012, 0.012], np.float32)
    # ---- the land: column marching in blocks
    r = np.concatenate([np.geomspace(260.0, 3300.0, 200, endpoint=False), np.linspace(3300.0, 9300.0, int((1200 if hero else 320) * max(scale, 0.3)), endpoint=False),
                        np.geomspace(9300.0, 16000.0 if hero else 30000.0, 60)])
    N = len(r)
    img = sky.copy(); zbuf = np.full((Hh, W), 1e9, np.float32); land = np.zeros((Hh, W), bool)
    order = el_deg[::-1]
    for j0 in range(0, W, 256):
        azb = az_deg[j0:j0 + 256]; a = np.radians(azb)[None, :]
        X = (r[:, None] * np.sin(a)).astype(np.float32); Y = (r[:, None] * np.cos(a)).astype(np.float32)
        Ht = B.terrain(X, Y)
        L = shade_land(X, Y, Ht, luz)
        T = np.exp(-np.broadcast_to(r[:, None], Ht.shape)[..., None].astype(np.float32) / TAU)
        L = L * T + haze[j0:j0 + 256][None] * (1 - T)
        Eang = np.degrees(np.arctan2(Ht - EYE, r[:, None]))
        Emax = np.maximum.accumulate(Eang, axis=0)
        for jj in range(len(azb)):
            k = np.searchsorted(Emax[:, jj], order, side="left")[::-1]
            hit = k < N; kk = np.minimum(k, N - 1); j = j0 + jj
            img[hit, j] = L[kk[hit], jj]; zbuf[hit, j] = r[kk[hit]]; land[hit, j] = True
    rng = np.random.default_rng(5 if hero else 9)
    kx = (W - 1) / (az_deg[-1] - az_deg[0]); ky = (Hh - 1) / (el_deg[0] - el_deg[-1])
    # ---- buildings of the city, dark, with their windows lit
    def edificios(n, dist, alto, ancho):
        out = []
        for i in range(n):
            out.append((rng.uniform(az_deg[0], az_deg[-1]), rng.uniform(*dist), rng.uniform(*alto) * (0.55 + 0.9 * rng.random() ** 2), rng.uniform(*ancho)))
        return sorted(out, key=lambda b: -b[1])
    n = (190 if hero else 620)
    for a, d, h, w in edificios(n, (1300, 3200), (22, 74), (16, 44)):
        x0 = (a - math.degrees(w / 2 / d) - az_deg[0]) * kx; x1 = (a + math.degrees(w / 2 / d) - az_deg[0]) * kx
        y1 = (el_deg[0] - math.degrees(math.atan2(-6.0, d))) * ky; y0 = (el_deg[0] - math.degrees(math.atan2(h - EYE, d))) * ky
        i0, i1, j0, j1 = max(0, int(y0)), min(Hh, int(y1)), max(0, int(x0)), min(W, max(int(x0) + 1, int(x1)))
        if i1 <= i0 or j1 <= j0:
            continue
        T = np.exp(-d * 1.2 / TAU)
        tono = rng.uniform(0.7, 1.3)
        c = np.array([0.20, 0.19, 0.18]) * tono * (Eh * 0.42 + oeste * (0.10 if a > SKY.SOL_JUEGO else 0.02) + np.array([0.05, 0.03, 0.017])) / np.pi
        c = c * T + haze[min(W - 1, max(0, int((x0 + x1) / 2)))] * (1 - T)
        cara = np.broadcast_to(c, (i1 - i0, j1 - j0, 3)).astype(np.float32).copy()
        pisos = max(4, int(h / 3.0)); cols = max(2, int(w / 3.6))
        fv = np.floor((i1 - np.arange(i0, i1) - 0.5) / max(1.0, y1 - y0) * pisos).astype(int); fu = np.floor((np.arange(j0, j1) + 0.5 - x0) / max(1.0, x1 - x0) * cols).astype(int)
        enc = rng.random((pisos + 1, cols + 1)) < rng.uniform(0.07, 0.26)
        tinte = np.array([[1.0, 0.70, 0.36], [1.0, 0.82, 0.55], [0.86, 0.95, 1.0]], np.float32)[rng.choice(3, (pisos + 1, cols + 1), p=[0.52, 0.33, 0.15])]
        fuerza = rng.uniform(0.08, 0.46, (pisos + 1, cols + 1))
        q = (enc * fuerza)[np.clip(fv, 0, pisos)[:, None], np.clip(fu, 0, cols)[None, :]]
        fy = (i1 - np.arange(i0, i1) - 0.5) / max(1.0, y1 - y0) * pisos % 1.0; fx = (np.arange(j0, j1) + 0.5 - x0) / max(1.0, x1 - x0) * cols % 1.0
        hueco = (sstep(0.18, 0.34, fy) * sstep(0.92, 0.78, fy))[:, None] * (sstep(0.10, 0.26, fx) * sstep(0.90, 0.74, fx))[None, :]      # the opening in its wall
        q = q * hueco * 1.25
        cara *= (1 - 0.35 * hueco)[..., None].astype(np.float32)                         # glass, darker than the wall
        px = min((x1 - x0) / cols, 3.0) / 3.0                                             # a window smaller than a pixel gives less light
        cara += (q[..., None] * tinte[np.clip(fv, 0, pisos)[:, None], np.clip(fu, 0, cols)[None, :]] * (0.45 + 0.55 * px) * float(T.mean())).astype(np.float32)
        vis = zbuf[i0:i1, j0:j1] > d
        img[i0:i1, j0:j1][vis] = cara[vis]; zbuf[i0:i1, j0:j1][vis] = d; land[i0:i1, j0:j1] = True
    # ---- street lamps and houses on the lower slopes and on the hills of the south
    pts = []
    for i in range(int((900 if hero else 5200) * max(0.3, scale))):
        a = rng.uniform(az_deg[0], az_deg[-1])
        e = abs(rng.normal(0, 0.85)) if hero else abs(rng.normal(0, 1.15))
        y = int((el_deg[0] - e) * ky); x = int((a - az_deg[0]) * kx)
        if 0 <= y < Hh and 0 <= x < W and land[y, x] and zbuf[y, x] < 6200:
            c = np.array([[1.0, 0.56, 0.20], [1.0, 0.72, 0.42], [0.9, 0.95, 1.0]])[rng.choice(3, p=[0.55, 0.33, 0.12])]
            pts.append((a, e, 0.95 if hero else 0.6, c * rng.uniform(0.15, 0.9)))
    luces(img, az_deg, el_deg, pts)
    if hero:
        ce = lambda a: math.degrees(math.atan2(float(crest(np.array([YC * math.tan(math.radians(a))]))[0]) - EYE, YC / math.cos(math.radians(a))))
        # ---- the round hotel on the ridge: a small lit cylinder
        a = HOTEL["az"]; e = ce(a)
        x = (a - az_deg[0]) * kx; y = (el_deg[0] - e) * ky
        w, hh = 0.062 * kx, 0.40 * ky
        yy, xx = np.arange(int(y - hh), int(y + 0.05 * ky)), np.arange(int(x - w) - 1, int(x + w) + 2)
        m = np.clip(w - np.abs(xx - x) + 0.5, 0, 1)[None, :, None] * np.ones((len(yy), 1, 1))
        c = np.array([0.10, 0.095, 0.105]) + np.array([0.34, 0.22, 0.11]) * (0.35 + 0.65 * ((yy[:, None, None] % 3) > 0))
        s = img[yy[0]:yy[-1] + 1, xx[0]:xx[-1] + 1]
        img[yy[0]:yy[-1] + 1, xx[0]:xx[-1] + 1] = s * (1 - m) + c * m
        luces(img, az_deg, el_deg, [(a, e + 0.42, 1.1, (1.6, 0.12, 0.06)), (a + 2.1, ce(a + 2.1) + 0.10, 0.9, (1.2, 0.10, 0.05)), (a - 3.4, ce(a - 3.4) + 0.22, 0.9, (1.2, 0.10, 0.05))])
        # ---- the cross: switched on every first of December, points of light on the dark mountain
        c = CRUZ; pts = []
        paso = c["alto"] / 15
        for i in range(16):
            pts.append((c["az"], c["el"] + c["alto"] / 2 - paso * i))
        for i in range(-5, 6):
            if i:
                pts.append((c["az"] + i * paso * 0.96, c["el"] + c["alto"] / 2 - paso * 4.6))
        luces(img, az_deg, el_deg, [(a, e, 1.5, (2.3, 2.15, 1.75)) for a, e in pts])
        xx = (az_deg[None, :] - c["az"]); yy = (el_deg[:, None] - c["el"])
        img += (np.exp(-np.hypot(xx, yy) / 0.42) * 0.10)[..., None].astype(np.float32) * np.array([1.0, 0.93, 0.75], np.float32)
    else:
        # ---- baseball tonight: towers seen by the pitcher over the south stand and by the high cameras
        for az, et in ((128.5, 5.5), (139.0, 5.75), (150.5, 5.3), (160.5, 5.55)):
            torre_beisbol(img, az_deg, el_deg, az, et, 0.95, 0.78)
        glow = np.exp(-((az_deg - 144.0) / 13.0) ** 2)[None, :] * np.exp(-np.maximum(el_deg, 0) / 2.4)[:, None]
        img += (glow * 0.13)[..., None].astype(np.float32) * np.array([0.95, 0.97, 1.0], np.float32)
    # ---- crowns of the campus along the bottom: nearly black against the glow
    near = np.zeros((Hh, W), np.float32)
    for i in range(int(1000 if hero else 4600)):
        a = rng.uniform(az_deg[0], az_deg[-1]); e = rng.uniform(-2.2, 0.75 if hero else 1.05); sz = rng.uniform(0.3, 0.85) if hero else rng.uniform(0.5, 1.4)
        rx, ry = sz * rng.uniform(0.8, 1.4), sz * rng.uniform(0.5, 0.8)
        j0, j1 = max(0, int((a - rx - az_deg[0]) * kx)), min(W, int((a + rx - az_deg[0]) * kx) + 1)
        i0, i1 = max(0, int((el_deg[0] - e - ry) * ky)), min(Hh, int((el_deg[0] - e + ry) * ky) + 1)
        if j1 <= j0 or i1 <= i0:
            continue
        ii = np.arange(i0, i1)[:, None]; jj = np.arange(j0, j1)[None, :]
        u = ((jj / kx + az_deg[0]) - a) / rx; v = ((el_deg[0] - ii / ky) - e) / ry
        fx, fy = 6.0 / max(2.0, rx * kx), 6.0 / max(2.0, ry * ky)
        lump = vn(jj * fx * 0.33 + a * 3.1, ii * fy * 0.33 + e * 5.3, 71) * 0.45 + vn(jj * fx + a, ii * fy + e * 3.0, 72) * 0.35 + vn(jj * fx * 2.7, ii * fy * 2.7 + a, 73) * 0.20
        inside = u * u + v * v + (lump - 0.5) * 1.5 < 1.0
        lit = np.clip(0.35 + 0.45 * v + 0.7 * (lump - 0.45), 0.05, 1)
        c = np.array([0.040, 0.060, 0.030]) * rng.uniform(0.7, 1.3) * (Eh * 0.55 + np.array([0.06, 0.035, 0.018])) / np.pi
        q = (c[None, None] * lit[..., None] + haze[j0:j1][None] * 0.02).astype(np.float32)
        img[i0:i1, j0:j1][inside] = q[inside]; near[i0:i1, j0:j1][inside] = 1
    if hero:
        alpha = np.ones((Hh, W), np.float32)
        alpha *= sstep(spec["el"][1], spec["el"][1] - 1.6, el_deg)[:, None]
        alpha *= (sstep(spec["az"][0], spec["az"][0] + 3.0, az_deg) * sstep(spec["az"][1], spec["az"][1] - 3.0, az_deg))[None, :]
    else:                                                                # the ring carries the land and the towers; the clear sky is transparent
        solid = land | (near > 0)
        dif = np.abs(img - sky).max(-1) / np.maximum(sky.max(-1), 0.02)
        alpha = np.maximum(np.clip(cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 0.7) * 2 - 0.5, 0, 1), sstep(0.02, 0.30, dif))
        alpha *= sstep(spec["el"][1], spec["el"][1] - 1.0, el_deg)[:, None]
    return img, alpha, az_deg, el_deg


def encode(img, alpha, path, q):
    v = np.clip(img / K, 0, None)
    v = np.where(v > 0.8, 0.8 + (1 - np.exp(-(v - 0.8) / 0.2)) * 0.2, v)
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


def main():
    quick = "--quick" in sys.argv
    solo = [a for a in sys.argv[1:] if not a.startswith("-")]
    ex = float(os.environ.get("SKY_EXPO", "1.8"))
    if not solo or "avila" in solo:
        img, alpha, az, el = render(AVILA, 0.25 if quick else 1.0, True)
        j0, j1 = np.searchsorted(az, -24.2), np.searchsorted(az, 24.2); i0, i1 = np.searchsorted(-el, -9.6), np.searchsorted(-el, 0.9)
        crop = vista.agx(img[i0:i1, j0:j1], ex)
        cv2.imwrite(os.path.join(PREV, "backdrop_avila%s.jpg" % ("_q" if quick else "")), cv2.resize(crop, (1920, int(1920 * crop.shape[0] / crop.shape[1])), interpolation=cv2.INTER_AREA)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not quick:
            print("backdrop_avila", encode(img, alpha, os.path.join(WORK, "tex", "backdrop_avila_base.webp"), 90), "bytes")
    if not solo or "fondo" in solo:
        img, alpha, az, el = render(FONDO, 0.5 if quick else 1.0, False)
        prev = vista.agx(img, ex)
        cv2.imwrite(os.path.join(PREV, "backdrop_fondo%s.jpg" % ("_q" if quick else "")), cv2.resize(np.concatenate([prev[:, : prev.shape[1] // 2], prev[:, prev.shape[1] // 2:]], 0), (2048, 1024 if not quick else 512))[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not quick:
            print("backdrop_fondo", encode(img, alpha, os.path.join(WORK, "tex", "backdrop_fondo_base.webp"), 84), "bytes")
    if not quick:
        save_json(os.path.join(WORK, "backdrop.json"), dict(K=K, avila=AVILA, fondo=FONDO))


if __name__ == "__main__":
    main()
