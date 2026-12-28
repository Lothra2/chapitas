"""Step: the tiling PBR texture sets of the Cancha de Honor stage -> work/tex/h_*.webp (base / normal / ORM).

Poly Haven sets (CC0) are cropped, made tileable again and regraded; the board marks of the concrete, the rows of the stands, the worn
paint, the nets, the plaza tiles and the glow of the lamps are painted here.

    python3 textures.py [name ...]      all sets, or only the named ones
"""
import cfg
from cfg import *
import sys, math
import numpy as np, cv2
from texkit import *
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
RIS = 0.34                                # share of a row taken by the riser, same as build.py


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def even(d, sigma=0.09, k=0.8):
    """Take out the large stains of a photo (they would repeat at every tile): divide by its own low frequencies."""
    lin = srgb_eotf(d[:, :, :3])
    Y = lin @ LUMA
    low = wrap_blur(Y, sigma * Y.shape[0])
    g = (float(Y.mean()) / np.maximum(low, 1e-4)) ** k
    return srgb_oetf(np.clip(lin * g[..., None], 0, 1))


def detalle(aid, S, k=1.0, frac=1.0, off=(0, 0)):
    """Relative luminance (mean 1) of a photo set, without its large stains, plus its normal map."""
    s = ph(aid)
    d, n = s["diff"], s["nor_gl"]
    if frac < 0.999:
        d, n = tile_crop(d, frac, off=off), tile_crop(n, frac, off=off)
    Y = srgb_eotf(resize(even(d), S)) @ LUMA
    return 1 + (Y / Y.mean() - 1) * k, renorm(resize(n, S))


def orm_of(ao, rough):
    o = np.zeros(rough.shape + (3,), np.float32)
    o[..., 0] = ao; o[..., 1] = np.clip(rough, 0.04, 1)
    return o


def salida(name, lin, nrm, orm, size, nrm_size, orm_size, q=84):
    save_set(name, srgb_oetf(np.clip(lin, 0, 1)), nrm, orm, size, nrm_size, orm_size, q=q)
    print("  %-12s mean linear albedo %s" % (name, np.round(np.clip(lin, 0, 1).mean((0, 1)), 3)))


# ------------------------------------------------------------------------------------------------ the painted floor
def gen_cancha(S=1024):
    """Sports paint rolled over old concrete, nearly white: the colour comes from the vertices.  Tile 4 m."""
    f, n = detalle("dirty_concrete", S, 0.55, 0.8, (0.3, 0.55))
    g, n2 = detalle("concrete_pavement", S, 0.35)
    rodillo = wrap_blur(fnoise(S, 1.0, 11, lo=30), 1.2, 16.0)                               # strokes of the roller
    rodillo = (rodillo - rodillo.mean()) / rodillo.std()
    nube = fnoise(S, 2.2, 12, lo=2, hi=12)
    poros = ss(0.70, 0.80, fnoise(S, 0.6, 13, lo=70))
    # hairline cracks: thin valleys of a warped noise
    w = fnoise(S, 2.4, 14, lo=2, hi=60)
    grieta = ss(0.010, 0.002, np.abs(w - 0.5)) * ss(0.5, 0.62, fnoise(S, 2.0, 15, lo=1, hi=5))
    # black marks of rubber soles: short soft arcs
    goma = np.zeros((S, S), np.float32)
    rng = np.random.default_rng(3)
    for i in range(46):
        cx, cy = rng.uniform(0, S, 2); r = rng.uniform(40, 260); a0 = rng.uniform(0, 360); da = rng.uniform(6, 22)
        for ox in (-S, 0, S):
            for oy in (-S, 0, S):
                cv2.ellipse(goma, (int(cx + ox), int(cy + oy)), (int(r), int(r * rng.uniform(0.95, 1.05))), 0, a0, a0 + da * 60 / r, float(rng.uniform(0.25, 0.8)), int(rng.integers(2, 6)), cv2.LINE_AA)
    goma = wrap_blur(goma, 1.1) * (0.4 + 0.6 * fnoise(S, 0.8, 16, lo=30))
    Y = 0.80 * f * g * (1 + 0.018 * rodillo) * (0.92 + 0.16 * nube)
    Y = Y * (1 - 0.30 * poros) * (1 - 0.65 * grieta) * (1 - 0.55 * goma)
    lin = Y[..., None] * np.array([1.0, 0.99, 0.97], np.float32)
    H = -2.2 * poros - 4.0 * grieta + 0.25 * rodillo
    nrm = blend_normals(blend_normals(n, normal_from_height(H, 0.8)), n2, 0.5)
    v = nrm * 2 - 1; v[..., :2] *= 0.75; nrm = renorm(v * 0.5 + 0.5)
    rough = 0.40 + 0.16 * (1 - nube) + 0.22 * poros + 0.3 * grieta + 0.05 * (f - 1) * 4
    salida("h_cancha", lin, nrm, orm_of(1 - 0.4 * grieta, rough), 1024, 512, 256)


def gen_desgaste(S=1024):
    """Raw concrete that shows where the paint is gone; alpha = how much of it is gone.  Tile 5 m."""
    f, n = detalle("rough_concrete", S, 0.9)
    a1 = fnoise(S, 2.6, 21, lo=2, hi=50); a2 = fnoise(S, 1.3, 22, lo=18); a3 = fnoise(S, 0.4, 23, lo=90)
    m = 0.60 * a1 + 0.30 * a2 + 0.10 * a3
    placa = ss(0.572, 0.590, m)                                                             # flakes with crisp edges
    chispa = ss(0.655, 0.68, 0.5 * a2 + 0.5 * a3) * ss(0.44, 0.52, a1)                       # small chips around them
    raya = np.zeros((S, S), np.float32)                                                     # scratches: goals dragged, studs, bicycles
    rng = np.random.default_rng(8)
    for i in range(70):
        x, y = rng.uniform(0, S, 2); a = rng.normal(0.3, 0.6) if i % 3 else rng.uniform(0, 3.14); L = rng.uniform(30, 260)
        p = np.array([[x + math.cos(a) * t * L + 6 * math.sin(t * 5 + i), y + math.sin(a) * t * L] for t in np.linspace(0, 1, 9)])
        for ox in (-S, 0, S):
            for oy in (-S, 0, S):
                cv2.polylines(raya, [np.int32((p + [ox, oy]) * 8)], False, float(rng.uniform(0.3, 0.9)), 1, cv2.LINE_AA, 3)
    raya = raya * ss(0.35, 0.6, a2)
    velo = 0.16 * ss(0.38, 0.66, a1)                                                        # paint worn thin
    al = np.clip(np.maximum(np.maximum(placa * 0.95, chispa * 0.85), raya * 0.7) + velo, 0, 1)
    borde = np.clip(wrap_blur(placa, 2.0) - placa, 0, 1) * 2.5
    Y = 0.185 * f * (0.86 + 0.28 * a2)
    lin = Y[..., None] * np.array([1.0, 0.965, 0.90], np.float32) * (1 - 0.35 * np.clip(borde, 0, 1))[..., None]
    nrm = blend_normals(n, normal_from_height(-2.0 * wrap_blur(placa, 1.0), 1.0))
    rgba = np.dstack([srgb_oetf(np.clip(lin, 0, 1)), al])
    save_webp(os.path.join(TEXDIR, "h_desgaste_base.webp"), rgba, 72)
    save_webp(os.path.join(TEXDIR, "h_desgaste_nrm.webp"), renorm(resize(nrm, 512)), 88)
    print("  h_desgaste   coverage %.3f" % al.mean())


# ------------------------------------------------------------------------------------------------ board marked concrete
def tablas(S, n, seed, W=None, amp=0.055):
    """Marks of the planks of a formwork, boards along u.  Returns (tone, height)."""
    W = W or S
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:W].astype(np.float32)
    onda = (wrap_blur(fnoise(S, 2.0, seed + 1, lo=1, hi=6, shape=(S, W)), 20, 2) - 0.5) * 5.0
    y = (yy + onda) / S * n
    k = np.floor(y).astype(int) % n; fy = y % 1.0
    corte = rng.uniform(0, W, n)[k]                                                         # where two boards of the row meet
    lado = ((xx - corte) % W < W * 0.52).astype(int)
    tono = 1 + rng.normal(0, amp, 2 * n)[k * 2 + lado]
    alto = rng.normal(0, 0.9, 2 * n)[k * 2 + lado]
    veta = wrap_blur(fnoise(S, 0.8, seed + 2, lo=20, shape=(S, W)), 26, 0.7)
    veta = (veta - veta.mean()) / veta.std()
    junta = ss(0.055, 0.0, np.minimum(fy, 1 - fy)) * (0.35 + 0.65 * fnoise(S, 1.6, seed + 3, lo=2, hi=30, shape=(S, W)))
    dx = np.minimum((xx - corte) % W, (corte - xx) % W)
    tope = ss(2.5, 0.3, dx) * 0.7
    return tono * (1 + 0.030 * veta) * (1 - 0.34 * junta) * (1 - 0.3 * tope), alto + 0.35 * veta - 2.6 * junta - 1.6 * tope


def gen_concreto(S=1024, n=20):
    """Villanueva's raw concrete: planks of 12 cm, rust, runs of rain and bug holes.  Tile 2.4 m."""
    f, nm = detalle("concrete_layers_02", S, 0.55)
    g, nm2 = detalle("rough_concrete", S, 0.5)
    t, H = tablas(S, n, 31)
    lluvia = wrap_blur(fnoise(S, 1.2, 35, lo=5, hi=80), 1.4, 90.0); lluvia = (lluvia - lluvia.mean()) / lluvia.std()
    moho = ss(0.50, 0.85, 0.6 * fnoise(S, 2.0, 36, lo=1, hi=40) + 0.4 * fnoise(S, 1.0, 38, lo=8))
    hoyo = ss(0.775, 0.80, fnoise(S, 0.5, 37, lo=60, hi=200))
    perno = np.zeros((S, S), np.float32)
    for px, py in ((0.13, 0.175), (0.63, 0.175), (0.38, 0.675), (0.88, 0.675)):
        cv2.circle(perno, (int(px * S), int(py * S)), 6, 1.0, -1, cv2.LINE_AA)
    Y = 0.43 * f * g * t * (1 + 0.055 * lluvia) * (1 - 0.24 * moho) * (1 - 0.45 * hoyo) * (1 - 0.5 * perno)
    lin = Y[..., None] * (np.array([1.0, 0.975, 0.915], np.float32) * (1 - 0.5 * moho[..., None]) + np.array([0.90, 0.95, 0.88], np.float32) * 0.5 * moho[..., None])
    nrm = blend_normals(blend_normals(nm, nm2, 0.6), normal_from_height(H - 3.0 * hoyo - 4.0 * wrap_blur(perno, 1.0), 0.55))
    salida("h_concreto", lin, nrm, orm_of(1 - 0.5 * hoyo - 0.4 * perno, 0.86 + 0.08 * moho - 0.05 * (t - 1)), 1024, 1024, 256)


def gen_grada(W=1024, S=512):
    """One row of a stand: v 0..RIS = riser (bottom to top), RIS..1 = tread (nosing to the foot of the next riser).  4 m x one row."""
    f, nm = detalle("dirty_concrete", 1024, 0.75, 0.8, (0.1, 0.2))
    g, nm2 = detalle("rough_concrete", 1024, 0.5)
    f = cv2.resize(f, (W, S), interpolation=cv2.INTER_AREA); g = cv2.resize(g, (W, S), interpolation=cv2.INTER_AREA)
    nm = renorm(cv2.resize(nm, (W, S), interpolation=cv2.INTER_AREA)); nm2 = renorm(cv2.resize(nm2, (W, S), interpolation=cv2.INTER_AREA))
    v = 1 - (np.arange(S, dtype=np.float32)[:, None] + 0.5) / S * np.ones((1, W), np.float32)
    t, H = tablas(S, 9, 41, W=W, amp=0.04)
    tab = v < RIS
    n1 = fnoise(S, 1.8, 42, lo=2, hi=60, shape=(S, W)); n2 = fnoise(S, 0.8, 43, lo=30, shape=(S, W)); n3 = fnoise(S, 2.2, 44, lo=1, hi=8, shape=(S, W))
    corre = wrap_blur(fnoise(S, 1.0, 45, lo=6, hi=120, shape=(S, W)), 1.6, 60.0); corre = (corre - corre.mean()) / corre.std()
    q = np.abs(v - RIS)                                                                     # distance to the nosing
    canto = np.exp(-(q / 0.022) ** 2) * (0.55 + 0.45 * n1)
    mordida = ss(0.60, 0.66, n1) * np.exp(-(q / 0.035) ** 2)                                # broken bits of the edge
    fondo = np.exp(-(1 - v) / 0.075) + 0.8 * np.exp(-v / 0.05)                              # the corner nobody sweeps
    mancha = ss(0.56, 0.70, n3 * 0.6 + n1 * 0.4)
    chicle = np.zeros((S, W), np.float32)
    rng = np.random.default_rng(6)
    for i in range(26):
        cv2.ellipse(chicle, (int(rng.uniform(8, W - 8)), int((1 - rng.uniform(RIS + 0.05, 0.95)) * S)), (int(rng.integers(3, 6)), int(rng.integers(2, 5))), float(rng.uniform(0, 180)), 0, 360, 0.7, -1, cv2.LINE_AA)
    Y = 0.345 * f * g * np.where(tab, t, 1.0)
    Y = Y * np.where(tab, 0.86 + 0.07 * corre - 0.10 * n3, 1.04)
    Y = Y * (1 - 0.52 * np.clip(fondo, 0, 1) * (0.6 + 0.5 * n1)) * (1 - 0.26 * mancha) * (1 + 0.42 * canto) * (1 - 0.40 * chicle)
    Y = np.where(mordida > 0.4, Y * (0.72 + 0.2 * n2), Y)
    lin = Y[..., None] * np.array([1.0, 0.975, 0.92], np.float32)
    lin = lin * (1 - 0.35 * mancha[..., None] * np.array([0.0, 0.10, 0.35], np.float32))
    Hh = np.where(tab, H * 0.8, 0) - 4.0 * mordida + 0.7 * canto + (n2 - 0.5) * 1.2
    nrm = blend_normals(blend_normals(nm, nm2, 0.5), normal_from_height(Hh, 0.6))
    save_webp(os.path.join(TEXDIR, "h_grada_base.webp"), srgb_oetf(np.clip(lin, 0, 1)), 84)
    save_webp(os.path.join(TEXDIR, "h_grada_nrm.webp"), renorm(nrm), 88)
    save_webp(os.path.join(TEXDIR, "h_grada_orm.webp"), cv2.resize(orm_of(1 - 0.5 * np.clip(fondo, 0, 1), 0.86 - 0.16 * canto + 0.05 * mancha), (512, 256), interpolation=cv2.INTER_AREA), 82)
    print("  h_grada      mean", np.round(lin.mean((0, 1)), 3))


def gen_liso(S=1024):
    f, nm = detalle("painted_plaster_wall", S, 0.8)
    corre = wrap_blur(fnoise(S, 1.2, 51, lo=4, hi=70), 1.6, 110.0); corre = (corre - corre.mean()) / corre.std()
    n1 = fnoise(S, 2.0, 52, lo=1, hi=20)
    Y = 0.68 * f * (1 + 0.055 * corre) * (0.86 + 0.24 * n1)
    lin = Y[..., None] * (1 - np.array([0.0, 0.05, 0.14], np.float32) * ss(0.4, 0.75, n1)[..., None])
    salida("h_liso", lin, nm, orm_of(np.ones((S, S), np.float32), 0.72 + 0.12 * n1), 512, 512, 128)


def gen_metal(S=512):
    s = ph("green_metal_rust")
    base = resize(neutral(s["diff"], 0.80, 0.70, 1.0), S)
    n1 = fnoise(S, 1.8, 61, lo=2, hi=60)
    oxido = ss(0.715, 0.76, 0.75 * n1 + 0.25 * fnoise(S, 0.8, 63, lo=20))[..., None]
    lin = srgb_eotf(base) * (1 - oxido) + np.array([0.20, 0.085, 0.035], np.float32) * oxido * (0.6 + 0.8 * fnoise(S, 1.0, 62, lo=20)[..., None])
    a = resize(s["arm"], S)
    salida("h_metal", lin, renorm(resize(s["nor_gl"], S)), orm_of(a[..., 0], np.clip(a[..., 1] * 0.75, 0.25, 0.9) + 0.25 * oxido[..., 0]), 512, 256, 128)


def gen_madera(S=512):
    s = ph("weathered_planks")
    d = tile_crop(s["diff"], 0.6); n = tile_crop(s["nor_gl"], 0.6); a = tile_crop(s["arm"], 0.6)
    lin = srgb_eotf(resize(grade(d, gain=1.05, sat=0.9, tint=(1.05, 0.95, 0.82)), S))
    salida("h_madera", lin, renorm(resize(n, S)), orm_of(resize(a, S)[..., 0], resize(a, S)[..., 1]), 512, 256, 128)


def gen_tierra(S=512):
    s = ph("dirt")
    lin = srgb_eotf(resize(grade(s["diff"], gain=0.62, sat=0.85, tint=(1.05, 0.97, 0.88)), S))
    a = resize(s["arm"], S)
    salida("h_tierra", lin, renorm(resize(s["nor_gl"], S)), orm_of(a[..., 0], a[..., 1]), 512, 256, 128, q=80)


def gen_cesped(S=512):
    s = ph("leafy_grass")
    lin = srgb_eotf(resize(s["diff"][:, :, :3], S)); Y = (lin @ LUMA)[..., None]
    lin = lin * 0.35 + Y * np.array([0.72, 1.08, 0.36], np.float32) * 0.65
    a = resize(s["arm"], S)
    salida("h_cesped", lin * 0.72, renorm(resize(s["nor_gl"], S)), orm_of(a[..., 0], a[..., 1]), 512, 256, 128, q=80)


def gen_corteza(S=512):
    s = ph("bark_brown_02")
    lin = srgb_eotf(resize(grade(s["diff"], gain=1.0, sat=0.42, tint=(1.0, 0.97, 0.93)), S))
    a = resize(s["arm"], S)
    salida("h_corteza", lin, renorm(resize(s["nor_gl"], S)), orm_of(a[..., 0], a[..., 1]), 512, 256, 128)


def gen_ladrillo(S=1024, n=24):
    """Floor of the plaza: brick coloured tiles of 25 cm with a pale strip across.  Tile 6 m."""
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    x = xx / S * n; y = yy / S * n
    k = (np.floor(y).astype(int) % n) * n + np.floor(x).astype(int) % n
    fx, fy = x % 1.0, y % 1.0
    junta = ss(0.035, 0.0, np.minimum(np.minimum(fx, 1 - fx), np.minimum(fy, 1 - fy)))
    tono = (1 + rng.normal(0, 0.10, n * n))[k]
    u = ((xx + yy) / S) % 1.0
    franja = ss(0.047, 0.041, np.abs(u - 0.5))
    f, nm = detalle("dirty_concrete", S, 0.7)
    n1 = fnoise(S, 2.0, 71, lo=1, hi=24)
    lad = np.array([0.215, 0.092, 0.062], np.float32); pal = np.array([0.42, 0.39, 0.33], np.float32)
    lin = (lad * (1 - franja[..., None]) + pal * franja[..., None]) * (tono * f * (0.78 + 0.44 * n1))[..., None]
    lin = lin * (1 - 0.6 * junta[..., None]) + 0.05 * junta[..., None]
    nrm = blend_normals(nm, normal_from_height(-3.0 * junta, 1.0), 1.0)
    salida("h_ladrillo", lin, nrm, orm_of(1 - 0.3 * junta, 0.62 + 0.2 * n1 + 0.2 * junta), 1024, 512, 256, q=82)


# ------------------------------------------------------------------------------------------------ cloth and nets
def gen_lona(S=512):
    """Shade cloth: a dark green plastic weave, faded and dusty at the folds.  Tile 1.6 m."""
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    p = S / 128.0
    trama = 0.5 + 0.5 * np.sin(2 * np.pi * xx / p) * np.sin(2 * np.pi * yy / p)
    n1 = fnoise(S, 2.2, 81, lo=1, hi=14); n2 = wrap_blur(fnoise(S, 1.0, 82, lo=3, hi=60), 1.5, 26); n2 = (n2 - n2.mean()) / n2.std()
    Y = (0.70 + 0.5 * n1 + 0.10 * n2) * (0.80 + 0.4 * trama)
    lin = np.array([0.016, 0.046, 0.030], np.float32) * Y[..., None] + 0.012 * ss(0.55, 0.8, n1)[..., None]
    H = 3.0 * wrap_blur(n1, 6) + 0.5 * n2 + 0.3 * trama
    salida("h_lona", lin, normal_from_height(H, 0.7), orm_of(np.ones((S, S), np.float32), np.full((S, S), 0.72, np.float32) + 0.1 * n1), 512, 256, 64)


def _alfa(name, lin, al, q=88):
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(al < 0.35, return_distances=False, return_indices=True)
    col = lin[idx[0], idx[1]]
    save_webp(os.path.join(TEXDIR, name + "_base.webp"), np.dstack([srgb_oetf(np.clip(col, 0, 1)), al]), q)
    print("  %-12s coverage %.3f" % (name, al.mean()))


def gen_malla(S=512, n=12):
    """Chain link: diamonds of 5 cm, wire of 3 mm.  Tile 0.6 m."""
    k = 4
    yy, xx = np.mgrid[0:S * k, 0:S * k].astype(np.float32) / (S * k)
    a = ((xx + yy) * n) % 1.0; b = ((xx - yy) * n) % 1.0
    r = 0.038                                                                                # half the wire, in cells
    da, db = np.abs(a - 0.5), np.abs(b - 0.5)
    al = np.clip((r - np.minimum(da, db)) / 0.012 + 0.5, 0, 1)
    cil = np.sqrt(np.clip(1 - (np.minimum(da, db) / r) ** 2, 0, 1))
    al = cv2.resize(al, (S, S), interpolation=cv2.INTER_AREA); cil = cv2.resize(cil, (S, S), interpolation=cv2.INTER_AREA)
    n1 = fnoise(S, 1.8, 91, lo=1, hi=40)
    lin = (0.25 + 0.35 * cil)[..., None] * np.array([0.96, 0.98, 1.0], np.float32)
    ox = ss(0.62, 0.74, n1)[..., None]
    lin = lin * (1 - ox) + np.array([0.17, 0.085, 0.045], np.float32) * ox
    _alfa("h_malla", lin, al)


def _red(name, S, n, r, col, giro=False, nudo=1.6):
    k = 4
    yy, xx = np.mgrid[0:S * k, 0:S * k].astype(np.float32) / (S * k)
    x, y = (xx * n, yy * n)
    if giro:
        x, y = (xx + yy) * n, (xx - yy) * n
    da, db = np.abs((x % 1.0) - 0.5), np.abs((y % 1.0) - 0.5)
    d = np.minimum(np.minimum(da, db) / r, np.hypot(da, db) / (r * nudo))
    al = np.clip((1 - d) / 0.25 + 0.5, 0, 1)
    al = cv2.resize(al, (S, S), interpolation=cv2.INTER_AREA)
    sh = cv2.resize(np.sqrt(np.clip(1 - np.minimum(d, 1) ** 2, 0, 1)), (S, S), interpolation=cv2.INTER_AREA)
    n1 = fnoise(S, 1.4, 95, lo=2, hi=60)
    lin = (0.55 + 0.45 * sh)[..., None] * np.asarray(col, np.float32) * (0.75 + 0.5 * n1)[..., None]
    _alfa(name, lin, al)


def gen_halo(S=256):
    """Glow of a floodlight on the humid air: a tight core, a wide skirt and the faint star of a dirty lens."""
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    x = (xx + 0.5) / S * 2 - 1; y = (yy + 0.5) / S * 2 - 1
    r = np.hypot(x, y)
    v = 0.85 * np.exp(-(r / 0.085) ** 2) + 0.30 * np.exp(-r / 0.11) + 0.105 * np.exp(-r / 0.30)
    a = np.arctan2(y, x)
    rayo = (np.abs(np.cos(3 * a + 0.4)) ** 60 + 0.6 * np.abs(np.cos(2 * a - 0.3)) ** 90) * np.exp(-r / 0.16) * 0.16
    v = (v + rayo) * ss(1.0, 0.55, r)
    v = np.maximum(v - 0.004, 0)
    save_webp(os.path.join(TEXDIR, "h_halo_base.webp"), srgb_oetf(np.clip(np.dstack([v] * 3), 0, 1)), 92)
    print("  h_halo")


SETS = dict(
    h_cancha=gen_cancha, h_desgaste=gen_desgaste, h_concreto=gen_concreto, h_grada=gen_grada, h_liso=gen_liso, h_metal=gen_metal, h_madera=gen_madera,
    h_tierra=gen_tierra, h_cesped=gen_cesped, h_corteza=gen_corteza, h_ladrillo=gen_ladrillo, h_lona=gen_lona, h_malla=gen_malla,
    h_red_alta=lambda: _red("h_red_alta", 512, 10, 0.017, (0.16, 0.165, 0.17)),
    h_red_arco=lambda: _red("h_red_arco", 512, 8, 0.040, (0.86, 0.86, 0.82), nudo=1.9),
    h_halo=gen_halo, h_manchas=lambda: gen_manchas(),
)


MANCHAS = dict(size=(1024, 512), cells=dict(charco_a=((0, 0, 448, 288), (2.8, 1.8)), charco_b=((448, 0, 736, 288), (1.7, 1.7)), parche=((736, 0, 1024, 288), (1.25, 1.25)),
                                            grieta_a=((0, 288, 1024, 400), (8.2, 0.9)), grieta_b=((0, 400, 640, 512), (5.0, 0.875)), cinta=((640, 400, 1024, 512), (1.5, 0.4375))))


def gen_manchas():
    """What lies on the floor: puddles left by the hose, cracks, a cement repair, strips of old tape.  Atlas with roughness: water shines."""
    from signs import fbm
    W, H = MANCHAS["size"]; Q = 2
    rgb = np.zeros((H * Q, W * Q, 3), np.float32) + 0.05; al = np.zeros((H * Q, W * Q), np.float32); ro = np.full((H * Q, W * Q), 0.85, np.float32)
    rng = np.random.default_rng(77)

    def sl(name):
        x0, y0, x1, y1 = [v * Q for v in MANCHAS["cells"][name][0]]
        return (slice(y0, y1), slice(x0, x1)), y1 - y0, x1 - x0

    # ---- puddles: a mirror in the middle, a damp halo that dries at the edge
    for name, seed in (("charco_a", 5), ("charco_b", 9)):
        s, h, w = sl(name)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); u, v = (xx / w - 0.5) / 0.40, (yy / h - 0.5) / 0.40
        n = fbm((h, w), 60 * Q, seed, 5); n2 = fbm((h, w), 14 * Q, seed + 1, 4)
        r = np.sqrt(u * u + v * v) - 1.35 * (n - 0.5) - 0.25 * (n2 - 0.5)
        borde = np.clip(1.24 - np.maximum(np.abs(u), np.abs(v)), 0, 1) * 5
        agua = ss(0.80, 0.66, r); mojado = ss(1.18, 0.72, r) * np.clip(borde, 0, 1)
        al[s] = np.clip(mojado * 0.46 + agua * 0.20, 0, 0.72)
        rgb[s] = np.array([0.012, 0.012, 0.014], np.float32)
        ro[s] = 0.62 - 0.56 * agua - 0.10 * mojado
    # ---- cement repair: a square cut, trowelled, paler than the old floor
    s, h, w = sl("parche")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); m = np.maximum(np.abs(xx / w - 0.5), np.abs(yy / h - 0.5))
    n = fbm((h, w), 26 * Q, 21, 4); n2 = fbm((h, w), 5 * Q, 22, 3)
    cuerpo = ss(0.452, 0.440, m + 0.018 * (n - 0.5)); linea = ss(0.012, 0.004, np.abs(m + 0.018 * (n - 0.5) - 0.446))
    al[s] = np.clip(cuerpo * 0.90 + linea * 0.9, 0, 0.94)
    rgb[s] = (0.165 * (0.75 + 0.5 * n) * (0.92 + 0.16 * n2))[..., None] * np.array([1.0, 0.97, 0.91], np.float32) * (1 - 0.8 * linea)[..., None]
    ro[s] = 0.80
    # ---- cracks
    def camina(im, p, a, n, paso, ancho, rama, giro=0.35, centro=None):
        for i in range(n):
            a += rng.normal(0, giro); a = float(np.clip(a * 0.86, -0.8, 0.8)) if centro is not None else a
            if centro is not None:
                a += -0.012 * (p[1] - centro) / Q
            q = (p[0] + math.cos(a) * paso, p[1] + math.sin(a) * paso)
            cv2.line(im, (int(p[0] * 8), int(p[1] * 8)), (int(q[0] * 8), int(q[1] * 8)), 1.0, max(1, int(round(ancho * rng.uniform(0.6, 1.4)))), cv2.LINE_AA, 3)
            if rng.random() < rama:
                camina(im, q, a + rng.choice([-1, 1]) * rng.uniform(0.6, 1.2), int(rng.integers(4, 13)), paso * 0.8, ancho * 0.6, 0.0, 0.4)
            p = q
    for name, seed in (("grieta_a", 1), ("grieta_b", 2)):
        s, h, w = sl(name)
        im = np.zeros((h, w), np.float32)
        camina(im, (6 * Q, h * 0.5), 0.0, int((w - 12 * Q) / (8 * Q)), 8 * Q, 1.0 * Q, 0.13, 0.40, h * 0.5)
        im[:, :3 * Q] = 0; im[:2 * Q] = 0; im[-2 * Q:] = 0
        halo_ = cv2.GaussianBlur(im, (0, 0), 4.5 * Q) * 1.4
        al[s] = np.clip(np.maximum(cv2.GaussianBlur(im, (0, 0), 0.6 * Q) * 1.5, 0) * 0.90 + 0.30 * np.clip(halo_, 0, 1), 0, 0.95)
        rgb[s] = 0.016; ro[s] = 0.95
    # ---- cloth tape: strips of an old home plate, dirty, half torn
    s, h, w = sl("cinta")
    im = np.zeros((h, w), np.float32)
    for (x0, y0, x1, y1) in ((0.05, 0.30, 0.44, 0.24), (0.52, 0.22, 0.94, 0.34), (0.10, 0.74, 0.60, 0.70), (0.68, 0.80, 0.93, 0.74)):
        a = math.atan2((y1 - y0) * h, (x1 - x0) * w); t = 6.5 * Q
        p = [(x0 * w - math.sin(a) * t, y0 * h + math.cos(a) * t), (x1 * w - math.sin(a) * t, y1 * h + math.cos(a) * t), (x1 * w + math.sin(a) * t, y1 * h - math.cos(a) * t), (x0 * w + math.sin(a) * t, y0 * h - math.cos(a) * t)]
        cv2.fillPoly(im, [np.int32(np.array(p) * 8)], 1.0, cv2.LINE_AA, 3)
    n = fbm((h, w), 9 * Q, 31, 4); n2 = fbm((h, w), 3 * Q, 32, 2)
    al[s] = im * ss(0.30, 0.40, n + 0.1 * n2) * 0.92
    rgb[s] = (0.42 * (0.55 + 0.7 * n))[..., None] * np.array([1.0, 0.96, 0.88], np.float32); ro[s] = 0.8
    f = lambda q: cv2.resize(q, (W, H), interpolation=cv2.INTER_AREA)
    a = f(al); c = np.clip(f(rgb * al[..., None]) / np.maximum(a, 1e-3)[..., None], 0, 1)
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(a < 0.02, return_distances=False, return_indices=True)
    save_webp(os.path.join(TEXDIR, "h_manchas_base.webp"), np.dstack([srgb_oetf(c[idx[0], idx[1]]), a]), 84)
    o = np.zeros((H, W, 3), np.float32); o[..., 0] = 1; o[..., 1] = f(ro)
    save_webp(os.path.join(TEXDIR, "h_manchas_orm.webp"), o, 84)
    save_json(os.path.join(WORK, "manchas.json"), dict(rects={k: dict(uv=[r[0] / W, 1 - r[3] / H, r[2] / W, 1 - r[1] / H], size=list(z)) for k, (r, z) in MANCHAS["cells"].items()}))
    print("  h_manchas    coverage %.3f" % a.mean())


def sheet():
    names = [n for n in SETS if os.path.exists(os.path.join(TEXDIR, n + "_base.webp"))]
    T, cols = 400, 6
    rows = (len(names) + cols - 1) // cols
    out = np.zeros((rows * T, cols * T, 3), np.uint8)
    for i, n in enumerate(names):
        im = cv2.imread(os.path.join(TEXDIR, n + "_base.webp"), cv2.IMREAD_UNCHANGED)
        if im.shape[2] == 4:
            a = im[:, :, 3:].astype(np.float32) / 255
            im = (im[:, :, :3] * a + np.array([90, 60, 40]) * (1 - a)).astype(np.uint8)
        im = cv2.resize(im[:, :, :3], (T, T), interpolation=cv2.INTER_AREA)
        cv2.putText(im, n, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out[(i // cols) * T:(i // cols + 1) * T, (i % cols) * T:(i % cols + 1) * T] = im
    cv2.imwrite(os.path.join(PREV, "texturas.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SETS)
    if len(want) > 3 and "--uno" not in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(3) as ex:
            list(ex.map(_uno, want))
    else:
        for n in want:
            _uno(n)
    sheet()
    print("texture bytes so far:", sum(os.path.getsize(os.path.join(TEXDIR, f)) for f in os.listdir(TEXDIR) if f.startswith("h_")))


def _uno(n):
    SETS[n]()


if __name__ == "__main__":
    main()
