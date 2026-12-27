"""Step: the tiling PBR texture sets of the UCV stage -> work/tex/u_*.webp (base / normal / ORM).

Poly Haven sets (CC0) are cropped, made tileable again and regraded; the glass mosaic, the perforated blocks, the louvre
windows, the hedge and the palm trunk are painted here.

    python3 textures.py [name ...]      all sets, or only the named ones
"""
import cfg
from cfg import *
import sys, math
import numpy as np, cv2
from texkit import *


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def even(d, sigma=0.09, k=0.8):
    """Take out the large stains of a photo (they would repeat at every tile): divide by its own low frequencies."""
    lin = srgb_eotf(d[:, :, :3])
    Y = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    low = wrap_blur(Y, sigma * Y.shape[0])
    g = (float(Y.mean()) / np.maximum(low, 1e-4)) ** k
    return srgb_oetf(np.clip(lin * g[..., None], 0, 1))


def from_ph(name, aid, frac=1.0, size=1024, nrm_size=None, orm_size=512, off=(0, 0), base_fn=None, nrm_k=1.0, rough=(1.0, 0.0), ao=1.0, rot=0, q=84):
    s = ph(aid)
    d, n, a = s["diff"], s["nor_gl"], s["arm"]
    if rot:                                                    # quarter turns (the normal map turns with it)
        for _ in range(rot):
            d = np.rot90(d).copy(); a = np.rot90(a).copy(); n = np.rot90(n).copy()
            n = np.dstack([1 - n[:, :, 1], n[:, :, 0], n[:, :, 2]])
    if frac < 0.999:
        d, n, a = (tile_crop(x, frac, off=off) for x in (d, n, a))
    base = base_fn(d) if base_fn else d[:, :, :3]
    if nrm_k != 1.0:
        v = n[:, :, :3] * 2 - 1
        v[:, :, :2] *= nrm_k
        n = v * 0.5 + 0.5
    orm = a[:, :, :3].copy()
    orm[:, :, 0] = 1 - (1 - orm[:, :, 0]) * ao
    orm[:, :, 1] = np.clip(orm[:, :, 1] * rough[0] + rough[1], 0.04, 1)
    orm[:, :, 2] = 0
    save_set(name, base, n, orm, size, nrm_size, orm_size, q=q)
    print(f"  {name:12s} <- {aid:22s} mean linear albedo {np.round(mean_lin(resize(base, 256)), 3)}")


def lawn(d):
    """Greener and more even than the source photo (which is half dry leaves): browns are pulled toward olive."""
    lin = srgb_eotf(d[:, :, :3])
    Y = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    g = lin[:, :, 1] / np.maximum(Y, 1e-4)
    brown = np.clip((lin[:, :, 0] - lin[:, :, 1]) / np.maximum(Y, 1e-4) * 2.2 + 0.25, 0, 1)[..., None]
    olive = Y[..., None] * np.array([0.78, 1.10, 0.42], np.float32)
    lin = lin * (1 - 0.72 * brown) + olive * (0.72 * brown)
    lin = lin * np.array([0.80, 1.02, 0.62], np.float32) * 0.86
    return srgb_oetf(np.clip(lin, 0, 1))


# ------------------------------------------------------------------------------------------------ glass mosaic
def gen_mosaico(S=512, n=24, seed=3):
    """Glass tesserae of 2 cm, near white (the colour of each field comes from the vertices). Tile = 0.48 m."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    p = S / n
    X = xx + (fnoise(S, 2.0, 31, lo=2, hi=10) - 0.5) * 3.0
    Y = yy + (fnoise(S, 2.0, 32, lo=2, hi=10) - 0.5) * 3.0
    ix = np.floor(X / p).astype(int) % n; iy = np.floor(Y / p).astype(int) % n
    fx = (X / p) % 1.0; fy = (Y / p) % 1.0
    tid = iy * n + ix
    nt = n * n
    gap = rng.uniform(0.05, 0.085, nt)[tid]
    ex = np.minimum(fx, 1 - fx); ey = np.minimum(fy, 1 - fy)
    cr = np.sqrt(np.maximum(0.16 - ex, 0) ** 2 + np.maximum(0.16 - ey, 0) ** 2)
    dist = np.minimum(np.minimum(ex, ey), 0.16 - cr + 0.0)
    tile = sstep(gap, gap + 0.06, dist)
    missing = (rng.random(nt) < 0.012)[tid]
    tile = tile * (1 - missing)
    val = (1 + rng.normal(0, 0.06, nt))[tid]
    hue = rng.normal(0, 0.014, (nt, 3))[tid]
    fine = fnoise(S, 1.0, 33, lo=40)
    cloud = fnoise(S, 2.2, 36, lo=1, hi=4)
    t3 = tile[..., None]
    lin_tile = (0.80 * val * (0.95 + 0.1 * cloud))[..., None] * (1 + hue) * (1 + (fine[..., None] - 0.5) * 0.05)
    grout = np.array([0.33, 0.32, 0.30], np.float32) * (0.8 + 0.4 * fnoise(S, 1.6, 34, lo=8)[..., None])
    lin = lin_tile * t3 + grout * (1 - t3)
    tilt = rng.normal(0, 1, (nt, 2))
    H = tile * (1.6 + (fx - 0.5) * tilt[tid, 0] * 0.9 + (fy - 0.5) * tilt[tid, 1] * 0.9 - 0.5 * sstep(0.22, 0.0, dist)) + (fine - 0.5) * 0.15
    nrm = normal_from_height(H, 1.3)
    orm = np.zeros((S, S, 3), np.float32)
    orm[..., 0] = 0.72 + 0.28 * sstep(0.0, 0.2, dist) * tile + 0.28 * (1 - tile) * 0
    rough_tile = (0.22 + rng.uniform(0, 0.16, nt))[tid] + (fine - 0.5) * 0.08
    orm[..., 1] = np.clip(rough_tile * tile + 0.92 * (1 - tile), 0.05, 1)
    save_set("u_mosaico", srgb_oetf(np.clip(lin, 0, 1)), nrm, orm, S, S, 256, q=90)
    print("  u_mosaico    procedural            mean", np.round(lin.mean((0, 1)), 3))


# ------------------------------------------------------------------------------------------------ perforated blocks
def gen_calado(S=512, n=4, seed=5):
    """Cast concrete screen blocks of 30 cm: a square frame with two diagonals (four triangular openings).  RGBA, tile 1.2 m."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    p = S / n
    fx = (xx / p) % 1.0; fy = (yy / p) % 1.0
    ix = (xx / p).astype(int) % n; iy = (yy / p).astype(int) % n
    ex = np.minimum(fx, 1 - fx); ey = np.minimum(fy, 1 - fy)
    fr = np.minimum(ex, ey)                                           # distance to the block edge
    d1 = np.abs(fx - fy) / math.sqrt(2); d2 = np.abs(fx + fy - 1) / math.sqrt(2)
    bar = np.minimum(d1, d2)
    FR, BAR = 0.085, 0.052
    sd = np.maximum(FR - fr, BAR - bar)                                # > 0 inside the solid, in block units
    solid = sstep(-0.006, 0.006, sd)
    joint = sstep(0.012, 0.004, fr)                                    # mortar line between blocks
    val = (1 + rng.normal(0, 0.035, n * n))[iy * n + ix]
    grime = fnoise(S, 2.0, 51, lo=1, hi=6); fine = fnoise(S, 1.0, 52, lo=30)
    streak = wrap_blur(fnoise(S, 1.5, 53, lo=6, hi=40), 0.5, 9.0)
    lin = (0.66 * val * (0.86 + 0.2 * grime) * (0.95 + 0.1 * fine) * (0.9 + 0.2 * streak))[..., None] * np.array([1.0, 0.985, 0.94], np.float32)
    lin = lin * (1 - 0.35 * joint[..., None])
    edge = sstep(0.03, 0.0, sd) * solid                                # chamfer toward the openings: a little darker (dirt gathers)
    lin = lin * (1 - 0.18 * edge[..., None])
    H = np.clip(sd / 0.03, 0, 1) * 5.0 + (fine - 0.5) * 0.6 - joint * 1.2
    nrm = normal_from_height(H, 1.0)
    orm = np.zeros((S, S, 3), np.float32)
    orm[..., 0] = 1 - 0.3 * edge
    orm[..., 1] = 0.88
    rgba = np.dstack([srgb_oetf(np.clip(lin, 0, 1)), solid])
    # colour bleed under the cut-out so the mip maps do not darken the rims
    from scipy import ndimage
    idx = ndimage.distance_transform_edt(solid < 0.5, return_distances=False, return_indices=True)
    rgba[..., :3] = rgba[..., :3][idx[0], idx[1]]
    save_webp(os.path.join(TEXDIR, "u_calado_base.webp"), rgba, 90)
    save_webp(os.path.join(TEXDIR, "u_calado_nrm.webp"), renorm(resize(nrm, 256)), 90)
    save_webp(os.path.join(TEXDIR, "u_calado_orm.webp"), resize(orm, 128), 82)
    print("  u_calado     procedural            open fraction", round(float(1 - solid.mean()), 3))


# ------------------------------------------------------------------------------------------------ louvre windows
def gen_ventana(W=1024, Hh=512, seed=7):
    """Band of aluminium windows with glass louvres, two different modules of 1.2 m side by side (u repeats every 2.4 m,
    v spans the height of the band).  Glossy glass in the ORM so the sky shows in it."""
    rng = np.random.default_rng(seed)
    lin = np.zeros((Hh, W, 3), np.float32)
    rough = np.full((Hh, W), 0.5, np.float32)
    H = np.zeros((Hh, W), np.float32)
    alu = np.array([0.42, 0.43, 0.44], np.float32)
    yy, xx = np.mgrid[0:Hh, 0:W].astype(np.float32)
    mod_w = W // 2
    fr = 12                                                            # frame thickness in px (about 2.8 cm)
    panes = []
    for m in range(2):
        x0 = m * mod_w
        # outer frame + centre mullion
        for (a, b) in ((x0, x0 + fr), (x0 + mod_w - fr, x0 + mod_w), (x0 + mod_w // 2 - fr // 2, x0 + mod_w // 2 + fr // 2)):
            lin[:, a:b] = alu * rng.uniform(0.85, 1.0); rough[:, a:b] = 0.45; H[:, a:b] = 3.0
        lin[:fr, x0:x0 + mod_w] = alu * 0.95; lin[-fr:, x0:x0 + mod_w] = alu * 0.8
        rough[:fr, x0:x0 + mod_w] = 0.45; rough[-fr:, x0:x0 + mod_w] = 0.45
        H[:fr, x0:x0 + mod_w] = 3.0; H[-fr:, x0:x0 + mod_w] = 3.0
        panes.append((x0 + fr, x0 + mod_w // 2 - fr // 2, m * 2))
        panes.append((x0 + mod_w // 2 + fr // 2, x0 + mod_w - fr, m * 2 + 1))
    kinds = ["closed", "open", "curtain", "closed2"]
    nb = 10
    for (a, b, k) in panes:
        kind = kinds[k]
        y0, y1 = fr, Hh - fr
        bh = (y1 - y0) / nb
        if kind == "curtain":
            back = np.array([0.30, 0.28, 0.23], np.float32)            # a pale curtain close behind the glass
        elif kind == "closed2":
            back = np.array([0.030, 0.045, 0.050], np.float32)
        else:
            back = np.array([0.022, 0.033, 0.038], np.float32)
        for i in range(nb):
            ya, yb = int(round(y0 + i * bh)), int(round(y0 + (i + 1) * bh))
            t = ((yy[ya:yb, a:b] - ya) / max(1, yb - ya))               # 0 at the top of the blade
            op = 0.55 if kind == "open" else 0.0
            if kind != "open" and rng.random() < 0.12:
                op = 0.4                                                # a blade left ajar
            tint = rng.uniform(0.85, 1.15)
            c = back * tint
            blade = np.ones_like(t)[..., None] * c
            # the lower edge of each blade overlaps the next: a bright edge and a dark slot (wider when open)
            slot = sstep(1 - 0.10 - 0.5 * op, 1 - 0.04 - 0.5 * op, t)
            edge = sstep(1 - 0.20 - 0.5 * op, 1 - 0.13 - 0.5 * op, t) * (1 - slot)
            blade = blade * (1 - slot[..., None]) + np.array([0.008, 0.009, 0.010], np.float32) * slot[..., None]
            blade = blade + edge[..., None] * np.array([0.10, 0.12, 0.12], np.float32)
            if kind == "curtain":
                fold = 0.82 + 0.18 * np.sin(xx[ya:yb, a:b] * 0.21 + 1.3)
                blade = blade * (fold[..., None] * (1 - slot[..., None]) + slot[..., None])
            lin[ya:yb, a:b] = blade
            rough[ya:yb, a:b] = 0.09 + 0.55 * slot + 0.06 * rng.random()
            H[ya:yb, a:b] = (1 - t) * 1.6 * (1 + op) - slot * 2.0
        # the operating rod of the louvres
        xr = b - 14
        lin[y0:y1, xr:xr + 5] = alu * 0.7; rough[y0:y1, xr:xr + 5] = 0.4; H[y0:y1, xr:xr + 5] = 3.0
        # the clips that hold the blades (both sides)
        for xa in (a, b - 7):
            lin[y0:y1, xa:xa + 7] = alu * 0.62; rough[y0:y1, xa:xa + 7] = 0.5; H[y0:y1, xa:xa + 7] = 2.4
    # dust and rain streaks over everything
    dust = np.asarray(cv2.resize(fnoise(256, 1.8, 71, lo=1, hi=30), (W, Hh)), np.float32)
    streak = cv2.GaussianBlur(np.asarray(cv2.resize(fnoise(256, 1.2, 72, lo=10), (W, Hh)), np.float32), (0, 0), 0.6, sigmaY=14)
    k = (0.5 * dust + 0.5 * streak)[..., None]
    lin = lin * (1 - 0.25 * k) + np.array([0.20, 0.19, 0.16], np.float32) * (0.10 * k)
    rough = np.clip(rough + 0.25 * k[..., 0] * (rough < 0.2), 0.05, 1)
    nrm = normal_from_height(H, 1.0, wrap=True)
    orm = np.zeros((Hh, W, 3), np.float32); orm[..., 0] = 1.0; orm[..., 1] = rough
    save_webp(os.path.join(TEXDIR, "u_ventana_base.webp"), srgb_oetf(np.clip(lin, 0, 1)), 88)
    save_webp(os.path.join(TEXDIR, "u_ventana_nrm.webp"), cv2.resize(nrm, (512, 256), interpolation=cv2.INTER_AREA), 88)
    save_webp(os.path.join(TEXDIR, "u_ventana_orm.webp"), cv2.resize(orm, (512, 256), interpolation=cv2.INTER_AREA), 84)
    print("  u_ventana    procedural            mean", np.round(lin.mean((0, 1)), 3))


# ------------------------------------------------------------------------------------------------ leaves (hedge body, far crowns)
def leaf_field(S, n, seed, lmin, lmax, wk=0.42, base=(0.060, 0.135, 0.030), deep=(0.006, 0.014, 0.005)):
    """Periodic field of overlapping leaves painted back to front: returns linear colour and a height map in [0, 1]."""
    rng = np.random.default_rng(seed)
    lin = np.ones((S, S, 3), np.float32) * np.array(deep, np.float32)
    Hm = np.zeros((S, S), np.float32)
    z = np.sort(rng.random(n) ** 0.8)
    base = np.array(base, np.float32)
    for i in range(n):
        L = rng.uniform(lmin, lmax) * (0.8 + 0.4 * z[i]); Wd = L * wk * rng.uniform(0.8, 1.2)
        ang = rng.uniform(0, 2 * math.pi)
        cx, cy = rng.uniform(0, S, 2)
        r = int(L * 0.62) + 2
        ys, xs = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
        ca, sa = math.cos(ang), math.sin(ang)
        u = (xs * ca + ys * sa) / (L / 2); v = (-xs * sa + ys * ca) / (Wd / 2)
        prof = np.clip(1 - u * u, 0, 1) ** 0.75 * (1 - 0.25 * u)        # wider toward the stem, pointed tip
        inside = np.abs(v) < prof
        if not inside.any():
            continue
        a = np.clip((prof - np.abs(v)) * (Wd / 2) / 1.2, 0, 1) * (np.abs(u) < 1)
        tone = 0.30 + 0.75 * z[i] ** 1.3
        hue = base * np.array([rng.uniform(0.8, 1.35), rng.uniform(0.9, 1.12), rng.uniform(0.6, 1.3)], np.float32)
        side = 1.0 + 0.16 * np.sign(v) * rng.choice([-1, 1])            # the two halves catch the light differently
        rib = 1.0 + 0.35 * np.exp(-(v * Wd / 2 / 0.9) ** 2)             # midrib
        gloss = 1.0 + 0.5 * np.exp(-((u - 0.2) ** 2 + (v - 0.3) ** 2) * 6) * z[i]
        c = hue[None, None, :] * (tone * side * rib * gloss)[..., None]
        yi = (np.arange(-r, r + 1) + int(cy)) % S; xi = (np.arange(-r, r + 1) + int(cx)) % S
        ii = np.ix_(yi, xi)
        a3 = a[..., None]
        lin[ii] = lin[ii] * (1 - a3) + c * a3
        Hm[ii] = Hm[ii] * (1 - a) + (z[i] + 0.06 * (1 - v * v)) * a
    return lin, Hm


def gen_seto(S=512, seed=11):
    """Clipped hedge (small glossy leaves, opaque). Tile 1.1 m."""
    lin, Hm = leaf_field(S, 2600, seed, 22, 34)
    occ = np.clip(Hm - wrap_blur(Hm, 6.0) + 0.5, 0, 1)
    lin = lin * (0.55 + 0.9 * occ[..., None])
    nrm = normal_from_height(Hm * 5.0, 1.0)
    orm = np.zeros((S, S, 3), np.float32); orm[..., 0] = np.clip(0.45 + 0.9 * Hm, 0, 1); orm[..., 1] = 0.55
    save_set("u_seto", srgb_oetf(np.clip(lin, 0, 1)), nrm, orm, S, 256, 256, q=86)
    print("  u_seto       procedural            mean", np.round(lin.mean((0, 1)), 3))


# ------------------------------------------------------------------------------------------------ palm trunk
def gen_palma(W=256, Hh=512, seed=13):
    """Royal palm trunk: smooth pale grey with the ring scars of old fronds. u around the trunk, v 1 m high."""
    rng = np.random.default_rng(seed)
    yy = np.arange(Hh, dtype=np.float32)[:, None] + (cv2.resize(fnoise(128, 2.0, 91, lo=1, hi=6), (W, Hh)) - 0.5) * 10
    rings = np.cumsum(rng.uniform(34, 52, 16)); rings = rings[rings < Hh - 10]
    per = Hh / (len(rings) + 0.0)
    ring = np.zeros((Hh, W), np.float32)
    for k in range(len(rings)):
        yk = (k + 0.5) * per
        dy = np.minimum(np.abs(yy - yk), Hh - np.abs(yy - yk))
        ring = np.maximum(ring, np.exp(-(dy / 2.2) ** 2))
    fine = cv2.resize(fnoise(256, 1.2, 92, lo=20), (W, Hh)); blot = cv2.resize(fnoise(256, 2.2, 93, lo=1, hi=8), (W, Hh))
    vert = cv2.GaussianBlur(cv2.resize(fnoise(256, 1.0, 94, lo=12), (W, Hh)), (0, 0), 0.5, sigmaY=10)
    v = 0.40 * (0.85 + 0.3 * blot) * (0.94 + 0.12 * fine) * (0.9 + 0.2 * vert) * (1 - 0.38 * ring)
    lichen = sstep(0.62, 0.78, cv2.resize(fnoise(256, 2.4, 95, lo=2, hi=12), (W, Hh)))[..., None]
    lin = v[..., None] * np.array([1.0, 0.97, 0.90], np.float32)
    lin = lin * (1 - 0.5 * lichen) + (v[..., None] * np.array([0.95, 1.05, 0.80], np.float32) * 1.25) * 0.5 * lichen
    Hm = -ring * 2.2 + (fine - 0.5) * 0.8 + (vert - 0.5) * 1.2
    nrm = normal_from_height(Hm, 1.0)
    orm = np.zeros((Hh, W, 3), np.float32); orm[..., 0] = 1 - 0.3 * ring; orm[..., 1] = 0.9
    save_webp(os.path.join(TEXDIR, "u_palma_base.webp"), srgb_oetf(np.clip(lin, 0, 1)), 86)
    save_webp(os.path.join(TEXDIR, "u_palma_nrm.webp"), cv2.resize(nrm, (128, 256), interpolation=cv2.INTER_AREA), 88)
    print("  u_palma      procedural            mean", np.round(lin.mean((0, 1)), 3))


SETS = dict(
    u_asfalto=lambda: from_ph("u_asfalto", "asphalt_02", nrm_size=512, orm_size=256, q=82,
                              base_fn=lambda d: grade(d, gain=0.95, sat=0.5, tint=(1.0, 1.0, 1.02)), nrm_k=1.3, rough=(1.0, 0.02)),
    u_acera=lambda: from_ph("u_acera", "dirty_concrete", frac=0.8, off=(0.3, 0.55), nrm_size=512, orm_size=256, q=80,
                            base_fn=lambda d: grade(even(d, 0.07, 0.85), gain=1.2, sat=0.5, tint=(1.0, 0.995, 0.97)), nrm_k=1.0),
    u_piso=lambda: from_ph("u_piso", "concrete_pavement", nrm_size=512, orm_size=256, q=80,
                           base_fn=lambda d: grade(d, gain=1.42, sat=0.42, tint=(1.0, 0.99, 0.965)), nrm_k=1.2),
    u_concreto=lambda: from_ph("u_concreto", "concrete_layers_02", nrm_size=512, orm_size=256, q=84,
                               base_fn=lambda d: grade(d, gain=1.68, sat=0.55, tint=(1.0, 0.985, 0.95)), nrm_k=1.35),
    u_friso=lambda: from_ph("u_friso", "painted_plaster_wall", size=512, nrm_size=512, orm_size=256, base_fn=lambda d: neutral(d, 0.82, 0.92, 1.15), nrm_k=1.1),
    u_metal=lambda: from_ph("u_metal", "green_metal_rust", size=512, nrm_size=512, orm_size=256, base_fn=lambda d: neutral(d, 0.80, 0.80, 1.1), rough=(0.9, 0.0)),
    u_cesped=lambda: from_ph("u_cesped", "leafy_grass", nrm_size=256, orm_size=256, q=80, base_fn=lawn, nrm_k=1.2),
    u_tierra=lambda: from_ph("u_tierra", "dirt", size=512, nrm_size=256, orm_size=256, base_fn=lambda d: grade(d, gain=0.8, sat=0.85, tint=(1.04, 0.98, 0.9))),
    u_corteza=lambda: from_ph("u_corteza", "bark_brown_02", size=512, nrm_size=256, orm_size=256, base_fn=lambda d: grade(d, gain=0.9, sat=0.6, tint=(1.0, 0.98, 0.95)), nrm_k=1.3),
    u_mosaico=gen_mosaico, u_calado=gen_calado, u_ventana=gen_ventana, u_seto=gen_seto, u_palma=gen_palma,
    tela=lambda: cfg.generic("textures").gen_tela(),
)


def sheet():
    """previews/texturas.jpg: every base map side by side."""
    names = [n for n in SETS if os.path.exists(os.path.join(TEXDIR, n + "_base.webp"))]
    T = 384
    cols = 5
    rows = (len(names) + cols - 1) // cols
    out = np.zeros((rows * T, cols * T, 3), np.uint8)
    for i, n in enumerate(names):
        im = cv2.imread(os.path.join(TEXDIR, n + "_base.webp"), cv2.IMREAD_UNCHANGED)
        if im.shape[2] == 4:
            a = im[:, :, 3:].astype(np.float32) / 255
            im = (im[:, :, :3] * a + np.array([180, 60, 160]) * (1 - a)).astype(np.uint8)
        im = cv2.resize(im[:, :, :3], (T, T), interpolation=cv2.INTER_AREA)
        cv2.putText(im, n, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        out[(i // cols) * T:(i // cols + 1) * T, (i % cols) * T:(i % cols + 1) * T] = im
    cv2.imwrite(os.path.join(PREV, "texturas.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SETS)
    for n in want:
        SETS[n]()
    sheet()
    tot = sum(os.path.getsize(os.path.join(TEXDIR, f)) for f in os.listdir(TEXDIR) if f.startswith("u_") or f.startswith("tela"))
    print("texture bytes so far:", tot)


if __name__ == "__main__":
    main()
