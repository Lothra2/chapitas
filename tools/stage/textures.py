"""Step: build the tiling PBR texture sets in work/tex (base / normal / ORM as WebP).

Poly Haven sets are cropped to the wanted physical size, made tileable again, regraded and (for tintable
materials) neutralised.  The hollow clay block wall ("bloque") is fully procedural.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np, cv2
from common import *
from texkit import *


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def from_ph(name, aid, frac=1.0, size=1024, nrm_size=None, orm_size=512, off=(0, 0), base_fn=None, nrm_k=1.0, rough=(1.0, 0.0), metal=None, ao=1.0):
    """Generic conversion. rough=(scale, bias); metal: None -> 0, 'tex' -> keep texture, float -> constant."""
    s = ph(aid)
    d, n, a = s["diff"], s["nor_gl"], s["arm"]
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
    if metal is None:
        orm[:, :, 2] = 0
    elif metal != "tex":
        orm[:, :, 2] = metal
    save_set(name, base, n, orm, size, nrm_size, orm_size)
    print(f"  {name:16s} <- {aid:24s} mean linear albedo {np.round(mean_lin(resize(base, 256)), 3)}")


# ------------------------------------------------------------------------------------------------ clay block wall
def gen_bloque(S=1024, nx=8, ny=12, seed=5):
    """Hollow clay blocks 30 x 20 cm (running bond, grey cement mortar, scored faces). Tile = 2.52 x 2.58 m."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    X = xx + (fnoise(S, 2.2, 12, lo=1, hi=5) - 0.5) * 6.0
    Y = yy + (fnoise(S, 2.2, 11, lo=1, hi=5) - 0.5) * 7.0
    bh, bw = S / ny, S / nx
    course = np.floor(Y / bh).astype(int) % ny
    fy = (Y / bh) % 1.0
    shift = np.array([(0.5 if j % 2 else 0.0) + rng.uniform(-0.09, 0.09) for j in range(ny)]) * bw
    Xs = X + shift[course]
    colx = np.floor(Xs / bw).astype(int) % nx
    fx = (Xs / bw) % 1.0
    bid = course * nx + colx
    nb = nx * ny
    r_val = rng.normal(0, 1, nb); r_hue = rng.normal(0, 1, nb); r_tilt = rng.normal(0, 1, (nb, 2)); r_kind = rng.random(nb)
    ex = np.minimum(fx, 1 - fx) * bw; ey = np.minimum(fy, 1 - fy) * bh
    dist = np.minimum(ex, ey)
    jn = fnoise(S, 1.4, 13, lo=3, hi=70)
    jw = 3.3 * (0.7 + 1.0 * jn)
    mortar = sstep(jw + 1.3, jw - 0.7, dist)
    face = sstep(jw + 1.0, jw + 6.0, dist)
    groove = 0.5 + 0.5 * np.cos(2 * np.pi * fy * 8.0 + 0.4)
    groove = groove ** 0.7
    fine = fnoise(S, 0.6, 14, lo=40)
    mid = fnoise(S, 1.8, 15, lo=6, hi=60)
    big = fnoise(S, 2.4, 16, lo=1, hi=5)
    tilt = (fx - 0.5) * r_tilt[bid, 0] * 0.10 + (fy - 0.5) * r_tilt[bid, 1] * 0.07 + r_val[bid] * 0.03
    # chipped corners / broken edges
    chipn = fnoise(S, 1.2, 17, lo=8, hi=90)
    chip = sstep(0.70, 0.80, chipn) * sstep(jw + 14, jw + 2, dist)
    Hblock = 1.0 + tilt - 0.11 * (1 - groove) * face + (fine - 0.5) * 0.08 + (mid - 0.5) * 0.06 - chip * 0.45
    mort_n = fnoise(S, 1.5, 18, lo=5, hi=120)
    Hmort = 0.72 + 0.42 * mort_n
    Hh = Hblock * (1 - mortar) + Hmort * mortar
    # mortar smeared over the block faces next to the joints
    sm_n = fnoise(S, 1.7, 19, lo=4, hi=50)
    smear = sstep(jw + 4 + 16 * sm_n, jw, dist) * sstep(0.46, 0.62, fnoise(S, 1.8, 20, lo=3, hi=30)) * (1 - mortar)
    Hh = Hh + smear * 0.05
    # ---- colour (linear)
    c_base = np.array([0.455, 0.150, 0.068], np.float32)
    c_yel = np.array([0.56, 0.26, 0.105], np.float32)
    c_dark = np.array([0.30, 0.092, 0.050], np.float32)
    t = np.clip(r_hue * 0.36, -1, 1)
    cb = np.where(t[:, None] > 0, c_base * (1 - t[:, None]) + c_yel * t[:, None], c_base * (1 + t[:, None]) + c_dark * (-t[:, None]))
    cb = cb * np.exp(0.10 * r_val)[:, None]
    cb = np.where((r_kind < 0.06)[:, None], cb * np.array([0.55, 0.5, 0.6]), cb)
    cb = np.where((r_kind > 0.93)[:, None], cb * 0.5 + np.array([0.60, 0.37, 0.21]) * 0.5, cb)
    C = cb[bid].astype(np.float32)
    C *= (0.90 + 0.20 * mid)[:, :, None] * (0.94 + 0.12 * fine)[:, :, None]
    C *= (1 - 0.10 * (1 - groove) * face)[:, :, None]
    C *= (1 - 0.35 * chip)[:, :, None]
    # pale efflorescence and weathering
    eff = sstep(0.55, 0.8, fnoise(S, 2.0, 21, lo=1, hi=12)) * 0.22
    C = C * (1 - eff[:, :, None]) + np.array([0.62, 0.55, 0.47], np.float32) * eff[:, :, None]
    streak = wrap_blur(fnoise(S, 1.0, 22, lo=6, hi=200), 1.2, 38)
    streak = (streak - streak.mean()) / (streak.std() + 1e-6)
    C *= np.clip(1 - 0.07 * streak, 0.8, 1.15)[:, :, None]
    cm = np.array([0.315, 0.300, 0.275], np.float32) * (0.72 + 0.55 * mort_n)[:, :, None]
    cm = cm * (0.92 + 0.16 * fine)[:, :, None]
    C = C * (1 - smear[:, :, None] * 0.62) + cm * smear[:, :, None] * 0.62
    C = C * (1 - mortar[:, :, None]) + cm * mortar[:, :, None]
    # soft baked cavity shading
    cav = np.clip(wrap_blur(Hh, 3.0) - Hh, 0, 1)
    C *= (1 - np.clip(cav * 1.6, 0, 0.30))[:, :, None]
    C *= (0.93 + 0.14 * big)[:, :, None]
    base = srgb_oetf(np.clip(C, 0, 1))
    nrm = normal_from_height(Hh * 2.4 * 1.9)
    ao = 1 - np.clip(cav * 2.2, 0, 0.5)
    rough = 0.86 + 0.08 * mortar + 0.05 * (fine - 0.5)
    orm = np.stack([ao, np.clip(rough, 0, 1), np.zeros_like(ao)], -1)
    save_set("bloque", base, nrm, orm, 1024, 1024, 512, q=90)
    print(f"  bloque           procedural                 mean linear albedo {np.round(mean_lin(base), 3)}")


def gen_tela(S=256):
    """Plain woven fabric (tintable)."""
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    w = 0.5 + 0.25 * np.sin(xx * 2 * np.pi / 4) * np.sin(yy * 2 * np.pi / 4)
    n = fnoise(S, 1.5, 3, lo=2, hi=40)
    v = np.clip(0.80 + 0.10 * (w - 0.5) + 0.10 * (n - 0.5), 0, 1)
    base = np.repeat(srgb_oetf(v)[:, :, None], 3, 2)
    nrm = normal_from_height(w * 1.2)
    save_set("tela", base, nrm, None, S, S)


def main():
    print("tiling texture sets:")
    from_ph("road", "asphalt_04", frac=0.62, off=(0.1, 0.2), base_fn=lambda d: grade(d, gain=0.74, sat=0.75, tint=(1.02, 1.0, 0.96)), nrm_k=1.25, rough=(1.0, 0.03))
    from_ph("acera", "dirty_concrete", base_fn=lambda d: grade(d, gain=0.86, sat=0.9), nrm_k=1.1)
    from_ph("concreto", "concrete_wall_008", base_fn=lambda d: grade(d, gain=0.92, sat=0.75, tint=(1.0, 0.985, 0.95)))
    from_ph("friso", "painted_plaster_wall", base_fn=lambda d: neutral(d, 0.80, 0.9, 1.25), nrm_k=1.2)
    from_ph("friso_turq", "blue_plaster_weathered", base_fn=lambda d: grade(d, gain=0.80, sat=1.15, tint=(0.92, 1.0, 0.98)))
    from_ph("friso_rosa", "peeling_painted_wall", base_fn=lambda d: grade(d, gain=1.12, sat=0.95, tint=(1.04, 0.93, 1.0)))
    from_ph("friso_rustico", "rough_concrete", size=512, nrm_size=512, orm_size=256, base_fn=lambda d: grade(d, gain=0.74, sat=0.8, tint=(1.0, 0.99, 0.96)), nrm_k=0.9)
    from_ph("ladrillo_friso", "damaged_plaster", base_fn=lambda d: grade(d, gain=0.95, sat=1.0))
    from_ph("zinc", "rusty_metal_sheet", base_fn=lambda d: grade(d, gain=1.0, sat=0.9), metal="tex", rough=(0.9, 0.05))
    from_ph("santamaria", "painted_metal_shutter", base_fn=lambda d: neutral(d, 0.78, 0.95, 1.2), rough=(0.9, 0.0), nrm_k=1.3)
    from_ph("metal_pintado", "green_metal_rust", size=512, nrm_size=512, orm_size=256, base_fn=lambda d: neutral(d, 0.76, 0.75, 1.0), rough=(1.0, 0.0))
    from_ph("madera", "weathered_planks", size=512, nrm_size=512, orm_size=256, base_fn=lambda d: grade(d, gain=1.15, sat=0.9))
    from_ph("tierra", "dirt", size=512, nrm_size=512, orm_size=256, base_fn=lambda d: grade(d, gain=0.95, sat=0.9, tint=(1.05, 0.98, 0.9)))
    gen_bloque()
    gen_tela()
    # contact sheet for eyeballing
    names = ["road", "acera", "concreto", "bloque", "friso", "friso_turq", "friso_rosa", "friso_rustico", "ladrillo_friso", "zinc", "santamaria", "metal_pintado", "madera", "tierra"]
    tiles = []
    for n in names:
        b = load(os.path.join(TEXDIR, n + "_base.webp"), size=384)
        nr = load(os.path.join(TEXDIR, n + "_nrm.webp"), size=384)
        t = np.concatenate([b[:, :, :3], nr[:, :, :3]], 0)
        t = to8(t)[:, :, ::-1].copy()
        cv2.putText(t, n, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(t)
    while len(tiles) % 7:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + 7], 1) for i in range(0, len(tiles), 7)]
    cv2.imwrite(os.path.join(PREV, "tex_sheet.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
