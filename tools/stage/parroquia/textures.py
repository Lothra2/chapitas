"""Step: the tiling PBR sets of La Parroquia -> work/tex/p_*.webp (base / normal / ORM).

Poly Haven sets (CC0) are cropped, evened out and regraded; the corrugated roof, the block wall, the chain link and the razor wire
are painted here.

    python3 textures.py [name ...]"""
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
    lin = srgb_eotf(d[:, :, :3]); Y = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    g = (float(Y.mean()) / np.maximum(wrap_blur(Y, sigma * Y.shape[0]), 1e-4)) ** k
    return srgb_oetf(np.clip(lin * g[..., None], 0, 1))


def from_ph(name, aid, frac=1.0, size=1024, nrm_size=None, orm_size=256, off=(0, 0), base_fn=None, nrm_k=1.0, rough=(1.0, 0.0), q=82):
    s = ph(aid); d, n, a = s["diff"], s["nor_gl"], s["arm"]
    if frac < 0.999:
        d, n, a = (tile_crop(x, frac, off=off) for x in (d, n, a))
    base = base_fn(d) if base_fn else d[:, :, :3]
    if nrm_k != 1.0:
        v = n[:, :, :3] * 2 - 1; v[:, :, :2] *= nrm_k; n = v * 0.5 + 0.5
    orm = a[:, :, :3].copy(); orm[:, :, 1] = np.clip(orm[:, :, 1] * rough[0] + rough[1], 0.04, 1); orm[:, :, 2] = 0
    save_set(name, base, n, orm, size, nrm_size or size // 2, orm_size, q=q)
    print(f"  {name:12s} <- {aid:22s} mean linear albedo {np.round(mean_lin(resize(base, 256)), 3)}")


def streaks(d, k=.35, seed=5):
    """Rain streaks that run down the tile (dark, vertical)."""
    S = d.shape[0]; n = wrap_blur(fnoise(S, 1.1, seed, lo=6, hi=90), .8, S * .10); n = (n - n.min()) / np.ptp(n)
    lin = srgb_eotf(d[:, :, :3]) * (1 - k * sstep(.45, .85, n))[..., None]
    return srgb_oetf(np.clip(lin, 0, 1))


def gen_techo(S=512, ondas=12, seed=7):
    """Corrugated sheet, faded red paint. Tile 0.912 m, the waves run along v."""
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32); H = np.cos(xx / S * ondas * 2 * np.pi) * 4.6
    cl = fnoise(S, 2.2, seed, lo=1, hi=7); st = wrap_blur(fnoise(S, 1.2, seed + 1, lo=8), .7, 40); st = (st - st.min()) / np.ptp(st); fi = fnoise(S, 1.0, seed + 2, lo=40)
    v = .80 * (.80 + .36 * cl) * (1 - .30 * sstep(.45, .85, st)) * (.95 + .1 * fi) * (.90 + .10 * np.cos(xx / S * ondas * 2 * np.pi))
    lin = v[..., None] * np.array([1.0, .99, .98], np.float32); ox = sstep(.66, .82, .6 * cl + .4 * st)[..., None]
    lin = lin * (1 - .55 * ox) + np.array([.50, .24, .12], np.float32) * .55 * ox * v[..., None]
    orm = np.zeros((S, S, 3), np.float32); orm[..., 0] = 1; orm[..., 1] = np.clip(.60 + .25 * ox[..., 0], 0, 1)
    save_set("p_techo", srgb_oetf(np.clip(lin, 0, 1)), normal_from_height(H, 1.0), orm, S, 256, 128, q=84); print("  p_techo      procedural")


def gen_bloque(S=1024, seed=9):
    """Wall of concrete blocks 40 x 20 cm, lime washed: 4 x 8 blocks in 1.6 m, half bond."""
    rs = np.random.default_rng(seed); yy, xx = np.mgrid[0:S, 0:S].astype(np.float32); nx, ny = 4, 8; px, py = S / nx, S / ny
    iy = np.floor(yy / py).astype(int) % ny; X = xx + (iy % 2) * px / 2; ix = np.floor(X / px).astype(int) % nx
    fx = (X / px) % 1 * px; fy = (yy / py) % 1 * py; e = np.minimum(np.minimum(fx, px - fx), np.minimum(fy, py - fy)) + (fnoise(S, 1.6, 2, lo=8) - .5) * 5
    lad = sstep(2.0, 7.0, e); tono = (1 + rs.normal(0, .035, nx * ny))[iy * nx + ix]; fi = fnoise(S, .9, 3, lo=60); cl = fnoise(S, 2.1, 4, lo=1, hi=6); st = wrap_blur(fnoise(S, 1.1, 6, lo=5), .8, 90); st = (st - st.min()) / np.ptp(st)
    v = .80 * tono * (.90 + .18 * cl) * (.90 + .2 * fi) * (.80 + .20 * lad) * (1 - .28 * sstep(.5, .9, st))
    peel = sstep(.70, .76, .62 * cl + .38 * fnoise(S, 1.6, 12, lo=4))[..., None]
    lin = v[..., None] * np.array([1.0, .985, .95], np.float32) * (1 - peel) + (v * .52)[..., None] * np.array([1.0, .98, .94], np.float32) * peel
    H = lad * 3.0 + (fi - .5) * 1.6; orm = np.zeros((S, S, 3), np.float32); orm[..., 0] = .75 + .25 * lad; orm[..., 1] = .93
    save_set("p_bloque", srgb_oetf(np.clip(lin, 0, 1)), normal_from_height(H, 1.0), orm, S, 512, 128, q=82); print("  p_bloque     procedural")


def gen_malla(S=256):
    """Chain link: 6 cm diamonds, 4 x 4 in the tile (0.34 m)."""
    k = 4; yy, xx = np.mgrid[0:S * 4, 0:S * 4].astype(np.float32); u = xx / (S * 4) * k; v = yy / (S * 4) * k
    a = np.abs(((u + v) % 1) - .5); b = np.abs(((u - v) % 1) - .5); d = np.minimum(.5 - a, .5 - b); al = sstep(.060, .040, d)
    al = cv2.resize(al, (S, S), interpolation=cv2.INTER_AREA); lin = np.ones((S, S, 3), np.float32) * np.array([.34, .35, .34], np.float32)
    save_webp(os.path.join(TEXDIR, "p_malla_base.webp"), np.dstack([srgb_oetf(lin), al]), 86); print("  p_malla      procedural            coverage", round(float(al.mean()), 3))


def gen_puas(W=512, Hh=128, seed=3):
    """Razor wire: overlapping coils with blades, seen from the side.  The card is 2.4 x 0.6 m and repeats along u."""
    from PIL import Image, ImageDraw
    k = 4; im = Image.new("L", (W * k * 3, Hh * k), 0); d = ImageDraw.Draw(im); w = W * k; h = Hh * k; rs = np.random.default_rng(seed)
    for rep in range(3):
        rs = np.random.default_rng(seed)
        for i in range(12):
            cx = rep * w + (i + .5) * w / 12 + rs.normal(0, 6); rx = h * .47 * rs.uniform(.72, .95); ry = h * .46 * rs.uniform(.93, 1.0); a0 = rs.uniform(0, .3); th = rs.uniform(-.10, .10)
            t = np.linspace(0, 2 * math.pi, 90); X = np.cos(t) * rx; Y = np.sin(t) * ry; x = cx + X * math.cos(th) - Y * math.sin(th); y = h / 2 + X * math.sin(th) + Y * math.cos(th)
            d.line(list(zip(x, y)), fill=255, width=7)
            for j in range(16):
                q = a0 + j / 16 * 2 * math.pi; bx = cx + math.cos(q) * rx; by = h / 2 + math.sin(q) * ry; tx, ty = -math.sin(q), math.cos(q)
                for s in (-1, 1):
                    d.polygon([(bx - tx * 12, by - ty * 12), (bx + tx * 12, by + ty * 12), (bx + tx * 20 * s + math.cos(q) * 13 * s, by + ty * 20 * s + math.sin(q) * 13 * s)], fill=255)
    al = np.asarray(im.crop((w, 0, 2 * w, h)).resize((W, Hh), Image.LANCZOS), np.float32) / 255; lin = np.ones((Hh, W, 3), np.float32) * np.array([.46, .47, .48], np.float32)
    save_webp(os.path.join(TEXDIR, "p_puas_base.webp"), np.dstack([srgb_oetf(lin), np.clip(al * 1.35, 0, 1)]), 86); print("  p_puas       procedural            coverage", round(float(al.mean()), 3))


def monte(d):
    lin = srgb_eotf(d[:, :, :3]); Y = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return srgb_oetf(np.clip(.45 * lin * np.array([.75, .95, .6]) + .55 * Y[..., None] * np.array([.62, .92, .34], np.float32), 0, 1).astype(np.float32))


SETS = dict(
    p_asfalto=lambda: from_ph("p_asfalto", "asphalt_04", nrm_size=512, q=84, base_fn=lambda d: grade(even(d, .07, .75), gain=.30, sat=.25, tint=(1.0, 1.0, 1.03)), nrm_k=1.5, rough=(.92, -.02)),
    p_acera=lambda: from_ph("p_acera", "dirty_concrete", frac=.8, off=(.3, .55), q=80, base_fn=lambda d: grade(even(d, .07, .85), gain=1.0, sat=.5, tint=(1.0, .995, .97))),
    p_viaducto=lambda: from_ph("p_viaducto", "concrete_wall_008", q=82, base_fn=lambda d: streaks(grade(even(d, .12, .6), gain=1.55, sat=.32, tint=(1.0, .99, .95)), .09), nrm_k=1.3),
    p_ladrillo=lambda: from_ph("p_ladrillo", "large_red_bricks", q=84, base_fn=lambda d: neutral(d, .62, .72, .85), nrm_k=.9),
    p_friso=lambda: from_ph("p_friso", "painted_plaster_wall", size=512, nrm_size=512, base_fn=lambda d: neutral(d, .82, .92, 1.25), nrm_k=1.1),
    p_metal=lambda: from_ph("p_metal", "green_metal_rust", size=512, nrm_size=256, base_fn=lambda d: neutral(d, .80, .80, 1.1), rough=(.8, 0.0)),
    p_tierra=lambda: from_ph("p_tierra", "dirt", size=512, nrm_size=256, base_fn=lambda d: grade(d, gain=1.0, sat=.7, tint=(1.0, .97, .90))),
    p_monte=lambda: from_ph("p_monte", "leafy_grass", size=512, nrm_size=256, q=78, base_fn=monte, nrm_k=1.2),
    p_corteza=lambda: from_ph("p_corteza", "bark_brown_02", size=512, nrm_size=256, base_fn=lambda d: grade(d, gain=.85, sat=.45, tint=(1.0, .98, .95)), nrm_k=1.3),
    p_techo=gen_techo, p_bloque=gen_bloque, p_malla=gen_malla, p_puas=gen_puas,
    tela=lambda: cfg.generic("textures").gen_tela(),
)


def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SETS)
    for n in want:
        SETS[n]()
    ns = [n for n in SETS if os.path.exists(os.path.join(TEXDIR, n + "_base.webp"))]; T = 300; out = np.zeros(((len(ns) + 6) // 7 * T, 7 * T, 3), np.uint8)
    for i, n in enumerate(ns):
        im = cv2.imread(os.path.join(TEXDIR, n + "_base.webp"), cv2.IMREAD_UNCHANGED)
        if im.shape[2] == 4:
            a = im[:, :, 3:].astype(np.float32) / 255; im = (im[:, :, :3] * a + np.array([120, 40, 110]) * (1 - a)).astype(np.uint8)
        im = cv2.resize(im[:, :, :3], (T, T), interpolation=cv2.INTER_AREA); cv2.putText(im, n, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2); out[i // 7 * T:i // 7 * T + T, i % 7 * T:i % 7 * T + T] = im
    cv2.imwrite(os.path.join(PREV, "texturas.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 88])


def halo():
    """Soft round glow (premultiplied shape in the alpha, white)."""
    n = 128; y, x = np.mgrid[0:n, 0:n]; r = np.hypot((x + .5) / n * 2 - 1, (y + .5) / n * 2 - 1); a = np.clip(1 - r, 0, 1); a = a * a * (3 - 2 * a) * (.35 + .65 * a)
    im = np.zeros((n, n, 4), np.uint8); im[..., :3] = 255; im[..., 3] = (a * 255 + .5).astype(np.uint8); Image.fromarray(im).save(os.path.join(WORK, "tex", "halo_base.webp"), lossless=True)



def encendidas():
    """What shines in two materials: the red of the tail lamps that are on, and the 8 x 8 lamps of a stadium tower."""
    im = Image.open(os.path.join(TEXDIR, "luces_base.webp")).convert("RGB"); im.save(os.path.join(TEXDIR, "luces_cola_base.webp"), quality=88, method=6); a = np.asarray(im, np.float32) / 255
    rojo = np.clip((a[..., 0] - 1.6 * a[..., 1] - .10) * 2.2, 0, 1); bl = cv2.GaussianBlur(rojo, (0, 0), 7); e = rojo * (.35 + .9 * bl ** 1.5)
    Image.fromarray((np.clip(np.stack([e, e * .085, e * .045], -1), 0, 1) * 255 + .5).astype(np.uint8)).save(os.path.join(TEXDIR, "luces_cola_emit.webp"), quality=90, method=6)
    n = 128; y, x = np.mgrid[0:n, 0:n]; r = np.hypot((x + .5) / 16 % 1 - .5, (y + .5) / 16 % 1 - .5); rs = np.random.RandomState(4); k = np.kron(rs.uniform(.72, 1.0, (8, 8)), np.ones((16, 16))); k *= np.kron((rs.rand(8, 8) > .06) * .94 + .06, np.ones((16, 16)))
    t = np.clip(1.25 - r / .40, 0, 1) ** 1.2 * k; Image.fromarray((np.repeat(t[..., None], 3, 2) * 255 + .5).astype(np.uint8)).save(os.path.join(TEXDIR, "torre_emit.webp"), quality=92, method=6); Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(os.path.join(TEXDIR, "torre_base.webp"), lossless=True)


if __name__ == "__main__":
    if "--luces" in sys.argv:
        encendidas()
    else:
        halo(); main()
