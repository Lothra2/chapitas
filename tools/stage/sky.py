"""Step: build the game sky from a CC0 Poly Haven pure-sky HDRI.

 - finds the sun, removes its bright core (measuring the removed energy),
 - warps elevation slightly so the sun sits at the contract elevation,
 - rotates azimuth so the sun is at the contract direction in the three.js equirect convention,
 - replaces the lower hemisphere with a plausible ground radiance,
 - scales everything so that the separate sun lamp has strength 4.0 with the measured sun/sky ratio,
 - writes sky.hdr (2048x1024), sky_1k.hdr and a full-res working copy + sky.json with the numbers.

three.js equirect convention (common.glsl equirectUv):
    u = atan2(dir.z, dir.x) / 2pi + 0.5 ,  v = asin(dir.y) / pi + 0.5   (v = 1 is the top image row)
"""
import os, sys, math, json
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
from common import *

SRC_ID = "table_mountain_1_puresky"
SRC_RES = "8k"
CORE_DEG = 3.2            # radius of the removed sun core / aureole
RING_DEG = (3.2, 4.4)     # annulus used to in-fill the core
RATIO_CLAMP = (3.0, 10.0)  # plausible sun(normal) / sky(horizontal) illuminance ratio for a low clear-ish sun
SUN_TINT = np.array([1.0, 0.74, 0.44])   # golden-hour sun colour target (linear), blended with the measured one
SUN_TINT_MIX = 0.55
GROUND_ALBEDO = np.array([0.20, 0.165, 0.14])


def load_hdr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    assert im is not None, p
    return im[:, :, ::-1].astype(np.float32).copy()


def save_hdr(p, im):
    cv2.imwrite(p, np.ascontiguousarray(im[:, :, ::-1]).astype(np.float32))


def grid(h, w):
    v = (np.arange(h) + 0.5) / h
    u = (np.arange(w) + 0.5) / w
    el = (0.5 - v) * np.pi
    az = (u - 0.5) * 2 * np.pi
    return el, az


def solid_angle(h, w):
    el, _ = grid(h, w)
    return ((np.pi / h) * (2 * np.pi / w) * np.cos(el))[:, None]


def ang_from(el0, az0, h, w):
    el, az = grid(h, w)
    EL, AZ = np.meshgrid(el, az, indexing="ij")
    c = np.sin(EL) * np.sin(el0) + np.cos(EL) * np.cos(el0) * np.cos(AZ - az0)
    return np.degrees(np.arccos(np.clip(c, -1, 1))), EL, AZ


def process(src_path, out_dir, work_dir, tag=""):
    im = load_hdr(src_path)
    h, w, _ = im.shape
    Y = im @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    # --- locate the sun: energy weighted centroid of the brightest pixels
    yb = cv2.GaussianBlur(Y, (0, 0), w / 2048.0)
    iy, ix = np.unravel_index(np.argmax(yb), yb.shape)
    el, az = grid(h, w)
    r = int(1.0 / 180 * h) + 2
    ys, xs = np.mgrid[iy - r:iy + r + 1, ix - r:ix + r + 1]
    wgt = Y[ys % h, xs % w].astype(np.float64)
    wgt = np.where(wgt > wgt.max() * 0.05, wgt, 0)
    cy, cx = (ys * wgt).sum() / wgt.sum(), (xs * wgt).sum() / wgt.sum()
    sun_el = (0.5 - (cy + 0.5) / h) * np.pi
    sun_az = ((cx + 0.5) / w - 0.5) * 2 * np.pi
    ang, EL, AZ = ang_from(sun_el, sun_az, h, w)
    sa = solid_angle(h, w)
    # --- remove the core: diffusion in-fill from the surrounding ring
    core = ang < CORE_DEG
    ring = (ang >= RING_DEG[0]) & (ang < RING_DEG[1])
    ring_mean = (im[ring] * np.broadcast_to(sa, Y.shape)[ring][:, None]).sum(0) / np.broadcast_to(sa, Y.shape)[ring].sum()
    filled = im.copy()
    filled[core] = ring_mean
    ys, xs = np.where(ang < CORE_DEG + 1.5)
    y0, y1, x0, x1 = ys.min() - 4, ys.max() + 5, xs.min() - 4, xs.max() + 5
    assert x0 >= 0 and x1 < w and y0 >= 0, "sun too close to the image seam; roll the source first"
    sub = filled[y0:y1, x0:x1].copy()
    m = core[y0:y1, x0:x1]
    for sig in (24, 12, 6, 3, 1.5):
        s = sig * w / 4096.0
        for _ in range(12):
            b = cv2.GaussianBlur(sub, (0, 0), s)
            sub[m] = b[m]
    # soft blend edge so there is no visible seam
    mf = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0 * w / 4096.0)[..., None]
    mf = np.clip(mf * 1.6, 0, 1)
    filled[y0:y1, x0:x1] = im[y0:y1, x0:x1] * (1 - mf) + np.minimum(sub, im[y0:y1, x0:x1]) * mf
    removed = np.clip(im - filled, 0, None).astype(np.float64)
    E_sun = (removed * sa[..., None]).sum((0, 1))             # irradiance on a surface facing the sun (source units)
    info = dict(source=os.path.basename(src_path), sun_el_src_deg=float(np.degrees(sun_el)), sun_az_src_deg=float(np.degrees(sun_az)),
                E_sun_src=E_sun.tolist(), peak_src=float(Y.max()), core_deg=CORE_DEG)
    # --- geometric remap: output grid in three.js convention with sun at the contract direction
    sd = sun_dir_game()
    tgt_el = math.asin(sd[1])
    tgt_u = math.atan2(sd[2], sd[0]) / (2 * math.pi) + 0.5
    info.update(sun_dir_game=sd.tolist(), sun_uv_three=[tgt_u, tgt_el / math.pi + 0.5])

    def remap(Wo, Ho, src):
        hs, ws, _ = src.shape
        v = (np.arange(Ho) + 0.5) / Ho
        u = (np.arange(Wo) + 0.5) / Wo
        el_o = (0.5 - v) * np.pi                     # output elevation
        # elevation warp: piecewise linear in elevation, fixed at 0 and 90 deg, sun moved src->tgt
        el_s = np.where(el_o <= tgt_el, el_o * (sun_el / tgt_el), sun_el + (el_o - tgt_el) * ((np.pi / 2 - sun_el) / (np.pi / 2 - tgt_el)))
        el_s = np.where(el_o < 0, el_o, el_s)
        du = (u - tgt_u)                               # in turns, relative to the sun
        src_u = ((sun_az / (2 * np.pi) + 0.5) + du) % 1.0
        mapx = (src_u * ws - 0.5).astype(np.float32)
        mapy = ((0.5 - el_s / np.pi) * hs - 0.5).astype(np.float32)
        MX, MY = np.meshgrid(mapx, mapy)
        pad = 8                                        # horizontal wrap padding for interpolation
        srcp = np.concatenate([src[:, -pad:], src, src[:, :pad]], axis=1)
        f = ws / Wo
        if f > 1.2:
            srcp = cv2.GaussianBlur(srcp, (0, 0), 0.45 * f)
        MXp = np.where(MX < -0.5, MX + ws, MX) + pad
        return np.maximum(cv2.remap(srcp, MXp.astype(np.float32), MY, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0)

    full = remap(w, h, filled)
    elo, _ = grid(h, w)
    E_sky = (full.astype(np.float64) * (np.clip(np.sin(elo), 0, None)[:, None] * sa)[..., None]).sum((0, 1))
    ratio = lum(E_sun) / lum(E_sky)
    ratio_used = float(np.clip(ratio, *RATIO_CLAMP))
    # --- sun colour: measured, nudged toward a golden hour tint, max component = 1
    c_meas = E_sun / E_sun.max()
    c_sun = c_meas * (1 - SUN_TINT_MIX) + SUN_TINT * SUN_TINT_MIX
    c_sun = c_sun / c_sun.max()
    # --- scale: lamp irradiance (luminance) = SUN_STRENGTH * Y(c_sun); sky keeps ratio_used
    k = SUN_STRENGTH * lum(c_sun) / (ratio_used * lum(E_sky))
    full = full * np.float32(k)
    # ground radiance for the lower hemisphere
    E_h_total = k * E_sky + SUN_STRENGTH * c_sun * math.sin(tgt_el) * 0.5
    L_ground = (GROUND_ALBEDO * E_h_total / math.pi).astype(np.float32)
    info.update(sun_color=c_sun.tolist(), sun_color_measured=c_meas.tolist(), ratio_measured=float(ratio), ratio_used=ratio_used,
                scale=float(k), L_ground=L_ground.tolist(), E_sky_h=(k * E_sky).tolist(), sun_strength=SUN_STRENGTH)

    def finish(o):
        Ho, Wo, _ = o.shape
        v = (np.arange(Ho) + 0.5) / Ho
        el_o = np.degrees((0.5 - v) * np.pi)
        t = np.clip((el_o + 3.0) / 3.0, 0, 1)[:, None, None]      # 0 below -3 deg, 1 above the horizon
        t = t * t * (3 - 2 * t)
        # horizon haze colour: mean of the 0..2 deg band, per column, heavily blurred
        band = o[(el_o > 0) & (el_o < 2.0)].mean(0, keepdims=True)
        band = cv2.GaussianBlur(np.concatenate([band] * 3, axis=1), (0, 0), Wo / 40.0)[:, Wo:2 * Wo]
        g = np.clip((-el_o) / 25.0, 0, 1)[:, None, None]
        ground = band * (1 - np.sqrt(g)) * 0.55 + L_ground[None, None, :] * (0.45 + 0.55 * np.sqrt(g))
        o = o * t + ground * (1 - t)
        return np.maximum(o, 0).astype(np.float32)

    full = finish(full)
    np.save(os.path.join(work_dir, "sky_full" + tag + ".npy"), full.astype(np.float16))
    outs = {}
    for name, (Wo, Ho) in dict(sky=(2048, 1024), sky_1k=(1024, 512)).items():
        f = w / Wo
        o = cv2.resize(cv2.GaussianBlur(full, (0, 0), 0.4 * f) if f > 1.2 else full, (Wo, Ho), interpolation=cv2.INTER_AREA if f > 1 else cv2.INTER_CUBIC)
        o = np.maximum(o, 0).astype(np.float32)
        save_hdr(os.path.join(out_dir, name + tag + ".hdr"), o)
        outs[name] = o
    # verification on the 2k output: where is the residual peak, sky irradiance
    o = outs["sky"]
    Ho, Wo, _ = o.shape
    sa2 = solid_angle(Ho, Wo)
    el2, _ = grid(Ho, Wo)
    Eh = (o.astype(np.float64) * (np.clip(np.sin(el2), 0, None)[:, None] * sa2)[..., None]).sum((0, 1))
    info.update(E_sky_h_out=Eh.tolist(), peak_out=float(o.max()), mean_upper=float(lum(o[: Ho // 2].mean((0, 1)))))
    save_json(os.path.join(work_dir, "sky" + tag + ".json"), info)
    return info, outs["sky"], full


def view_crop(sky, cam, res=(960, 443), expo=1.0):
    """Perspective preview of the sky only from a gameplay camera (three.js convention equirect)."""
    W, H = res
    pos, look = np.array(cam["pos"], float), np.array(cam["look"], float)
    f = look - pos; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    t = math.tan(math.radians(cam["vfov"]) / 2)
    xs = (np.arange(W) + 0.5) / W * 2 - 1
    ys = 1 - (np.arange(H) + 0.5) / H * 2
    X, Yv = np.meshgrid(xs * t * W / H, ys * t)
    d = f[None, None] + X[..., None] * r + Yv[..., None] * u
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    uu = np.arctan2(d[..., 2], d[..., 0]) / (2 * np.pi) + 0.5
    vv = np.arcsin(np.clip(d[..., 1], -1, 1)) / np.pi + 0.5
    hs, ws, _ = sky.shape
    mx = (uu % 1.0 * ws - 0.5).astype(np.float32)
    my = ((1 - vv) * hs - 0.5).astype(np.float32)
    c = cv2.remap(sky.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * expo
    c = c / (1 + c) * 1.25
    return (np.clip(c, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[:, :, ::-1]


if __name__ == "__main__":
    src = os.path.join(DL, "hdri", f"{SRC_ID}_{SRC_RES}.hdr")
    if len(sys.argv) > 1:
        src = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    out_dir = OUT_STAGE if not tag else WORK
    info, sky2k, full = process(src, out_dir, WORK, tag)
    print(json.dumps(info, indent=1))
    ex = 2.5
    a = view_crop(full, CAM_BATTER, expo=ex)
    b = view_crop(full, CAM_PITCHER, expo=ex)
    # whole-sky strip
    s = sky2k[:640] * ex
    s = (np.clip(s / (1 + s) * 1.25, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[:, :, ::-1]
    s = cv2.resize(s, (1920, 600))
    sheet = np.concatenate([np.concatenate([a, b], axis=1), s], axis=0)
    cv2.imwrite(os.path.join(PREV, "sky_check" + tag + ".png"), sheet)
