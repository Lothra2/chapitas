"""Step: the sky of the UCV stage (four in the afternoon, dry season: deep blue with fair-weather cumulus).

Source: Poly Haven `kloofendal_48d_partly_cloudy_puresky` (CC0), 16k.

 - finds the sun, removes its core and aureole (the sun is the run-time directional light) and measures what was removed,
 - maps the dome so that the sun sits at the contract direction (azimuth rotation + a mild elevation warp 48 -> 41 deg),
 - replaces everything below the horizon by one ground radiance (it is never seen; it only bounces a little light and
   it keeps the .hdr small),
 - scales the sky so that the separate sun lamp has strength 4.0,
 - writes sky.hdr (2048 x 1024), sky_1k.hdr, work/sky_full.npy (4k, for the backdrop) and work/sky.json.

`Sky` can also be imported: sample(dirs) returns the same graded radiance for arbitrary directions straight from the
16k source, which is how the backdrop gets a sharp sky behind El Avila for the long lens of the batter.

three.js equirect convention: u = atan2(z, x) / 2pi + 0.5, v = asin(y) / pi + 0.5 (v = 1 is the top row).
"""
import os, sys, math, json
import cfg
from cfg import *
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np, cv2

SRC_ID = "kloofendal_48d_partly_cloudy_puresky"
SRC = os.path.join(DL, "hdri", SRC_ID + "_16k.hdr")
MIRROR = False                # mirror the source in azimuth (which clouds end up over the mountain)
AZ_NUDGE_DEG = 0.0
CORE_DEG = 4.0
RING_DEG = (4.0, 5.5)
RATIO_CLAMP = (4.2, 6.5)      # sun (normal) / sky (horizontal) illuminance for a clear tropical afternoon with cumulus
SUN_TINT = np.array([1.0, 0.945, 0.86])       # clean, slightly warm
SUN_TINT_MIX = 0.6
GROUND_ALBEDO = np.array([0.13, 0.145, 0.10])
SAT = 1.10                    # a little more colour in the blue
CACHE4K = os.path.join(WORK, "sky_src4k.npy")
LUMW = np.array([0.2126, 0.7152, 0.0722], np.float32)


def load_hdr(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    assert im is not None, p
    return np.ascontiguousarray(im[:, :, ::-1])


def save_hdr(p, im):
    tmp = p[:-4] + ".tmp.hdr"
    cv2.imwrite(tmp, np.ascontiguousarray(im[:, :, ::-1]).astype(np.float32))
    os.replace(tmp, p)


def grid(h, w):
    v = (np.arange(h) + 0.5) / h
    u = (np.arange(w) + 0.5) / w
    return (0.5 - v) * np.pi, (u - 0.5) * 2 * np.pi          # elevation per row, azimuth per column


def solid_angle(h, w):
    el, _ = grid(h, w)
    return ((np.pi / h) * (2 * np.pi / w) * np.cos(el))[:, None]


def grade(rgb):
    """Per pixel only (so the 16k window and the 2k dome agree exactly)."""
    Y = (rgb @ LUMW)[..., None]
    return np.maximum(Y + (rgb - Y) * SAT, 0.0)


class Sky:
    """The mapping source -> game sky.  Built once from the 4k copy (sun position, energies, scale)."""

    def __init__(self, need16=False):
        self.src16 = None
        jp = os.path.join(WORK, "sky.json")
        if os.path.exists(jp) and os.path.exists(CACHE4K) and not need16:
            self.info = load_json(jp)
        else:
            self._analyse()
        I = self.info
        self.sun_el_s, self.sun_az_s = I["sun_el_src"], I["sun_az_src"]
        sd = np.array(I["sun_dir_game"])
        self.tgt_el = math.asin(sd[1]); self.tgt_az = math.atan2(sd[2], sd[0])
        self.k = I["scale"]

    # ------------------------------------------------------------------
    def _load16(self):
        if self.src16 is None:
            self.src16 = load_hdr(SRC)
        return self.src16

    def _analyse(self):
        s16 = self._load16()
        H, W, _ = s16.shape
        f = W // 4096
        s4 = cv2.resize(s16, (W // f, H // f), interpolation=cv2.INTER_AREA)
        h, w, _ = s4.shape
        Y = s4 @ LUMW
        yb = cv2.GaussianBlur(Y, (0, 0), 2.0)
        iy, ix = np.unravel_index(np.argmax(yb), yb.shape)
        el, az = grid(h, w)
        r = int(1.2 / 180 * h) + 2
        ys, xs = np.mgrid[iy - r:iy + r + 1, ix - r:ix + r + 1]
        wgt = Y[ys % h, xs % w].astype(np.float64)
        wgt = np.where(wgt > wgt.max() * 0.05, wgt, 0)
        cy, cx = (ys * wgt).sum() / wgt.sum(), (xs * wgt).sum() / wgt.sum()
        sun_el = (0.5 - (cy + 0.5) / h) * np.pi
        sun_az = ((cx + 0.5) / w - 0.5) * 2 * np.pi
        EL, AZ = np.meshgrid(el, az, indexing="ij")
        c = np.sin(EL) * np.sin(sun_el) + np.cos(EL) * np.cos(sun_el) * np.cos(AZ - sun_az)
        ang = np.degrees(np.arccos(np.clip(c, -1, 1)))
        sa = solid_angle(h, w)
        core = ang < CORE_DEG
        ring = (ang >= RING_DEG[0]) & (ang < RING_DEG[1])
        saf = np.broadcast_to(sa, Y.shape)
        ring_mean = (s4[ring] * saf[ring][:, None]).sum(0) / saf[ring].sum()
        filled = s4.copy()
        filled[core] = ring_mean
        yy, xx = np.where(ang < CORE_DEG + 2.0)
        y0, y1, x0, x1 = yy.min() - 4, yy.max() + 5, xx.min() - 4, xx.max() + 5
        assert x0 >= 0 and x1 < w and y0 >= 0, "sun too close to the seam of the source"
        sub = filled[y0:y1, x0:x1].copy()
        m = core[y0:y1, x0:x1]
        for sig in (24, 12, 6, 3, 1.5):
            for _ in range(12):
                b = cv2.GaussianBlur(sub, (0, 0), sig)
                sub[m] = b[m]
        mf = np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.5)[..., None] * 1.6, 0, 1)
        filled[y0:y1, x0:x1] = s4[y0:y1, x0:x1] * (1 - mf) + np.minimum(sub, s4[y0:y1, x0:x1]) * mf
        removed = np.clip(s4 - filled, 0, None).astype(np.float64)
        E_sun = (removed * sa[..., None]).sum((0, 1))
        E_sky = (filled.astype(np.float64) * (np.clip(np.sin(el), 0, None)[:, None] * sa)[..., None]).sum((0, 1))
        np.save(CACHE4K, filled.astype(np.float32))
        sd = sun_dir_game()
        ratio = float(lum(E_sun) / lum(E_sky))
        ratio_used = float(np.clip(ratio, *RATIO_CLAMP))
        c_meas = E_sun / E_sun.max()
        c_sun = c_meas * (1 - SUN_TINT_MIX) + SUN_TINT * SUN_TINT_MIX
        c_sun = c_sun / c_sun.max()
        self.info = dict(source=os.path.basename(SRC), sun_el_src=float(sun_el), sun_az_src=float(sun_az), sun_el_src_deg=float(np.degrees(sun_el)),
                         E_sun_src=E_sun.tolist(), E_sky_src=E_sky.tolist(), ratio_measured=ratio, ratio_used=ratio_used,
                         sun_color=c_sun.tolist(), sun_color_measured=c_meas.tolist(), sun_dir_game=sd.tolist(), mirror=MIRROR, scale=1.0)

    # ------------------------------------------------------------------
    def src_coords(self, el_o, az_o):
        """Output (game) elevation / three.js azimuth (radians) -> source elevation / azimuth."""
        te, se = self.tgt_el, self.sun_el_s
        el_s = np.where(el_o <= te, el_o * (se / te), se + (el_o - te) * ((np.pi / 2 - se) / (np.pi / 2 - te)))
        el_s = np.where(el_o < 0, el_o, el_s)
        daz = az_o - self.tgt_az + math.radians(AZ_NUDGE_DEG)
        az_s = self.sun_az_s + (-daz if MIRROR else daz)
        return el_s, az_s

    def sample(self, el_o, az_o, src=None, blur=0.0):
        """Graded, scaled radiance for arrays of output directions.  src: source image (default the sun-less 4k copy)."""
        src = np.load(CACHE4K) if src is None else src
        hs, ws, _ = src.shape
        el_s, az_s = self.src_coords(np.asarray(el_o, np.float64), np.asarray(az_o, np.float64))
        mx = ((az_s / (2 * np.pi) + 0.5) % 1.0) * ws - 0.5
        my = (0.5 - el_s / np.pi) * hs - 0.5
        pad = 8
        srcp = np.concatenate([src[:, -pad:], src, src[:, :pad]], axis=1)
        if blur > 0:
            srcp = cv2.GaussianBlur(srcp, (0, 0), blur)
        mx = np.where(mx < -0.5, mx + ws, mx) + pad
        out = cv2.remap(srcp, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return grade(np.maximum(out, 0)) * np.float32(self.k)

    def sample16(self, el_o, az_o):
        """Same as sample() but from the 16k source (only valid away from the sun: its core is not removed there)."""
        return self.sample(el_o, az_o, src=self._load16())

    def dome(self, Wo, Ho):
        el, az = grid(Ho, Wo)
        # three.js u -> azimuth atan2(z, x):  az = (u - 0.5) * 2 pi
        EL, AZ = np.meshgrid(el, az, indexing="ij")
        f = 4096 / Wo
        return self.sample(EL, AZ, blur=0.45 * f if f > 1.2 else 0.0)


def finish(o, L_ground):
    """Below the horizon: one ground radiance (the horizon row fades into it over 3 degrees)."""
    Ho, Wo, _ = o.shape
    el_o = np.degrees((0.5 - (np.arange(Ho) + 0.5) / Ho) * np.pi)
    t = np.clip((el_o + 3.0) / 3.0, 0, 1)[:, None, None]
    t = t * t * (3 - 2 * t)
    last = o[el_o >= 0][-1][None]
    below = last * t + L_ground[None, None, :] * (1 - t)
    o = np.where(el_o[:, None, None] >= 0, o, below)
    return np.maximum(o, 0).astype(np.float32)


def polar_blur(o):
    """Horizontal blur growing like 1 / cos(elevation): the angular resolution stays what it is at the horizon and the
    over-sampled rows near the zenith become cheap to store."""
    Ho, Wo, _ = o.shape
    out = o.copy()
    el = (0.5 - (np.arange(Ho) + 0.5) / Ho) * np.pi
    for y in range(Ho // 2):
        k = 1.0 / max(math.cos(el[y]), 1e-3)
        sig = 0.5 * math.sqrt(max(k * k - 1.0, 0.0))
        if sig < 0.3:
            continue
        sig = min(sig, Wo / 6)
        r = int(min(3 * sig + 1, Wo // 2 - 1))
        row = np.concatenate([o[y, -r:], o[y], o[y, :r]])[None]
        out[y] = cv2.GaussianBlur(row, (0, 0), sig, sigmaY=0.01)[0, r:-r]
    return out


def view_crop(sky, cam, res=(960, 443), expo=1.0, aspect=None):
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


def main():
    S = Sky(need16=not os.path.exists(CACHE4K) or "--force" in sys.argv)
    I = S.info
    # ---- scale: the lamp gives SUN_STRENGTH * Y(c_sun) on a surface facing it; the sky keeps ratio_used below that
    S.k = 1.0
    full = S.dome(4096, 2048)
    h, w, _ = full.shape
    el, _ = grid(h, w)
    sa = solid_angle(h, w)
    E_sky = (full.astype(np.float64) * (np.clip(np.sin(el), 0, None)[:, None] * sa)[..., None]).sum((0, 1))
    c_sun = np.array(I["sun_color"])
    k = SUN_STRENGTH * lum(c_sun) / (I["ratio_used"] * lum(E_sky))
    S.k = float(k); I["scale"] = float(k)
    full = full * np.float32(k)
    E_h_total = k * E_sky + SUN_STRENGTH * c_sun * math.sin(S.tgt_el)
    L_ground = (GROUND_ALBEDO * E_h_total / math.pi).astype(np.float32)
    I.update(L_ground=L_ground.tolist(), E_sky_h=(k * E_sky).tolist(), sun_strength=SUN_STRENGTH,
             sun_uv_three=[S.tgt_az / (2 * math.pi) + 0.5, S.tgt_el / math.pi + 0.5], mirror=MIRROR)
    full = finish(full, L_ground)
    np.save(os.path.join(WORK, "sky_full.npy"), full.astype(np.float16))
    outs = {}
    # 1792 x 896 instead of 2048 x 1024: with clouds all around the dome the .hdr run lengths are short and the budget
    # of the stage is 2 MB (the sky behind the mountain, where the long lens looks, is painted sharp in the backdrop)
    for name, (Wo, Ho) in dict(sky=(1792, 896), sky_1k=(1024, 512)).items():
        f = w / Wo
        o = cv2.resize(cv2.GaussianBlur(full, (0, 0), 0.4 * f), (Wo, Ho), interpolation=cv2.INTER_AREA)
        o = np.exp(cv2.bilateralFilter(np.log(np.maximum(o, 1e-4)), 5, 0.02, 1.2))      # sensor grain out of the clear blue
        o = polar_blur(o)
        o = finish(np.maximum(o, 0), L_ground)
        save_hdr(os.path.join(OUT_STAGE, name + ".hdr"), o)
        outs[name] = o
        print(name, o.shape, os.path.getsize(os.path.join(OUT_STAGE, name + ".hdr")), "bytes")
    o = outs["sky"]
    Ho, Wo, _ = o.shape
    el2, _ = grid(Ho, Wo)
    Eh = (o.astype(np.float64) * (np.clip(np.sin(el2), 0, None)[:, None] * solid_angle(Ho, Wo))[..., None]).sum((0, 1))
    I.update(E_sky_h_out=Eh.tolist(), peak_out=float(o.max()), mean_upper=float(lum(o[: Ho // 2].mean((0, 1)))))
    save_json(os.path.join(WORK, "sky.json"), I)
    print(json.dumps(I, indent=1))
    ex = float(os.environ.get("SKY_EXPO", "1.0"))
    a = view_crop(full, CAMS["bateador"], expo=ex)
    b = view_crop(full, CAMS["pitcher"], expo=ex)
    c = view_crop(full, dict(pos=(0, 1.6, 0), look=(0, 6.0, -10), vfov=60), expo=ex)
    d = view_crop(full, dict(pos=(0, 1.6, 0), look=(0, 6.0, 10), vfov=60), expo=ex)
    s = o[:560] * ex
    s = (np.clip(s / (1 + s) * 1.25, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[:, :, ::-1]
    s = cv2.resize(s, (1920, 525))
    sheet = np.concatenate([np.concatenate([a, b], axis=1), np.concatenate([c, d], axis=1), s], axis=0)
    # mark the directions: -Z (north, where the batter looks) and the sun
    for name, az in (("N (-Z)", math.atan2(-1, 0)), ("S (+Z)", math.atan2(1, 0)), ("SOL", S.tgt_az), ("E (+X)", 0.0)):
        x = int((az / (2 * math.pi) + 0.5) % 1.0 * 1920)
        cv2.putText(sheet, name, (x - 30, sheet.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(PREV, "sky_check.png"), sheet)
    for nm, az in (("toward -Z", math.atan2(-1.0, 0.0)), ("toward +Z", math.atan2(1.0, 0.0)), ("sun azimuth", S.tgt_az)):
        uu = (az / (2 * math.pi) + 0.5) % 1.0
        col = full[:, int(uu * w) % w]
        print(nm, "radiance at el 2/5/8/12/20/45/80 deg:", [np.round(col[int((0.5 - e / 180.0) * h)], 2).tolist() for e in (2, 5, 8, 12, 20, 45, 80)])


if __name__ == "__main__":
    main()
