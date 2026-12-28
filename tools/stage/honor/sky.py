"""Step: the sky of the Cancha de Honor stage (half past six in December: deep blue, magenta clouds, the last glow in the west).

Source: Poly Haven `belfast_sunset_puresky` (CC0), 8k, mirrored.  Its sunset is turned to 40 degrees west of north so that
it warms the left of the batter's frame (in the real place it is further to the left).

 - every pixel is graded: the bright range is compressed, cool parts go to the blue of the hour, pinkish clouds to magenta,
   the glow to orange,
 - everything below the horizon is one ground radiance (never seen, it only bounces a little light),
 - the dome is scaled so that its illuminance leaves the court to the floodlights (key about 10 to 1, the baked lamps fill the rest),
 - writes sky.hdr (1792 x 896), sky_1k.hdr, work/sky_full.npy (4k) and work/sky.json.

`Cielo` can also be imported: sample(el, az) returns the same radiance for arbitrary directions, which is how the painted
mountain gets the right sky behind it.

Azimuth here: 0 = -Z of the game (north), positive toward +X (east).  three.js: u = atan2(z, x) / 2pi + 0.5.
"""
import cfg
from cfg import *
import sys, math, json
import numpy as np, cv2

SRC = os.path.join(DL, "hdri", "belfast_sunset_puresky_8k.hdr")
SOL_SRC, SOL_JUEGO, ESPEJO = 37.0, -42.0, True      # azimuth of the glow in the source and in the game
E_OBJ = float(os.environ.get("SKY_E", "0.20"))      # luminance of the horizontal illuminance of the finished sky
KEY = np.array([1.0, 0.935, 0.83])                  # colour of the floodlights (metal halide, a little warm next to the blue)
LUMW = np.array([0.2126, 0.7152, 0.0722], np.float32)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def grade(c, el, daz):
    """c = source radiance, el = elevation (deg), daz = distance in azimuth from the glow (deg)."""
    Y = np.maximum(c @ LUMW, 1e-5); ch = c / Y[..., None]
    t = np.log2(Y / 0.92)
    Yc = np.minimum(0.92 * 2 ** np.where(t > 0, t * 0.38, t * 1.25), 3.2)
    rb = ch[..., 0] / np.maximum(ch[..., 2], 1e-3)
    oeste = np.exp(-(daz / 40.0) ** 2) * np.exp(-(np.maximum(el, 0) / 11.5) ** 2)      # where the sun went down: the only warm part of the sky
    ch = np.maximum(1 + (ch - 1) * (1.0 + 0.35 * oeste)[..., None], 0.02)
    warm = (ss(0.84, 1.24, rb) * (0.36 + 0.64 * oeste))[..., None]                      # elsewhere the lit clouds are a dusty mauve on blue
    hot = (ss(1.0, 2.8, t) * ss(13, 0.5, el) * (0.10 + 0.90 * oeste))[..., None]
    cool = np.array([0.36, 0.66, 1.75], np.float32); ora = np.array([1.95, 0.66, 0.26], np.float32)
    mag = np.array([1.02, 0.93, 1.02], np.float32) * (1 - oeste[..., None]) + np.array([1.44, 0.74, 0.54], np.float32) * oeste[..., None]      # salmon near the glow, almost grey far from it
    tint = cool * (1 - warm) + mag * warm
    tint = tint * (1 - hot) + ora * hot
    o = ch * tint
    o = o / np.maximum((o @ LUMW)[..., None], 1e-4)
    fall = 0.30 + 0.70 * np.exp(-(daz / 58.0) ** 2)                 # the evening is darker away from the glow
    up = 1.0 - 0.58 * ss(4, 42, el)
    o = o * (Yc * fall * up)[..., None]
    # the pale band of the blue hour over the ridge: the mountain is cut out against it
    o = o + np.array([0.105, 0.185, 0.300], np.float32) * (np.exp(-((np.maximum(el, 0) - 5.0) / 7.5) ** 2) * np.exp(-((daz - 50.0) / 30.0) ** 2))[..., None]
    # light of the city on the haze of the horizon, all around
    o = o + np.array([0.085, 0.052, 0.040], np.float32) * (np.exp(-np.maximum(el, 0) / 3.4) * (0.8 + 0.2 * fall))[..., None]
    return o


class Cielo:
    def __init__(self, src=None):
        im = cv2.imread(src or SRC, cv2.IMREAD_UNCHANGED)
        assert im is not None, "missing " + SRC + " (run fetch.py)"
        self.im = np.ascontiguousarray(im[:, :, ::-1])
        self.pad = {}
        p = os.path.join(WORK, "sky.json")
        self.k = load_json(p)["scale"] if os.path.exists(p) else 1.0

    def _src(self, blur):
        if blur not in self.pad:
            im = self.im
            q = np.concatenate([im[:, -16:], im, im[:, :16]], 1)
            self.pad[blur] = cv2.GaussianBlur(q, (0, 0), blur) if blur > 0 else q
        return self.pad[blur]

    def _bajo(self):
        """The last degrees over the horizon of the source are filled in with blocks: a wide horizontal blur replaces them."""
        if not hasattr(self, "suave"):
            im = self.im
            H, W, _ = im.shape
            a = cv2.resize(im[: H // 2 + H // 90], (W // 8, (H // 2 + H // 90) // 2), interpolation=cv2.INTER_AREA)
            q = np.concatenate([a[:, -200:], a, a[:, :200]], 1)
            q = cv2.GaussianBlur(q, (0, 0), 34, sigmaY=3.0)[:, 200:-200]
            self.suave = q
        return self.suave

    def sample(self, el, az, blur=0.0):
        """Radiance for arrays of elevation and azimuth in degrees."""
        el = np.asarray(el, np.float64); az = np.asarray(az, np.float64)
        H, W, _ = self.im.shape
        d = (az - SOL_JUEGO + 180) % 360 - 180
        s = SOL_SRC + (-d if ESPEJO else d)
        x = ((s / 360 + 0.5) % 1.0) * W - 0.5 + 16
        y = (0.5 - np.maximum(el, 0.15) / 180) * H - 0.5
        c = np.maximum(cv2.remap(self._src(blur), x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC), 0)
        b = self._bajo()
        m = ss(5.6, 3.2, el).astype(np.float32)[..., None]
        if m.max() > 0:
            xb = ((s / 360 + 0.5) % 1.0) * b.shape[1] - 0.5
            yb = (0.5 - np.maximum(el, 0.9) / 180) * (H / 2.0) - 0.5
            c = c * (1 - m) + np.maximum(cv2.remap(b, xb.astype(np.float32), yb.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 0) * m
        return grade(c, el.astype(np.float32), np.abs(d).astype(np.float32)) * np.float32(self.k)


def grid(h, w):
    el = (0.5 - (np.arange(h) + 0.5) / h) * 180.0
    u = (np.arange(w) + 0.5) / w                                    # three.js u -> azimuth of atan2(z, x)
    t = (u - 0.5) * 2 * math.pi
    az = np.degrees(np.arctan2(np.cos(t), -np.sin(t)))              # x = cos t, z = sin t; az = atan2(x, -z)
    return el, az


def solid(h, w):
    el, _ = grid(h, w)
    return ((math.pi / h) * (2 * math.pi / w) * np.cos(np.radians(el)))[:, None]


def main():
    U = generic_ucv_sky()
    S = Cielo(); S.k = 1.0
    h, w = 2048, 4096
    el, az = grid(h, w)
    EL, AZ = np.meshgrid(el, az, indexing="ij")
    full = S.sample(EL, AZ, blur=0.8)
    sa = solid(h, w)
    E = (full.astype(np.float64) * (np.clip(np.sin(np.radians(el)), 0, None)[:, None] * sa)[..., None]).sum((0, 1))
    k = E_OBJ / float(lum(E))
    full = full * np.float32(k)
    sd = sun_dir_game()
    Eh = k * E + 0.45 * SUN_STRENGTH * KEY * sd[1]
    L_ground = (np.array([0.10, 0.09, 0.085]) * Eh / math.pi).astype(np.float32)
    full = U.finish(full, L_ground)
    # What lights the place is half way to a neutral dusk: the picture of the sky is more saturated than a surface under it should be
    Yl = (full @ LUMW)[..., None]
    luz = np.where(np.asarray(el)[:, None, None] > 0, 0.45 * full + 0.55 * Yl * np.array([0.80, 0.97, 1.88], np.float32), full)
    np.save(os.path.join(WORK, "sky_full.npy"), luz.astype(np.float16))
    k_luz = lambda M: (M.astype(np.float64) * (np.clip(np.sin(np.radians(el)), 0, None)[:, None] * sa)[..., None]).sum((0, 1))
    print("E of the light", k_luz(luz).round(3), "of the picture", k_luz(full).round(3))
    info = dict(source=os.path.basename(SRC), mirror=ESPEJO, scale=float(k), sun_color=KEY.tolist(), E_sky_h=k_luz(luz).tolist(), ratio_used=float(SUN_STRENGTH * sd[1] * lum(KEY) / E_OBJ),
                sun_dir_game=sd.tolist(), L_ground=L_ground.tolist(), sun_uv_three=None, glow_az=SOL_JUEGO)
    outs = {}
    for name, (Wo, Ho) in dict(sky=(1792, 896), sky_1k=(1024, 512)).items():
        f = w / Wo
        o = cv2.resize(cv2.GaussianBlur(full, (0, 0), 0.4 * f), (Wo, Ho), interpolation=cv2.INTER_AREA)
        o = np.exp(cv2.bilateralFilter(np.log(np.maximum(o, 1e-4)), 5, 0.03, 1.4))
        o = U.finish(np.maximum(U.polar_blur(o), 0), L_ground)
        U.save_hdr(os.path.join(OUT_STAGE, name + ".hdr"), o)
        outs[name] = o
        print(name, o.shape, os.path.getsize(os.path.join(OUT_STAGE, name + ".hdr")), "bytes")
    save_json(os.path.join(WORK, "sky.json"), info)
    print(json.dumps(info))
    import vista
    ex = float(os.environ.get("SKY_EXPO", "1.8"))
    f = lambda e, a: np.where((e > 0)[..., None], S.sample(e, a) * k, 0.02)
    v = [vista.agx(vista.camara(f, c), ex) for c in (CAMS["bateador"], CAMS["menu"], CAMS["valle"], dict(pos=(0, 1.6, 0), look=(0, 8.0, -10), vfov=80))]
    q = vista.agx(cv2.resize(np.roll(outs["sky"][:470], 448, 1), (1920, 500)), ex)                      # the panorama, north in the middle
    cv2.imwrite(os.path.join(PREV, "sky_check.jpg"), np.concatenate([np.concatenate(v[:2], 1), np.concatenate(v[2:], 1), q], 0)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    for nm, q in (("glow", SOL_JUEGO), ("north", 0.0), ("+15", 15.0), ("east", 90.0), ("south", 180.0)):
        print(nm, [np.round(S.sample(np.array([[e]]), np.array([[q]]), blur=0.8)[0, 0] * k, 3).tolist() for e in (1, 4, 8, 15, 30, 60)])


def generic_ucv_sky():
    """The numeric helpers of the UCV sky step (finish, polar_blur, view_crop, save_hdr)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ucv_sky", os.path.join(STAGE_TOOLS, "ucv", "sky.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


if __name__ == "__main__":
    main()
