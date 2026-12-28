"""Step: the night sky of La Parroquia: a violet dome with the warm glow of Caracas at the horizon and low clouds lit from below.

Everything is computed; only the shapes of the clouds come from a photograph (Poly Haven `kloofendal_48d_partly_cloudy_puresky`, CC0).
`Sky.sample(el, az)` gives the radiance for any direction (three.js azimuth = atan2(z, x)), which is how the painted distance
continues the dome exactly.

`fondo.hdr` is the sky one sees; sky.hdr gets the lights of the street painted into its lower part later (reflejos.py), for the reflections.

    python3 sky.py          sky.hdr, sky_1k.hdr, fondo.hdr, work/sky.json, previews/cielo.jpg"""
import cfg
from cfg import *
import math
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np, cv2

SRC = os.path.join(DL, "hdri", "kloofendal_48d_partly_cloudy_puresky_16k.hdr")
NUBES = os.path.join(WORK, "nubes.npy")
GIRO = 118.0                                               # which part of the photo hangs over the stadium (degrees)
HOR = np.array([.0600, .0370, .0330]); MED = np.array([.0215, .0160, .0215]); CEN = np.array([.0065, .0072, .0140])      # horizon, 25 degrees, zenith
NUB = np.array([.0520, .0335, .0300])                      # what a thick cloud adds over the city
LUMW = np.array([0.2126, 0.7152, 0.0722])


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def nubes():
    """Cloud density of the photo, 3072 x 1536: white clouds have no colour, the clear sky is blue."""
    if os.path.exists(NUBES):
        return np.load(NUBES)
    im = cv2.imread(SRC, cv2.IMREAD_UNCHANGED); im = cv2.resize(im, (3072, 1536), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    r = im[..., 0] / np.maximum(im[..., 2], 1e-4); h = im.shape[0]; el = (0.5 - (np.arange(h) + .5) / h) * 180
    base = np.array([np.percentile(r[i], 12) for i in range(h)]); base = cv2.GaussianBlur(base[None].astype(np.float32), (0, 0), 12)[0]          # the blue of each height
    d = ss(.10, .52, r - base[:, None]).astype(np.float32); d[el < 0] = 0
    Y = (im @ LUMW).astype(np.float32); b = cv2.GaussianBlur(Y, (0, 0), 30); rel = np.clip(Y / np.maximum(b, 1e-4), .5, 1.6)
    out = np.stack([d, rel], -1).astype(np.float16); np.save(NUBES, out)
    return out


class Sky:
    def __init__(self):
        self.n = nubes().astype(np.float32)

    def sample(self, el, az):
        """el, az in radians -> radiance (…, 3)."""
        el = np.asarray(el, float); az = np.asarray(az, float); e = np.degrees(np.maximum(el, 0)); shp = np.broadcast(el, az).shape
        e = np.broadcast_to(e, shp); azd = np.degrees(np.broadcast_to(az, shp))
        a = ss(0, 24, e)[..., None]; b = ss(14, 78, e)[..., None]; L = HOR * (1 - a) + MED * a; L = L * (1 - b) + CEN * b
        # the glow is stronger toward the valley (ahead and to the left) and weaker toward the hills of the south
        L = L * (1 + .28 * np.cos(np.radians(azd + 110)) * (1 - ss(10, 70, e)))[..., None]
        h, w = self.n.shape[:2]; X = (((azd + GIRO) / 360 + .5) % 1 * w - .5).astype(np.float32); Y = ((0.5 - np.clip(e * .92 + 3.5, 0, 89.9) / 180) * h - .5).astype(np.float32)
        q = np.concatenate([self.n, self.n[:, :8]], 1); s = [cv2.remap(q[..., k], np.atleast_2d(X), np.atleast_2d(Y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(shp) for k in (0, 1)]
        d = s[0] * (1 - .25 * ss(30, 80, e)); som = 1.22 - .30 * np.clip(s[1], .5, 1.6)        # the lit side of the day is the dark side at night
        base = NUB * (.30 + .70 * (1 - ss(4, 62, e)))[..., None]
        L = L * (1 - .25 * d)[..., None] + base * (d * som)[..., None]
        return np.maximum(L, 0)


def grid(h, w):
    el = (0.5 - (np.arange(h) + .5) / h) * np.pi; az = ((np.arange(w) + .5) / w - .5) * 2 * np.pi
    return np.meshgrid(el, az, indexing="ij")


def save_hdr(p, im, bits=6):
    e = np.ceil(np.log2(np.maximum(im.max(2, keepdims=True), 1e-9))); s = 2.0 ** (bits - e); im = np.round(im * s) / s          # shorter mantissas: the file packs much better
    tmp = p[:-4] + ".tmp.hdr"; cv2.imwrite(tmp, np.ascontiguousarray(im[:, :, ::-1]).astype(np.float32)); os.replace(tmp, p)


def main():
    S = Sky(); os.makedirs(OUT_STAGE, exist_ok=True); I = {}
    for name, (w, h) in dict(sky=(1536, 768), sky_1k=(1024, 512), fondo=(1024, 512)).items():
        EL, AZ = grid(h, w); L = S.sample(EL, AZ); L = cv2.GaussianBlur(L, (0, 0), .7)
        for y in range(h // 2):                                       # over-sampled rows near the zenith
            k = .5 * math.sqrt(max(1 / max(math.cos(EL[y, 0]), 1e-3) ** 2 - 1, 0))
            if k > .3:
                k = min(k, w / 6); r = int(min(3 * k + 1, w // 2 - 1)); L[y] = cv2.GaussianBlur(np.concatenate([L[y, -r:], L[y], L[y, :r]])[None], (0, 0), k, sigmaY=.01)[0, r:-r]
        ab = (EL < 0); suelo = np.array([.012, .009, .007]); t = ss(-1.4 if name == "fondo" else -6, 0, np.degrees(EL))[..., None]; L = np.where(ab[..., None], L * t + suelo * (1 - t), L)
        save_hdr(os.path.join(OUT_STAGE, name + ".hdr"), L); print(name, L.shape, os.path.getsize(os.path.join(OUT_STAGE, name + ".hdr")) // 1024, "KB")
        if name == "sky":
            sa = (np.pi / h) * (2 * np.pi / w) * np.cos(EL); E = (L * (np.clip(np.sin(EL), 0, None) * sa)[..., None]).sum((0, 1)); I = dict(E_sky_h=[float(x) for x in E], source=os.path.basename(SRC), sun_color=[1, 1, 1], peak=float(L.max()))
            v = np.clip(L[: h * 6 // 10] * 9, 0, 1) ** (1 / 2.2) * 255; cv2.imwrite(os.path.join(PREV, "cielo.jpg"), v[:, :, ::-1])
    save_json(os.path.join(WORK, "sky.json"), I); print(I, "piso_abierto %.4f" % (float(np.dot(I["E_sky_h"], LUMW)) / math.pi))


if __name__ == "__main__":
    main()
