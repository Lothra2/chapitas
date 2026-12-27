"""Texture helpers (numpy / cv2 / Pillow): periodic noise, tileable crops, normal maps from height, WebP output."""
import os
import numpy as np
import cv2
from PIL import Image
from common import srgb_eotf, srgb_oetf, WORK, DL

TEXDIR = os.path.join(WORK, "tex")
os.makedirs(TEXDIR, exist_ok=True)


def fnoise(S, beta=2.0, seed=0, lo=1.0, hi=None, shape=None):
    """Periodic fractal noise in [0, 1] (spectral synthesis, power ~ 1/f^beta between lo and hi cycles per image)."""
    rng = np.random.default_rng(seed)
    h, w = shape or (S, S)
    fy = np.fft.fftfreq(h)[:, None] * h
    fx = np.fft.fftfreq(w)[None, :] * w
    f = np.sqrt(fx * fx + fy * fy)
    amp = np.where(f > 0, 1.0 / np.maximum(f, 1e-6) ** (beta / 2), 0.0)
    amp = np.where(f < lo, 0.0, amp)
    if hi is not None:
        amp = np.where(f > hi, 0.0, amp)
    spec = amp * np.exp(1j * rng.uniform(0, 2 * np.pi, (h, w)))
    n = np.real(np.fft.ifft2(spec))
    n = (n - n.mean()) / (n.std() + 1e-9)
    return np.clip(0.5 + n / 6.0, 0, 1)


def wrap_blur(img, sigma, sigma_y=None):
    """Gaussian blur with periodic borders."""
    sy = sigma if sigma_y is None else sigma_y
    if sigma <= 0 and sy <= 0:
        return img
    px, py = int(3 * sigma + 2), int(3 * sy + 2)
    pad = ((py, py), (px, px)) + (((0, 0),) if img.ndim == 3 else ())
    b = cv2.GaussianBlur(np.pad(img, pad, mode="wrap"), (0, 0), sigmaX=max(sigma, 0.01), sigmaY=max(sy, 0.01))
    return b[py:py + img.shape[0], px:px + img.shape[1]]


def load(path, linear=False, size=None):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        im = im[:, :, None]
    if im.shape[2] >= 3:
        im = np.concatenate([im[:, :, 2::-1], im[:, :, 3:]], axis=2)
    im = im.astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
    if size is not None and (im.shape[0] != size or im.shape[1] != size):
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        if im.ndim == 2:
            im = im[:, :, None]
    if linear:
        im = im.copy(); im[:, :, :3] = srgb_eotf(im[:, :, :3])
    return im


def ph(aid):
    """Poly Haven PBR set as float arrays: diff (sRGB encoded), nor (GL), arm."""
    d = os.path.join(DL, "tex", aid)
    out = {}
    for k in ("diff", "nor_gl", "arm", "disp"):
        for ext in (".jpg", ".png"):
            p = os.path.join(d, k + ext)
            if os.path.exists(p):
                out[k] = load(p)
                break
    return out


def tile_crop(img, frac, blend=0.12, off=(0.0, 0.0)):
    """Crop frac of a periodic image and make the crop itself periodic by cross-fading a border strip."""
    h, w = img.shape[:2]
    n = int(round(h * frac)); b = max(2, int(round(n * blend)))
    oy, ox = int(off[1] * h), int(off[0] * w)
    big = np.roll(img, (-oy, -ox), axis=(0, 1))
    big = np.concatenate([big, big], 0); big = np.concatenate([big, big], 1)
    c = big[:n + b, :n + b].copy()
    r = np.linspace(0, 1, b, dtype=np.float32)
    r = r * r * (3 - 2 * r)
    # horizontal: the first b columns fade from the wrapped extra strip into themselves
    c[:, :b] = c[:, n:n + b] * (1 - r)[None, :, None] + c[:, :b] * r[None, :, None]
    c = c[:, :n]
    c[:b] = c[n:n + b] * (1 - r)[:, None, None] + c[:b] * r[:, None, None]
    return c[:n]


def resize(img, size):
    if img.shape[0] == size and img.shape[1] == size:
        return img
    out = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA if size < img.shape[0] else cv2.INTER_CUBIC)
    return out if out.ndim == 3 else out[:, :, None]


def renorm(n):
    """Re-normalise a normal map stored in [0,1]."""
    v = n[:, :, :3] * 2 - 1
    v = v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-6)
    return v * 0.5 + 0.5


def normal_from_height(H, strength=1.0, wrap=True):
    """OpenGL-convention normal map (stored [0,1]) from a height field in pixels-equivalent units."""
    bt = cv2.BORDER_WRAP if wrap else cv2.BORDER_REPLICATE
    Hp = cv2.copyMakeBorder(H.astype(np.float32), 1, 1, 1, 1, bt)
    dx = (Hp[1:-1, 2:] - Hp[1:-1, :-2]) * 0.5 * strength
    dy = (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) * 0.5 * strength      # along image rows (downwards)
    n = np.stack([-dx, dy, np.ones_like(dx)], -1)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5


def blend_normals(a, b, kb=1.0):
    """Whiteout blend of two [0,1] normal maps."""
    A = a * 2 - 1; B = b * 2 - 1
    n = np.stack([A[..., 0] + B[..., 0] * kb, A[..., 1] + B[..., 1] * kb, A[..., 2] * (1 + (B[..., 2] - 1) * min(kb, 1.0))], -1)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    return n * 0.5 + 0.5


def neutral(diff, target=0.78, desat=0.85, contrast=1.0):
    """Turn a coloured surface photo into a tintable near-white detail map (linear mean = target)."""
    lin = srgb_eotf(diff[:, :, :3])
    Y = (lin @ np.array([0.2126, 0.7152, 0.0722], np.float32))[:, :, None]
    lin = lin * (1 - desat) + Y * desat
    m = lin.mean(axis=(0, 1), keepdims=True)
    lin = lin / np.maximum(m, 1e-5)
    lin = 1 + (lin - 1) * contrast
    return srgb_oetf(np.clip(lin * target, 0, 1))


def grade(diff, gain=1.0, sat=1.0, tint=(1, 1, 1), gamma=1.0):
    lin = srgb_eotf(diff[:, :, :3]) * gain * np.asarray(tint, np.float32)
    Y = (lin @ np.array([0.2126, 0.7152, 0.0722], np.float32))[:, :, None]
    lin = np.clip(Y + (lin - Y) * sat, 0, 1)
    if gamma != 1.0:
        lin = lin ** gamma
    return srgb_oetf(lin)


def to8(img):
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def save_webp(path, img, q=88, lossless=False):
    a = to8(img)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    Image.fromarray(a).save(path, "WEBP", quality=q, method=4, lossless=lossless, exact=True)


def save_set(name, base=None, nrm=None, orm=None, size=1024, nrm_size=None, orm_size=512, q=88, emit=None):
    if base is not None:
        save_webp(os.path.join(TEXDIR, f"{name}_base.webp"), resize(base, size) if base.shape[0] == base.shape[1] else base, q)
    if nrm is not None:
        save_webp(os.path.join(TEXDIR, f"{name}_nrm.webp"), renorm(resize(nrm, nrm_size or size)), 90)
    if orm is not None:
        save_webp(os.path.join(TEXDIR, f"{name}_orm.webp"), resize(orm, orm_size), 82)
    if emit is not None:
        save_webp(os.path.join(TEXDIR, f"{name}_emit.webp"), emit, q)


def mean_lin(base):
    return srgb_eotf(base[:, :, :3]).mean(axis=(0, 1))
