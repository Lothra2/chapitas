"""The picture the game makes of a radiance image: three.js AgX plus the contrast and saturation of src/gfx/renderer.ts.
Used by the steps that paint (sky, backdrop) to look at their own work the way the player will."""
import numpy as np

_IN = np.array([[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0113], [0.0164, 0.0880, 0.8956]])
_OUT = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]])
_INSET = np.array([[0.856627153315983, 0.0951212405381588, 0.0482516061458583], [0.137318972929847, 0.761241990602591, 0.101439036467562],
                   [0.11189821299995, 0.0767994186031903, 0.811302368396859]])
_OUTSET = np.array([[1.1271005818144368, -0.11060664309660323, -0.016493938717834573], [-0.1413297634984383, 1.157823702216272, -0.016493938717834257],
                    [-0.14132976349843826, -0.11060664309660294, 1.2519364065950405]])


def agx(img, exposure=1.8, contraste=0.5, color=1.16):
    """Linear radiance -> 8 bit sRGB picture (rows of RGB)."""
    c = np.maximum(np.asarray(img, np.float64) * exposure, 0) @ _IN.T @ _INSET.T
    x = np.clip((np.log2(np.maximum(c, 1e-10)) + 12.47393) / (4.026069 + 12.47393), 0, 1)
    x2 = x * x; x4 = x2 * x2
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
    c = np.maximum(x @ _OUTSET.T, 0) ** 2.2
    c = np.clip(c @ _OUT.T, 0, 1)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)
    s = s * (1 - contraste) + s * s * (3 - 2 * s) * contraste
    y = (s @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    s = np.clip(y + (s - y) * color, 0, 1)
    return (s * 255 + 0.5).astype(np.uint8)


def camara(muestra, cam, res=(960, 443)):
    """muestra(el, az) in degrees (0 = -Z, positive toward +X) seen through a game camera."""
    W, H = res
    pos, look = np.array(cam["pos"], float), np.array(cam["look"], float)
    f = look - pos; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    t = np.tan(np.radians(cam["vfov"]) / 2)
    X, Y = np.meshgrid(((np.arange(W) + 0.5) / W * 2 - 1) * t * W / H, (1 - (np.arange(H) + 0.5) / H * 2) * t)
    d = f + X[..., None] * r + Y[..., None] * u
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return muestra(np.degrees(np.arcsin(np.clip(d[..., 1], -1, 1))), np.degrees(np.arctan2(d[..., 0], -d[..., 2])))
