"""Compone el icono con las capas de render.py y saca todos los tamanos.

    python3 arma.py --trabajo DIR --salida DIR

Todo se mezcla en luz lineal; el revelado (curva, color, grano) va de ultimo.
Coordenadas del cuadro: -1..1 es el icono; el lienzo llega a +-1.25 para el recorte redondo.
"""
import os, math, argparse
import numpy as np
import cv2
from PIL import Image

AQUI = os.path.dirname(os.path.abspath(__file__))
TRABAJO = os.path.join(AQUI, "work")
MARGEN = 1.25


# ============================================================================================================== utiles
def liso(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def a_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


def a_lineal(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def carga(n, N):
    a = np.load(os.path.join(TRABAJO, n + ".npy")).astype(np.float32)
    if a.shape[0] != N:
        a = cv2.resize(a, (N, N), interpolation=cv2.INTER_AREA if a.shape[0] > N else cv2.INTER_CUBIC)
    a[..., 3] = np.clip(a[..., 3], 0, 1)
    return np.maximum(a, 0)


def suave(a, s):
    """Gaussiana; las muy anchas se hacen en pequeno."""
    if s < 0.3: return a
    f = max(1, int(s / 6))
    if f == 1: return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REPLICATE)
    h, w = a.shape[:2]
    b = cv2.resize(a, (max(2, w // f), max(2, h // f)), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(b, (0, 0), s / f, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(b, (w, h), interpolation=cv2.INTER_CUBIC)


def lente(a, r):
    """Desenfoque de lente: cada punto de luz se vuelve un disco con el borde un poco mas claro."""
    n = int(math.ceil(r)) + 1; y, x = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32); d = np.hypot(x, y)
    k = np.clip(r - d + 0.5, 0, 1) * (0.80 + 0.35 * (d / r) ** 3); k /= k.sum()
    return cv2.filter2D(a, -1, k, borderType=cv2.BORDER_REPLICATE)


def ruido(N, celdas, semilla, octavas=4):
    rng = np.random.default_rng(semilla); s = np.zeros((N, N), np.float32); p = 0
    for o in range(octavas):
        n = int(celdas * 2 ** o) + 3; s += cv2.resize(rng.random((n, n), np.float32), (N, N), interpolation=cv2.INTER_CUBIC) / 2 ** o; p += 1 / 2 ** o
    s /= p; lo, hi = [float(v) for v in np.percentile(s, [1, 99])]
    return np.clip((s - lo) / (hi - lo), 0, 1)


def encima(fondo, capa, fuerza=1.0):
    return fondo * (1 - capa[..., 3:] * fuerza) + capa[..., :3] * fuerza


# ============================================================================================================== cuadro
SOL = (0.06, 0.50)                                                  # el resplandor asoma por detras de la chapa
CHOQUE = None


def rejilla(N):
    q = ((np.arange(N, dtype=np.float32) + 0.5) / N * 2 - 1) * MARGEN
    return np.meshgrid(q, -q)


def cielo(N):
    x, y = rejilla(N); d = np.hypot((x - SOL[0]) * 0.92, y - SOL[1])
    c = lambda *v: np.float32(v)
    puntos = [(0.0, c(2.40, 1.10, 0.28)), (0.30, c(1.70, 0.66, 0.125)), (0.62, c(0.92, 0.235, 0.036)), (0.95, c(0.40, 0.066, 0.015)), (1.35, c(0.120, 0.015, 0.008)), (2.2, c(0.026, 0.004, 0.005))]
    r = np.array([p[0] for p in puntos]); col = np.stack([p[1] for p in puntos])
    return np.stack([np.exp(np.interp(d, r, np.log(col[:, i]))) for i in range(3)], -1).astype(np.float32)


def rayos(N, semilla=3):
    """Rayos de sol: anchos distintos, se deshacen con la distancia."""
    x, y = rejilla(N); a = np.arctan2(y - SOL[1], x - SOL[0]); d = np.hypot(x - SOL[0], y - SOL[1])
    rng = np.random.default_rng(semilla); f = np.zeros_like(a)
    for _ in range(26):
        c, w, q = rng.uniform(-math.pi, math.pi), rng.uniform(0.02, 0.10), rng.uniform(0.25, 1.0)
        f += q * np.exp(-(np.angle(np.exp(1j * (a - c))) / w) ** 2)
    return np.clip(f, 0, 1.3) * np.exp(-d * 0.85) * liso(0.05, 0.6, d)


def compone(N, limpio=False):
    e = N / 1280
    x, y = rejilla(N)
    chapa, palo, chispas = [carga(n, N) for n in ("chapa", "palo", "chispas")]
    # ------------------------------------------------------------------------------ fondo
    img = cielo(N)
    casas = carga("fondo", N)
    casas = lente(casas, 15 * e)
    img = encima(img, np.dstack([casas[..., :3] * np.float32([0.80, 0.62, 0.55]), casas[..., 3]]))
    img += rayos(N)[..., None] * np.float32([0.62, 0.25, 0.055])
    v = np.hypot(x * 0.96, y)
    img *= (1 - 0.86 * liso(0.72, 1.50, v))[..., None]
    # halo pegado a la silueta: recorta la chapa contra el fondo
    a = chapa[..., 3]
    halo = suave(a, 60 * e) * 0.60 + suave(a, 22 * e) * 0.40
    img += (halo * (0.45 + 0.55 * liso(-1.2, 0.9, x * 0.45 + y)))[..., None] * np.float32([1.05, 0.40, 0.075])
    # ------------------------------------------------------------------------------ palo
    img = encima(img, palo)
    # sombra corta de la chapa sobre lo que tiene detras
    M = np.float32([[1, 0, 9 * e], [0, 1, 15 * e]])
    s = cv2.warpAffine(suave(a, 11 * e), M, (N, N))
    img *= (1 - 0.50 * s * liso(0, 0.9, palo[..., 3]))[..., None]
    # ------------------------------------------------------------------------------ fogonazo
    kx, ky = CHOQUE; d = np.hypot(x - kx, y - ky); ang = np.arctan2(y - ky, x - kx)
    rng = np.random.default_rng(9); pic = np.zeros_like(d)
    for _ in range(17):
        c, w, l = rng.uniform(-math.pi, math.pi), rng.uniform(0.025, 0.09), rng.uniform(0.12, 0.40)
        pic += np.exp(-(np.angle(np.exp(1j * (ang - c))) / w) ** 2) * np.exp(-d / l * 1.6)
    fog = 1.2 * np.exp(-(d / 0.085) ** 2) + 0.42 * np.exp(-d / 0.13) + 0.7 * pic * liso(0.0, 0.10, d)
    img += fog[..., None] * np.float32([1.9, 0.86, 0.25])
    # ------------------------------------------------------------------------------ chapa
    img = encima(img, chapa)
    img += (fog * 0.16)[..., None] * np.float32([1.0, 0.42, 0.10])
    # polvillo del golpe, entibiado por el fogonazo
    polvo = ruido(N, 7, 21, 5) * np.exp(-(d / 0.42) ** 2) * liso(-0.3, 0.5, (x - kx) * 0.74 - (y - ky) * 0.67 + 0.25)
    img = img * (1 - 0.16 * polvo[..., None]) + polvo[..., None] * np.float32([0.30, 0.13, 0.045])
    img = encima(img, chispas)
    return img


# ============================================================================================================ revelado
def revela(img, expo=1.0, brillo=0.10, N=None):
    N = img.shape[0]; e = N / 1280
    img = img * expo
    alto = np.maximum(img - 1.05, 0); alto = np.minimum(alto, 12)
    glow = suave(alto, 4 * e) * 0.42 + suave(alto, 14 * e) * 0.34 + suave(alto, 46 * e) * 0.24
    img = img + glow * brillo * np.float32([1.0, 0.80, 0.55]) * 3.0
    a = 0.60                                                        # recto hasta 0.6 y despues se dobla: los colores de la marca salen fieles
    q = np.where(img < a, img, a + (1 - a) * (1 - np.exp(-(np.maximum(img, a) - a) / (1 - a) * 0.92)))
    s = a_srgb(q)
    s = s + 0.10 * (s - 0.5) * (1 - np.abs(2 * s - 1)) * 1.0       # un poco de contraste en los medios
    l = s @ np.float32([0.2126, 0.7152, 0.0722])
    s = l[..., None] + (s - l[..., None]) * 1.10
    return np.clip(s, 0, 1).astype(np.float32)


def a8(s, semilla=5):
    """A 8 bits con un pelo de ruido para que los degradados no hagan escalones."""
    rng = np.random.default_rng(semilla)
    return np.clip(np.round(s * 255 + rng.uniform(-0.5, 0.5, s.shape[:2] + (1,))), 0, 255).astype(np.uint8)


def afila(s, r, f):
    return np.clip(s + (s - cv2.GaussianBlur(s, (0, 0), r)) * f, 0, 1)


def achica(s, L, f=0.35):
    """Reduce en luz lineal (area) y devuelve un poco de filo."""
    q = cv2.resize(a_lineal(s).astype(np.float32), (L, L), interpolation=cv2.INTER_AREA)
    return afila(a_srgb(q).astype(np.float32), 0.7, f)


def main():
    global TRABAJO, CHOQUE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trabajo", default=TRABAJO); ap.add_argument("--salida", default=None)
    a = ap.parse_args()
    TRABAJO = os.path.abspath(a.trabajo); sal = os.path.abspath(a.salida or os.path.join(TRABAJO, "salida")); os.makedirs(sal, exist_ok=True)
    N = np.load(os.path.join(TRABAJO, "chapa.npy"), mmap_mode="r").shape[0]
    CHOQUE = (0.90 / 2.08, -0.88 / 2.08)
    s = revela(compone(N))
    m = int(round(N * (1 - 1 / MARGEN) / 2)); icono = s[m:N - m, m:N - m]
    Image.fromarray(a8(icono)).save(os.path.join(sal, "icono_%d.png" % icono.shape[0]))
    print(icono.shape)


if __name__ == "__main__":
    main()
