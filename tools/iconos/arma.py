"""Compone el icono con las capas de render.py y saca todos los tamanos.

    python3 arma.py --trabajo DIR --salida DIR

Salen: icono_1024.png, 512.png, 192.png, 180.png, 512-recorte.png (para recortes redondos), favicon_64.png,
emblema.webp (la chapa sola), emblema_palo.webp (con el palo y las chispas) y chapa_giro.webp (24 cuadros de 128).
Todo se mezcla en luz lineal; el revelado (curva, color, grano) va de ultimo.
Coordenadas del cuadro: -1..1 es el icono; el lienzo llega a +-1.25 para el recorte redondo.
"""
import os, math, argparse
import numpy as np
import cv2
from PIL import Image

AQUI = os.path.dirname(os.path.abspath(__file__))
TRABAJO = os.path.join(AQUI, "work")
MARGEN, MARGEN_EMBLEMA = 1.25, 1.50                               # los mismos de render.py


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
SOL = (-0.12, 0.46)                                                  # el resplandor asoma por detras de la chapa
CHOQUE = None
ESTELA, VELO = 0.34, 0.8                                           # cuanto tapa y cuanto alumbra el rastro del palo


def rejilla(N):
    q = ((np.arange(N, dtype=np.float32) + 0.5) / N * 2 - 1) * MARGEN
    return np.meshgrid(q, -q)


def cielo(N):
    x, y = rejilla(N); d = np.hypot((x - SOL[0]) * 0.92, y - SOL[1])
    c = lambda *v: np.float32(v)
    puntos = [(0.0, c(1.80, 0.76, 0.17)), (0.30, c(1.25, 0.42, 0.070)), (0.56, c(0.74, 0.155, 0.024)), (0.84, c(0.34, 0.042, 0.014)), (1.20, c(0.110, 0.0105, 0.0110)), (2.2, c(0.024, 0.0025, 0.0060))]
    r = np.array([p[0] for p in puntos]); col = np.stack([p[1] for p in puntos])
    return np.stack([np.exp(np.interp(d, r, np.log(col[:, i]))) for i in range(3)], -1).astype(np.float32)


def rayos(N, semilla=3):
    """Rayos de sol: anchos distintos, se deshacen con la distancia."""
    x, y = rejilla(N); a = np.arctan2(y - SOL[1], x - SOL[0]); d = np.hypot(x - SOL[0], y - SOL[1])
    rng = np.random.default_rng(semilla); f = np.zeros_like(a)
    for _ in range(26):
        c, w, q = rng.uniform(-math.pi, math.pi), rng.uniform(0.035, 0.12), rng.uniform(0.25, 0.9)
        f += q * np.exp(-(np.angle(np.exp(1j * (a - c))) / w) ** 2)
    return np.clip(f, 0, 1.3) * np.exp(-d * 0.85) * liso(0.05, 0.6, d)


def compone(N):
    e = N / 1280
    x, y = rejilla(N)
    chapa, palo, chispas = [carga(n, N) for n in ("chapa", "palo", "chispas")]
    # ------------------------------------------------------------------------------ fondo
    img = cielo(N)
    casas = carga("fondo", N)
    foco = np.maximum(casas[..., :3] - 1.2, 0) * casas[..., 3:]     # las ventanas se abren en discos; las casas conservan algo de forma
    casas[..., :3] = np.minimum(casas[..., :3], 1.2); casas = lente(casas, 9.5 * e); foco = lente(foco, 17 * e)
    kx, ky = CHOQUE; d = np.hypot(x - kx, y - ky); ang = np.arctan2(y - ky, x - kx)
    foco *= liso(0.30, 0.85, d)[..., None]                          # detras de la rafaga no hay luces que compitan
    baja = liso(0.55, -1.15, y)[..., None]                          # hacia abajo se enrojece y se apaga
    casas[..., :3] *= np.float32([0.95, 0.70, 0.66]) * (1 - baja) + np.float32([0.30, 0.10, 0.14]) * baja
    img = encima(img, casas) + foco * np.float32([1.5, 1.15, 0.95])
    img += rayos(N)[..., None] * np.float32([0.55, 0.20, 0.040])
    v = np.hypot(x * 0.96, y); q = liso(0.62, 1.50, v)[..., None]
    img *= 1 - q * np.float32([0.84, 0.93, 0.92])                   # las esquinas caen a un rojo muy oscuro
    # halo pegado a la silueta: recorta la chapa contra el fondo
    a = chapa[..., 3]
    halo = suave(a, 60 * e) * 0.60 + suave(a, 22 * e) * 0.40
    img += (halo * (0.45 + 0.55 * liso(-1.2, 0.9, x * 0.45 + y)))[..., None] * np.float32([1.05, 0.40, 0.075])
    # ------------------------------------------------------------------------------ palo, con la estela del swing
    est = np.zeros_like(palo); peso = 0.0
    for k in range(1, 33):
        w = math.exp(-k / 11.0); M = np.float32([[1, 0, 5.0 * k * e], [0, 1, 5.0 * k * e]])
        est += cv2.warpAffine(palo, M, (N, N)) * w; peso += w
    est = cv2.GaussianBlur(est / peso, (0, 0), 1.6 * e)
    u = (x + y) / math.sqrt(2)                                      # a lo largo del palo: la estela va en hilos, no pareja
    q = np.random.default_rng(14).random((3, 400), np.float32); t = np.linspace(-2.0, 2.0, 4000)
    hilos = sum(np.interp(t, np.linspace(-2.0, 2.0, n), q[i, :n]) * f for i, (n, f) in enumerate(((36, 0.45), (110, 0.35), (300, 0.20))))
    hilos = liso(0.30, 0.78, np.interp(u, t, hilos).astype(np.float32))[..., None]
    img = encima(img, est * np.float32([1.10, 0.62, 0.48, 1.0]), ESTELA)
    img += est[..., 3:] * hilos * np.float32([0.62, 0.25, 0.070]) * VELO
    img = encima(img, palo)
    # sombra corta de la chapa sobre lo que tiene detras
    M = np.float32([[1, 0, 9 * e], [0, 1, 15 * e]])
    s = cv2.warpAffine(suave(a, 11 * e), M, (N, N))
    img *= (1 - 0.50 * s * liso(0, 0.9, palo[..., 3]))[..., None]
    # ------------------------------------------------------------------------------ fogonazo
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
    img = img * (1 - 0.12 * polvo[..., None]) + polvo[..., None] * np.float32([0.20, 0.065, 0.022])
    return encima(img, chispas * liso(1.18, 0.92, d)[..., None])


# ============================================================================================================ revelado
def revela(img, brillo=0.10):
    """De luz lineal a pantalla: resplandor de lo encendido, curva y color."""
    e = img.shape[0] / 1280
    if brillo:
        alto = np.minimum(np.maximum(img - 1.05, 0), 12)
        glow = suave(alto, 4 * e) * 0.42 + suave(alto, 14 * e) * 0.34 + suave(alto, 46 * e) * 0.24
        img = img + glow * brillo * np.float32([3.0, 2.4, 1.65])
    a = 0.60                                                        # recta hasta 0.6 y despues se dobla: los colores de la marca salen fieles
    q = np.where(img < a, img, a + (1 - a) * (1 - np.exp(-(np.maximum(img, a) - a) / (1 - a) * 0.92)))
    s = a_srgb(q); p, c = 0.42, 1.20                                # contraste en S alrededor de los medios
    s = np.where(s < p, p * (np.maximum(s, 0) / p) ** c, 1 - (1 - p) * (np.maximum(1 - s, 0) / (1 - p)) ** c)
    l = s @ np.float32([0.2126, 0.7152, 0.0722])
    return np.clip(l[..., None] + (s - l[..., None]) * 1.10, 0, 1).astype(np.float32)


def a8(s, grano=0.0):
    """A 8 bits. grano: un pelo de ruido para que los degradados del original grande no hagan escalones."""
    return np.clip(np.round(s * 255 + np.random.default_rng(5).uniform(-grano, grano, s.shape[:2] + (1,))), 0, 255).astype(np.uint8)


def afila(s, r, f):
    return np.clip(s + (s - cv2.GaussianBlur(s, (0, 0), r)) * f, 0, 1)


def achica(s, L, f=0.35):
    """Reduce en luz lineal (area) y devuelve un poco de filo."""
    q = cv2.resize(a_lineal(s).astype(np.float32), (L, L), interpolation=cv2.INTER_AREA)
    return afila(a_srgb(q).astype(np.float32), 0.7, f)


# ==================================================================================== piezas sueltas, con transparencia
def suelta(capa):
    """De premultiplicado lineal a color de pantalla + alfa. Lo que alumbra se hace opaco segun lo que brilla sobre negro."""
    a = capa[..., 3]
    col = revela(capa[..., :3] / np.maximum(a, 1e-4)[..., None], 0)
    return col, a


def sobre(ca, a, cb, b):
    """(ca, a) encima de (cb, b), en color de pantalla como lo hace el navegador."""
    t = a + b * (1 - a)
    return (ca * a[..., None] + cb * (b * (1 - a))[..., None]) / np.maximum(t, 1e-5)[..., None], t


def emblema(N, con_palo=True):
    """La chapa suelta; con_palo: tambien el palo entero y las chispas, en un lienzo mas ancho."""
    chapa = carga("chapa", N)
    if not con_palo: return suelta(chapa)
    e = N / 1280; borde = int(round(N * (MARGEN_EMBLEMA / MARGEN - 1) / 2)); T = N + 2 * borde
    x, y = rejilla(N); d = np.hypot(x - CHOQUE[0], y - CHOQUE[1])
    ch = carga("chispas", N) * (liso(1.25, 1.02, np.maximum(np.abs(x), np.abs(y))) * liso(1.18, 0.92, d))[..., None]     # que la rafaga no termine cortada
    ancho = lambda q: cv2.copyMakeBorder(q, borde, borde, borde, borde, cv2.BORDER_CONSTANT, value=0)
    chapa, ch = ancho(chapa), ancho(ch); palo = carga("palo_corto", T)
    M = np.float32([[1, 0, 9 * e], [0, 1, 15 * e]]); s = cv2.warpAffine(suave(chapa[..., 3], 11 * e), M, (T, T))
    palo[..., :3] *= (1 - 0.50 * s)[..., None]
    c, a = suelta(palo)
    q = ((np.arange(T, dtype=np.float32) + 0.5) / T * 2 - 1) * MARGEN_EMBLEMA; x, y = np.meshgrid(q, -q)
    d = np.hypot(x - CHOQUE[0], y - CHOQUE[1])
    D = revela((0.9 * np.exp(-(d / 0.10) ** 2) + 0.35 * np.exp(-d / 0.12))[..., None] * np.float32([1.7, 0.72, 0.19]) * liso(0.62, 0.0, d)[..., None], 0)
    q = D.max(-1); c, a = sobre(D / np.maximum(q, 1e-4)[..., None], np.clip(q, 0, 1), c, a)        # fogonazo, detras de la chapa
    cc, ac = suelta(chapa); c, a = sobre(cc, ac, c, a)
    luz = np.minimum(np.maximum(ch[..., :3] - 1.0, 0), 12); g = suave(luz, 4 * e) * 0.15 + suave(luz, 13 * e) * 0.09
    D = revela(ch[..., :3] + g * np.float32([1, 0.8, 0.55]), 0); q = np.maximum(ch[..., 3], D.max(-1))
    return sobre(D / np.maximum(q, 1e-4)[..., None], np.clip(q, 0, 1), c, a)


def recorta(c, a, L, aire=0.012):
    """Encuadra lo visible en un cuadrado, reduce con alfa premultiplicado y limpia el alfa."""
    ys, xs = np.where(a > 0.03); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    t = int(math.ceil(max(x1 - x0, y1 - y0) * (1 + 2 * aire))); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    M = np.float32([[1, 0, t / 2 - cx], [0, 1, t / 2 - cy]])
    p = cv2.warpAffine(np.dstack([c * a[..., None], a]).astype(np.float32), M, (t, t))
    p = cv2.resize(p, (L, L), interpolation=cv2.INTER_AREA if L < t else cv2.INTER_CUBIC)
    al = np.clip(p[..., 3], 0, 1); col = np.clip(p[..., :3] / np.maximum(al, 1e-4)[..., None], 0, 1)
    al = np.where(al < 0.012, 0, al)
    return afila(col.astype(np.float32), 0.7, 0.30), al


def rgba(c, a):
    v = np.dstack([a8(c), np.clip(np.round(a * 255), 0, 255).astype(np.uint8)])
    v[v[..., 3] == 0] = 0
    return Image.fromarray(v, "RGBA")


def webp(im, archivo, tope, q0=90):
    """La mejor calidad que quepa en el tope (bytes)."""
    for q in range(q0, 30, -2):
        im.save(archivo, "WEBP", quality=q, method=6, alpha_quality=min(100, q + 8))
        if os.path.getsize(archivo) <= tope: break
    print("%s: %s, calidad %d, %.1f KB" % (os.path.basename(archivo), im.size, q, os.path.getsize(archivo) / 1024))


def main():
    global TRABAJO, CHOQUE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trabajo", default=TRABAJO); ap.add_argument("--salida", default=None)
    a = ap.parse_args()
    TRABAJO = os.path.abspath(a.trabajo); sal = os.path.abspath(a.salida or os.path.join(TRABAJO, "salida")); os.makedirs(sal, exist_ok=True)
    s = lambda n: os.path.join(sal, n)
    hay = lambda n: os.path.exists(os.path.join(TRABAJO, n + ".npy"))
    CHOQUE = tuple(float(v) for v in np.load(os.path.join(TRABAJO, "toma.npy")))
    N = np.load(os.path.join(TRABAJO, "chapa.npy"), mmap_mode="r").shape[0]
    lienzo = revela(compone(N))
    m = int(round(N * (1 - 1 / MARGEN) / 2)); icono = lienzo[m:N - m, m:N - m]
    # ------------------------------------------------------------------------------ el icono y sus tamanos
    g = afila(icono, 0.9, 0.22); Image.fromarray(a8(g, 0.5)).save(s("icono_%d.png" % icono.shape[0]), optimize=True)
    for L in (512, 192, 180):
        if L <= icono.shape[0]: Image.fromarray(a8(achica(icono, L))).save(s("%d.png" % L), optimize=True)
    t = int(round(N / MARGEN * 1.13)) // 2 * 2; m2 = (N - t) // 2      # recorte redondo: la chapa entera cabe en el 80 % del centro
    Image.fromarray(a8(achica(lienzo[m2:N - m2, m2:N - m2], 512))).save(s("512-recorte.png"), optimize=True)
    # ------------------------------------------------------------------------------ piezas sueltas
    c, al = suelta(carga("chica", 512)) if hay("chica") else emblema(N, False)      # la de la pestana es una chapa aparte, mas simple
    rgba(*recorta(c, al, 64, 0.004)).save(s("favicon_64.png"), optimize=True)
    webp(rgba(*recorta(*emblema(N, False), 720)), s("emblema.webp"), 108 * 1024)
    if hay("palo_corto"):
        c, al = emblema(N); webp(rgba(*recorta(c, al, 720)), s("emblema_palo.webp"), 108 * 1024)
    if hay("giro"):
        q = np.load(os.path.join(TRABAJO, "giro.npy")).astype(np.float32); cuadros = []
        for f in q:
            c, al = suelta(f); p = cv2.resize(np.dstack([c * al[..., None], al]), (128, 128), interpolation=cv2.INTER_AREA)
            al = np.clip(p[..., 3], 0, 1); cuadros.append((afila(np.clip(p[..., :3] / np.maximum(al, 1e-4)[..., None], 0, 1), 0.7, 0.30), np.where(al < 0.012, 0, al)))
        webp(rgba(np.concatenate([c for c, _ in cuadros], 1), np.concatenate([al for _, al in cuadros], 1)), s("chapa_giro.webp"), 155 * 1024)
    for f in sorted(os.listdir(sal)): print("%-20s %7.1f KB" % (f, os.path.getsize(s(f)) / 1024))


if __name__ == "__main__":
    main()
