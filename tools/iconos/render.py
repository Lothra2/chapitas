"""El icono del juego en 3D: una chapa de verdad y el palo de escoba que la conecta (Blender + Cycles, todo por codigo).

    nice -n 5 python3 render.py                                         todas las capas con la calidad final: de 20 a 40 minutos
    nice -n 5 python3 render.py chapa palo --lado 400 --muestras 48     una prueba rapida (pide antes esmalte y madera)
    python3 arma.py                                                     despues: compone y saca los tamanos

Capas: esmalte (texturas de la chapa), madera (texturas del palo), fondo, chapa, palo, palo_corto (el del emblema suelto),
chispas, giro (la vuelta en 24 cuadros) y chica (la chapa simplificada para la pestana del navegador).
Cada capa queda en <trabajo>/<capa>.npy: RGBA lineal, alfa premultiplicado, fila 0 arriba. Con --hilos 2 no pasa de 2.7 GB.

El mundo es la pantalla: X a la derecha, Y arriba, Z hacia la camara. Una unidad = 1 cm; la chapa se mide en mm.
"""
import os, math, time, argparse
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
LETRA = os.path.join(RAIZ, "node_modules", "@fontsource", "bowlby-one", "files", "bowlby-one-latin-400-normal.woff2")
TRABAJO = os.path.join(AQUI, "work")

# ---------------------------------------------------------------------------------------------- medidas de la chapa (mm)
DIENTES = 21
R_DOMO = 100.0                      # la tapa no es plana: es un domo muy suave, por eso el brillo barre en curva
S_TAPA, R_HOMBRO = 12.9, 2.0        # largo de arco hasta el hombro y radio del hombro
FI_1, FI_2 = math.radians(80), math.radians(63)      # caida del faldon al empezar y al terminar
L_FALDON = 4.0
AMP = 0.90                          # hondo de los pliegues en el borde
GROSOR, R_BORDE = 0.26, 0.24        # lamina y borde enrollado
R_MAPA = 20.5                       # el mapa cubre un circulo de este largo de arco

ROJO, CREMA, AMARILLO, NEGRO = (0xd8, 0x43, 0x2b), (0xf4, 0xef, 0xe4), (0xf2, 0xb2, 0x33), (0x23, 0x20, 0x18)


# ============================================================================================================== utiles
def liso(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def a_lineal(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def a_srgb(c):
    c = np.clip(np.asarray(c, np.float32), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055).astype(np.float32)


def ruido(lado, celdas, semilla, octavas=4, caida=0.5, estira=(1.0, 1.0)):
    """Ruido suave de varias octavas en [0, 1]. celdas: cuantas manchas caben a lo ancho en la primera octava."""
    if np.isscalar(lado):
        lado = (lado, lado)
    al, an = lado
    rng = np.random.default_rng(semilla)
    s = np.zeros((al, an), np.float32); peso = 0.0
    for o in range(octavas):
        ny = max(2, int(round(celdas * 2 ** o * estira[0]))) + 3
        nx = max(2, int(round(celdas * 2 ** o * estira[1]))) + 3
        g = rng.random((ny, nx), np.float32)
        s += cv2.resize(g, (an, al), interpolation=cv2.INTER_CUBIC) * caida ** o
        peso += caida ** o
    s /= peso
    lo, hi = [float(v) for v in np.percentile(s[::7, ::7], [0.5, 99.5])]
    return np.clip((s - lo) / (hi - lo), 0, 1)


def distancia(m):
    """Distancia con signo en pixeles al borde de una mascara: positiva adentro."""
    m = (m > 127).astype(np.uint8)
    return cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - cv2.distanceTransform(1 - m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


# ====================================================================================================== esmalte (texturas)
def dientes(th):
    """Forma de los pliegues: +1 en la cresta (redonda y angosta), -1 en el valle (ancho)."""
    e = 0.42
    x = (np.sqrt(np.sin(DIENTES * th / 2) ** 2 + e * e) - e) / (math.sqrt(1 + e * e) - e)
    return 1 - 2 * x


def letras(N, k, escala=1.0):
    """La marca CH como mascara del mapa (N x N, k px por mm)."""
    alto, ancho_x = 9.9 * escala, 0.93              # alto de la mayuscula en mm y cuanto se angosta la letra
    px = int(round(alto * k / 0.785))
    f = ImageFont.truetype(LETRA, px)
    piezas = []
    for ch in "CH":
        x0, y0, x1, y1 = f.getbbox(ch)
        g = Image.new("L", (x1 - x0 + 40, y1 - y0 + 40), 0)
        ImageDraw.Draw(g).text((20 - x0, 20 - y0), ch, font=f, fill=255)
        a = np.asarray(g)[20:-20, 20:-20]
        piezas.append(cv2.resize(a, (int(round(a.shape[1] * ancho_x)), a.shape[0]), interpolation=cv2.INTER_CUBIC))
    hueco = int(round(0.62 * escala * k))
    W = piezas[0].shape[1] + hueco + piezas[1].shape[1]; H = max(p.shape[0] for p in piezas)
    m = np.zeros((N, N), np.uint8)
    x = N // 2 - W // 2 - int(0.05 * k); yc = N // 2
    for p in piezas:
        y = yc - p.shape[0] // 2
        m[y:y + p.shape[0], x:x + p.shape[1]] = np.maximum(m[y:y + p.shape[0], x:x + p.shape[1]], p)
        x += p.shape[1] + hueco
    return m, W / k, H / k


def texto_en_arco(N, r, th, texto, radio, alto, centro, abajo, aire=1.0):
    """Texto pegado a un circulo. radio: el de la linea media de las letras. abajo: se lee por el arco de abajo."""
    e = 160.0                                       # px por mm de la tira donde se escribe derecho
    f = ImageFont.truetype(LETRA, int(round(alto * e / 0.785)))
    anchos = [f.getlength(c) + aire * 0.16 * alto * e for c in texto]
    W = int(sum(anchos)) + 80; H = int(alto * e * 1.5)
    tira = Image.new("L", (W, H), 0); d = ImageDraw.Draw(tira)
    x = 40.0
    for c, a in zip(texto, anchos):
        if c == "*":                                # una estrella de cinco puntas
            cx, cy, q = x + a / 2, H / 2, alto * e * 0.60
            d.polygon([(cx + q * (1 if i % 2 == 0 else 0.42) * math.sin(i * math.pi / 5), cy - q * (1 if i % 2 == 0 else 0.42) * math.cos(i * math.pi / 5)) for i in range(10)], fill=255)
        elif c == "·":
            q = alto * e * 0.17
            d.ellipse([x + a / 2 - q, H / 2 - q, x + a / 2 + q, H / 2 + q], fill=255)
        else:
            d.text((x + a / 2, H / 2 + 0.3925 * f.size), c, font=f, fill=255, anchor="ms")
        x += a
    dt = np.angle(np.exp(1j * (th - math.radians(centro))))
    u = dt * radio if abajo else -dt * radio
    v = radio - r if abajo else r - radio
    return cv2.remap(np.asarray(tira), (W / 2 + u * e).astype(np.float32), (H / 2 - v * e).astype(np.float32), cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32) / 255


def celdas(N, k, paso, semilla, torcer=0.0):
    """Mosaico de Voronoi: devuelve un valor al azar por celda. Sirve para que los desconchados salgan con esquinas."""
    rng = np.random.default_rng(semilla)
    n = int((N / k / paso) ** 2)
    m = np.ones((N, N), np.uint8)
    ij = rng.integers(0, N, (n, 2)); m[ij[:, 0], ij[:, 1]] = 0
    _, et = cv2.distanceTransformWithLabels(m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    v = rng.random(et.max() + 1).astype(np.float32)[et]
    if torcer:
        yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
        dx = (ruido(N, N / k / paso * 1.3, semilla + 1, 3) - 0.5) * torcer * k
        dy = (ruido(N, N / k / paso * 1.3, semilla + 2, 3) - 0.5) * torcer * k
        v = cv2.remap(v, xx + dx, yy + dy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    return v


def rayas(N, k, n, semilla, largo, ancho, r_max, fuerza=(0.3, 1.0)):
    """Rayones finos: lineas apenas curvas repartidas por la tapa."""
    rng = np.random.default_rng(semilla)
    m = np.zeros((N, N), np.uint8)
    for _ in range(n):
        a = rng.uniform(0, 2 * math.pi); rr = r_max * math.sqrt(rng.random())
        L = rng.uniform(*largo); d = rng.normal(0.65, 0.55) + (math.pi if rng.random() < 0.5 else 0); c = rng.normal(0, 0.05)
        t = np.linspace(-0.5, 0.5, 14) * L
        x = rr * math.cos(a) + t * math.cos(d) - c * t * t * math.sin(d); y = rr * math.sin(a) + t * math.sin(d) + c * t * t * math.cos(d)
        pts = np.stack([N / 2 + x * k, N / 2 - y * k], 1)
        cv2.polylines(m, [np.round(pts * 16).astype(np.int32)], False, int(255 * rng.uniform(*fuerza)), max(1, int(round(rng.uniform(*ancho) * k))), cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255


def pinta_esmalte(N=3072, chica=False):
    """Color, relieve y desgaste de la chapa en un mapa desenrollado: el radio del mapa es el largo de arco desde el centro.
    chica: la version para 16 a 64 px, con la marca mas grande, sin letra menuda y con menos rayas."""
    k = N / (2 * R_MAPA)
    ax = ((np.arange(N) + 0.5) / k - R_MAPA).astype(np.float32)
    X, Y = np.meshgrid(ax, -ax)
    r = np.hypot(X, Y); th = np.arctan2(Y, X)
    s1, s2, s3 = PERFIL["s1"], PERFIL["s2"], PERFIL["s3"]
    f = dientes(th).astype(np.float32)
    w = np.clip((r - s2) / (s3 - s2), 0, 1)
    borde = lambda d: np.clip(d * k + 0.5, 0, 1)                    # antialias de un pixel; d en mm, positivo adentro

    # ---------------------------------------------------------------- la litografia
    c = {n: a_lineal(np.array(v) / 255.0) for n, v in dict(rojo=ROJO, crema=CREMA, amarillo=AMARILLO, negro=NEGRO).items()}
    col = np.empty((N, N, 3), np.float32); col[:] = c["rojo"]
    met = np.full((N, N), 0.34, np.float32)                         # el rojo es laca sobre lata: deja ver algo del metal

    def pon(color, a, m=0.0):
        a = a[..., None] if a.ndim == 2 else a
        col[:] = col * (1 - a) + np.asarray(color, np.float32) * a
        met[:] = met * (1 - a[..., 0]) + m * a[..., 0]

    R_CREMA, R_LINEA, R_CORDON = (11.0, 11.45, 12.35) if chica else (9.65, 10.20, 10.85)
    pon(c["amarillo"] * 0.92, borde(R_CORDON - r), 0.55)            # cordon dorado
    pon(c["negro"], borde(R_LINEA - r), 0.0)
    pon(c["crema"], borde(R_CREMA - r), 0.0)
    rayos = liso(-0.10, 0.10, np.cos(th * 18)) * liso(2.0, 9.5, r) * borde(R_CREMA - r)
    pon(a_lineal(np.array([0xee, 0xc0, 0x7c]) / 255.0), rayos * 0.46, 0.0)     # sol naciente, muy palido
    pon(a_lineal(np.array([0xd9, 0xa8, 0x62]) / 255.0), 0.42 * liso(5.5, R_CREMA + 0.6, r) * borde(R_CREMA - r), 0.0)
    pon(a_lineal(np.array([0x96, 0x1c, 0x14]) / 255.0), 0.62 * liso(11.4, 15.2, r), 0.38)
    nada = np.zeros_like(r)
    t1 = nada if chica else texto_en_arco(N, r, th, "CARACAS · 2003", 11.88, 1.30, -91, True, 1.15)
    t2 = nada if chica else np.maximum(texto_en_arco(N, r, th, "*", 11.88, 1.30, -91 - 51, True), texto_en_arco(N, r, th, "*", 11.88, 1.30, -91 + 51, True))
    pon(c["crema"], t1, 0.0); pon(c["amarillo"] * 1.05, t2, 0.3)
    if not chica: pon(c["amarillo"], 0.92 * borde(0.080 - np.abs(r - 13.05)), 0.45)  # filete dorado donde la tapa empieza a doblar

    L, anc, alt = letras(N, k, 1.20 if chica else 1.0)
    dl = distancia(L) / k                                           # mm hasta el borde de la letra, positivo adentro
    dl = cv2.GaussianBlur(dl, (0, 0), 0.03 * k)
    CONTORNO = 1.45 if chica else 1.08
    # el contorno lleva su espesor hacia abajo, como los letreros
    M = np.float32([[1, 0, 0.10 * k], [0, 1, 0.55 * k]])
    dl2 = cv2.warpAffine(dl, M, (N, N), borderMode=cv2.BORDER_REPLICATE)
    dc = np.maximum(dl, dl2) + CONTORNO
    dc = np.maximum(dc, distancia((dc > -0.9).astype(np.uint8) * 255) / k - 0.9)     # cierra los recovecos entre las dos letras
    pon(c["negro"], borde(dc), 0.0)
    g = np.clip(Y / alt + 0.5, 0, 1)[..., None]
    am = a_lineal(np.array([0xe9, 0x8f, 0x1c]) / 255.0) * (1 - g) + a_lineal(np.array([0xff, 0xcb, 0x45]) / 255.0) * g
    a = borde(dl)[..., None]
    col[:] = col * (1 - a) + am * a
    met[:] = met * (1 - a[..., 0]) + 0.12 * a[..., 0]

    # ---------------------------------------------------------------- relieve grande (va a la malla), en mm
    def cuarto(d, ancho):                                           # canto redondo: sube rapido y se acuesta
        q = np.clip(d / ancho, 0, 1)
        return np.sqrt(np.maximum(1 - (1 - q) ** 2, 0)) * 0.55 + liso(0, 1, q) * 0.45
    gordo = 0.10 * cuarto(dc, 0.20) + 0.36 * cuarto(dl, 0.62)
    q = np.clip(np.abs(r - (R_LINEA + R_CORDON) / 2) / 0.46, 0, 1)
    fuera = 1 - borde(dc + 0.10)
    gordo = np.maximum(gordo, 0.24 * np.sqrt(1 - q * q) * fuera)
    gordo += 0.05 * cv2.GaussianBlur(np.maximum(t1, t2), (0, 0), 0.03 * k)
    abolla = np.zeros_like(r)
    rng = np.random.default_rng(12)
    for _ in range(9):                                              # golpecitos suaves: tuercen el reflejo y lo hacen creible
        a0 = rng.uniform(0, 2 * math.pi); r0 = rng.uniform(3, 13); sg = rng.uniform(0.9, 2.2)
        abolla -= rng.uniform(0.002, 0.009) * np.exp(-((X - r0 * math.cos(a0)) ** 2 + (Y - r0 * math.sin(a0)) ** 2) / (2 * sg * sg))
    abolla += (ruido(N, 7, 31, 2) - 0.5) * 0.006 * liso(14.5, 12.5, r)

    # ---------------------------------------------------------------- desgaste: donde se fue la pintura
    n1 = ruido(N, 14, 41, 4); n2 = ruido(N, 60, 42, 4)
    cresta = liso(0.15, 0.95, f) * liso(0.10, 0.75, w)
    golpe = np.exp(-(np.angle(np.exp(1j * (th - math.radians(PEGA)))) / 0.42) ** 2)   # el lado donde pega el palo
    p = 0.010 + 0.05 * liso(s1 - 0.6, s1 + 1.2, r) + 0.62 * cresta * (0.35 + 0.9 * n1) + 0.35 * golpe * liso(s1, s2, r) * n1
    p *= liso(R_CREMA - 1.0, R_CORDON, r)                           # la crema queda sana: ahi va la marca
    p *= 1 - 0.85 * borde(dc + 0.3)                                 # la marca y las letras del aro se respetan
    p *= 1 - 0.92 * np.clip(cv2.GaussianBlur(np.maximum(t1, t2), (0, 0), 0.45 * k) * 4, 0, 1)
    if chica: p *= 0.45
    grande = (celdas(N, k, 0.62, 51, 0.55) < p * 0.62).astype(np.float32)
    cerca = cv2.GaussianBlur(grande, (0, 0), 0.35 * k)
    chico = (celdas(N, k, 0.20, 52, 0.18) < p * 0.25 + cerca * 0.55).astype(np.float32)
    filo = liso(s3 - 0.55, s3 - 0.10, r + 0.42 * (n2 - 0.5) + 0.12 * f)              # el borde siempre va pelado
    pelado = np.maximum(np.maximum(grande, chico), (filo > 0.5).astype(np.float32))
    pelado = cv2.GaussianBlur(pelado, (0, 0), 0.028 * k)
    pelado = liso(0.36, 0.64, pelado)
    fino = rayas(N, k, 230, 61, (0.8, 6.5), (0.010, 0.022), 14.2, (0.15, 0.7))
    medio = rayas(N, k, 26, 62, (1.0, 5.0), (0.03, 0.055), 14.0, (0.35, 1.0))
    limpia = (1 - 0.45 * borde(dl)) * (0.35 if chica else 1.0)                                   # en las letras, menos rayas: se tienen que leer chiquitas
    fino *= limpia; medio *= limpia
    rayon = np.clip(fino * 0.55 + medio, 0, 1) * (0.35 + 0.65 * liso(0.25, 0.7, n2))
    lata = np.clip(np.maximum(pelado, 0.62 * medio * liso(0.45, 0.8, n2) * (1 - 0.7 * borde(dc))), 0, 1)

    # mugre en los rincones: alrededor del relieve y en el fondo de los pliegues
    h = gordo
    hueco = np.clip((cv2.GaussianBlur(h, (0, 0), 0.35 * k) - h) / 0.10, 0, 1)
    valle = liso(0.2, -0.9, f) * liso(0.05, 0.9, w)
    sucio = np.clip(0.42 * hueco * (0.5 + n1) + 0.45 * valle * (0.4 + 0.9 * n1), 0, 0.75)
    col *= (0.93 + 0.14 * n2)[..., None]
    col = col * (1 - sucio[..., None]) + col * np.float32([0.20, 0.13, 0.09]) * sucio[..., None]
    col = col * (1 - 0.30 * rayon[..., None]) + np.float32([0.80, 0.76, 0.70]) * 0.30 * rayon[..., None]
    # orilla del desconchado: se ve el fondo gris claro antes de llegar a la lata
    orilla = np.clip(cv2.GaussianBlur(pelado, (0, 0), 0.05 * k) * 1.9, 0, 1) * (1 - pelado) * liso(s1 - 1.5, s1, r)
    col = col * (1 - 0.35 * orilla[..., None]) + np.float32([0.62, 0.50, 0.42]) * 0.35 * orilla[..., None]
    acero = np.float32([0.78, 0.76, 0.73]) * (0.86 + 0.22 * n2)[..., None]
    col = col * (1 - lata[..., None]) + acero * lata[..., None]

    # ---------------------------------------------------------------- relieve fino (va al bump), en mm
    pelo = cv2.GaussianBlur(np.random.default_rng(71).random((N, N), np.float32), (0, 0), 1.2)
    pelo = (pelo - pelo.mean()) / (pelo.std() + 1e-6)
    menudo = -0.040 * cv2.GaussianBlur(pelado, (0, 0), 0.018 * k) - 0.010 * fino - 0.026 * medio + 0.0011 * pelo * lata + 0.0016 * (n2 - 0.5)
    aspero = np.clip(0.34 + 0.10 * (n1 - 0.5) + 0.05 * (n2 - 0.5) - 0.02 * lata + 0.12 * sucio, 0.05, 1)
    capa = np.clip(1 - lata, 0, 1) * (1 - 0.80 * borde(dc) * (1 - borde(dl)) - 0.35 * borde(dl))   # la tinta de la marca brilla menos: el negro se queda negro
    return dict(color=a_srgb(col), metal=np.clip(np.maximum(met, lata), 0, 1), aspero=aspero, capa=capa,
                gordo=(gordo + abolla).astype(np.float32), menudo=menudo.astype(np.float32), rayon=rayon)


def guarda_esmalte(N, nombre="esmalte"):
    t = time.time()
    e = pinta_esmalte(N, nombre == "chica")
    a8 = lambda x: np.clip(np.round(x * 255), 0, 255).astype(np.uint8)
    Image.fromarray(a8(e["color"])).save(ruta(nombre + "_color.png"), compress_level=1)
    Image.fromarray(np.dstack([a8(e["metal"]), a8(e["aspero"]), a8(e["capa"])])).save(ruta(nombre + "_mapas.png"), compress_level=1)
    m = e["menudo"]; lo, hi = float(m.min()), float(m.max())
    cv2.imwrite(ruta(nombre + "_menudo.png"), np.round((m - lo) / (hi - lo) * 65535).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    np.save(ruta(nombre + "_gordo.npy"), e["gordo"].astype(np.float32))
    np.save(ruta(nombre + "_rango.npy"), np.array([lo, hi]))
    print("%s: %d px, relieve %.2f mm, %.0f s" % (nombre, N, e["gordo"].max(), time.time() - t), flush=True)


# ===================================================================================================== perfil de la chapa
def perfil():
    """Curva que se tornea: largo de arco s -> radio r, altura z (mm). El faldon se abre un poco hacia el borde."""
    fi_a = S_TAPA / R_DOMO
    s1 = S_TAPA; s2 = s1 + R_HOMBRO * (FI_1 - fi_a); s3 = s2 + L_FALDON
    s = np.linspace(0, s3, 6001); ds = s[1]
    fi = np.interp(s, [0, s1, s2, s3], [0, fi_a, FI_1, FI_2])
    n = int(0.35 / ds); nucleo = np.exp(-np.linspace(-2.5, 2.5, 5 * n) ** 2 / 2); nucleo /= nucleo.sum()
    m = len(nucleo)
    fi = np.convolve(np.concatenate([-fi[m:0:-1], fi, fi[-1] + (fi[-1] - fi[-2]) * np.arange(1, m + 1)]), nucleo, "same")[m:m + len(s)]
    r = np.concatenate([[0], np.cumsum((np.cos(fi[1:]) + np.cos(fi[:-1])) / 2) * ds])
    z = -np.concatenate([[0], np.cumsum((np.sin(fi[1:]) + np.sin(fi[:-1])) / 2) * ds])
    return dict(s=s, r=r, z=z, s1=s1, s2=s2, s3=s3)


PERFIL = perfil()

# ------------------------------------------------------------------------------------------------ la toma (cm, grados)
MARGEN_EMBLEMA = 1.50               # el emblema suelto necesita mas campo: se ven las dos puntas del palo
MARGEN = 1.25                       # el lienzo sobra 25 %: el centro es el icono y lo demas sirve para el recorte redondo
D_CAM, MEDIO = 9.0, 2.03            # distancia de la camara y medio ancho del icono en el plano de la chapa
CHAPA = dict(centro=(-0.17, 0.27, 0.0), inclina=24.0, hacia=113.0, giro=9.0)
PALO = dict(radio=0.48, angulo=45.0, fondo=-0.20, corre=1.06, largo=(-6.0, 7.5))
CHOQUE = (0.91, -0.81, 0.05)        # de donde salen las chispas: el borde de la chapa sobre el palo
CORTO = (-3.35, 3.55)               # el palo del emblema se ve completo
VERDE = 0.455                        # hasta que fraccion del largo llega la pintura verde
PEGA = -48.0 - CHAPA["giro"]        # en el mapa, el lado de la chapa que recibe el palo


# ============================================================================================================ mallas
def dientes_malla(s, th):
    """Punto de la chapa (mm) por fuera, sin relieve. s: largo de arco, th: angulo."""
    P = PERFIL
    r = np.interp(s, P["s"], P["r"]); z = np.interp(s, P["s"], P["z"])
    w = np.clip((s - (P["s2"] - 1.1)) / (P["s3"] - P["s2"] + 1.1), 0, 1)
    a = AMP * (w * w * (3 - 2 * w)) ** 0.62 * dientes(th)
    r = r + a; z = z + 0.62 * a * w                                 # la lamina mide igual en la cresta y en el valle: la cresta sube
    return np.stack([r * np.cos(th), r * np.sin(th), z], -1)


def normales(P):
    """Normales de una malla en anillos (anillo, angulo, 3); la vuelta cierra en el angulo."""
    ds = np.gradient(P, axis=0); dt = np.roll(P, -1, 1) - np.roll(P, 1, 1)
    n = np.cross(ds, dt)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def mira_mapa(m, s, th):
    k = m.shape[0] / (2 * R_MAPA)
    x = m.shape[1] / 2 + s * np.cos(th) * k - 0.5; y = m.shape[0] / 2 - s * np.sin(th) * k - 0.5
    return cv2.remap(m, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def malla_chapa(gordo, por_diente=64, paso=0.042):
    """Vertices (mm), uv, caras y material por cara (0 esmalte, 1 lata por dentro)."""
    n = DIENTES * por_diente
    th1 = np.linspace(0, 2 * np.pi, n, endpoint=False)
    s3 = PERFIL["s3"]
    s = np.linspace(0.5, s3, int(s3 / paso))                        # el centro se tapa con un abanico: sin triangulos degenerados
    S, TH = np.meshgrid(s, th1, indexing="ij")
    P0 = dientes_malla(S, TH); N0 = normales(P0)
    N0 *= np.sign(np.einsum("ijk,ijk->ij", N0, np.stack([np.cos(TH), np.sin(TH), np.full_like(TH, 0.6)], -1)))[..., None]
    fuera = P0 + N0 * (mira_mapa(gordo, S, TH) * liso(s3 - 0.4, s3 - 1.6, S))[..., None]
    # borde enrollado: media vuelta de radio R_BORDE entre la cara de afuera y la de adentro
    e = PERFIL["s3"]
    T = P0[-1] - P0[-2]; T /= np.linalg.norm(T, axis=-1, keepdims=True)
    C = P0[-1] - N0[-1] * R_BORDE
    a = np.linspace(0, np.pi, 11)[1:]
    filo = np.stack([C + R_BORDE * (np.cos(q) * N0[-1] + np.sin(q) * T) for q in a])
    # por dentro: la misma lamina corrida hacia adentro; se engorda al llegar al borde
    sd = np.concatenate([np.linspace(s3, s3 - 4.5, 34)[1:], np.linspace(s3 - 4.5, 0.4, 26)[1:]])
    Sd, THd = np.meshgrid(sd, th1, indexing="ij")
    Pd = dientes_malla(Sd, THd)
    paso_f = 0.02
    Nd = np.cross(dientes_malla(np.minimum(Sd + paso_f, s3), THd) - dientes_malla(Sd - paso_f, THd), dientes_malla(Sd, THd + 0.002) - dientes_malla(Sd, THd - 0.002))
    Nd /= np.linalg.norm(Nd, axis=-1, keepdims=True)
    Nd *= np.sign(np.einsum("ijk,ijk->ij", Nd, np.stack([np.cos(THd), np.sin(THd), np.full_like(THd, 0.6)], -1)))[..., None]
    g = GROSOR + (2 * R_BORDE - GROSOR) * liso(s3 - 0.8, s3, Sd)
    dentro = Pd - Nd * g[..., None]
    anillos = np.concatenate([fuera, filo, dentro])
    su = np.concatenate([s, e + a * R_BORDE, sd])
    m = len(anillos)
    uv = 0.5 + su[:, None, None] * np.stack([np.cos(TH[0]), np.sin(TH[0])], -1)[None] / (2 * R_MAPA)
    V = np.concatenate([[[0, 0, float(mira_mapa(gordo, np.zeros((1, 1)), np.zeros((1, 1)))[0, 0])]], anillos.reshape(-1, 3), [[0, 0, -GROSOR]]])
    UV = np.concatenate([[[0.5, 0.5]], uv.reshape(-1, 2), [[0.5, 0.5]]])
    j = np.arange(n); j2 = (j + 1) % n
    I = np.arange(m - 1)[:, None] * n + 1
    Q = np.stack([I + j, I + n + j, I + n + j2, I + j2], -1).reshape(-1, 4)
    mat = np.repeat((np.arange(m - 1) >= len(s) + len(a) - 1).astype(np.int32), n)
    t1 = np.stack([np.zeros(n, int), 1 + j, 1 + j2], -1); u = 1 + (m - 1) * n
    t2 = np.stack([np.full(n, len(V) - 1), u + j2, u + j], -1)
    return V, UV, Q, np.concatenate([t1, t2]), mat, np.concatenate([np.zeros(n, int), np.ones(n, int)]).astype(np.int32)


def torno(perf, n):
    """Tornea un perfil [(r, z)...] alrededor de Z. Devuelve vertices y cuadros."""
    perf = np.asarray(perf, float); th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.stack([perf[:, :1] * np.cos(th), perf[:, :1] * np.sin(th), np.repeat(perf[:, 1:], n, 1)], -1).reshape(-1, 3)
    j = np.arange(n); j2 = (j + 1) % n; I = np.arange(len(perf) - 1)[:, None] * n
    return V, np.stack([I + j, I + n + j, I + n + j2, I + j2], -1).reshape(-1, 4)


def giro_eje(eje, ang):
    eje = np.asarray(eje, float); x, y, z = eje / np.linalg.norm(eje); c, s = math.cos(ang), math.sin(ang); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def pose_chapa():
    """Rotacion de la chapa: primero gira sobre si misma (la marca queda subiendo) y despues se inclina."""
    a = math.radians(CHAPA["hacia"])
    return giro_eje((-math.sin(a), math.cos(a), 0), math.radians(CHAPA["inclina"])) @ giro_eje((0, 0, 1), math.radians(CHAPA["giro"]))


def eje_palo(borde_chapa):
    """Punto y direccion del palo. Se acerca desde atras hasta que toca el borde de la chapa (borde_chapa: puntos, cm)."""
    a = math.radians(PALO["angulo"])
    d = np.array([math.cos(a), math.sin(a), PALO["fondo"]]); d /= np.linalg.norm(d)
    lado = np.array([math.sin(a), -math.cos(a), 0.0])               # hacia abajo a la derecha en la pantalla
    base = np.array(CHAPA["centro"]) + lado * PALO["corre"]
    lo, hi = -6.0, 0.0
    for _ in range(40):                                             # biseccion sobre la profundidad
        z = (lo + hi) / 2; q = base + [0, 0, z]
        v = borde_chapa - q; dist = np.linalg.norm(v - np.outer(v @ d, d), axis=1).min()
        if dist > PALO["radio"] - 0.015: lo = z
        else: hi = z
    q = base + [0, 0, lo]
    v = borde_chapa - q; dist = np.linalg.norm(v - np.outer(v @ d, d), axis=1); i = int(dist.argmin())
    return q, d, borde_chapa[i]


# =========================================================================================================== Blender
def arranca(lado, muestras, hilos):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    r = sc.render; r.engine = "CYCLES"
    r.resolution_x = r.resolution_y = lado; r.resolution_percentage = 100
    r.film_transparent = True; r.threads_mode = "FIXED"; r.threads = hilos; r.use_persistent_data = True
    r.image_settings.file_format = "OPEN_EXR"; r.image_settings.color_mode = "RGBA"; r.image_settings.color_depth = "32"
    c = sc.cycles
    c.device = "CPU"; c.samples = muestras; c.seed = 7
    c.use_adaptive_sampling = True; c.adaptive_threshold = 0.008; c.adaptive_min_samples = min(64, muestras)
    c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.denoising_input_passes = "RGB_ALBEDO_NORMAL"; c.denoising_prefilter = "ACCURATE"
    c.max_bounces = 8; c.diffuse_bounces = 3; c.glossy_bounces = 5; c.transparent_max_bounces = 8
    c.caustics_reflective = False; c.caustics_refractive = False; c.sample_clamp_indirect = 6.0; c.blur_glossy = 0.3
    c.pixel_filter_type = "BLACKMAN_HARRIS"; c.filter_width = 1.4
    return bpy, sc


def pon_camara(bpy, sc, medio, desenfoque=0.0, foco=None):
    cd = bpy.data.cameras.new("cam"); ob = bpy.data.objects.new("cam", cd); sc.collection.objects.link(ob)
    cd.angle = 2 * math.atan(medio / D_CAM); cd.clip_start = 0.05; cd.clip_end = 500
    ob.location = (0, 0, D_CAM)
    if desenfoque:
        cd.dof.use_dof = True; cd.dof.focus_distance = foco or D_CAM; cd.dof.aperture_fstop = (cd.lens / 10) / (2 * desenfoque) * 10
        cd.dof.aperture_blades = 0
    sc.camera = ob
    return ob


def malla(bpy, nombre, V, caras, mats, uv=None, mat_cara=None, color=None, suave=True):
    """Objeto de Blender a partir de arreglos. caras: lista de matrices de indices (triangulos y/o cuadros)."""
    me = bpy.data.meshes.new(nombre)
    V = np.asarray(V, np.float32)
    me.vertices.add(len(V)); me.vertices.foreach_set("co", V.reshape(-1))
    li = np.concatenate([np.asarray(c).reshape(-1) for c in caras]).astype(np.int32)
    tot = np.concatenate([np.full(len(c), np.asarray(c).shape[1], np.int32) for c in caras])
    me.loops.add(len(li)); me.loops.foreach_set("vertex_index", li)
    me.polygons.add(len(tot))
    me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(tot)[:-1]]).astype(np.int32)); me.polygons.foreach_set("loop_total", tot)
    me.update(calc_edges=True)
    if uv is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uv, np.float32)[li].reshape(-1))
    if color is not None:
        me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT").data.foreach_set("color", np.asarray(color, np.float32).reshape(-1))
    me.polygons.foreach_set("use_smooth", np.full(len(tot), suave, bool))
    for m in mats: me.materials.append(m)
    if mat_cara is not None: me.polygons.foreach_set("material_index", np.asarray(mat_cara, np.int32))
    ob = bpy.data.objects.new(nombre, me); bpy.context.scene.collection.objects.link(ob)
    return ob


def material(bpy, nombre):
    m = bpy.data.materials.new(nombre)
    try: m.use_nodes = True
    except Exception: pass
    nt = m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    return m, nt, out


def imagen(bpy, nt, archivo, color=False):
    n = nt.nodes.new("ShaderNodeTexImage"); n.image = bpy.data.images.load(ruta(archivo), check_existing=True)
    n.image.colorspace_settings.name = "sRGB" if color else "Non-Color"
    n.interpolation = "Cubic"; n.extension = "EXTEND"
    return n


def mat_esmalte(bpy, nombre):
    m, nt, out = material(bpy, "esmalte")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled"); nt.links.new(b.outputs[0], out.inputs[0])
    c = imagen(bpy, nt, nombre + "_color.png", True); q = imagen(bpy, nt, nombre + "_mapas.png"); h = imagen(bpy, nt, nombre + "_menudo.png")
    sep = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(q.outputs[0], sep.inputs[0])
    lo, hi = np.load(ruta(nombre + "_rango.npy"))
    bu = nt.nodes.new("ShaderNodeBump"); bu.inputs["Strength"].default_value = 1.0; bu.inputs["Distance"].default_value = float(hi - lo) * 0.1
    nt.links.new(h.outputs[0], bu.inputs["Height"])
    nt.links.new(c.outputs[0], b.inputs["Base Color"]); nt.links.new(sep.outputs[0], b.inputs["Metallic"]); nt.links.new(sep.outputs[1], b.inputs["Roughness"])
    nivel = nt.nodes.new("ShaderNodeMath"); nivel.operation = "MULTIPLY"; nivel.inputs[1].default_value = 0.5     # donde no hay barniz tampoco brilla la base
    nt.links.new(sep.outputs[2], nivel.inputs[0]); nt.links.new(nivel.outputs[0], b.inputs["Specular IOR Level"])
    nt.links.new(sep.outputs[2], b.inputs["Coat Weight"]); b.inputs["Coat Roughness"].default_value = 0.035; b.inputs["Coat IOR"].default_value = 1.55
    nt.links.new(bu.outputs[0], b.inputs["Normal"]); nt.links.new(bu.outputs[0], b.inputs["Coat Normal"])
    return m


def mat_liso(bpy, nombre, color, metal, aspero, capa=0.0, grano=0.0):
    m, nt, out = material(bpy, nombre)
    b = nt.nodes.new("ShaderNodeBsdfPrincipled"); nt.links.new(b.outputs[0], out.inputs[0])
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Metallic"].default_value = metal; b.inputs["Roughness"].default_value = aspero
    b.inputs["Coat Weight"].default_value = capa; b.inputs["Coat Roughness"].default_value = 0.08
    if grano:
        no = nt.nodes.new("ShaderNodeTexNoise"); no.inputs["Scale"].default_value = 14; no.inputs["Detail"].default_value = 6
        tc = nt.nodes.new("ShaderNodeTexCoord"); nt.links.new(tc.outputs["Object"], no.inputs["Vector"])
        bu = nt.nodes.new("ShaderNodeBump"); bu.inputs["Distance"].default_value = grano; nt.links.new(no.outputs[0], bu.inputs["Height"]); nt.links.new(bu.outputs[0], b.inputs["Normal"])
    return m


def pon_chapa(bpy, nombre="esmalte"):
    """La chapa completa (tapa, faldon, borde, interior y empaque) colgada de un vacio con su pose."""
    gordo = np.load(ruta(nombre + "_gordo.npy"))
    V, UV, Q, T, mq, mt = malla_chapa(gordo)
    V = V * 0.1
    lata = mat_liso(bpy, "lata", (0.56, 0.55, 0.54), 1.0, 0.33, grano=0.004)
    ob = malla(bpy, "chapa", V, [Q, T], [mat_esmalte(bpy, nombre), lata], UV, np.concatenate([mq, mt]))
    # empaque: (radio, cuanto cuelga por debajo de la lata). Sigue el abombado y muere dentro del espesor, para no asomar por la cara
    perf = np.array([(0.001, 0.55), (9.2, 0.42), (9.6, 0.42), (9.9, 0.80), (10.4, 0.95), (10.9, 0.90), (11.4, 0.62), (11.7, 0.22), (11.85, -0.12)])
    u = np.linspace(0, len(perf) - 1, 90); fina = np.stack([np.interp(u, np.arange(len(perf)), perf[:, i]) for i in (0, 1)], 1)
    fina[4:-4] = (fina[2:-6] + fina[3:-5] + fina[4:-4] + fina[5:-3] + fina[6:-2]) / 5
    fina[:, 1] = np.interp(fina[:, 0], PERFIL["r"], PERFIL["z"]) - GROSOR - fina[:, 1]
    Vl, Ql = torno(fina, 180)
    li = malla(bpy, "empaque", Vl * 0.1, [Ql], [mat_liso(bpy, "empaque", (0.74, 0.66, 0.50), 0.0, 0.42, 0.25)])
    vacio = bpy.data.objects.new("pose", None); bpy.context.scene.collection.objects.link(vacio)
    for o in (ob, li): o.parent = vacio
    from mathutils import Matrix
    vacio.matrix_world = Matrix.Translation(CHAPA["centro"]) @ Matrix(pose_chapa().tolist()).to_4x4()
    return vacio, [ob, li]


def borde_en_mundo():
    """Puntos del borde de la chapa ya en su pose (cm)."""
    th = np.linspace(0, 2 * np.pi, DIENTES * 40, endpoint=False)
    P = np.concatenate([dientes_malla(np.full_like(th, PERFIL["s3"] - q), th) for q in (0.0, 0.5, 1.0, 1.6, 2.2)]) * 0.1
    return P @ pose_chapa().T + np.array(CHAPA["centro"])


# ============================================================================================================== madera
def pinta_madera(L=4096, C=1024):
    """Palo de escoba: madera clara de veta recta, manoseada, con restos de pintura verde hacia el mango.
    Filas = vuelta completa, columnas = largo (0 en el mango, abajo a la izquierda; 1 en la punta)."""
    R = PALO["radio"]
    def r2(cx, cy, sem, oct=3, caida=0.5):                          # ruido estirado que cierra en la vuelta
        a = ruido((C + 160, L), 1, sem, oct, caida, (cy, cx)); q = np.linspace(0, 1, 160, dtype=np.float32)[:, None]
        a[:160] = a[:160] * q + a[C:] * (1 - q)
        return a[:C]
    u = ((np.arange(L, dtype=np.float32) + 0.5) / L)[None, :]
    fi = ((np.arange(C, dtype=np.float32) + 0.5) / C * 2 * np.pi)[:, None]
    # anillos de crecimiento: el palo sale de una tabla, el corazon del arbol queda afuera
    x0 = 1.90 + 0.20 * (r2(2, 1, 1, 2) - 0.5); y0 = 0.35 + 0.30 * (r2(3, 1, 2, 2) - 0.5)
    rho = np.hypot(R * np.cos(fi) - x0, R * np.sin(fi) - y0) + 0.016 * (r2(26, 5, 3) - 0.5)
    fase = rho / 0.066; diente = fase - np.floor(fase)
    tarde = liso(0.25, 0.93, diente) * (1 - liso(0.93, 1.0, diente))
    tono = np.random.default_rng(8).random(200).astype(np.float32)[np.floor(fase).astype(int) % 200]
    fibra = r2(34, 210, 4, 3, 0.6); hebra = r2(110, 420, 5, 2, 0.6); mancha = r2(7, 2, 6, 4)
    c1, c2, c3 = [a_lineal(np.float32(c) / 255) for c in ((214, 158, 90), (158, 94, 42), (84, 44, 18))]
    q = np.clip(tarde * (0.30 + 0.55 * tono), 0, 1)[..., None]
    col = c1 * (1 - q) + c2 * q
    col *= (1 - 0.30 * liso(0.45, 0.95, fibra) - 0.12 * (hebra - 0.5))[..., None]
    rng = np.random.default_rng(5); poro = np.zeros((C, L), np.uint8)
    for k in range(2400):                                           # poros: rayitas oscuras a lo largo
        x, y = rng.uniform(0, L), rng.uniform(0, C); l = rng.uniform(25, 260 if k % 4 else 700)
        cv2.line(poro, (int(x * 16), int(y * 16)), (int((x + l) * 16), int((y + rng.normal(0, 2)) * 16)), int(rng.uniform(50, 255)), 2 if k % 5 == 0 else 1, cv2.LINE_AA, 4)
    poro = cv2.GaussianBlur(poro.astype(np.float32) / 255, (0, 0), 0.5)
    q = np.clip(0.72 * poro, 0, 1)[..., None]
    col = col * (1 - q) + c3 * q
    col *= (0.70 + 0.44 * mancha)[..., None]
    # pintura verde vieja: entera hacia el mango y a jirones hacia el medio, saltada a lo largo de la veta
    e = 0.46 * r2(16, 26, 7, 4) + 0.26 * r2(5, 7, 9) + 0.16 * fibra + 0.12 * r2(90, 90, 12, 3)
    m = liso(-0.006, 0.008, (1 - u / VERDE) * 1.05 + 0.13 - e) * liso(VERDE + 0.10, VERDE + 0.02, u + 0.05 * e)
    verde = np.clip(cv2.GaussianBlur(m, (0, 0), 0.7), 0, 1)
    pv = a_lineal(np.float32([30, 138, 78]) / 255) * (0.72 + 0.42 * mancha + 0.16 * (hebra - 0.5))[..., None]
    sombra = np.clip(cv2.GaussianBlur(verde, (0, 0), 3.0) - verde, 0, 1) * 1.3             # la pintura tiene espesor: hace sombrita en la orilla
    col = col * (1 - 0.55 * sombra)[..., None]
    col = col * (1 - verde[..., None]) + pv * verde[..., None]
    # golpes y raspones de tanto batear: hendiduras oscuras y rayas atravesadas que dejan ver madera clara
    golpes = np.zeros((C, L), np.float32); raspon = np.zeros((C, L), np.uint8)
    for _ in range(90):
        x, y = int(rng.uniform(80, L - 80)), int(rng.uniform(80, C - 80)); a, b = rng.uniform(5, 30), rng.uniform(3, 9)
        g = np.zeros((160, 160), np.uint8); cv2.ellipse(g, (80, 80), (int(a), int(b)), math.degrees(rng.uniform(0, 3.14)), 0, 360, int(rng.uniform(90, 255)), -1)
        g = cv2.GaussianBlur(g.astype(np.float32) / 255, (0, 0), 3.2)
        golpes[y - 80:y + 80, x - 80:x + 80] = np.maximum(golpes[y - 80:y + 80, x - 80:x + 80], g)
    for _ in range(170):
        x, y = rng.uniform(0, L), rng.uniform(0, C); l = rng.uniform(15, 120); t = rng.normal(1.2, 0.5) * (1 if rng.random() < 0.5 else -1)
        cv2.line(raspon, (int(x * 16), int(y * 16)), (int((x + l * math.cos(t)) * 16), int((y + l * math.sin(t)) * 16)), int(rng.uniform(60, 230)), int(rng.integers(1, 3)), cv2.LINE_AA, 4)
    raspon = cv2.GaussianBlur(raspon.astype(np.float32) / 255, (0, 0), 0.6)
    col *= (1 - 0.55 * golpes)[..., None]
    q = (0.50 * raspon)[..., None]; col = col * (1 - q) + a_lineal(np.float32([236, 196, 140]) / 255) * q
    h = 0.30 * tarde - 0.70 * poro + 0.20 * fibra + 0.12 * hebra - 1.1 * golpes - 0.45 * raspon + 0.42 * verde
    asp = np.clip(0.40 + 0.18 * (mancha - 0.5) + 0.12 * poro - 0.12 * verde + 0.10 * golpes, 0.1, 1)
    return a_srgb(col), h, asp


def guarda_madera():
    c, h, a = pinta_madera()
    Image.fromarray(np.round(c * 255).astype(np.uint8)).save(ruta("madera_color.png"), compress_level=1)
    Image.fromarray(np.round(a * 255).astype(np.uint8)).save(ruta("madera_aspero.png"), compress_level=1)
    h = (h - h.min()) / (h.max() - h.min())
    cv2.imwrite(ruta("madera_relieve.png"), np.round(h * 65535).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def pon_palo(bpy, q, d, largo=None):
    """Cilindro con las puntas redondeadas; q, d: punto y direccion del eje. La textura no se estira si el palo es corto."""
    R = PALO["radio"]; A0, B0 = PALO["largo"]; a, b = largo or PALO["largo"]
    n = 128; k = 0.42 * R
    t = np.linspace(0, math.pi / 2 - 0.02, 22)[1:]
    punta = [(R * math.cos(v) ** 0.55, k * math.sin(v)) for v in t]
    perf = [(r, a + k - z) for r, z in punta[::-1]] + [(R, x) for x in np.linspace(a + k, b - k, 160)] + [(r, b - k + z) for r, z in punta]
    perf = np.array(perf); th = np.linspace(0, 2 * np.pi, n + 1)
    z = d; x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    # apenas irregular: ningun palo de escoba es perfecto
    r = perf[:, :1] * (1 + 0.012 * np.sin(perf[:, 1:] * 1.3 + 1) + 0.008 * np.sin(2 * th[None] + perf[:, 1:] * 0.7))
    V = q + (r * np.cos(th))[..., None] * x + (r * np.sin(th))[..., None] * y + perf[:, 1][:, None, None] * z
    uv = np.stack(np.broadcast_arrays((perf[:, 1:] - A0) / (B0 - A0), th[None] / (2 * np.pi)), -1)
    j = np.arange(n); I = np.arange(len(perf) - 1)[:, None] * (n + 1)
    Q = np.stack([I + j, I + j + 1, I + n + 2 + j, I + n + 1 + j], -1).reshape(-1, 4)
    m, nt, out = material(bpy, "madera")
    p = nt.nodes.new("ShaderNodeBsdfPrincipled"); nt.links.new(p.outputs[0], out.inputs[0])
    c = imagen(bpy, nt, "madera_color.png", True); asp = imagen(bpy, nt, "madera_aspero.png"); h = imagen(bpy, nt, "madera_relieve.png")
    for t in (c, asp, h): t.extension = "REPEAT"
    bu = nt.nodes.new("ShaderNodeBump"); bu.inputs["Distance"].default_value = 0.015; nt.links.new(h.outputs[0], bu.inputs["Height"])
    nt.links.new(c.outputs[0], p.inputs["Base Color"]); nt.links.new(asp.outputs[0], p.inputs["Roughness"]); nt.links.new(bu.outputs[0], p.inputs["Normal"])
    p.inputs["Coat Weight"].default_value = 0.30; p.inputs["Coat Roughness"].default_value = 0.28
    return malla(bpy, "palo", V.reshape(-1, 3), [Q], [m], uv.reshape(-1, 2))


# ================================================================================================================ luz
def cielo(bpy, sc, fuerza=1.0):
    """Ambiente pintado: atardecer detras de la chapa, cielo lila arriba, calle oscura abajo y el frente en penumbra."""
    H, W = 256, 512
    v = (0.5 - (np.arange(H) + 0.5) / H) * math.pi; u = (0.5 - (np.arange(W) + 0.5) / W) * 2 * math.pi
    U, Vv = np.meshgrid(u, v)
    dx, dy, dz = np.cos(Vv) * np.cos(U), np.cos(Vv) * np.sin(U), np.sin(Vv)      # convencion de Blender: u=0.5 mira a +X
    alto, atras = dy, -dz                                           # en este mundo Y es arriba y -Z es el fondo
    der = dx
    c = lambda *x: np.float32(x)
    suelo, horiz, cenit = c(0.060, 0.030, 0.018), c(0.95, 0.52, 0.24), c(0.20, 0.24, 0.42)
    t = liso(-0.10, 0.06, alto)[..., None]; q = liso(0.02, 0.75, alto)[..., None]
    img = (suelo * (1 - t) + horiz * t) * (1 - q) + cenit * q
    img = img * (0.35 + 0.95 * liso(-0.4, 0.8, atras))[..., None]
    sol = np.exp(-(((der - 0.62) / 0.40) ** 2 + ((alto - 0.20) / 0.22) ** 2)) * (atras > 0)
    img = img + sol[..., None] * c(5.0, 2.3, 0.7)
    im = bpy.data.images.new("cielo", W, H, float_buffer=True, alpha=False)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(np.concatenate([img, np.ones((H, W, 1))], -1)[::-1].astype(np.float32).reshape(-1)); im.update()
    w = bpy.data.worlds.new("cielo"); sc.world = w
    try: w.use_nodes = True
    except Exception: pass
    nt = w.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    o = nt.nodes.new("ShaderNodeOutputWorld"); bg = nt.nodes.new("ShaderNodeBackground"); e = nt.nodes.new("ShaderNodeTexEnvironment"); e.image = im
    bg.inputs["Strength"].default_value = fuerza
    nt.links.new(e.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], o.inputs[0])


def mira(ob, desde, hacia, arriba=(0, 1, 0)):
    from mathutils import Matrix
    z = np.asarray(desde, float) - np.asarray(hacia, float); z /= np.linalg.norm(z)
    x = np.cross(arriba, z); x /= np.linalg.norm(x); y = np.cross(z, x)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, desde
    ob.matrix_world = Matrix(M.tolist())


def luz_area(bpy, sc, nombre, desde, hacia, tam, color, fuerza, brillo=True, difusa=True, arriba=(0, 1, 0)):
    l = bpy.data.lights.new(nombre, "AREA"); l.shape = "RECTANGLE"; l.size, l.size_y = tam; l.color = color; l.energy = fuerza
    ob = bpy.data.objects.new(nombre, l); sc.collection.objects.link(ob); mira(ob, desde, hacia, arriba)
    ob.visible_camera = False; ob.visible_glossy = brillo; ob.visible_diffuse = difusa
    return ob


def softbox(bpy, sc, punto, tam, dist, giro, fuerza, color=(1, 0.97, 0.93), nombre="barrido"):
    """Panel que solo se ve en los reflejos. punto: donde de la tapa (mm, en el mapa) debe caer el brillo."""
    Rm = pose_chapa(); x, y = punto
    p = Rm @ (np.array([x, y, -(x * x + y * y) / (2 * R_DOMO)]) * 0.1) + np.array(CHAPA["centro"])
    n = np.array([x / R_DOMO, y / R_DOMO, 1.0]); n = Rm @ (n / np.linalg.norm(n))
    v = np.array([0, 0, D_CAM]) - p; v /= np.linalg.norm(v)
    r = 2 * (n @ v) * n - v
    desde = p + r * dist
    a = math.radians(giro); arr = np.array([math.cos(a), math.sin(a), 0.0])
    return luz_area(bpy, sc, nombre, desde, p, tam, color, fuerza, True, False, arr)


# nombre: tipo, de donde viene (cm), tamano, color, fuerza, se refleja, ilumina
LUCES = dict(
    cielo=dict(tipo="cielo", fuerza=0.45),
    sol=dict(tipo="sol", desde=(0.80, 0.16, -0.58), color=(1.0, 0.58, 0.24), fuerza=11.5),                              # contraluz dorado, bajo
    contra=dict(desde=(-6.0, 4.5, -4.5), tam=(3, 3), color=(1.0, 0.62, 0.30), fuerza=640),                              # orilla de arriba a la izquierda
    brasa=dict(desde=(-3.5, -6.0, -3.0), tam=(3, 3), color=(1.0, 0.28, 0.09), fuerza=500),                              # orilla roja de abajo
    principal=dict(desde=(-5.0, 7.5, 5.0), tam=(3.5, 3.5), color=(1.0, 0.95, 0.88), fuerza=1340, brillo=False),         # la que dibuja el relieve
    relleno=dict(desde=(0.0, 3.0, 11.0), tam=(8, 8), color=(0.92, 0.94, 1.0), fuerza=235, brillo=False),
    lateral=dict(desde=(8.0, -2.5, 4.0), tam=(3, 3), color=(1.0, 0.55, 0.20), fuerza=440),                              # dorado de lado, en los cantos de las letras
    barrido=dict(tipo="softbox", punto=(-4.2, 4.9), tam=(13.0, 1.7), giro=130.0, fuerza=720),                           # la banda de brillo que cruza el esmalte
    barrido2=dict(tipo="softbox", punto=(-0.9, 1.1), tam=(13.0, 0.30), giro=130.0, fuerza=200),
    rebote=dict(desde=(-1.5, -7.0, 4.5), tam=(5, 3), color=(1.0, 0.46, 0.22), fuerza=260),                              # la calle devuelve algo de luz por debajo
    chispazo=dict(tipo="punto", color=(1.0, 0.52, 0.18), fuerza=16.0),
)


def pon_luces(bpy, sc, contacto=None, solo=None):
    """solo: nombre de una sola luz (para mezclarlas despues y afinar sin volver a renderizar)."""
    for n, l in LUCES.items():
        if solo and n != solo: continue
        t = l.get("tipo", "area")
        if t == "cielo": cielo(bpy, sc, l["fuerza"])
        elif t == "sol":
            s = bpy.data.lights.new(n, "SUN"); s.color = l["color"]; s.energy = l["fuerza"]; s.angle = math.radians(2.5)
            o = bpy.data.objects.new(n, s); sc.collection.objects.link(o); mira(o, np.array(l["desde"]) * 10, (0, 0, 0))
        elif t == "area": luz_area(bpy, sc, n, l["desde"], (0, 0, 0), l["tam"], l["color"], l["fuerza"], l.get("brillo", True))
        elif t == "softbox": softbox(bpy, sc, l["punto"], l["tam"], 10.0, l["giro"], l["fuerza"], nombre=n)
        elif t == "punto" and contacto is not None:
            p = bpy.data.lights.new(n, "POINT"); p.color = l["color"]; p.energy = l["fuerza"]; p.shadow_soft_size = 0.10
            o = bpy.data.objects.new(n, p); sc.collection.objects.link(o); o.location = contacto


# ============================================================================================================ chispas
def pon_chispas(bpy):
    """La rafaga del golpe: hilos encendidos que salen del contacto, pavesas, y esquirlas de pintura y de madera."""
    K = np.array(CHOQUE); rng = np.random.default_rng(37)
    V, Q, C = [], [], []
    def hilo(P, r, col):                                            # tubo de radio variable a lo largo de P
        n = 8; base = sum(len(v) for v in V); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        a = np.cross(T, [0.3, 0.2, 1.0]); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(T, a)
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        V.append((P[:, None] + r[:, None, None] * (np.cos(th)[None, :, None] * a[:, None] + np.sin(th)[None, :, None] * b[:, None])).reshape(-1, 3))
        C.append(np.repeat(np.concatenate([col, np.ones((len(col), 1))], 1), n, 0))
        I = np.arange(len(P) - 1)[:, None] * n; j = np.arange(n); j2 = (j + 1) % n
        Q.append((np.stack([I + j, I + n + j, I + n + j2, I + j2], -1) + base).reshape(-1, 4))
    centro = math.radians(-42)
    for k in range(100):
        fuerte = k < 24
        a = centro + rng.normal(0, 0.80 if fuerte else 1.05)
        if abs(a - centro) > 2.2: continue
        el = rng.uniform(-0.25, 0.85)                               # hacia la camara o hacia el fondo
        d = np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
        r0 = rng.uniform(0.05, 0.60) if fuerte else abs(rng.normal(0, 0.80)) + 0.15
        L = rng.uniform(0.28, 1.02) if fuerte else rng.uniform(0.03, 0.24)
        g = rng.uniform(0.05, 0.22)
        t = np.linspace(r0, r0 + L, 14)[:, None]; P = K + rng.normal(0, 0.05, 3) + d * t + np.array([0, -g, 0]) * t * t
        q = np.linspace(0, 1, 14); gr = rng.uniform(0.008, 0.018) if fuerte else rng.uniform(0.004, 0.010)
        r = gr * (0.10 + 0.90 * q ** 0.8) * np.sqrt(np.clip((1 - q) / 0.10, 0, 1)) + 0.0004
        calor = (0.25 + 0.75 * q ** 1.6)[:, None] * np.exp(-0.28 * t)
        col = (np.array([1.0, 0.30, 0.045]) * (1 - calor) + np.array([1.0, 0.72, 0.30]) * calor) * (2.2 + 20 * calor)
        hilo(P, r, col)
    for _ in range(70):                                             # pavesas sueltas, algunas muy cerca de la camara
        a = centro + rng.normal(0, 1.2); q = abs(rng.normal(0, 1.1)) + 0.35; z = rng.uniform(-1.0, 3.4)
        c = K + np.array([math.cos(a) * q, math.sin(a) * q, z]); rr = rng.uniform(0.006, 0.017)
        P = c + np.array([math.cos(a), math.sin(a), 0]) * np.linspace(-1, 1, 7)[:, None] * rr * rng.uniform(1.0, 2.6)
        hilo(P, rr * np.sqrt(np.clip(1 - np.linspace(-1, 1, 7) ** 2, 0, 1)) + 0.0003, np.tile(np.array([1.0, 0.48, 0.12]) * rng.uniform(3, 13), (7, 1)))
    m, nt, out = material(bpy, "candela")
    at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "Col"; em = nt.nodes.new("ShaderNodeEmission"); em.inputs[1].default_value = 1.0
    nt.links.new(at.outputs[0], em.inputs[0]); nt.links.new(em.outputs[0], out.inputs[0])
    obs = [malla(bpy, "candela", np.concatenate(V), [np.concatenate(Q)], [m], color=np.concatenate(C))]
    # esquirlas: laminitas de esmalte (rojas por un lado, lata por el otro) y astillas
    rojo = mat_liso(bpy, "cascara", (0.80, 0.055, 0.025), 0.10, 0.30, 0.8)
    pelada = mat_liso(bpy, "pelada", (0.86, 0.60, 0.36), 0.8, 0.45); astilla = mat_liso(bpy, "astilla", (0.50, 0.24, 0.075), 0.0, 0.55)
    for k in range(40):
        a = centro + rng.normal(0, 0.95); q = abs(rng.normal(0, 0.75)) + 0.30; z = rng.uniform(-0.2, 1.9)
        if k % 5 == 0: a = centro + rng.uniform(-1.35, 1.35); q = rng.uniform(0.55, 1.25); z = rng.uniform(0.2, 1.0)
        c = K + np.array([math.cos(a) * q, math.sin(a) * q, z])
        madera = k % 3 == 2
        if madera: n = 5; w, l = rng.uniform(0.005, 0.013), rng.uniform(0.035, 0.115); F = np.array([[-l, 0], [-l * .2, -w * .8], [l * .6, -w], [l, w * .1], [-l * .4, w * .7]])
        else:                                                       # punta de un lado y mordida del otro, como salta el esmalte
            n = 7; th = (np.arange(n) + rng.uniform(-0.35, 0.35, n)) * 2 * np.pi / n; e = rng.uniform(0.050, 0.078) if k % 5 == 0 else rng.uniform(0.018, 0.042)
            m = e * rng.uniform(0.35, 1.1, n); F = np.stack([np.cos(th) * m * 1.45, np.sin(th) * m * 0.75], 1)
        gz = 0.010 if madera else 0.005
        P = np.concatenate([np.c_[F, np.full(n, gz)], np.c_[F, np.full(n, -gz)]])
        G = giro_eje(rng.normal(0, 1, 3), rng.uniform(0, 6.28))
        if madera: G = giro_eje((0, 0, 1), a + rng.normal(0, 0.45)) @ giro_eje((0, 1, 0), rng.normal(0, 0.5)) @ giro_eje((1, 0, 0), rng.uniform(0, 6.28))     # vuelan mas o menos de punta
        P = P @ G.T + c
        j = np.arange(n); caras = [j[None], (j[::-1] + n)[None], np.stack([j, j + n, (j + 1) % n + n, (j + 1) % n], 1)]
        mats = [astilla] if madera else [rojo, pelada]
        obs.append(malla(bpy, "esquirla%d" % k, P, caras, mats, mat_cara=None if madera else [0, 1] + [1] * n, suave=False))
    return obs


# ============================================================================================================== fondo
def pon_fondo(bpy, sc):
    """El cerro: casitas de bloque apiladas en la ladera al atardecer, a contraluz. Se ve siempre fuera de foco."""
    rng = np.random.default_rng(2003)
    sol = np.array([0.55, 0.16, -0.82]); sol /= np.linalg.norm(sol)
    # neblina dorada segun la distancia, puesta en el material: no hace falta volumen
    def mat(nombre, color, brillo=0.0, neb=1.0):
        m, nt, out = material(bpy, nombre)
        b = nt.nodes.new("ShaderNodeBsdfPrincipled"); b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = 0.7
        if brillo:
            b.inputs["Emission Color"].default_value = (*color, 1); b.inputs["Emission Strength"].default_value = brillo
        cam = nt.nodes.new("ShaderNodeCameraData"); f = nt.nodes.new("ShaderNodeMath"); f.operation = "MULTIPLY"; f.inputs[1].default_value = -1 / 150.0 * neb
        ex = nt.nodes.new("ShaderNodeMath"); ex.operation = "EXPONENT"; inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
        em = nt.nodes.new("ShaderNodeEmission"); em.inputs[0].default_value = (1.0, 0.24, 0.055, 1); em.inputs[1].default_value = 0.34
        mx = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(cam.outputs["View Distance"], f.inputs[0]); nt.links.new(f.outputs[0], ex.inputs[0]); nt.links.new(ex.outputs[0], inv.inputs[1])
        nt.links.new(inv.outputs[0], mx.inputs[0]); nt.links.new(b.outputs[0], mx.inputs[1]); nt.links.new(em.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs[0])
        return m
    paredes = [mat("p%d" % i, c) for i, c in enumerate([(0.46, 0.16, 0.07), (0.52, 0.20, 0.09), (0.38, 0.12, 0.06), (0.30, 0.25, 0.20), (0.10, 0.34, 0.34), (0.55, 0.34, 0.08), (0.48, 0.18, 0.20), (0.50, 0.44, 0.34)])]
    luz = [mat("v%d" % i, c, b, 0.25) for i, (c, b) in enumerate([((1.0, 0.50, 0.14), 4.0), ((1.0, 0.60, 0.20), 9.0), ((1.0, 0.72, 0.34), 19.0), ((0.80, 0.90, 1.0), 6.0)])]
    techo = mat("techo", (0.42, 0.36, 0.32)); tierra = mat("tierra", (0.10, 0.07, 0.035)); cerro = mat("cerro", (0.05, 0.06, 0.05))
    # dos laderas: la de la izquierda baja hacia el centro, la de la derecha queda mas cerca
    def alto(x, d):
        a = 30 * np.exp(-((x + 46) / 26.0) ** 2) * liso(16, 66, d) + 27 * np.exp(-((x - 44) / 24.0) ** 2) * liso(14, 58, d)
        return a - 14 + 0.05 * d
    cajas = {i: [] for i in range(len(paredes))}; techos = []; focos = {0: [], 1: [], 2: [], 3: []}
    def caja(x, y, z, w, h, l):                                     # frente mirando a la camara (+Z)
        return np.array([[x - w, y, z], [x + w, y, z], [x + w, y + h, z], [x - w, y + h, z], [x - w, y, z - l], [x + w, y, z - l], [x + w, y + h, z - l], [x - w, y + h, z - l]])
    for d in np.arange(20, 110, 3.6):
        for x in np.arange(-0.62 * d - 12, 0.62 * d + 12, 4.6):
            xx = x + rng.normal(0, 0.7); dd = d + rng.normal(0, 0.8); y = float(alto(xx, dd))
            if y < -9 + 0.05 * dd or rng.random() < 0.10: continue
            w = rng.uniform(1.6, 2.5); h = rng.choice([2.8, 5.2, 5.4, 7.6]) + rng.uniform(0, 0.6)
            V = caja(xx, y - 3, -dd, w, h + 3, 4.0); cajas[int(rng.choice(len(paredes), p=[.24, .2, .16, .13, .07, .08, .06, .06]))].append(V)
            techos.append(caja(xx, y + h, -dd + 0.3, w + 0.25, 0.16, 4.5))
            for piso in range(int(h // 2.6)):
                for c in (-0.5, 0.5):
                    if rng.random() < 0.27:
                        k = int(rng.choice(4, p=[.40, .32, .18, .10])); cx = xx + c * w; cy = y + 0.9 + piso * 2.6
                        focos[k].append(np.array([[cx - .34, cy, -dd + .05], [cx + .34, cy, -dd + .05], [cx + .34, cy + .8, -dd + .05], [cx - .34, cy + .8, -dd + .05]]))
    C6 = np.array([[0, 1, 2, 3], [5, 4, 7, 6], [4, 0, 3, 7], [1, 5, 6, 2], [3, 2, 6, 7], [4, 5, 1, 0]])
    def junta(lista, caras, m, nombre):
        if lista: malla(bpy, nombre, np.concatenate(lista), [(np.arange(len(lista))[:, None, None] * len(lista[0]) + caras[None]).reshape(-1, 4)], [m], suave=False)
    for i, l in cajas.items(): junta(l, C6, paredes[i], "casas%d" % i)
    junta(techos, C6, techo, "techos")
    for i, l in focos.items(): junta(l, np.array([[0, 1, 2, 3]]), luz[i], "ventanas%d" % i)
    gx, gd = np.meshgrid(np.linspace(-150, 150, 160), np.linspace(8, 190, 120)); n, k = gx.shape
    V = np.stack([gx, alto(gx, gd) - 0.4, -gd], -1).reshape(-1, 3); i = np.arange(n - 1)[:, None] * k; j = np.arange(k - 1)
    malla(bpy, "tierra", V, [np.stack([i + j, i + j + 1, i + k + j + 1, i + k + j], -1).reshape(-1, 4)], [tierra])
    # la montana grande al fondo
    x = np.linspace(-700, 700, 260); r = np.random.default_rng(4); y = 92 + 16 * np.sin(x / 130 + 0.6) + 9 * np.sin(x / 47) + sum(3.5 / o * np.sin(x / (21 / o) + r.uniform(0, 6)) for o in (1, 2, 3))
    V = np.concatenate([np.stack([x, y, np.full_like(x, -640)], 1), np.stack([x, np.full_like(x, -60), np.full_like(x, -640)], 1)]); j = np.arange(259)
    malla(bpy, "cerro", V, [np.stack([j + 260, j + 261, j + 1, j], -1)], [cerro])
    w = bpy.data.worlds.new("tarde"); sc.world = w
    try: w.use_nodes = True
    except Exception: pass
    nt = w.node_tree; bg = [n for n in nt.nodes if n.type == "BACKGROUND"][0]; bg.inputs[0].default_value = (0.42, 0.20, 0.20, 1); bg.inputs[1].default_value = 0.24
    s = bpy.data.lights.new("sol", "SUN"); s.color = (1.0, 0.50, 0.18); s.energy = 8.0; s.angle = math.radians(1.5)
    o = bpy.data.objects.new("sol", s); sc.collection.objects.link(o); mira(o, sol * 10, (0, 0, 0))
    cd = bpy.data.cameras.new("cam"); ob = bpy.data.objects.new("cam", cd); sc.collection.objects.link(ob)
    cd.angle = math.radians(56); cd.clip_end = 2000; mira(ob, (0, 9, 6), (0, 12.5, -60)); sc.camera = ob


def saca(bpy, sc, nombre):
    """Renderiza y guarda <nombre>.npy (RGBA lineal premultiplicado, fila 0 arriba)."""
    t = time.time(); f = ruta(nombre + ".exr"); sc.render.filepath = f
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(f, check_existing=False); w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im); os.remove(f)
    a = a.reshape(h, w, 4)[::-1]
    np.save(ruta(nombre + ".npy"), a.astype(np.float16)); print("%s: %d px, %.0f s" % (nombre, w, time.time() - t), flush=True)
    return a


def ruta(n):
    os.makedirs(TRABAJO, exist_ok=True)
    return os.path.join(TRABAJO, n)


def giro(bpy, sc, cuadros=24, lado=256):
    """La misma chapa dando una vuelta completa sobre un eje casi horizontal: cara con la marca, canto, y la lata con su empaque."""
    from mathutils import Matrix
    CHAPA["centro"] = (0.0, 0.0, 0.0)
    pon_camara(bpy, sc, 1.86)
    eje = (math.cos(math.radians(9)), math.sin(math.radians(9)), 0)
    base = giro_eje((0, 0, 1), math.radians(7))
    vacio, _ = pon_chapa(bpy); pon_luces(bpy, sc)
    for n, f in dict(lateral=0.45, rebote=0.45, relleno=2.4).items(): bpy.data.lights[n].energy *= f     # el empaque tiene que verse crema
    sc.render.resolution_x = sc.render.resolution_y = lado
    tira = []
    for k in range(cuadros):
        R = giro_eje(eje, -2 * math.pi * k / cuadros) @ base
        c = R @ np.array([0, 0, -0.24])                             # gira sobre su centro, no sobre la tapa
        vacio.matrix_world = Matrix.Translation((-c).tolist()) @ Matrix(R.tolist()).to_4x4()
        tira.append(saca(bpy, sc, "cuadro"))
    os.remove(ruta("cuadro.npy"))
    np.save(ruta("giro.npy"), np.stack(tira).astype(np.float16))


def chica(bpy, sc, lado=512):
    """La chapa para la pestana del navegador: casi de frente, con la marca grande y nada de letra menuda."""
    CHAPA.update(centro=(0.0, 0.0, 0.0), inclina=13.0, giro=6.0)
    pon_camara(bpy, sc, 1.80); pon_chapa(bpy, "chica"); pon_luces(bpy, sc)
    sc.render.resolution_x = sc.render.resolution_y = lado; saca(bpy, sc, "chica")


def main():
    global TRABAJO
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capas", nargs="*")
    ap.add_argument("--trabajo", default=TRABAJO)
    ap.add_argument("--mapa", type=int, default=3072)
    ap.add_argument("--lado", type=int, default=1280, help="lado del lienzo con margen")
    ap.add_argument("--muestras", type=int, default=224)
    ap.add_argument("--hilos", type=int, default=2)
    a = ap.parse_args()
    TRABAJO = os.path.abspath(a.trabajo)
    quiero = lambda c: not a.capas or c in a.capas
    if quiero("esmalte"): guarda_esmalte(a.mapa)
    if quiero("madera"): guarda_madera()
    if quiero("fondo"):
        bpy, sc = arranca(640, 96, a.hilos)
        pon_fondo(bpy, sc); saca(bpy, sc, "fondo")
    if any(quiero(c) for c in ("chapa", "palo", "palo_corto", "chispas")) or "todo" in a.capas:
        bpy, sc = arranca(a.lado, a.muestras, a.hilos)
        q, d, toca = eje_palo(borde_en_mundo())
        np.save(ruta("toma.npy"), np.array([CHOQUE[0], CHOQUE[1]]) / MEDIO)     # arma.py necesita saber donde fue el golpe
        print("el palo pasa por", np.round(q, 2), "y toca la chapa en", np.round(toca, 2), flush=True)
        cam = pon_camara(bpy, sc, MEDIO * MARGEN, 0.010, D_CAM - 0.1)
        _, ch = pon_chapa(bpy); pa = pon_palo(bpy, q, d)
        pon_luces(bpy, sc, CHOQUE)
        if "todo" in a.capas: saca(bpy, sc, "todo")
        if quiero("chapa"):
            pa.visible_camera = False; saca(bpy, sc, "chapa"); pa.visible_camera = True
        for o in ch: o.visible_camera = False
        sc.cycles.samples = max(32, a.muestras // 2)                # la madera es mate: con la mitad sobra
        if quiero("palo"): saca(bpy, sc, "palo")
        if quiero("palo_corto"):                                    # el palo entero, para el emblema suelto
            pa.hide_render = True; corto = pon_palo(bpy, q, d, CORTO)
            cam.data.angle = 2 * math.atan(MEDIO * MARGEN_EMBLEMA / D_CAM); saca(bpy, sc, "palo_corto")
            cam.data.angle = 2 * math.atan(MEDIO * MARGEN / D_CAM); bpy.data.objects.remove(corto); pa.hide_render = False
        for o in ch: o.visible_camera = True
        if quiero("chispas"):
            pon_chispas(bpy)
            for o in ch + [pa]: o.is_holdout = True
            sc.cycles.use_denoising = False; sc.cycles.samples = 160; sc.cycles.use_adaptive_sampling = False
            cam.data.dof.aperture_fstop /= 4.5                      # las que vienen hacia la camara salen de foco
            saca(bpy, sc, "chispas")
    toma = dict(CHAPA)
    if quiero("giro"):
        bpy, sc = arranca(256, max(48, a.muestras // 2), a.hilos)
        giro(bpy, sc); CHAPA.update(toma)
    if quiero("chica"):
        guarda_esmalte(min(2048, a.mapa), "chica")
        bpy, sc = arranca(512, a.muestras, a.hilos)
        chica(bpy, sc); CHAPA.update(toma)


if __name__ == "__main__":
    main()
