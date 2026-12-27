"""Saca de una captura de Carnegie Mellon (toma 124_07, swing de beisbol) lo que
pasa del contacto en adelante: el peso que se va a la pierna de adelante, el cuerpo que
termina derecho y se devuelve, la mano de arriba que suelta, el palo que baja por
delante en una sola mano y la otra que lo vuelve a agarrar.

Los BVH no van en este repositorio. Uso:
    python3 recoge.py CARPETA_DE_CMU_MOCAP salida.ts

Mismo marco y mismas columnas que los swings (ver export.py): +X hacia el pitcher,
+Y arriba, +Z hacia el plato, bateador derecho.
"""
import sys, os, base64
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, '..', 'gente'))
BASE, OUT = sys.argv[1].rstrip('/'), sys.argv[2]
import export as gente  # noqa: E402
from bvh import huesos  # noqa: E402

TOMA = '124_07'
Q = 8192
FPS = 40
# nombre, desde el contacto, hasta que vuelve a estar armado
TRAMOS = [('a', 2.86, 5.90), ('b', 8.50, 10.72)]
# Cuando esta en guardia: de ahi salen el rumbo, el sitio y como lleva el palo.
GUARDIA = (6.7, 7.8)
HANDS = 0.0475  # del centro de la mano izquierda al medio de las dos
ORDEN = ['hip', 'pel', 'tor', 'cab', 'homL', 'homR', 'mid', 'rodL', 'rodR', 'pieL', 'girL', 'pieR', 'girR', 'codL', 'codR', 'manL', 'manR', 'munR', 'pal', 'dir', 'dos']


def unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def suave(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


dt, P, R = huesos('%s/data/124/%s.bvh' % (BASE, TOMA))
fs = 1 / dt
n = len(P['Hips'])
g = slice(int(GUARDIA[0] * fs), int(GUARDIA[1] * fs))
t = np.arange(n) * dt

# Del marco de la sala al del bateador: el pitcher estaba hacia +Z y el plato hacia -X.
A = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
L, D = P['LeftHand'] @ A.T, P['RightHand'] @ A.T
sep = np.linalg.norm(D - L, axis=1)
# El palo en la mano izquierda: en guardia va de una mano a la otra.
eje = unit(np.einsum('nji,nj->ni', A @ R['LeftHand'], unit(D - L))[g].mean(0))
con_izq = np.einsum('nij,j->ni', A @ R['LeftHand'], eje)
con_dos = unit(D - L)
# Con las dos manos manda la linea entre ellas; cuando la de arriba suelta, la muneca.
dos = 1 - suave((gente.low(sep, fs, 8) - 0.27) / 0.12)
pal_dir = unit(gente.low(unit(con_izq * 0.6 + con_dos * 0.4 * dos[:, None]), fs, 7))

lineas = []
for nombre, t0, t1 in TRAMOS:
    # La funcion de la gente acomoda pies, giros y escala; aqui se le cambia el rumbo.
    keys, tab, cuerpo, extra, info = gente.saca('para_' + nombre, TOMA, t0, t1, FPS, 7, 'quieto')
    # `saca` puso de frente la pelvis de este tramo: se le devuelve su rumbo.
    a = max(0, int(t0 * fs))
    b = min(n, int(t1 * fs))
    H = R['Hips'] @ np.linalg.inv(R['Hips'][0])
    f = H[a:b, :, 2]
    puso = np.arctan2(np.median(f[:, 0]), np.median(f[:, 2]))
    giro = puso + np.pi / 2
    c, s = np.cos(giro), np.sin(giro)
    Y = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    qy = np.array([0, np.sin(giro / 2), 0, np.cos(giro / 2)])

    def porq(q):
        x, y, z, w = q.T
        X, YY, Z, W = qy
        return np.stack([W * x + X * w + YY * z - Z * y, W * y - X * z + YY * w + Z * x, W * z + X * y - YY * x + Z * w, W * w - X * x - YY * y - Z * z], 1)

    for k in ('hip', 'mid', 'rodL', 'rodR', 'pieL', 'pieR', 'codL', 'codR', 'munR', 'munL'):
        tab[k] = tab[k] @ Y.T
    for k in ('pel', 'tor', 'cab', 'manL', 'manR'):
        tab[k] = porq(tab[k])
        for i in range(1, len(tab[k])):
            if tab[k][i] @ tab[k][i - 1] < 0:
                tab[k][i] = -tab[k][i]
    for k in ('girL', 'girR'):
        tab[k][:, 0] = tab[k][:, 0] + giro
        tab[k][:, 0] -= np.round(np.median(tab[k][:, 0]) / (2 * np.pi)) * 2 * np.pi
    # Origen: el medio de los pies cuando ya esta parado otra vez.
    fin = slice(int(len(keys) * 0.8), len(keys))
    o = (np.median(tab['pieL'][fin], 0) + np.median(tab['pieR'][fin], 0)) / 2
    o[1] = 0
    for k in ('hip', 'mid', 'pieL', 'pieR'):
        tab[k] = tab[k] - o
    # Con la pierna casi estirada no se sabe hacia donde dobla la rodilla y el dato brinca:
    # ahi se sigue derecho del ultimo bueno al proximo.
    for k in ('rodL', 'rodR'):
        x, y, z, w = tab['pel'].T
        frente = np.stack([2 * (x * z + w * y), np.zeros(len(x)), 1 - 2 * (x * x + y * y)], 1)
        bueno = (tab[k] * unit(frente)).sum(1) > 0.35
        if not bueno.all():
            i = np.arange(len(bueno))
            tab[k] = unit(np.stack([np.interp(i, i[bueno], tab[k][bueno, c]) for c in range(3)], 1))
            print(nombre, k, 'rodilla sin rumbo en', int((~bueno).sum()), 'cuadros')
    # El palo, en los mismos instantes.
    tt = t0 + keys
    en = lambda v: np.stack([np.interp(tt, t, v[:, i]) for i in range(v.shape[1])], 1)
    tab['dir'] = unit(en(pal_dir))
    tab['dos'] = np.interp(tt, t, dos)[:, None]
    # Muneca izquierda en su sitio: hombro izquierdo mas lo que dice la captura.
    from scipy.spatial.transform import Rotation as Rot
    medio = Rot.from_quat(tab['tor']).apply(np.tile([cuerpo[0], 0, 0], (len(keys), 1)) + (tab['homL'] - tab['homR']) / 2)
    mun = tab['mid'] + medio + tab['munL'] * cuerpo[2]
    dedos = Rot.from_quat(tab['manL']).apply(np.tile([1.0, 0, 0], (len(keys), 1)))
    tab['pal'] = mun + dedos * 0.085 + tab['dir'] * HANDS
    M = np.concatenate([tab[k] for k in ORDEN], 1)
    assert M.shape[1] == 66 and np.isfinite(M).all() and np.abs(M).max() < 3.99, (M.shape, np.abs(M).max())
    I = np.round(M * Q).astype('<i2')
    d = np.concatenate([I[:1], np.diff(I.astype(np.int32), axis=0).astype('<i2')], 0).T
    b64 = lambda v: base64.b64encode(v.tobytes()).decode()
    lineas.append("  %s: {\n    t: '%s',\n    d: '%s',\n  }," % (nombre, b64(np.round(keys * 10000).astype('<i2')), b64(d)))
    np.set_printoptions(precision=2, suppress=True, linewidth=170)
    print(nombre, info)
    for i in range(0, len(keys), 6):
        q = tab['pel'][i]
        yaw = np.degrees(np.arctan2(2 * (q[0] * q[2] + q[1] * q[3]), 1 - 2 * (q[0] ** 2 + q[1] ** 2)))
        print('%.2f cad %4.0f' % (keys[i], yaw), 'pal', tab['pal'][i], 'dir', tab['dir'][i], 'dos %.2f' % tab['dos'][i, 0], 'pies', tab['pieL'][i], tab['pieR'][i], 'gir', np.degrees(tab['girL'][i, 0]).round(), np.degrees(tab['girR'][i, 0]).round())
cab = open(os.path.join(AQUI, 'recoge_cabecera.txt')).read()
open(OUT, 'w').write(cab + '\nexport const RECOGE_CRUDO: Record<string, { t: string; d: string }> = {\n' + '\n'.join(lineas) + '\n};\n')
print('bytes', os.path.getsize(OUT))
