"""Los lanzamientos propios (de video, ver tools/chars) en el mismo formato que los de los
profesionales. Se respeta la forma cuadro a cuadro. Solo se aprieta el reloj desde que pisa
hasta que suelta: en el video lanza suave y en el juego la chapa sale con todo.

    python3 propio.py crudo.json salida.ts
"""
import base64
import json
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, filtfilt

ENTRA, SALE = sys.argv[1:3]
R = json.load(open(ENTRA))
s = R['s']
Q = 4096
COL = dict(hip=(0, 3), pel=(3, 7), tor=(7, 11), cab=(11, 15), homL=(15, 18), homR=(18, 21), mid=(21, 24), rodL=(24, 27), rodR=(27, 30),
           pieL=(30, 33), girL=(33, 36), pieR=(36, 39), girR=(39, 42), codL=(42, 45), codR=(45, 48), manL=(48, 52), manR=(52, 56), munR=(56, 59), munL=(59, 62))
GIROS = ('pel', 'tor', 'cab', 'manL', 'manR')
RUMBOS = ('rodL', 'rodR', 'codL', 'codR')
# Cuanto dura cada tramo en el juego: hasta la rodilla arriba, hasta pisar y hasta soltar.
TRAMOS = {'pitch_yo_a': dict(ini=0.50, dur=(0.40, 0.42, 0.235)), 'pitch_yo_b': dict(ini=0.96, dur=(0.36, 0.32, 0.225))}


def tiempos(t0, t1):
    a = np.arange(t0, -0.36 - 1e-6, 1 / 36)
    b = np.arange(-0.36, 0.12 - 1e-6, 1 / 120)
    c = np.arange(0.12, t1 + 1e-6, 1 / 60)
    return np.concatenate([a, b, c])


def pie_continuo(g):
    """Cuando el talon pasa de la vertical el giro no se voltea: el angulo sigue de largo."""
    g = g.copy()
    for i in range(1, len(g)):
        y, p, r = g[i]
        mejor = None
        for a, b, c in ((y, p, r), (y + np.pi, np.pi - p, r + np.pi)):
            a += 2 * np.pi * np.round((g[i - 1, 0] - a) / (2 * np.pi))
            b += 2 * np.pi * np.round((g[i - 1, 1] - b) / (2 * np.pi))
            c += 2 * np.pi * np.round((g[i - 1, 2] - c) / (2 * np.pi))
            d = abs(a - g[i - 1, 0]) + abs(b - g[i - 1, 1]) + abs(c - g[i - 1, 2])
            if mejor is None or d < mejor[0]:
                mejor = (d, a, b, c)
        g[i] = mejor[1:]
    g[:, 0] -= 2 * np.pi * np.round(np.median(g[:, 0]) / (2 * np.pi))
    return g


filas = []
for n in ('pitch_yo_a', 'pitch_yo_b'):
    c = R['clips'][n]
    ev = c['meta']['events']
    F = np.array(c['filas'])
    t, X = F[:, 0], F[:, 1:].copy()
    for a, b in ((33, 36), (39, 42)):
        X[:, a:b] = pie_continuo(X[:, a:b])
    # El origen es la bola del pie de apoyo.
    x0, z0 = X[0, 36], X[0, 38]
    for k in ('hip', 'mid', 'pieL', 'pieR'):
        X[:, COL[k][0]] -= x0
        X[:, COL[k][0] + 2] -= z0
    for k in GIROS:
        a, b = COL[k]
        for i in range(1, len(X)):
            if X[i, a:b] @ X[i - 1, a:b] < 0:
                X[i, a:b] *= -1
    # Reloj del juego -> segundo del video. Pasa por cada momento sin frenar en seco.
    T = TRAMOS[n]
    d0, d1, d2 = T['dur']
    pisa, pico, ini = -d2, -d2 - d1, -d2 - d1 - d0
    v0 = ev['t_set'] if n.endswith('a') else T['ini'] - 0.16
    v1 = ev['t_end_follow']
    sigue = v1 - ev['t_release']
    nudos = [(ini - (T['ini'] - v0), v0), (ini, T['ini']), (pico, ev['t_leg_peak']), (pisa, ev['t_foot_plant']), (0, ev['t_release']),
             (0.09, ev['t_release'] + 0.165), (0.09 + (sigue - 0.165) * 0.92, v1)]
    x, y = np.array(nudos).T
    reloj = PchipInterpolator(x, y)
    keys = tiempos(x[0], x[-1])
    tv = reloj(keys)
    tab = np.stack([np.interp(tv, t, X[:, k]) for k in range(X.shape[1])], 1)
    for k in GIROS + RUMBOS:
        a, b = COL[k]
        tab[:, a:b] /= np.linalg.norm(tab[:, a:b], axis=1, keepdims=True)
    e = [round(float(v), 4) for v in (keys[0], ini, pico, pisa, 0.0, keys[-1])]
    cuerpo = [round(R['reposo']['hombros'] / s, 4), round(sum(R['arm']) / s, 4), round(sum(R['arm']) / s, 4)]
    assert np.isfinite(tab).all() and np.abs(tab).max() < 7.99
    I = np.round(tab * Q).astype('<i2')
    d = np.concatenate([I[:1], np.diff(I.astype(np.int32), axis=0).astype('<i2')], 0).T
    i0 = int(np.argmin(np.abs(keys)))
    m = tab[i0, 56:59]
    v = np.gradient(tab[:, 21:24] + tab[:, 56:59] * cuerpo[1], keys, axis=0)
    print(n, 'momentos', e, 'cuerpo', cuerpo, 'filas', len(keys), 'brazo al soltar %.0f grados' % np.degrees(np.arctan2(m[1], np.hypot(m[0], m[2]))),
          'mano %.1f m/s' % np.linalg.norm(v, axis=1).max())
    filas.append("  {\n    e: %s,\n    c: %s,\n    t: '%s',\n    d: '%s',\n  }," % (e, cuerpo, base64.b64encode(np.round(keys * 10000).astype('<i2').tobytes()).decode(), base64.b64encode(d.astype('<i2').tobytes()).decode()))
open(SALE, 'w').write("""// Dos lanzamientos propios, sacados de video con tools/chars. No son datos de terceros.
// Se genera con tools/pitcheo/propio.py. No editar a mano.

/**
 * e: arranca la toma, sale la pierna, rodilla arriba, pisa, suelta, termina.
 * c: medio ancho de hombros, brazo derecho y brazo izquierdo, en metros.
 */
export const PROPIO_CRUDO: { e: number[]; c: number[]; t: string; d: string }[] = [
""" + '\n'.join(filas) + "\n];\n")
