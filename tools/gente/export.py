"""Convierte capturas de la base de Carnegie Mellon (mocap.cs.cmu.edu, uso libre)
en las tablas compactas que mueven a la banca, a los que fildean y las reacciones.

Los BVH no van en este repositorio. Uso:
    git clone https://github.com/una-dinosauria/cmu-mocap
    python3 export.py CARPETA_DE_ESE_REPO salida.ts

Marco del modelo: +Z al frente, +Y arriba, +X a la izquierda de la persona.
Origen: entre los dos pies al empezar la toma. Mismas columnas que el pitcheo.
"""
import sys, os, base64
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh import huesos

BASE = sys.argv[1].rstrip('/')
OUT = sys.argv[2]
HIP = 0.93
Q = 4096

# nombre, toma, desde, hasta, cuadros por segundo, corte del filtro
# modo: quieto (la raiz no se va), corre (en el sitio, un ciclo que cierra)
TOMAS = [
    ('para_a', '137_28', 14.9, 25.2, 15, 5, 'quieto'),
    ('para_b', '137_41', 28.2, 43.0, 15, 5, 'quieto'),
    ('para_c', '137_19', 14.1, 21.4, 15, 5, 'quieto'),
    ('sienta_a', '13_04', 3.9, 7.9, 15, 5, 'quieto'),
    ('sienta_b', '14_30', 14.4, 20.1, 15, 5, 'quieto'),
    ('sienta_c', '13_05', 29.8, 36.4, 15, 5, 'quieto'),
    ('toma_a', '13_09', 0.1, 9.0, 20, 6, 'quieto'),
    ('listo_a', '139_03', 2.2, 8.1, 15, 5, 'quieto'),
    ('listo_b', '140_06', 8.0, 17.8, 15, 5, 'quieto'),
    ('feliz_a', '79_69', 0.8, 5.9, 30, 10, 'quieto'),
    ('feliz_b', '34_02', 0.0, 3.3, 30, 10, 'quieto'),
    ('feliz_c', '14_17', 0.2, 3.1, 30, 10, 'quieto'),
    ('salta_a', '13_39', 0.25, 2.8, 30, 12, 'quieto'),
    ('risa_a', '79_70', 0.8, 5.5, 30, 10, 'quieto'),
    ('risa_b', '14_17', 3.1, 7.0, 30, 10, 'quieto'),
    ('burla_a', '13_15', 5.0, 8.8, 30, 10, 'quieto'),
    ('triste_a', '79_71', 0.8, 8.2, 20, 7, 'quieto'),
    ('reclama_a', '19_10', 0.1, 4.1, 30, 10, 'quieto'),
    ('reclama_b', '18_10', 0.8, 3.8, 30, 10, 'quieto'),
    ('hombros_a', '141_21', 0.35, 1.7, 30, 10, 'quieto'),
    ('baila_a', '141_12', 0.6, 4.4, 30, 10, 'quieto'),
    ('baila_b', '143_35', 0.7, 10.4, 24, 8, 'quieto'),
    ('corre_a', '09_01', None, None, 60, 14, 'corre'),
    ('corre_b', '16_35', None, None, 60, 14, 'corre'),
]


def unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def low(a, fs, fc):
    b, c = butter(2, fc / (fs / 2))
    return filtfilt(b, c, a, axis=0, padlen=min(len(a) - 1, 90))


def quat(R):
    q = Rot.from_matrix(R).as_quat()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return q


def ry(a):
    c, s = np.cos(a), np.sin(a)
    o = np.zeros_like(c)
    return np.moveaxis(np.array([[c, o, s], [o, o + 1, o], [-s, o, c]]), 2, 0)


def pole(H, A, M, fs, fc):
    d = unit(A - H)
    v = M - H
    v = v - (v * d).sum(-1, keepdims=True) * d
    return unit(low(v, fs, fc) * 0.35 + v)


def tramos(m, n):
    """Corridas seguidas de verdadero con al menos n cuadros."""
    out, i = [], 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            if j - i + 1 >= n:
                out.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    return out


def saca(nombre, toma, t0, t1, fps, fc, modo):
    dt, P, R = huesos('%s/data/%03d/%s.bvh' % (BASE, int(toma.split('_')[0]), toma))
    fs = 1 / dt
    n = len(P['Hips'])
    rel = {j: R[j] @ np.linalg.inv(R[j][0]) for j in R}
    P = {j: p.copy() for j, p in P.items()}
    # Fuera la T: el primer cuadro repite al segundo.
    for d in (P, rel):
        for j in d:
            d[j][0] = d[j][1]
    muslo = np.median(np.linalg.norm(P['LeftUpLeg'] - P['LeftLeg'], axis=1))
    canilla = np.median(np.linalg.norm(P['LeftLeg'] - P['LeftFoot'], axis=1))
    piso = {s: np.percentile(P[s + 'ToeBase'][:, 1], 4) for s in ('Left', 'Right')}
    tob = np.median([np.percentile(P[s + 'Foot'][:, 1], 8) - piso[s] for s in piso]) + 0.02
    k = HIP / (muslo + canilla + tob)

    a = 0 if t0 is None else max(0, int(t0 * fs))
    b = n if t1 is None else min(n, int(t1 * fs))
    # Rumbo: de frente al empezar (o hacia donde corre).
    if modo == 'corre':
        v = P['Hips'][b - 1] - P['Hips'][a]
        yaw = np.arctan2(v[0], v[2])
    else:
        f = rel['Hips'][:, :, 2]
        m = slice(a, min(b, a + int(0.5 * fs))) if nombre[:4] not in ('para', 'sien', 'list', 'toma') else slice(a, b)
        yaw = np.arctan2(np.median(f[m, 0]), np.median(f[m, 2]))
    Y = ry(np.full(n, -yaw))
    P = {j: np.einsum('nij,nj->ni', Y, p) for j, p in P.items()}
    G = {j: Y @ r for j, r in rel.items()}

    # Pies: bola, altura sobre el piso, giro, talon y borde.
    pies = {}
    for s in ('Left', 'Right'):
        ball = P[s + 'ToeBase'].copy()
        ball[:, 1] -= piso[s]
        F = G[s + 'Foot']
        yw = np.unwrap(np.arctan2(F[:, 0, 2], F[:, 2, 2]))
        pit = np.arcsin(np.clip(-F[:, 1, 2], -1, 1))
        rol = np.arcsin(np.clip(F[:, 1, 0], -1, 1))
        v = np.linalg.norm(np.gradient(low(ball, fs, 10)[:, [0, 2]], dt, axis=0), axis=1)
        plano = (v < 0.12) & (ball[:, 1] < 0.03) & (P[s + 'Foot'][:, 1] - piso[s] < tob + 0.012)
        if plano.sum() > 8:
            pit = pit - np.median(pit[plano])
            rol = rol - np.median(rol[plano])
        pies[s] = dict(ball=ball, yaw=yw, pit=pit, rol=rol, v=v)

    cad = (P['LeftUpLeg'] + P['RightUpLeg']) / 2
    if modo == 'corre':
        # Un ciclo completo: de un apoyo del pie izquierdo al siguiente, en el sitio.
        z = low(P['LeftToeBase'][:, 2] - cad[:, 2], fs, 8)
        mx = [i for i in range(2, n - 2) if z[i] > z[i - 1] and z[i] >= z[i + 1] and z[i] > 0.6 * z.max()]
        mejor = None
        for i in mx:
            for j in mx:
                if 0.45 * fs < j - i < 0.95 * fs:
                    e = sum(np.linalg.norm((P[q][i] - cad[i]) - (P[q][j] - cad[j])) for q in ('LeftFoot', 'RightFoot', 'LeftHand', 'RightHand', 'Head'))
                    if mejor is None or e < mejor[0]:
                        mejor = (e, i, j)
        if mejor is None:
            # Media zancada no alcanza: se busca el par de cuadros que mas se parecen.
            for i in range(0, n - int(0.5 * fs)):
                for j in range(i + int(0.5 * fs), min(n, i + int(0.95 * fs))):
                    e = sum(np.linalg.norm((P[q][i] - cad[i]) - (P[q][j] - cad[j])) for q in ('LeftFoot', 'RightFoot', 'LeftHand', 'RightHand', 'Head'))
                    if mejor is None or e < mejor[0]:
                        mejor = (e, i, j)
        a, b = mejor[1], mejor[2] + 1
        vel = (cad[b - 1] - cad[a]) / ((b - 1 - a) * dt)
        linea = cad[a][None] + vel[None] * (np.arange(n) - a)[:, None] * dt
        # El centro del vaiven, no el primer cuadro.
        linea = linea + np.mean(cad[a:b] - linea[a:b], axis=0)
        o = linea.copy()
        o[:, 1] = 0
    else:
        q = slice(a, min(b, a + max(2, int(0.15 * fs))))
        c0 = (np.median(pies['Left']['ball'][q], axis=0) + np.median(pies['Right']['ball'][q], axis=0)) / 2
        o = np.tile([c0[0], 0, c0[2]], (n, 1))

    # Un pie apoyado no patina.
    for s in ('Left', 'Right'):
        d = pies[s]
        ball = d['ball'].copy()
        y = np.where(ball[:, 1] < 0.012, 0, ball[:, 1] - 0.012 * np.exp(-(ball[:, 1] - 0.012) / 0.03))
        ball[:, 1] = low(np.maximum(0, y), fs, min(fc * 1.4, 14)).clip(0)
        if modo != 'corre':
            fijo = (d['v'] < 0.22) & (d['ball'][:, 1] < 0.022)
            pos = ball[:, [0, 2]].copy()
            for i, j in tramos(fijo, int(0.12 * fs)):
                pos[i:j] = np.median(ball[i:j][:, [0, 2]], axis=0)
                d['yaw'][i:j] = np.median(d['yaw'][i:j])
            ball[:, [0, 2]] = low(pos, fs, 9)
            d['yaw'] = low(d['yaw'], fs, 9)
        else:
            ball[:, [0, 2]] = low(ball[:, [0, 2]], fs, fc)
        d['ball'] = ball - o

    L = {s: np.median(np.linalg.norm(P[s + 'Arm'] - P[s + 'ForeArm'], axis=1)) + np.median(np.linalg.norm(P[s + 'ForeArm'] - P[s + 'Hand'], axis=1)) for s in ('Left', 'Right')}
    # La escapula: cuanto se corre el hombro dentro del pecho respecto a tener el brazo guindando.
    esc = {}
    for s in ('Left', 'Right'):
        x = np.einsum('nji,nj->ni', G['Spine1'], P[s + 'Arm'] - P['Spine1'])
        d = unit(P[s + 'ForeArm'] - P[s + 'Arm'])
        gu = d[:, 1] < -0.86
        base = np.median(x[gu], axis=0) if gu.sum() > 20 else x[0]
        esc[s] = (x - base) * k
    E = {'Left': np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float), 'Right': np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)}
    f_ = lambda v: low(v, fs, fc)
    org = o * k
    ch = {
        'hip': f_(cad * k - org), 'pel': quat(G['Hips']), 'tor': quat(G['Spine1']), 'cab': quat(G['Head']),
        'homL': f_(esc['Left']), 'homR': f_(esc['Right']),
        'mid': f_((P['LeftArm'] + P['RightArm']) / 2 * k - org),
        'rodL': pole(P['LeftUpLeg'], P['LeftFoot'], P['LeftLeg'], fs, fc), 'rodR': pole(P['RightUpLeg'], P['RightFoot'], P['RightLeg'], fs, fc),
        'pieL': pies['Left']['ball'] * k, 'girL': f_(np.stack([pies['Left']['yaw'], pies['Left']['pit'], pies['Left']['rol']], 1)),
        'pieR': pies['Right']['ball'] * k, 'girR': f_(np.stack([pies['Right']['yaw'], pies['Right']['pit'], pies['Right']['rol']], 1)),
        'codL': pole(P['LeftArm'], P['LeftHand'], P['LeftForeArm'], fs, fc), 'codR': pole(P['RightArm'], P['RightHand'], P['RightForeArm'], fs, fc),
        'manL': quat(G['LeftHand'] @ E['Left']), 'manR': quat(G['RightHand'] @ E['Right']),
        'munR': f_((P['RightHand'] - P['RightArm']) / L['Right']), 'munL': f_((P['LeftHand'] - P['LeftArm']) / L['Left']),
    }
    giros = ('pel', 'tor', 'cab', 'manL', 'manR')
    for c in giros:
        ch[c] = unit(low(ch[c], fs, fc))
    dur = (b - 1 - a) * dt
    m = max(3, int(round(dur * fps)) + 1)
    keys = np.linspace(0, dur, m)
    tt = (np.arange(n) - a) * dt
    tab = {c: np.stack([np.interp(keys, tt, v[:, i]) for i in range(v.shape[1])], 1) for c, v in ch.items()}
    if modo == 'corre':
        # Que el final sea igual al principio, repartiendo la diferencia.
        u = (keys / dur)[:, None]
        for c, v in tab.items():
            e = v[-1] - v[0]
            if c in giros and v[-1] @ v[0] < 0:
                e = -v[-1] - v[0]
            v -= e * (u - 0.5)
    for c in giros + ('rodL', 'rodR', 'codL', 'codR'):
        tab[c] = unit(tab[c])
    for c in ('girL', 'girR'):
        tab[c][:, 0] -= np.round(np.median(tab[c][:, 0]) / (2 * np.pi)) * 2 * np.pi
    cuerpo = [round(float(x), 4) for x in (np.median(np.linalg.norm(P['LeftArm'] - P['RightArm'], axis=1)) / 2 * k, L['Right'] * k, L['Left'] * k)]
    info = dict(dur=round(dur, 2), k=round(k, 3), filas=m, cuerpo=cuerpo,
                cad=[tab['hip'][:, 1].min().round(2), tab['hip'][:, 1].max().round(2)],
                viaje=np.linalg.norm(tab['hip'][-1, [0, 2]]).round(2), lejos=np.linalg.norm(tab['hip'][:, [0, 2]], axis=1).max().round(2))
    extra = {}
    if modo == 'corre':
        extra['v'] = round(float(np.linalg.norm(vel[[0, 2]]) * k), 3)
        info['vel'] = extra['v']
        info['error'] = round(float(mejor[0]), 3)
    return keys, tab, cuerpo, extra, info


ORDEN = ['hip', 'pel', 'tor', 'cab', 'homL', 'homR', 'mid', 'rodL', 'rodR', 'pieL', 'girL', 'pieR', 'girR', 'codL', 'codR', 'manL', 'manR', 'munR', 'munL']

if __name__ == '__main__':
    np.set_printoptions(precision=3, suppress=True, linewidth=180)
    lineas = []
    for x in TOMAS:
        keys, tab, cuerpo, extra, info = saca(*x)
        A = np.concatenate([tab[c] for c in ORDEN], 1)
        assert np.isfinite(A).all(), x
        assert np.abs(A).max() < 7.99, (x, np.abs(A).max())
        I = np.round(A * Q).astype('<i2')
        d = np.concatenate([I[:1], np.diff(I.astype(np.int32), axis=0).astype('<i2')], 0).T
        b64 = lambda v: base64.b64encode(v.tobytes()).decode()
        lineas.append("  %s: { c: %s,%s t: '%s', d: '%s' }," % (x[0], cuerpo, ' v: %s,' % extra['v'] if extra else '', b64(np.round(keys * 1000).astype('<i2')), b64(d)))
        print(x[0], x[1], info)
    cab = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cabecera.txt')).read()
    open(OUT, 'w').write(cab + '\n/** c: medio ancho de hombros y largo de cada brazo, en metros. v: a que velocidad iba. t en milesimas. */\nexport const GENTE_CRUDO: Record<string, { c: number[]; v?: number; t: string; d: string }> = {\n' + '\n'.join(lineas) + '\n};\n')
    print('bytes', os.path.getsize(OUT))
