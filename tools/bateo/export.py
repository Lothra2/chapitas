"""Convierte swings de bateadores profesionales (OpenBiomechanics Project, Driveline
Baseball, CC BY-NC-SA 4.0) en las tablas compactas que usa el juego.

Los datos crudos no van en este repositorio. Uso:
    python3 export.py CARPETA_DE_DATOS salida.ts
La carpeta necesita obp_mk.pkl (marcadores por swing, marco del modelo),
obp_pro.pkl (centros de articulacion) y obp_static/ (pruebas estaticas).

Marco del modelo: +X hacia el pitcher, +Y arriba, +Z hacia el plato, bateador
derecho. En reposo el cuerpo mira a +Z y su izquierda es +X.
"""
import sys, os, glob, base64, pickle, json
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as Rot, Slerp

B = sys.argv[1].rstrip('/') + '/'
OUT = sys.argv[2]
STYLES = [('jefe', '17_4'), ('chamo', '478_5'), ('goleo', '89_5'), ('gian', '447_2')]
HIP = 0.93            # altura de la articulacion de la cadera del cuerpo de referencia
TAPE = 0.1625         # del pomo del bate al centro de las dos manos, cuerpo de 1.75
CONTACT = np.array([0.55, 0.0, 0.40])  # donde quedan las manos en el contacto (x, z)

K = pickle.load(open(B + 'obp_mk.pkl', 'rb'))
P = pickle.load(open(B + 'obp_pro.pkl', 'rb'))


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def low(a, fs, fc):
    b, c = butter(2, fc / (fs / 2))
    pad = min(len(a) - 1, 150)
    return filtfilt(b, c, a, axis=0, padlen=pad)


def frame(z, y0):
    """Base ortonormal [x izquierda, y arriba, z frente] con z exacto."""
    z = unit(z)
    x = unit(np.cross(y0, z))
    y = np.cross(z, x)
    return np.stack([x, y, z], -1)


def pelvis(m):
    left = m['LASI'] - m['RASI'] + 0.6 * (m['LPSI'] - m['RPSI'])
    front = (m['LASI'] + m['RASI'] - m['LPSI'] - m['RPSI']) / 2
    x = unit(left)
    z = unit(front - (front * x).sum(-1, keepdims=True) * x)
    return np.stack([x, np.cross(z, x), z], -1)


def thorax(m):
    front = (m['CLAV'] + m['STRN'] - m['C7'] - m['T10']) / 2
    up = (m['CLAV'] + m['C7'] - m['STRN'] - m['T10']) / 2
    return frame(front, up)


def head(m):
    left = m['LFHD'] - m['RFHD'] + m['LBHD'] - m['RBHD']
    front = (m['LFHD'] + m['RFHD'] - m['LBHD'] - m['RBHD']) / 2
    x = unit(left)
    z = unit(front - (front * x).sum(-1, keepdims=True) * x)
    return np.stack([x, np.cross(z, x), z], -1)


def static(sess, side):
    import ezc3d
    f = [x for x in glob.glob(B + 'obp_static/*_model.c3d') if os.path.basename(x).split('_')[1].lstrip('0') == sess][0]
    c = ezc3d.c3d(f)
    lab = [l.strip() for l in c['parameters']['POINT']['LABELS']['value']]
    pts = np.nanmedian(c['data']['points'][:3], axis=2).T
    raw = {l: pts[i] for i, l in enumerate(lab)}
    # Frente del cuerpo: de los talones a las puntas.
    fr = raw['LTOE'] + raw['RTOE'] - raw['LHEE'] - raw['RHEE']
    fr[2] = 0
    fr = unit(fr)
    left = np.array([-fr[1], fr[0], 0.0])
    m = {}
    for l, p in raw.items():
        q = np.array([p @ left, p[2], p @ fr])
        n = l
        if side == 'L' and l[0] in 'LR':
            n = ('R' if l[0] == 'L' else 'L') + l[1:]
        if side == 'L':
            q[0] = -q[0]
        m[n] = q
    return m


def hand(m, s):
    """Marco de la mano: dedos (f), indice a menique (a). El marcador va 18 mm sobre el nudillo."""
    A, Bp, F = m[s + 'WRA'], m[s + 'WRB'], m[s + 'FIN']
    W = (A + Bp) / 2
    a = unit(Bp - A)
    J = F.copy()
    for _ in range(3):
        f = unit(J - W)
        a2 = unit(a - (a * f).sum(-1, keepdims=True) * f)
        n = np.cross(f, a2) * (1 if s == 'L' else -1)
        J = F - n * 0.018
    return f, a2


def quat(R):
    q = Rot.from_matrix(R).as_quat()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return q


def times(t0, t1):
    a = np.arange(t0, -0.3 - 1e-6, 1 / 40)
    b = np.arange(-0.3, 0.2 - 1e-6, 1 / 120)
    c = np.arange(0.2, t1 + 1e-6, 1 / 60)
    return np.concatenate([a, b, c])


def pole(H, A, M):
    d = unit(A - H)
    v = M - H
    v = v - (v * d).sum(-1, keepdims=True) * d
    return unit(v)


def export(name, sid):
    M = K[sid]
    side = M['side'] if 'side' in M else M['_side']
    n = len(M['t'])
    t = np.asarray(M['t'])
    fs = 360.0
    st = static(sid.split('_')[0], side)
    mk = {k: np.asarray(v)[:n] for k, v in M.items() if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == 3}
    fast = {'Marker1', 'Marker2', 'Marker3', 'LWRA', 'LWRB', 'RWRA', 'RWRB', 'LFIN', 'RFIN'}
    F = {k: low(v, fs, 28 if k in fast else 14) for k, v in mk.items()}
    J = P[sid]
    tj = np.asarray(J['t'])
    jc = {}
    for k in ['left_hip', 'right_hip', 'lsjc', 'rsjc', 'lejc', 'rejc', 'lkjc', 'rkjc', 'lajc', 'rajc', 'lwjc', 'rwjc']:
        v = np.stack([np.interp(t, tj, np.asarray(J[k])[:, i]) for i in range(3)], 1)
        jc[k] = low(v, fs, 14 if k[1:] not in ('wjc', 'ejc') else 22)
    # Escala por la pierna: muslo + canilla + tobillo.
    thigh = np.median(np.linalg.norm(jc['left_hip'] - jc['lkjc'], axis=1) + np.linalg.norm(jc['right_hip'] - jc['rkjc'], axis=1)) / 2
    shank = np.median(np.linalg.norm(jc['lkjc'] - jc['lajc'], axis=1) + np.linalg.norm(jc['rkjc'] - jc['rajc'], axis=1)) / 2
    ank = (st['LANK'][1] + st['RANK'][1]) / 2
    k = HIP / (thigh + shank + ank)

    # Bate y manos.
    kn = F['Marker1']
    d = unit((F['Marker2'] + F['Marker3']) / 2 - kn)
    H = kn + d * TAPE * (M['_H'] / 1.75 if '_H' in M else 1.0)
    # El contacto: el bate atravesado, justo a 90 grados de la linea del pitcheo.
    w = (t > -0.03) & (t < 0.03)
    yaw = np.arctan2(d[:, 0], d[:, 2])
    i0 = np.where(w & (yaw > 0) & (np.roll(yaw, 1) <= 0))[0][0]
    tc = t[i0 - 1] + (t[i0] - t[i0 - 1]) * (0 - yaw[i0 - 1]) / (yaw[i0] - yaw[i0 - 1])
    tt = t - tc

    Rp = pelvis(F) @ pelvis({a: b[None] for a, b in st.items()})[0].T
    Rt = thorax(F) @ thorax({a: b[None] for a, b in st.items()})[0].T
    Rh = head(F) @ head({a: b[None] for a, b in st.items()})[0].T
    # La pelvis sale con la inclinacion natural de esa persona parada.
    cen = (F['CLAV'] + F['C7'] + F['STRN'] + F['T10']) / 4
    scen = (st['CLAV'] + st['C7'] + st['STRN'] + st['T10']) / 4
    sh = {}
    for s, jn in (('L', 'lsjc'), ('R', 'rsjc')):
        # Cuanto se movio el hombro respecto al pecho, comparado con la prueba estatica.
        rel = np.einsum('nji,nj->ni', Rt, F[s + 'SHO'] - cen) - (st[s + 'SHO'] - scen)
        sh[s] = rel * k

    feet = {}
    for s in 'LR':
        toe, heel = F[s + 'TOE'], F[s + 'HEE']
        s_toe, s_heel = st[s + 'TOE'], st[s + 'HEE']
        fw = toe - heel
        lat = (F[s + 'ANK'] - F[s + 'MANK']) * (1 if s == 'L' else -1)
        z = unit(fw)
        # Pie plano = talon y punta a la altura de la prueba estatica.
        pit = np.arctan2(-(fw[:, 1] - (s_toe[1] - s_heel[1])), np.hypot(fw[:, 0], fw[:, 2]))
        yw = np.arctan2(fw[:, 0], fw[:, 2])
        x = unit(lat)
        slat = (st[s + 'ANK'] - st[s + 'MANK']) * (1 if s == 'L' else -1)
        roll = np.arcsin(np.clip(x[:, 1], -1, 1)) - np.arcsin(np.clip(unit(slat)[1], -1, 1))
        ball = toe.copy()
        ball[:, 1] = toe[:, 1] - s_toe[1]
        feet[s] = dict(ball=ball * k, yaw=np.unwrap(yw), pitch=pit, roll=roll)

    # Un pie apoyado no patina ni flota: donde casi no se mueve, se clava.
    for s in 'LR':
        b = feet[s]['ball']
        y = b[:, 1]
        base = np.percentile(y[tt < -0.05], 5) if s == 'L' else np.percentile(y, 5)
        y = np.maximum(0, y - base)
        y = np.where(y < 0.012, 0, y - 0.012 * np.exp(-(y - 0.012) / 0.02))
        b[:, 1] = low(np.maximum(0, y), fs, 14).clip(0)
        v = np.linalg.norm(np.gradient(b[:, [0, 2]], 1 / fs, axis=0), axis=1)
        hold = (v < 0.22) & (b[:, 1] < 0.012)
        i = 0
        out = b[:, [0, 2]].copy()
        while i < n:
            if hold[i]:
                j = i
                while j + 1 < n and hold[j + 1]:
                    j += 1
                if j - i > 18:
                    out[i:j + 1] = np.median(b[i:j + 1][:, [0, 2]], axis=0)
                i = j + 1
            else:
                i += 1
        b[:, [0, 2]] = low(out, fs, 9)

    hands = {}
    for s in 'LR':
        f, a = hand(F, s)
        hands[s] = np.stack([f, a, np.cross(f, a)], -1)

    # Cuando suelta la mano de arriba.
    r = F['RFIN'] - kn
    al = (r * d).sum(1)
    rad = np.linalg.norm(r - al[:, None] * d, axis=1)
    loose = (tt > 0.03) & (rad > 0.075)
    g = np.ones(n)
    if loose.any():
        ir = np.where(loose)[0][0]
        g = 1 - np.clip((tt - (tt[ir] - 0.02)) / 0.035, 0, 1)

    ih = np.argmin(np.abs(tt))
    shift = np.array([CONTACT[0] - H[ih, 0] * k, 0, CONTACT[2] - H[ih, 2] * k])
    hip = (jc['left_hip'] + jc['right_hip']) / 2 * k + shift
    ch = {
        'hip': hip,
        'pel': quat(Rp), 'tor': quat(Rt), 'cab': quat(Rh),
        'homL': sh['L'], 'homR': sh['R'],
        'mid': (jc['lsjc'] + jc['rsjc']) / 2 * k + shift,
        'rodL': pole(jc['left_hip'], jc['lajc'], jc['lkjc']),
        'rodR': pole(jc['right_hip'], jc['rajc'], jc['rkjc']),
        'pieL': feet['L']['ball'] + shift, 'girL': np.stack([feet['L']['yaw'], feet['L']['pitch'], feet['L']['roll']], 1),
        'pieR': feet['R']['ball'] + shift, 'girR': np.stack([feet['R']['yaw'], feet['R']['pitch'], feet['R']['roll']], 1),
        'codL': pole(jc['lsjc'], jc['lwjc'], jc['lejc']),
        'codR': pole(jc['rsjc'], jc['rwjc'], jc['rejc']),
        'manL': quat(hands['L']), 'manR': quat(hands['R']),
        'munR': (jc['rwjc'] - jc['rsjc']) / (np.linalg.norm(jc['rejc'] - jc['rsjc'], axis=1) + np.linalg.norm(jc['rwjc'] - jc['rejc'], axis=1))[:, None],
        'pal': H * k + shift, 'dir': d, 'dos': g[:, None],
    }
    T0 = max(tt[0] + 0.02, -1.35)
    T1 = tt[-1] - 0.012
    keys = times(T0, T1)
    tab = {}
    for c, v in ch.items():
        tab[c] = np.stack([np.interp(keys, tt, v[:, i]) for i in range(v.shape[1])], 1)
        if c in ('pel', 'tor', 'cab', 'manL', 'manR', 'dir', 'rodL', 'rodR', 'codL', 'codR'):
            tab[c] = unit(tab[c])
    info = dict(sid=sid, side=side, k=round(k, 4), H=round(float(M['_H']) if '_H' in M else 0, 3), tc=round(float(tc), 4), T0=round(float(T0), 3), T1=round(float(T1), 3), suelta=(round(float(tt[ir]), 3) if loose.any() else None), keys=len(keys))
    return keys, tab, info


ORDER = ['hip', 'pel', 'tor', 'cab', 'homL', 'homR', 'mid', 'rodL', 'rodR', 'pieL', 'girL', 'pieR', 'girR', 'codL', 'codR', 'manL', 'manR', 'munR', 'pal', 'dir', 'dos']

if __name__ == '__main__':
    np.set_printoptions(precision=3, suppress=True, linewidth=180)
    res = []
    for name, sid in STYLES:
        keys, tab, info = export(name, sid)
        print(name, info)
        res.append((name, keys, tab, info))
    pickle.dump(res, open(B + 'bateo_tab.pkl', 'wb'))
    q = 8192  # 1/8192 de metro o de radian: sobra
    lines = []
    for name, keys, tab, info in res:
        A = np.concatenate([tab[c] for c in ORDER], 1)
        assert np.abs(A).max() < 3.99, np.abs(A).max()
        I = np.round(A * q).astype('<i2')
        # Diferencias entre cuadros: comprime mucho mejor.
        D = np.concatenate([I[:1], np.diff(I.astype(np.int32), axis=0).astype('<i2')], 0).T
        lines.append("  %s: {\n    t: '%s',\n    d: '%s',\n  }," % (name, base64.b64encode(np.round(keys * 10000).astype('<i2').tobytes()).decode(), base64.b64encode(D.astype('<i2').tobytes()).decode()))
    head = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cabecera.txt')).read()
    open(OUT, 'w').write(head + 'export const BATEO_CRUDO: Record<string, { t: string; d: string }> = {\n' + '\n'.join(lines) + '\n};\n')
    print('bytes', os.path.getsize(OUT))
