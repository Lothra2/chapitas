"""Convierte lanzamientos de pitchers profesionales (OpenBiomechanics Project,
Driveline Baseball, CC BY-NC-SA 4.0) en las tablas compactas que usa el juego.

Los datos crudos no van en este repositorio. Uso:
    python3 leer.py CARPETA metadata.csv poi_metrics.csv   (deja obp_pitch.pkl)
    python3 export.py CARPETA salida.ts
La carpeta necesita obp_pitch.pkl y obp_pc3d/ con las pruebas estaticas.

Marco del modelo: +Z hacia el home, +Y arriba, +X la izquierda del pitcher.
Origen: la bola del pie de apoyo. Tiempo 0: la bola sale de la mano.
"""
import sys, os, glob, base64, pickle
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as Rot

B = sys.argv[1].rstrip('/') + '/'
OUT = sys.argv[2]
# Por encima con la patada alta, a tres cuartos, a tres cuartos bajo y de lado.
STYLES = [
    ('arriba', ['3035_2', '3035_1', '3035_4', '3035_5']),
    ('tres', ['2860_3', '2860_1', '2860_2', '2860_5']),
    ('bajo', ['3037_3', '3037_1', '3037_4', '3037_5']),
    ('lado', ['1562_1', '1562_2', '1562_3']),
]
HIP = 0.93

D = pickle.load(open(B + 'obp_pitch.pkl', 'rb'))


def unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def low(a, fs, fc):
    b, c = butter(2, fc / (fs / 2))
    pad = min(len(a) - 1, 150)
    return filtfilt(b, c, a, axis=0, padlen=pad)


def frame(z, y0):
    z = unit(z)
    x = unit(np.cross(y0, z))
    return np.stack([x, np.cross(z, x), z], -1)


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
    f = [x for x in glob.glob(B + 'obp_pc3d/*_model.c3d') if os.path.basename(x).split('_')[1].lstrip('0') == sess][0]
    c = ezc3d.c3d(f)
    lab = [l.strip() for l in c['parameters']['POINT']['LABELS']['value']]
    pts = np.nanmedian(c['data']['points'][:3], axis=2).T
    raw = {l: pts[i] for i, l in enumerate(lab)}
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
    a = np.arange(t0, -0.36 - 1e-6, 1 / 36)
    b = np.arange(-0.36, 0.12 - 1e-6, 1 / 120)
    c = np.arange(0.12, t1 + 1e-6, 1 / 60)
    return np.concatenate([a, b, c])


def pole(H, A, M, fs):
    """Hacia donde se dobla la articulacion. Casi estirada no se sabe: se filtra con su peso."""
    d = unit(A - H)
    v = M - H
    v = v - (v * d).sum(-1, keepdims=True) * d
    return unit(low(v, fs, 10) * 0.35 + v)


def export(sid):
    M = D[sid]
    side = M['side']
    fs = 360.0
    n = len(M['t'])
    t = np.asarray(M['t'])
    tt = t - M['BR_time']
    st = static(sid.split('_')[0], side)
    fast = {'LWRA', 'LWRB', 'RWRA', 'RWRB', 'LFIN', 'RFIN'}
    F = {}
    for k, v in M['mk'].items():
        v = np.asarray(v)[:n]
        if np.isnan(v).any():
            for i in range(3):
                bad = np.isnan(v[:, i])
                if bad.all():
                    break
                v[bad, i] = np.interp(t[bad], t[~bad], v[~bad, i])
        F[k] = low(v, fs, 30 if k in fast else 14)
    jc = {k: low(np.asarray(v)[:n], fs, 26 if k[1:] in ('wjc', 'ejc') else 14) for k, v in M['jc'].items()}

    thigh = np.median(np.linalg.norm(jc['left_hip'] - jc['lkjc'], axis=1) + np.linalg.norm(jc['right_hip'] - jc['rkjc'], axis=1)) / 2
    shank = np.median(np.linalg.norm(jc['lkjc'] - jc['lajc'], axis=1) + np.linalg.norm(jc['rkjc'] - jc['rajc'], axis=1)) / 2
    ank = (st['LANK'][1] + st['RANK'][1]) / 2
    k = HIP / (thigh + shank + ank)

    # Momentos: arranca la pierna, rodilla arriba, pisa, suelta.
    pico = tt[np.argmin(np.abs(t - M['pkh_time']))]
    vl = np.linalg.norm(np.gradient(F['LTOE'], 1 / fs, axis=0), axis=1)
    before = np.where((tt < pico) & (vl < 0.12))[0]
    ini = tt[before[-1]] if len(before) else tt[0]
    ymin = np.minimum.accumulate(F['LTOE'][::-1, 1])[::-1]
    pisa = tt[np.where((tt > pico) & (vl < 0.6) & (F['LTOE'][:, 1] < np.nanmedian(F['LTOE'][(tt > 0) & (tt < 0.1), 1]) + 0.03))[0][0]]

    # Bajarlo del monticulo: la calle es plana.
    quiet = tt < max(ini, tt[0] + 0.08)
    y0 = np.median(F['RTOE'][quiet, 1]) - st['RTOE'][1]
    piv = np.median(F['RTOE'][quiet], axis=0)
    land = np.median(F['LTOE'][(tt > pisa + 0.04) & (tt < 0.1)], axis=0)
    y1 = land[1] - st['LTOE'][1]
    slope = lambda z: y0 + (y1 - y0) * np.clip((z - piv[2] - 0.15) / (land[2] - piv[2] - 0.15), 0, 1)
    hipm = (jc['left_hip'] + jc['right_hip']) / 2
    ip = np.argmin(np.abs(tt - pisa))
    ii = np.argmin(np.abs(tt - pico))
    u = np.clip((hipm[:, 2] - hipm[ii, 2]) / (hipm[ip, 2] - hipm[ii, 2]), 0, 1)
    u = np.where(tt < pico, 0, np.where(tt > pisa, 1, u * u * (3 - 2 * u)))
    gb = low(y0 + (y1 - y0) * u, fs, 8)

    Rp = pelvis(F) @ pelvis({a: b[None] for a, b in st.items()})[0].T
    Rt = thorax(F) @ thorax({a: b[None] for a, b in st.items()})[0].T
    Rh = head(F) @ head({a: b[None] for a, b in st.items()})[0].T
    cen = (F['CLAV'] + F['C7'] + F['STRN'] + F['T10']) / 4
    scen = (st['CLAV'] + st['C7'] + st['STRN'] + st['T10']) / 4
    sh = {s: (np.einsum('nji,nj->ni', Rt, F[s + 'SHO'] - cen) - (st[s + 'SHO'] - scen)) * k for s in 'LR'}

    feet = {}
    for s in 'LR':
        toe, heel = F[s + 'TOE'], F[s + 'HEE']
        s_toe, s_heel = st[s + 'TOE'], st[s + 'HEE']
        fw = toe - heel
        lat = (F[s + 'ANK'] - F[s + 'MANK']) * (1 if s == 'L' else -1)
        pit = np.arctan2(-(fw[:, 1] - (s_toe[1] - s_heel[1])), np.hypot(fw[:, 0], fw[:, 2]))
        yw = np.unwrap(np.arctan2(fw[:, 0], fw[:, 2]))
        slat = (st[s + 'ANK'] - st[s + 'MANK']) * (1 if s == 'L' else -1)
        roll = np.arcsin(np.clip(unit(lat)[:, 1], -1, 1)) - np.arcsin(np.clip(unit(slat)[1], -1, 1))
        ball = toe.copy()
        g = slope(toe[:, 2])
        ball[:, 1] = toe[:, 1] - s_toe[1] - g
        # En el monticulo el pie que cae apunta un poco hacia abajo: se endereza al pisar.
        flat = np.median(pit[(tt > pisa + 0.04) & (tt < 0.08)]) if s == 'L' else np.median(pit[quiet])
        ramp = np.clip((tt - (pisa - 0.12)) / 0.12, 0, 1) if s == 'L' else np.clip(1 - (tt - pico) / 0.2, 0, 1)
        pit = pit - flat * ramp
        feet[s] = dict(ball=ball * k, yaw=yw, pitch=pit, roll=roll * np.clip(1 - ball[:, 1] / 0.5, 0.4, 1))

    for s in 'LR':
        b = feet[s]['ball']
        y = b[:, 1].copy()
        rest = (tt > pisa + 0.04) & (tt < 0.1) if s == 'L' else quiet
        y = np.maximum(0, y - np.median(y[rest]))
        y = np.where(y < 0.014, 0, y - 0.014 * np.exp(-(y - 0.014) / 0.02))
        b[:, 1] = low(y, fs, 14).clip(0)
        v = np.linalg.norm(np.gradient(b[:, [0, 2]], 1 / fs, axis=0), axis=1)
        hold = (v < 0.25) & (b[:, 1] < 0.014)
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

    p0 = np.median(feet['R']['ball'][quiet], axis=0)
    shift = np.array([-p0[0], 0, -p0[2]])
    body = lambda v: (v - np.stack([0 * gb, gb, 0 * gb], 1)) * k + shift
    arm = {}
    size = {}
    for s in 'lr':
        L = np.median(np.linalg.norm(jc[s + 'ejc'] - jc[s + 'sjc'], axis=1)) + np.median(np.linalg.norm(jc[s + 'wjc'] - jc[s + 'ejc'], axis=1))
        arm[s] = (jc[s + 'wjc'] - jc[s + 'sjc']) / L
        size[s] = L * k
    size['h'] = np.median(np.linalg.norm(jc['lsjc'] - jc['rsjc'], axis=1)) / 2 * k
    ch = {
        'hip': body(hipm),
        'pel': quat(Rp), 'tor': quat(Rt), 'cab': quat(Rh),
        'homL': sh['L'], 'homR': sh['R'],
        'mid': body((jc['lsjc'] + jc['rsjc']) / 2),
        'rodL': pole(jc['left_hip'], jc['lajc'], jc['lkjc'], fs),
        'rodR': pole(jc['right_hip'], jc['rajc'], jc['rkjc'], fs),
        'pieL': feet['L']['ball'] + shift, 'girL': np.stack([feet['L']['yaw'], feet['L']['pitch'], feet['L']['roll']], 1),
        'pieR': feet['R']['ball'] + shift, 'girR': np.stack([feet['R']['yaw'], feet['R']['pitch'], feet['R']['roll']], 1),
        'codL': pole(jc['lsjc'], jc['lwjc'], jc['lejc'], fs),
        'codR': pole(jc['rsjc'], jc['rwjc'], jc['rejc'], fs),
        'manL': quat(hands['L']), 'manR': quat(hands['R']),
        'munR': arm['r'], 'munL': arm['l'],
    }
    T0 = max(tt[0] + 0.02, ini - 0.25)
    T1 = tt[-1] - 0.02
    keys = times(T0, T1)
    tab = {}
    for c, v in ch.items():
        tab[c] = np.stack([np.interp(keys, tt, v[:, i]) for i in range(v.shape[1])], 1)
        if c in ('pel', 'tor', 'cab', 'manL', 'manR', 'rodL', 'rodR', 'codL', 'codR'):
            tab[c] = unit(tab[c])
    # Los angulos de los pies, sin vueltas de mas.
    for c in ('girL', 'girR'):
        off = np.round(np.median(tab[c][:, 0]) / (2 * np.pi)) * 2 * np.pi
        tab[c][:, 0] -= off
    # La punta de los dedos al soltar, donde va la chapa: desde la muneca.
    i0 = np.argmin(np.abs(keys))
    ev = [round(float(x), 4) for x in (T0, max(ini, T0 + 0.02), pico, pisa, 0.0, T1)]
    cuerpo = [round(float(size[c]), 4) for c in 'hrl']
    info = dict(cuerpo=cuerpo, sid=sid, side=side, k=round(k, 4), ev=ev, baja=round(float((y1 - y0) * k), 3), pies=(tab['pieL'][i0].round(2).tolist(), tab['pieR'][0].round(2).tolist()), keys=len(keys), cad=(tab['hip'][0].round(2).tolist(), tab['hip'][i0].round(2).tolist()))
    return keys, tab, ev, cuerpo, info


ORDER = ['hip', 'pel', 'tor', 'cab', 'homL', 'homR', 'mid', 'rodL', 'rodR', 'pieL', 'girL', 'pieR', 'girR', 'codL', 'codR', 'manL', 'manR', 'munR', 'munL']

if __name__ == '__main__':
    np.set_printoptions(precision=3, suppress=True, linewidth=180)
    q = 4096
    res = {}
    lines = []
    for name, sids in STYLES:
        rows = []
        for sid in sids:
            keys, tab, ev, cuerpo, info = export(sid)
            print(name, info)
            res[sid] = (name, keys, tab, ev)
            A = np.concatenate([tab[c] for c in ORDER], 1)
            assert np.isfinite(A).all(), sid
            assert np.abs(A).max() < 7.99, np.abs(A).max()
            I = np.round(A * q).astype('<i2')
            d = np.concatenate([I[:1], np.diff(I.astype(np.int32), axis=0).astype('<i2')], 0).T
            rows.append("    {\n      e: %s,\n      c: %s,\n      t: '%s',\n      d: '%s',\n    }," % (ev, cuerpo, base64.b64encode(np.round(keys * 10000).astype('<i2').tobytes()).decode(), base64.b64encode(d.astype('<i2').tobytes()).decode()))
        lines.append('  %s: [\n%s\n  ],' % (name, '\n'.join(rows)))
    pickle.dump(res, open(B + 'pitcheo_tab.pkl', 'wb'))
    head_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cabecera.txt')).read()
    open(OUT, 'w').write(head_ + '/**\n * e: arranca la toma, sale la pierna, rodilla arriba, pisa, suelta, termina.\n * c: medio ancho de hombros, brazo derecho y brazo izquierdo, en metros.\n */\nexport const PITCHEO_CRUDO: Record<string, { e: number[]; c: number[]; t: string; d: string }[]> = {\n' + '\n'.join(lines) + '\n};\n')
    print('bytes', os.path.getsize(OUT))
