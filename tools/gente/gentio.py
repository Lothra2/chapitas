"""El movimiento del gentio: tramos de la base de Carnegie Mellon (mocap.cs.cmu.edu, uso libre) que se
repiten sin costura, mas unos cuantos armados con ellos (con el vaso en la mano, aplaudiendo).

    python3 gentio.py CARPETA_DEL_REPO_CMU salida.npz

Cada fila lleva, para las 22 articulaciones, cuanto giro cada una respecto a estar parado con los brazos
en cruz (cuaternion en el mundo), el sitio de la cadera y cuanto tiene levantado cada tobillo. Los largos
van en alturas de cadera, para que le sirva a cualquier cuerpo.
Marco: +Z al frente, +Y arriba, +X a la izquierda de la persona.
"""
import sys, os
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh import huesos

BASE = sys.argv[1].rstrip('/')
OUT = sys.argv[2]
HUESOS = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head'] + [s + b for s in ('Left', 'Right') for b in ('Shoulder', 'Arm', 'ForeArm', 'Hand')] + [s + b for s in ('Left', 'Right') for b in ('UpLeg', 'Leg', 'Foot', 'ToeBase')]
DE = {'Spine': 'LowerBack', 'Spine1': 'Spine', 'Spine2': 'Spine1'}
IX = {n: i for i, n in enumerate(HUESOS)}
VISTO = {}

# En que segundo de la toma va cada segundo del gesto: el susto es mas rapido que la prueba en el laboratorio.
AGACHA = [(0, 1.60), (.50, 2.10), (.95, 2.70), (1.30, 3.05), (2.40, 4.25)]
QUITA = [(0, 1.05), (.55, 2.00), (.85, 2.45), (1.25, 2.95), (2.55, 4.65)]

# nombre: toma, desde, dura (None: no se repite, se hace una vez), cuadros por segundo, extra
#   baila: cuantos golpes de la musica dura. con: la pareja, que va en el mismo marco.
CLIPS = {
    'para_a': dict(t='137_28', d=8.05, L=5.60, f=12),
    'para_b': dict(t='40_11', d=0.05, L=5.50, f=12),            # espera el autobus: mira el reloj
    'para_c': dict(t='137_19', d=36.95, L=4.10, f=12),
    'vaso_a': dict(t='40_10', d=0.30, L=4.20, f=12, vaso=True),  # se asoma a ver si viene
    'vaso_b': dict(t='137_41', d=19.10, L=5.40, f=12, vaso=True),
    'toma_a': dict(t='79_33', d=0.55, a=4.45, f=15, vaso='toma'),
    'habla_a': dict(t='19_08', d=3.65, L=6.85, f=15),
    'oye_a': dict(t='18_08', d=7.65, L=8.55, f=10),
    'sienta_a': dict(t='13_05', d=18.85, L=4.00, f=12, sienta=True),
    'sienta_b': dict(t='18_12', d=4.25, L=5.40, f=12, sienta=True),
    'sienta_c': dict(t='14_30', d=14.30, L=6.65, f=12, sienta=True),
    'baila_a': dict(t='60_08', d=5.70, L=4.85, f=20, con='61_08', baila=8),
    'baila_b': dict(t='61_08', d=5.70, L=4.85, f=20, con='60_08', baila=8),
    'baila_c': dict(t='60_14', d=7.70, L=5.80, f=20, con='61_14', baila=8),
    'baila_d': dict(t='61_14', d=7.70, L=5.80, f=20, con='60_14', baila=8),
    'suelto_a': dict(t='111_05', d=1.70, L=5.70, f=20, baila=8),
    'suelto_b': dict(t='55_02', d=13.95, L=3.75, f=20, baila=6, vaso=True),
    'suelto_c': dict(t='143_35', d=3.40, L=5.30, f=20, baila=8),
    'feliz_a': dict(t='79_69', d=0.8, a=5.6, f=20),
    'feliz_b': dict(t='34_02', d=0.05, a=3.2, f=20),
    'salta_a': dict(t='13_39', d=0.3, a=2.7, f=24),
    'risa_a': dict(t='79_70', d=0.8, a=5.3, f=15),
    'aplaude_a': dict(t='137_41', d=9.0, L=2.0, f=30, palmas=7),
    'aplaude_s': dict(t='13_05', d=18.85, L=2.0, f=30, palmas=7, sienta=True),
    # con la cerveza en la mano: el cuerpo es el de la toma y el brazo derecho lleva la botella
    'habla_v': dict(t='34_01', d=2.27, L=5.00, f=12, vaso=True),
    'habla_w': dict(t='18_08', d=9.77, L=5.00, f=12, vaso=True),
    'oye_v': dict(t='18_08', d=2.52, L=5.00, f=10, vaso='bajo'),
    'para_v': dict(t='137_41', d=4.27, L=4.00, f=12, vaso='bajo'),
    'sienta_v': dict(t='18_12', d=4.25, L=5.40, f=12, sienta=True, vaso='muslo'),
    'toma_b': dict(t='79_33', d=0.55, a=4.45, f=15, vaso='toma', pico=True),
    'toma_s': dict(t='13_05', d=18.85, a=22.75, f=15, vaso='toma', pico=True, sienta=True, cabeza='79_33'),
    'salud_a': dict(t='79_69', d=0.8, a=4.6, f=15, vaso='salud'),
    'salud_s': dict(t='13_05', d=18.85, a=21.85, f=15, vaso='salud', sienta=True),
    'salud_b': dict(t='34_02', d=0.05, a=3.2, f=20, vaso='salud'),
    'risa_v': dict(t='79_70', d=0.8, a=5.3, f=15, vaso='bajo'),
    'brinda_c': dict(t='137_41', d=19.10, a=21.70, f=15, vaso='brinda'),
    # la chapa les viene encima: se agachan, o dan un paso al lado y vuelven. En la captura esquivaban algo de verdad
    **{'agacha_' + k: dict(t='77_09', ritmo=AGACHA, f=24, **v) for k, v in (('a', {}), ('v', dict(vaso='cuida')))},
    **{'quitad_' + k: dict(t='83_33', ritmo=QUITA, f=24, **v) for k, v in (('a', {}), ('v', dict(vaso='bajo')))},
    **{'quitai_' + k: dict(t='83_33', ritmo=QUITA, f=24, espejo=True, **v) for k, v in (('a', {}), ('v', dict(vaso='bajo')))},
}


def low(a, fs, fc):
    b, c = butter(2, fc / (fs / 2))
    return filtfilt(b, c, a, axis=0, padlen=min(len(a) - 1, 60))


def ry(a):
    return Rot.from_rotvec(np.outer(a, [0, 1, 0])).as_matrix()


def unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def seguido(q):
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return q


def abre(toma):
    """Giros respecto a la T, posiciones y alturas de tobillo de una toma entera, ya filtrados y con los pies planos en el piso."""
    if toma in VISTO:
        return VISTO[toma]
    dt, P, R = huesos('%s/data/%03d/%s.bvh' % (BASE, int(toma.split('_')[0]), toma))
    fs = 1 / dt
    rel = {}
    for h in HUESOS:
        r = R[DE.get(h, h)]
        x = r @ np.linalg.inv(r[0])
        x[0] = x[1]
        rel[h] = x
    P = {k: v.copy() for k, v in P.items()}
    for v in P.values():
        v[0] = v[1]
    piso = {s: np.percentile(P[s + 'ToeBase'][:, 1], 4) for s in ('Left', 'Right')}
    muslo = np.median(np.linalg.norm(P['LeftUpLeg'] - P['LeftLeg'], axis=1)); canilla = np.median(np.linalg.norm(P['LeftLeg'] - P['LeftFoot'], axis=1))
    alza = {}
    tob = {}
    for s in ('Left', 'Right'):
        a = P[s + 'Foot'][:, 1] - piso[s]
        tob[s] = np.percentile(a, 10)
        alza[s] = np.maximum(0, low(a - tob[s], fs, 8))
        F = rel[s + 'Foot']
        yw = np.unwrap(np.arctan2(F[:, 0, 2], F[:, 2, 2])); pit = np.arcsin(np.clip(-F[:, 1, 2], -1, 1)); rol = np.arcsin(np.clip(F[:, 1, 0], -1, 1))
        v = np.linalg.norm(np.gradient(low(P[s + 'ToeBase'], fs, 10), dt, axis=0), axis=1)
        pl = (v < .15) & (a - tob[s] < .02)
        if pl.sum() > 8:
            pit = pit - np.median(pit[pl]); rol = rol - np.median(rol[pl])
        pit = np.where(alza[s] < .012, np.maximum(pit, 0) * .3, pit)
        rel[s + 'Foot'] = Rot.from_euler('YXZ', np.stack([yw, pit, rol * .6], 1)).as_matrix()
        # la punta del pie se queda en el piso cuando el talon se levanta
        k = np.clip(pit, 0, .7)[:, None] * np.array([1.0, 0, 0])
        rel[s + 'ToeBase'] = rel[s + 'Foot'] @ Rot.from_rotvec(-k * .85).as_matrix()
    H = muslo + canilla + np.mean(list(tob.values()))
    cad = (P['LeftUpLeg'] + P['RightUpLeg']) / 2
    Qs = {h: unit(low(seguido(Rot.from_matrix(r).as_quat()), fs, 7)) for h, r in rel.items()}
    VISTO[toma] = dict(dt=dt, fs=fs, q=Qs, cad=low(cad, fs, 7) / H, alza={s: a / H for s, a in alza.items()}, P=P, H=H, piso=np.mean(list(piso.values())) / H)
    return VISTO[toma]


def en(T, t):
    """Todo en los instantes t."""
    n = len(T['cad']); x = np.clip(t / T['dt'], 1, n - 1.001); i = x.astype(int); f = (x - i)[:, None]
    q = {}
    for h, v in T['q'].items():
        q[h] = unit(v[i] * (1 - f) + v[i + 1] * f)
    c = T['cad'][i] * (1 - f) + T['cad'][i + 1] * f
    a = np.stack([T['alza'][s][i] * (1 - f[:, 0]) + T['alza'][s][i + 1] * f[:, 0] for s in ('Left', 'Right')], 1)
    return q, c, a


def gira(q, Y):
    """Gira en el mundo un cuaternion por fila."""
    return (Rot.from_matrix(Y) * Rot.from_quat(q)).as_quat()


def alinea(Ta, ta, Tb, tb):
    """Giro y corrimiento en el piso que llevan la nube de puntos del instante tb sobre la de ta."""
    J = ['Hips', 'Neck1', 'LeftArm', 'RightArm', 'LeftFoot', 'RightFoot', 'LeftHand', 'RightHand', 'Head']
    A = np.concatenate([T['P'][j][int(ta / T['dt'])][None] / T['H'] for T in Ta for j in J]); B = np.concatenate([T['P'][j][int(tb / T['dt'])][None] / T['H'] for T in Tb for j in J])
    ca, cb = A.mean(0), B.mean(0)
    za = (A[:, 2] - ca[2]) + 1j * (A[:, 0] - ca[0]); zb = (B[:, 2] - cb[2]) + 1j * (B[:, 0] - cb[0])
    g = np.angle((np.conj(zb) * za).sum())
    return g, ca, cb


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ik(h, m, l1, l2, polo):
    """Codo de un brazo de largos l1 y l2 que va de h a m."""
    d = m - h; r = np.linalg.norm(d, axis=-1, keepdims=True); d = d / np.maximum(r, 1e-6)
    r = np.minimum(r, (l1 + l2) * .999)
    x = (l1 * l1 - l2 * l2 + r * r) / (2 * r)
    y = np.sqrt(np.maximum(0, l1 * l1 - x * x))
    p = polo - (polo * d).sum(-1, keepdims=True) * d
    return h + d * x + unit(p) * y, h + d * r


def apunta(ex, z):
    """Giro que lleva el eje X de la T a `ex` y el +Z de la T lo mas cerca posible de `z`."""
    ex = unit(ex); z = unit(z - (z * ex).sum(-1, keepdims=True) * ex); y = np.cross(z, ex)
    return np.stack([ex, y, z], -1)


# Un cuerpo de referencia, en alturas de cadera: hombros y largos de brazo.
HOMBRO = np.array([.185, .555, -.02]); L1, L2 = .30, .275
# De la cadera a la cabeza, hueso por hueso: el promedio de los cuatro cuerpos.
CADENA = [('Hips', (0, .174, .025)), ('Spine', (0, .112, -.014)), ('Spine1', (0, .137, -.030)), ('Spine2', (0, .196, .024)), ('Neck', (.002, .059, .018))]
HOMBRO_EN = np.array([-.193, .091, .041]); L1m, L2m = .274, .268


TUERCE = []


def brazos(q, lado, mano, polo, dedos, pulgar, w=1.0, hombro=None):
    """Pone un brazo entero dado donde va la muneca respecto a la cadera, en alturas de cadera."""
    s = 1 if lado == 'Left' else -1
    pecho = Rot.from_quat(q['Spine2']).as_matrix()
    hb = np.einsum('nij,j->ni', pecho, np.array([HOMBRO[0] * s, HOMBRO[1] - .33, HOMBRO[2]])) + np.array([0, .33, 0])
    codo, mu = ik(hb, mano, L1, L2, polo) if hombro is None else ik(hombro, mano, L1m, L2m, polo)
    hb = hb if hombro is None else hombro
    # El biceps mira hacia donde se dobla el codo: contra un frente fijo, un brazo que apunta al frente gira media vuelta de golpe.
    # Y lo que la mano voltea respecto al codo se reparte entre el codo y la muneca, como lo hacen los dos huesos del antebrazo.
    B = apunta((codo - hb) * s, mu - codo); xa = unit((mu - codo) * s); za = np.cross(xa, B[:, :, 1])
    zp = unit(pulgar - (pulgar * xa).sum(-1, keepdims=True) * xa)
    TUERCE.append(np.degrees(np.arccos(np.clip((unit(za) * zp).sum(1), -1, 1))).max())
    e = {lado + 'Arm': B, lado + 'ForeArm': apunta(xa, unit(za) + zp), lado + 'Hand': apunta(dedos * s, pulgar)}
    for h, M in e.items():
        n = seguido(Rot.from_matrix(M).as_quat())
        if w is None or np.isscalar(w):
            q[h] = n
        else:
            d = np.sign((n * q[h]).sum(-1, keepdims=True)); q[h] = unit(q[h] * (1 - w[:, None]) + n * d * w[:, None])
        q[h] = seguido(q[h])
    q[lado + 'Shoulder'] = q['Spine2'].copy()


def cadena(q, hasta):
    """Donde queda una articulacion del espinazo respecto a la cadera, en alturas de cadera."""
    p = np.zeros((len(q['Hips']), 3))
    for h, v in CADENA:
        if h == hasta:
            break
        p = p + np.einsum('nij,j->ni', Rot.from_quat(q[h]).as_matrix(), np.array(v))
    return p


def saca(nom, e):
    TUERCE.clear()
    T = abre(e['t']); par = [T] + ([abre(e['con'])] if e.get('con') else [])
    fps = e['f']
    if 'L' in e:
        n = int(round(e['L'] * fps)); t = np.arange(n + 1) * (e['L'] / n)
        t0 = e['d']; t1 = t0 + e['L']; cruce = min(.6, e['L'] * .2)
        # una vuelta: lo que sigue despues del final se funde con el comienzo, y lo que se corrio o giro se reparte
        lazo = e.get('de', e['L'])
        orden = sorted([e['t']] + ([e['con']] if e.get('con') else []))
        ps = [abre(x) for x in orden]
        g, ca, cb = alinea(ps, t0, ps, t1)
        recto = abs(np.degrees(g)) > 45          # la macarena se voltea: eso se queda
        q0, c0, a0 = en(T, t0 + t); q1, c1, a1 = en(T, t1 + t)
        Y = ry(np.full(n + 1, g))
        q1 = {h: gira(v, Y) for h, v in q1.items()}
        c1 = np.einsum('nij,nj->ni', Y, c1 - cb) + ca
        w = 1 - smooth(t / cruce); w[-1] = 0
        for h in q0:
            d = np.sign((q0[h] * q1[h]).sum(-1, keepdims=True)); q0[h] = unit(q0[h] * (1 - w[:, None]) + q1[h] * d * w[:, None])
        y0 = c0[:, 1].copy()
        c0 = c0 * (1 - w[:, None]) + c1 * w[:, None]; a0 = a0 * (1 - w[:, None]) + a1 * w[:, None]
        # reparto: al final de la vuelta hay que estar donde se empezo
        u = t / e['L']
        Yr = ry(u * g)
        eje = ca * (1 - u[:, None]) + cb * u[:, None]
        q0 = {h: gira(v, Yr) for h, v in q0.items()}
        c0 = np.einsum('nij,nj->ni', Yr, c0 - eje) + ca
        q, c, a = q0, c0, a0
        for h in q:
            q[h] = seguido(q[h])
    else:
        if e.get('ritmo'):
            u, v = np.array(e['ritmo'], float).T; t = np.linspace(0, u[-1], int(round(u[-1] * fps)) + 1)
            q, c, a = en(T, PchipInterpolator(u, v)(t))
        else:
            n = int(round((e['a'] - e['d']) * fps)); t = np.linspace(e['d'], e['a'], n + 1)
            q, c, a = en(T, t)
        if e.get('espejo'):
            otro = lambda h: h.replace('Left', '@').replace('Right', 'Left').replace('@', 'Right')
            q = {h: q[otro(h)] * [1, -1, -1, 1] for h in q}; c = c * [-1, 1, 1]; a = a[:, ::-1]
        for h in q:
            q[h] = seguido(q[h])
    # rumbo y centro: de frente en promedio; la pareja, uno a cada lado del centro
    if e.get('con'):
        ps = [abre(x) for x in sorted([e['t'], e['con']])]
        tt = t0 + t
        A, B = (np.mean([p['cad'][int(x / p['dt'])] for x in tt], axis=0) for p in ps)
        cen = np.mean([[p['cad'][int(x / p['dt'])] for x in tt] for p in ps], axis=(0, 1))
        rumbo = 0.0
        # la linea entre los dos, en promedio de angulo doble porque se cambian de lado
        v = np.array([ps[1]['cad'][int(x / ps[1]['dt'])] - ps[0]['cad'][int(x / ps[0]['dt'])] for x in tt])
        ang = np.angle(np.mean(np.exp(2j * np.arctan2(v[:, 2], v[:, 0])))) / 2
        rumbo = ang
    else:
        F = Rot.from_quat(q['Hips']).as_matrix()[:, :, 2]
        m = slice(None) if 'L' in e else slice(0, max(2, int(.4 * fps)))
        rumbo = -np.arctan2(np.mean(F[m, 0]), np.mean(F[m, 2]))
        cen = np.mean(c[m], axis=0)
    Y = ry(np.full(len(c), rumbo))
    q = {h: gira(v, Y) for h, v in q.items()}
    piso = 0.0 if e.get('sienta') else T['piso']
    c = np.einsum('nij,nj->ni', Y, c - np.array([cen[0], piso, cen[2]]))
    if e.get('sienta'):
        c[:, 1] -= np.median(c[:, 1])
        c[:, [0, 2]] *= .6
    if e.get('cabeza'):
        # sentado, pero con la cabeza de quien toma de pie: se va atras con la botella
        o = en(abre(e['cabeza']), CLIPS['toma_b']['d'] + t - t[0])[0]; aqui = Rot.from_quat(q['Spine2']) * Rot.from_quat(o['Spine2']).inv()
        for h in ('Neck', 'Head'):
            q[h] = seguido((aqui * Rot.from_quat(o[h])).as_quat())
    # con el vaso: codo doblado, el vaso derecho; al tomar se lo lleva a la boca y lo empina
    if e.get('vaso'):
        cab = np.median(Rot.from_quat(q['Head']).as_matrix()[:, :, 2], axis=0)
        fr = Rot.from_quat(q['Spine2']).as_matrix()
        reposo = np.einsum('nij,j->ni', fr, np.array([-.185, .02, .315])) + np.array([0, .33, 0])
        up = np.broadcast_to([0., 1, 0], reposo.shape)
        if e['vaso'] == 'toma':
            # Los tiempos son los de la captura, que es de alguien tomando de verdad: el vaso llega a la boca,
            # la cabeza se va atras con el vaso y vuelve, y despues es que baja la mano.
            t = t - t[0] + CLIPS['toma_a']['d']
            Hm = Rot.from_quat(q['Head']).as_matrix()
            pit = np.arcsin(np.clip(Hm[:, 1, 2], -1, 1))
            k = smooth((t - 1.50) / .62) * (1 - smooth((t - 3.50) / .72))
            tau = np.radians(np.clip(22 + (low(pit, fps, 3.0) + .45) / 1.23 * 58, 8, 82)) * smooth((k - .55) / .45)
            if e.get('pico'):        # la botella se empina mas que el vaso: el fondo termina mas alto que la boca
                tau = tau * 1.22 + np.radians(8) * smooth((k - .55) / .45)
            # el vaso y la mano son una sola pieza: se empinan juntos alrededor del labio
            lado = unit(Hm[:, :, 0] * [1, 0, 1]); del_ = np.cross(lado, [0., 1, 0])
            ct, st = np.cos(tau)[:, None], np.sin(tau)[:, None]
            eje = up * ct - del_ * st                      # del fondo del vaso al borde
            hacia = -(del_ * ct + up * st)                 # del centro del vaso a la boca
            ded = unit(lado * .88 - hacia * .47)
            palma = np.cross(ded, eje)
            labio = np.einsum('nij,j->ni', Hm, np.array([0, .004, .143])) + cadena(q, None)
            boca = labio - (ded * .121 - palma * .042 + (eje * .088 + hacia * .004 if e.get('pico') else eje * .057 + hacia * .037))
            # sube y baja por delante, sin rozarse el pecho
            mano = reposo * (1 - k[:, None]) + boca * k[:, None] + np.einsum('nij,j->ni', fr, np.array([-.02, 0, .05])) * np.sin(np.pi * k)[:, None]
            d0 = unit(np.einsum('nij,j->ni', fr, np.array([.62, .05, .75])))
            w = smooth(k)[:, None]
            ded = unit(d0 * (1 - w) + ded * w); pul = unit(up * (1 - w) + eje * w)
            brazos(q, 'Right', mano, np.einsum('nij,j->ni', fr, np.array([-.45, -.9, -.35])) * (1 - w) + np.einsum('nij,j->ni', fr, np.array([-.62, -.90, .30])) * w, ded, pul, hombro=cadena(q, 'Spine2') + np.einsum('nij,j->ni', fr, HOMBRO_EN))
        elif e['vaso'] in ('salud', 'brinda'):
            # la botella arriba y al frente, o chocada con la de quien esta enfrente. La muneca se dobla lo que se dobla una de verdad
            en_ = lambda v: np.einsum('nij,j->ni', fr, np.array(v, float)); x = t - t[0]; D = x[-1]
            if e['vaso'] == 'salud':
                k = smooth((x - .10) / .50) * (1 - smooth((x - (D - .95)) / .75)); meta = en_([-.155, .315 + .02, .355]) + np.array([0, .33, 0]); meta[:, 1] += .022 * np.sin(2 * np.pi * 1.7 * x) * k; ladea = 17.0; polo2 = [-.80, -.62, .05]; d1 = [.50, .02, .86]
            else:
                k = smooth((x - .12) / .62) * (1 - smooth((x - 1.45) / .80)); meta = np.zeros((len(x), 3)); meta[:] = [-.062, .335 + .02, .440]; toque = np.exp(-((x - .86) / .07) ** 2); meta[:, 2] += .020 * toque; ladea = 6.0; polo2 = [-.62, -.80, -.10]; d1 = [.50, .02, .86]
            w = k[:, None]; mano = reposo * (1 - w) + meta * w + en_([-.03, .015, .03]) * np.sin(np.pi * k)[:, None]
            la = np.radians(ladea) * k; fz = unit(fr[:, :, 2] * [1, 0, 1]); eje = up * np.cos(la)[:, None] - fz * np.sin(la)[:, None]
            ded = unit(en_([.62, .05, .75]) * (1 - w) + en_(d1) * w); ded = unit(ded - (ded * eje).sum(-1, keepdims=True) * eje)
            brazos(q, 'Right', mano, en_([-.45, -.9, -.35]) * (1 - w) + en_(polo2) * w, ded, eje)
        elif e['vaso'] == 'cuida':
            # agachado, pero la cerveza no se bota: la aparta de la rodilla y la mantiene derecha
            lado = unit(Rot.from_quat(q['Hips']).as_matrix()[:, :, 0] * [1, 0, 1]); fz = np.cross(lado, [0., 1, 0])
            hb = cadena(q, 'Spine2') + np.einsum('nij,j->ni', fr, HOMBRO_EN)
            k = smooth((.90 - c[:, 1]) / .30)[:, None]
            # medido desde el hombro: medido desde la cadera, al doblarse la mano le pasaria por dentro del hombro
            mano = hb + lado * (-.057 - .213 * k) + up * (-.30 + .18 * k) + fz * (.235 + .065 * k)
            brazos(q, 'Right', mano, -lado * .75 - up * .55 - fz * .25, unit(fz * .95 + lado * .25), up + 0, hombro=hb)
        else:
            vai = c[:, 0] - c[:, 0].mean()
            d_, p_ = [.62, .05, .75], [-.45, -.9, -.35]
            if e['vaso'] == 'bajo':              # suelta, a la altura del cinturon
                reposo = np.einsum('nij,j->ni', fr, np.array([-.250, -.115, .255])) + np.array([0, .33, 0]); d_, p_ = [.34, -.10, .93], [-.40, -.75, -.60]
            elif e['vaso'] == 'muslo':           # sentado: la botella parada en la pierna
                reposo = np.zeros((len(c), 3)); reposo[:] = [-.150, .205, .300]; d_, p_ = [.42, .0, .90], [-.75, -.65, -.25]
            reposo = reposo + np.stack([vai * .25, np.abs(vai) * .1, 0 * vai], 1)
            ded = unit(np.einsum('nij,j->ni', fr, np.array(d_)))
            eje = up + 0
            if e['vaso'] != True:
                ded = unit(ded * [1, .4, 1]); eje = unit(up - (up * ded).sum(-1, keepdims=True) * ded)
            brazos(q, 'Right', reposo, np.einsum('nij,j->ni', fr, np.array(p_)), ded, eje)
            if e['t'] == '55_02':        # baila solo: el otro brazo tampoco abraza a nadie
                izq = np.einsum('nij,j->ni', fr, np.array([.27, -.03, .20])) + np.array([0, .33, 0]) + np.stack([vai * .5, np.abs(vai) * .5, -vai * .6], 1)
                brazos(q, 'Left', izq, np.einsum('nij,j->ni', fr, np.array([.6, -.7, -.5])), unit(np.einsum('nij,j->ni', fr, np.array([-.25, .25, .9]))), np.einsum('nij,j->ni', fr, np.array([-.55, .8, 0])))
    if e.get('palmas'):
        fr = Rot.from_quat(q['Spine2']).as_matrix()
        w = .5 - .5 * np.cos(2 * np.pi * e['palmas'] * t / e['L'])
        for lado, s in (('Left', 1), ('Right', -1)):
            m = np.stack([s * (.035 + .13 * w), .07 + .02 * w - (0 if s > 0 else .02), .27 + 0 * w], 1)
            mano = np.einsum('nij,nj->ni', fr, m) + np.array([0, .33, 0])
            brazos(q, lado, mano, np.einsum('nij,j->ni', fr, np.array([s * .8, -.6, -.1])), unit(np.einsum('nij,j->ni', fr, np.array([-s * .12, .75, .65]))), np.einsum('nij,j->ni', fr, np.array([-s * .15, .55, -.75])) + 0)
    if (e.get('sienta') and e.get('vaso') != 'toma') or nom.startswith(('para', 'vaso', 'aplaude', 'oye', 'brinda')):
        # ven el juego: ni al piso ni al techo
        M = Rot.from_quat(q['Head']).as_matrix()
        pit = np.median(np.arcsin(np.clip(-M[:, 1, 2], -1, 1)))
        if abs(pit) > .1:
            corr = Rot.from_rotvec(np.array([-(pit - .06 * np.sign(pit)), 0, 0]))
            q['Head'] = seguido((Rot.from_quat(q['Head']) * corr).as_quat())
            q['Neck'] = seguido((Rot.from_quat(q['Neck']) * Rot.from_rotvec(np.array([-pit * .4, 0, 0]))).as_quat())
    if nom in ('feliz_b', 'salud_b'):
        # este festejo brinca por media cancha: que brinque en su sitio, que hay gente sentada al lado
        from scipy.ndimage import gaussian_filter1d
        c[:, [0, 2]] -= .88 * gaussian_filter1d(c[:, [0, 2]], 3, axis=0, mode='nearest')
    if nom.startswith('quita'):
        # donde pisa al volver es donde estaba: lo que le falto a la toma se reparte en la vuelta
        u = smooth((t - t[0] - 1.0) / 1.4)[:, None]; c[:, [0, 2]] -= (c[-1, [0, 2]] - c[0, [0, 2]]) * u
    fila = np.concatenate([seguido(q[h]) for h in HUESOS] + [c, a], 1).astype(np.float32)
    assert np.isfinite(fila).all(), nom
    # Entre un renglon y otro el juego mezcla en linea recta: si un hueso da un salto, el brazo sale disparado.
    for h in HUESOS:
        s_ = np.degrees(2 * np.arccos(np.clip(np.abs((unit(q[h][1:]) * unit(q[h][:-1])).sum(1)), 0, 1)))
        if s_.max() > 45:
            print('   OJO %s: %s salta %.0f grados en el renglon %d' % (nom, h, s_.max(), s_.argmax()))
    inf = dict(n=len(fila), dura=float(t[-1] - t[0]), vuelta='L' in e, golpes=e.get('baila', 0), sienta=bool(e.get('sienta')))
    print('%-10s %-6s filas %4d  dura %.2f  cadera %.2f a %.2f  lejos %.2f  alza %.2f' % (nom, e['t'], len(fila), inf['dura'], c[:, 1].min(), c[:, 1].max(), np.abs(c[:, [0, 2]]).max(), a.max()) + ('  tuerce %.0f' % max(TUERCE) if TUERCE else ''))
    return fila, inf


if __name__ == '__main__':
    import json
    filas = []; ind = {}; k = 0
    for n, e in CLIPS.items():
        f, inf = saca(n, e)
        ind[n] = dict(fila=k, **inf); k += len(f)
        filas.append(f)
    F = np.concatenate(filas)
    print('filas', F.shape, 'maximo', np.abs(F).max())
    np.savez(OUT, f=F, i=json.dumps(ind))
