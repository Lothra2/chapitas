"""Lee los lanzamientos descargados de OpenBiomechanics y los deja en obp_pitch.pkl,
en el marco del juego: +X la izquierda del pitcher (mirando al home), +Y arriba,
+Z hacia el home. Los zurdos quedan reflejados como derechos.

Uso: python3 leer.py CARPETA metadata.csv poi_metrics.csv
La carpeta necesita:
    obp_pc3d/*FF*.c3d                        los lanzamientos que interesan
    obp_dl_pitch/pitching_landmarks.zip      los centros de articulacion
Los dos .csv vienen del repositorio de OpenBiomechanics (baseball_pitching/data).
"""
import sys, os, glob, csv, pickle, zipfile
import numpy as np
import pandas as pd
import ezc3d

S = sys.argv[1].rstrip('/') + '/'
META, POI = sys.argv[2], sys.argv[3]

# Nombre en el juego -> nombre en landmarks.csv. "r" es el lado que lanza.
MAP = {
    'rear_hip': 'right_hip', 'lead_hip': 'left_hip', 'rear_knee_jc': 'rkjc', 'lead_knee_jc': 'lkjc',
    'rear_ankle_jc': 'rajc', 'lead_ankle_jc': 'lajc', 'shoulder_jc': 'rsjc', 'elbow_jc': 'rejc',
    'wrist_jc': 'rwjc', 'hand_jc': 'rhjc', 'glove_shoulder_jc': 'lsjc', 'glove_elbow_jc': 'lejc',
    'glove_wrist_jc': 'lwjc', 'glove_hand_jc': 'lhjc', 'centerofmass': 'com',
}
TIEMPOS = ('pkh_time', 'fp_10_time', 'fp_100_time', 'MER_time', 'BR_time', 'MIR_time')


def marco(a, side):
    """Laboratorio (x al home, y a la izquierda, z arriba) -> juego."""
    return np.stack([a[:, 1] * (1 if side == 'R' else -1), a[:, 2], a[:, 0]], 1)


meta = {r['filename_new']: r for r in csv.DictReader(open(META))}
brazo = {r['session_pitch']: (r['p_throws'], float(r['arm_slot'])) for r in csv.DictReader(open(POI))}
files = sorted(glob.glob(S + 'obp_pc3d/*FF*.c3d'))
ids = {meta[os.path.basename(f)]['session_pitch'] for f in files if os.path.basename(f) in meta}

with zipfile.ZipFile(S + 'obp_dl_pitch/pitching_landmarks.zip') as Z:
    trozos = pd.read_csv(Z.open('landmarks.csv'), chunksize=200000)
    lm = pd.concat([c[c.session_pitch.isin(ids)] for c in trozos])

out = {}
for f in files:
    r = meta.get(os.path.basename(f))
    if not r or r['session_pitch'] not in brazo:
        continue
    sp = r['session_pitch']
    side, slot = brazo[sp]
    g = lm[lm.session_pitch == sp]
    c = ezc3d.c3d(f)
    lab = [x.strip() for x in c['parameters']['POINT']['LABELS']['value']]
    P = c['data']['points'][:3]
    mk = {}
    for i, n in enumerate(lab):
        if side == 'L' and n[0] in 'LR' and n != 'T10':
            n = ('R' if n[0] == 'L' else 'L') + n[1:]
        mk[n] = marco(P[:, i, :].T, side)
    jc = {v: marco(g[[k + '_x', k + '_y', k + '_z']].values, side) for k, v in MAP.items()}
    out[sp] = dict(
        id=sp, ses=r['session'], side=side, slot=slot, H=float(r['session_height_m']),
        v=float(r['pitch_speed_mph']), t=g.time.values, mk=mk, jc=jc,
        **{k: float(g[k].iloc[0]) for k in TIEMPOS},
    )
    # Los marcadores y los centros de articulacion tienen que contar la misma historia.
    m = (mk['RANK'] + mk['RMANK']) / 2
    if len(m) == len(g):
        print(sp, side, round(slot), 'tobillo contra marcadores', round(float(np.nanmax(np.abs(m - jc['rajc']))), 4), 'm')
    else:
        print(sp, side, round(slot), 'OJO largos distintos', len(m), len(g))

pickle.dump(out, open(S + 'obp_pitch.pkl', 'wb'))
print(len(out), 'lanzamientos')
