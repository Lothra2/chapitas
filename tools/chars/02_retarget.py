#!/usr/bin/env python3
"""Stage 02: clean the captured landmarks, rebuild root motion and retarget to the shared skeleton.

  python3 02_retarget.py [clip ...]

Reads  work/pose/<video>.npz (+ _hands.npz) and work/chars/rick_skeleton.json
Writes work/clips/<clip>.npz   (pose-basis quaternions per bone + Hips location, 60 fps)
       work/clips/<clip>.json  (events / measurements)
"""
import os, sys, json
import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chapi_common as C
import chapi_mocap as M
from chapi_mocap import *

SRC_FPS = 30.0
FPS = 60.0
IMG_W, IMG_H = 1080, 1920
FOCAL = 1400.0            # px at 1920 long side (about 26 mm equivalent, iPhone main camera video)

# vp = vanishing point of the vertical door edges (px, 1080x1920), measured with calib_vp.py.
# It gives the direction of gravity in the camera frame (the phone is pitched ~6 deg down and slightly rolled).
VIDEOS = {
    '2753': dict(kind='pitch', vp=(702.2, 15286.4)),
    '2754': dict(kind='pitch', vp=(605.0, 15774.8)),
    '2755': dict(kind='bat', vp=(938.3, 13932.8)),
    '2756': dict(kind='bat', vp=(1225.0, 14262.1)),
}

CLIPS = {
    'pitch_a': dict(video='2753', f0=24, f1=96),
    'bat_swing_a': dict(video='2756', f0=30, f1=73),
}


def log(*a):
    print('[02]', *a, flush=True)


# --------------------------------------------------------------------------------------
# 1. raw landmarks -> cleaned camera-space joints
# --------------------------------------------------------------------------------------
def load_video(vid):
    d = np.load(os.path.join(C.WORK, 'pose', vid + '.npz'))
    img = d['img'].astype(float)        # (V,T,33,5)
    wld = d['world'].astype(float)      # (V,T,33,3)
    img_m = np.nanmedian(img, axis=0)
    wld_m = np.nanmedian(wld, axis=0)
    spread = np.nanstd(wld, axis=0).mean(-1)     # (T,33) disagreement between passes (m)
    return img_m, wld_m, spread


def solve_translation(wld, img, vis, focal=FOCAL):
    """Per-frame camera-space position of the world-landmark origin (mid hip), from 2D landmarks.
    Linear least squares:  (W + T).x - xn (W + T).z = 0 ,  same for y."""
    T = wld.shape[0]
    out = np.zeros((T, 3))
    use = [LSH, RSH, LHIP, RHIP, LEL, REL, LKNEE, RKNEE, LANK, RANK, LWR, RWR, NOSE]
    for t in range(T):
        xn = (img[t, use, 0] * IMG_W - IMG_W / 2) / focal
        yn = (img[t, use, 1] * IMG_H - IMG_H / 2) / focal
        W = wld[t, use]
        w = np.clip(vis[t, use], 0.05, 1.0)
        # ignore points outside the picture (extrapolated by the model)
        inside = (img[t, use, 0] > 0.0) & (img[t, use, 0] < 1.0) & (img[t, use, 1] > 0.0) & (img[t, use, 1] < 1.0)
        w = w * np.where(inside, 1.0, 0.05)
        A = np.zeros((2 * len(use), 3)); b = np.zeros(2 * len(use))
        A[0::2, 0] = 1; A[0::2, 2] = -xn; b[0::2] = -(W[:, 0] - xn * W[:, 2])
        A[1::2, 1] = 1; A[1::2, 2] = -yn; b[1::2] = -(W[:, 1] - yn * W[:, 2])
        ww = np.repeat(w, 2)
        out[t] = np.linalg.lstsq(A * ww[:, None], b * ww, rcond=None)[0]
    return out


def clean_video(vid):
    kind = VIDEOS[vid]['kind']
    img, wld, spread = load_video(vid)
    T = wld.shape[0]
    vis = img[..., 3]
    # mid-hip centred already; light zero-phase smoothing in 30 fps domain
    trans = solve_translation(wld, img, vis)
    cam = wld + trans[:, None, :]                 # camera space, metres (x right, y down, z away)
    return dict(kind=kind, cam=cam, trans=trans, vis=vis, img=img, spread=spread, T=T)


def camera_rotation(vid):
    """Rotation taking camera-space vectors (x right, y down, z away) to char space (+Y up along gravity).
    pitch clips: he faces the camera, so +Z_char = horizontal direction toward the camera.
    bat clips:   the camera is the pitcher = the batter's left, so +X_char = toward the camera."""
    v = VIDEOS[vid]
    g = unit(np.array([(v['vp'][0] - IMG_W / 2) / FOCAL, (v['vp'][1] - IMG_H / 2) / FOCAL, 1.0]))   # gravity (down)
    up = -g
    b = np.array([0, 0, -1.0])
    toward = unit(b - (b @ up) * up)
    if v['kind'] == 'pitch':
        zc = toward; xc = np.cross(up, zc)
    else:
        xc = toward; zc = np.cross(xc, up)
    return np.stack([xc, up, zc], axis=0)        # rows: char = Rm @ cam


# --------------------------------------------------------------------------------------
# 2. segment frames -> world delta rotations
# --------------------------------------------------------------------------------------
def segment_frames(P, rest=False, fps=FPS):
    """P: (T,33,3) landmarks in char space (or (1,33,3) rest landmarks). Returns dict of (T,3,3) frames."""
    F = {}
    midhip = (P[:, LHIP] + P[:, RHIP]) / 2
    midsh = (P[:, LSH] + P[:, RSH]) / 2
    spine = unit(midsh - midhip)
    F['pelvis'] = frame(P[:, LHIP] - P[:, RHIP], spine)
    F['chest'] = frame(P[:, LSH] - P[:, RSH], spine)
    if rest:
        F['head'] = np.eye(3)[None]
    else:
        ears = P[:, LEAR] - P[:, REAR]
        faceup = (P[:, LEYE] + P[:, REYE]) / 2 - (P[:, LMOUTH] + P[:, RMOUTH]) / 2
        F['head'] = frame(ears, faceup)
    for side, sh, el, wr, idx, pk in (('L', LSH, LEL, LWR, LINDEX, LPINKY), ('R', RSH, REL, RWR, RINDEX, RPINKY)):
        d1 = unit(P[:, el] - P[:, sh]); d2 = unit(P[:, wr] - P[:, el])
        h = np.cross(d1, d2)
        if not rest:
            h = lowpass(h, 7.0, fps)
        F['uarm' + side] = frame(d1, h)
        F['farm' + side] = frame(d2, h)
        F['hand' + side] = frame((P[:, idx] + P[:, pk]) / 2 - P[:, wr], P[:, idx] - P[:, pk])
    for side, hip, kn, an, heel, toe in (('L', LHIP, LKNEE, LANK, LHEEL, LTOE), ('R', RHIP, RKNEE, RANK, RHEEL, RTOE)):
        d1 = unit(P[:, kn] - P[:, hip]); d2 = unit(P[:, an] - P[:, kn])
        if rest:
            h = np.array([[1.0, 0, 0]])
        else:
            f = unit(P[:, toe] - P[:, heel])
            fb = unit(np.cross(f, d2)) * 0.6 + unit(P[:, LHIP] - P[:, RHIP]) * 0.4
            h = lowpass(np.cross(d1, d2), 7.0, fps) + 0.12 * fb
        F['thigh' + side] = frame(d1, h)
        F['shin' + side] = frame(d2, h)
        f = P[:, toe] - P[:, heel]
        if rest:
            lat = np.cross(np.array([[0, 1.0, 0]]), f)
        else:
            lat = np.cross(P[:, an] - P[:, heel], f)
        F['foot' + side] = frame(f, lat)
    return F


def delta(Ft, Fr):
    return Ft @ np.swapaxes(Fr, -1, -2)


def retarget(P, skel):
    """P: (T,33,3) char-space landmarks. Returns Rd: dict bone -> (T,3,3)."""
    T = P.shape[0]
    Fr = segment_frames(skel.rest_landmarks()[None], rest=True)
    Ft = segment_frames(P)
    D = {k: delta(Ft[k], Fr[k]) for k in Ft}
    D['pelvis'] = smooth_rotations(D['pelvis'], 6.0, FPS)
    D['chest'] = smooth_rotations(D['chest'], 8.0, FPS)
    D['head'] = smooth_rotations(D['head'], 5.0, FPS)
    Rd = {}
    Rd['Hips'] = D['pelvis']
    Rd['Spine'] = slerp_mats(D['pelvis'], D['chest'], 0.25)
    Rd['Spine1'] = slerp_mats(D['pelvis'], D['chest'], 0.6)
    Rd['Spine2'] = D['chest']
    Rd['Neck'] = slerp_mats(D['chest'], D['head'], 0.45)
    Rd['Head'] = D['head']
    for side, s in (('Left', 'L'), ('Right', 'R')):
        Rd[side + 'Shoulder'] = D['chest']
        Rd[side + 'Arm'] = D['uarm' + s]
        Rd[side + 'ForeArm'] = D['farm' + s]
        Rd[side + 'Hand'] = D['farm' + s]
        Rd[side + 'UpLeg'] = D['thigh' + s]
        Rd[side + 'Leg'] = D['shin' + s]
        Rd[side + 'Foot'] = smooth_rotations(D['foot' + s], 6.0, FPS)
        Rd[side + 'ToeBase'] = Rd[side + 'Foot']
    for n in skel.order:
        if n not in Rd:
            Rd[n] = Rd[skel.parent[n]]
    return Rd


def floor_points(skel, Rd, heads):
    """Trajectories of sole points (heel, ball, toe tip) of both feet."""
    pts = {}
    for side in ('Left', 'Right'):
        a = skel.head[side + 'Foot']; ball = skel.head[side + 'ToeBase']; tip = skel.tail[side + 'ToeBase']
        f = tip - a; f[1] = 0; f = unit(f)
        heel = np.array([a[0], 0.0, a[2]]) - f * 0.055
        pts[side + 'Heel'] = skel.point(Rd, heads, side + 'Foot', heel)
        pts[side + 'Ball'] = skel.point(Rd, heads, side + 'Foot', np.array([ball[0], 0.0, ball[2]]))
        pts[side + 'Tip'] = skel.point(Rd, heads, side + 'ToeBase', np.array([tip[0], 0.0, tip[2]]))
    return pts


# --------------------------------------------------------------------------------------
def build_clip(name, skel, cache):
    spec = CLIPS[name]
    vid = spec['video']
    if vid not in cache:
        cache[vid] = clean_video(vid)
    v = cache[vid]
    kind = v['kind']
    f0, f1 = spec['f0'], min(spec['f1'], v['T'] - 1)
    Rcw = camera_rotation(vid)
    P30 = v['cam'] @ Rcw.T                                 # (T,33,3) char axes, camera origin
    # scale the subject to the character (leg length)
    leg_m = np.nanmedian(np.linalg.norm(P30[:, LKNEE] - P30[:, LHIP], axis=-1) + np.linalg.norm(P30[:, LANK] - P30[:, LKNEE], axis=-1))
    leg_c = skel.length['LeftUpLeg'] + skel.length['LeftLeg']
    scale = leg_c / leg_m
    P30 = P30 * scale
    P30 = np.stack([savgol(P30[:, j]) for j in range(33)], axis=1)
    P, tn = resample(P30, SRC_FPS, FPS, f0 / SRC_FPS, f1 / SRC_FPS)
    T = P.shape[0]
    Rd = retarget(P, skel)
    # root: mocap mid-hip -> Hips head
    midhip = (P[:, LHIP] + P[:, RHIP]) / 2
    rest_mid = (skel.head['LeftUpLeg'] + skel.head['RightUpLeg']) / 2
    root = midhip + Rd['Hips'] @ (skel.head['Hips'] - rest_mid)
    root = lowpass(root, 6.0, FPS)
    heads = skel.fk(Rd, root)
    fp = floor_points(skel, Rd, heads)
    low = np.min(np.stack([p[:, 1] for p in fp.values()], axis=1), axis=1)
    lowf = lowpass(low, 6.0, FPS)
    cam_pos = np.array([0.0, -np.median(lowf), 0.0])
    root[:, 1] -= lowf
    # start at origin (between the feet at clip start)
    heads = skel.fk(Rd, root)
    mid_feet = (heads['LeftFoot'][0] + heads['RightFoot'][0]) / 2
    root[:, 0] -= mid_feet[0]; root[:, 2] -= mid_feet[2]
    cam_pos[0] -= mid_feet[0]; cam_pos[2] -= mid_feet[2]
    B = skel.pose_basis(Rd)
    quats = np.stack([quat_continuity(R.from_matrix(B[n]).as_quat()) for n in skel.order], axis=1)   # (T,nb,4) xyzw
    loc = (root - skel.head['Hips']) @ skel.rest['Hips']        # Rest^T @ delta, row-vector form
    os.makedirs(os.path.join(C.WORK, 'clips'), exist_ok=True)
    np.savez_compressed(os.path.join(C.WORK, 'clips', name + '.npz'), quats=quats, loc=loc, root=root,
                        bones=np.array(skel.order), fps=FPS, src_times=tn,
                        cam_pos=cam_pos, cam_R=Rcw.T, focal=FOCAL)
    meta = dict(name=name, duration=(T - 1) / FPS, fps=FPS, loop=False, source='IMG_%s.mov' % vid, source_id=vid, frames=T)
    C.save_json(os.path.join(C.WORK, 'clips', name + '.json'), meta, indent=1)
    log(name, 'frames', T, 'scale %.3f' % scale, 'root travel', np.round(root[-1] - root[0], 3))


def savgol(x, win=5, poly=2):
    from scipy.signal import savgol_filter
    return savgol_filter(x, win, poly, axis=0, mode='interp')


def main():
    names = [a for a in sys.argv[1:] if not a.startswith('-')] or list(CLIPS.keys())
    skel = M.Skeleton(os.path.join(C.WORK, 'chars', 'rick_skeleton.json'))
    cache = {}
    for n in names:
        build_clip(n, skel, cache)


if __name__ == '__main__':
    main()
