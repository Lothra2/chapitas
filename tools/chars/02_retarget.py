#!/usr/bin/env python3
"""Stage 02: reference videos -> pitching clips on the shared skeleton.

  python3 02_retarget.py            builds pitch_yo_idle, pitch_yo_a, pitch_yo_b (+ measured swing timings)

Reads  work/pose/<video>.npz (2D + world landmarks from stage 01) and work/chars/chamo_skeleton.json
Writes work/solve/solve_<video>.npz   cached monocular 3D solve (chapi_solve)
       work/clips/<clip>.npz / .json  60 fps tracks + events
       work/clips/_stances.npz        frame 0 of pitch_yo_idle
       work/clips/_reference.json     timings measured on the two batting reference videos

Method: 3D joints (chapi_solve) -> zero-phase adaptive low-pass -> 60 fps -> control tracks of the rig
(pelvis, chest, head, wrists, ankles; chapi_rig) -> feet locked to the ground during the annotated
contacts -> analytic IK.  Every pitch starts and ends on frame 0 of pitch_yo_idle: the capture is blended
in from the idle pose, and after the follow-through the character steps back to the stance.
(Batting is procedural in the game; the batting videos are only measured.)
"""
import os, sys
import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chapi_common as C
import chapi_mocap as M
from chapi_mocap import *
import chapi_rig as G
from chapi_rig import *
from chapi_clip import *

SRC_FPS = 30.0
IMG_W, IMG_H = 1080, 1920
FOCAL = 1400.0            # px at 1920 long side (about 26 mm equivalent, phone main camera video)

# vp = vanishing point of vertical edges (px, 1080x1920), measured with calib_vp.py: gives gravity in the camera frame.
# contacts = (first frame, last frame, kind) at 30 fps, per foot; together = frames where both hands touch.
VIDEOS = {
    '2753': dict(kind='pitch', vp=(702.2, 15286.4), frames=100, together=[(27, 40, 0.07)],
                 contacts=dict(L=[(0, 36, 'flat'), (63, 120, 'flat')], R=[(0, 68, 'flat'), (69, 74, 'toe')])),
    '2754': dict(kind='pitch', vp=(605.0, 15774.8), together=[(32, 48, 0.07)],
                 contacts=dict(L=[(0, 56, 'flat'), (71, 92, 'flat')], R=[(0, 78, 'flat'), (79, 82, 'toe')])),
    '2755': dict(kind='bat', vp=(938.3, 13932.8), together=[(0, 51, 0.085)],
                 contacts=dict(L=[(0, 33, 'flat'), (38, 51, 'flat')], R=[(0, 40, 'flat'), (41, 51, 'toe')])),
    '2756': dict(kind='bat', vp=(1225.0, 14262.1), together=[(0, 73, 0.085)],
                 contacts=dict(L=[(0, 44, 'flat'), (50, 73, 'flat')], R=[(0, 51, 'flat'), (52, 73, 'toe')])),
}
BODY = BODY_KEYS + ['knL', 'knR']
IDLE = 'pitch_yo_idle'


def log(*a):
    print('[02]', *a, flush=True)


# --------------------------------------------------------------------------------------
# camera + 3D solve
# --------------------------------------------------------------------------------------
def camera_rotation(vid):
    """Rotation taking camera-space vectors (x right, y down, z away) to char space (+Y up along gravity).
    pitch videos: the subject faces the camera, so +Z_char = horizontal direction toward the camera.
    bat videos:   the camera is where the pitcher stands = the batter's left, so +X_char = toward the camera."""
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


def solve_translation(wld, img, vis, focal=FOCAL):
    """Per-frame camera-space position of the world-landmark origin (mid hip) from the 2D landmarks."""
    T = wld.shape[0]
    out = np.zeros((T, 3))
    use = [LSH, RSH, LHIP, RHIP, LEL, REL, LKNEE, RKNEE, LANK, RANK, LWR, RWR, NOSE]
    for t in range(T):
        xn = (img[t, use, 0] * IMG_W - IMG_W / 2) / focal
        yn = (img[t, use, 1] * IMG_H - IMG_H / 2) / focal
        W = wld[t, use]
        w = np.clip(vis[t, use], 0.05, 1.0)
        inside = (img[t, use, 0] > 0.0) & (img[t, use, 0] < 1.0) & (img[t, use, 1] > 0.0) & (img[t, use, 1] < 1.0)
        w = w * np.where(inside, 1.0, 0.05)
        A = np.zeros((2 * len(use), 3)); b = np.zeros(2 * len(use))
        A[0::2, 0] = 1; A[0::2, 2] = -xn; b[0::2] = -(W[:, 0] - xn * W[:, 2])
        A[1::2, 1] = 1; A[1::2, 2] = -yn; b[1::2] = -(W[:, 1] - yn * W[:, 2])
        ww = np.repeat(w, 2)
        out[t] = np.linalg.lstsq(A * ww[:, None], b * ww, rcond=None)[0]
    return out


def load_pose(vid):
    d = np.load(os.path.join(C.WORK, 'pose', vid + '.npz'))
    return d['img'].astype(float), d['world'].astype(float)


def load_solved(vid, skel):
    p = os.path.join(C.WORK, 'solve', 'solve_%s.npz' % vid)
    if os.path.exists(p):
        return np.load(p)
    import chapi_solve as S
    v = VIDEOS[vid]
    img_all, wld_all = load_pose(vid)
    img = np.nanmedian(img_all, 0); wld = np.nanmedian(wld_all, 0)
    px = img[..., :2] * [IMG_W, IMG_H]
    spread = np.nanstd(img_all[..., :2] * [IMG_W, IMG_H], axis=0).mean(-1)
    vis = img[..., 3]
    T = min(len(px), v.get('frames', len(px)))
    px, wld, vis, spread, img = px[:T], wld[:T], vis[:T], spread[:T], img[:T]
    Rcw = camera_rotation(vid); up = Rcw[1]
    leg_m = np.median(np.linalg.norm(wld[:, LKNEE] - wld[:, LHIP], axis=-1) + np.linalg.norm(wld[:, LANK] - wld[:, LKNEE], axis=-1)
                      + np.linalg.norm(wld[:, RKNEE] - wld[:, RHIP], axis=-1) + np.linalg.norm(wld[:, RANK] - wld[:, RKNEE], axis=-1)) / 2
    scale = (skel.length['LeftUpLeg'] + skel.length['LeftLeg']) / leg_m
    trans = solve_translation(wld * scale, img, vis)
    cont = {k: [(a, min(b, T - 1), c) for a, b, c in vv if a < T] for k, vv in v['contacts'].items()}
    log('solving', vid, '(%d frames)' % T)
    res = S.solve(px, wld, vis, spread, up, FOCAL, (IMG_W, IMG_H), scale, cont, v['together'], init_trans=trans, iters=40, verbose=0)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, X=res['X'], h_cam=res['h_cam'], up=up, Rcw=Rcw, scale=scale)
    log('  reprojection px: median %.1f p90 %.1f' % (np.median(res['reproj_px']), np.percentile(res['reproj_px'], 90)))
    return np.load(p)


# --------------------------------------------------------------------------------------
# filtering
# --------------------------------------------------------------------------------------
def adaptive_lp(x, fps, lo=3.5, hi=12.0, v0=0.25, v1=1.5):
    """Zero-phase low-pass whose cutoff follows the local speed: slow parts are smoothed hard (no jitter),
    fast parts keep their detail (peak speeds survive). x: (T, J, 3) positions."""
    xl = lowpass(x, lo, fps); xh = lowpass(x, hi, fps)
    v = np.linalg.norm(np.gradient(xh, axis=0), axis=-1) * fps
    w = np.clip(lowpass(sstep(v, v0, v1), 6.0, fps), 0, 1)
    return xl + (xh - xl) * w[..., None]


def adaptive_rot(Rm, fps, lo=3.5, hi=11.0, v0=1.0, v1=5.0):
    Rlo = smooth_rotations(Rm, lo, fps); Rhi = smooth_rotations(Rm, hi, fps)
    rv = (R.from_matrix(Rhi[1:]) * R.from_matrix(Rhi[:-1]).inv()).as_rotvec()
    sp = np.linalg.norm(rv, axis=1) * fps
    sp = np.concatenate([sp[:1], sp])
    w = np.clip(lowpass(sstep(sp, v0, v1), 6.0, fps), 0, 1)
    return slerp_mats(Rlo, Rhi, w)


def soft_clip(x, a, lim):
    """Identity up to a, then saturates smoothly at lim."""
    ax = np.abs(x)
    return np.sign(x) * np.where(ax < a, ax, a + (lim - a) * np.tanh((ax - a) / (lim - a)))


def aim_head(rig, P, roll=None, target=(0.0, 1.0, 10.0), look=None):
    """The head looks at the target (the batter, 10 m down the line) inside the range of the neck.
    roll: degrees, positive = the head tilts toward the left shoulder; look: extra local rotation (T,3,3)."""
    s = rig.s
    ch = rig.chain(P)
    T = p_len(P)
    eye = ch['pos']['Head'] + mv(ch['Rh'], (rig.lm['eye_l'] + rig.lm['eye_r']) / 2 - s.head['Head'])
    f = unit(np.asarray(target, float) - eye)
    x0 = unit(np.cross(Y, f)); u0 = np.cross(f, x0)
    r = np.radians(np.zeros(T) if roll is None else roll)
    x = x0 * np.cos(r)[:, None] - u0 * np.sin(r)[:, None]
    Rw = np.stack([x, np.cross(f, x), f], axis=-1)
    if look is not None:
        Rw = Rw @ look
    e = R.from_matrix(tr(ch['Rc']) @ Rw).as_euler('YXZ', degrees=True)
    e = np.stack([soft_clip(e[:, 0], 55.0, 84.0), soft_clip(e[:, 1], 25.0, 42.0), soft_clip(e[:, 2], 18.0, 30.0)], axis=1)
    P['Rh'] = R.from_euler('YXZ', e, degrees=True).as_matrix()
    return P


def peak_time(y, k):
    if 0 < k < len(y) - 1:
        a, b, c = y[k - 1], y[k], y[k + 1]
        den = a - 2 * b + c
        return k + (0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0)
    return float(k)


# --------------------------------------------------------------------------------------
# video -> control tracks at 60 fps (whole video)
# --------------------------------------------------------------------------------------
def mocap_tracks(vid, rig):
    s = rig.s
    sol = load_solved(vid, s)
    Rcw = camera_rotation(vid)
    Xc = sol['X'].astype(float)
    T30 = len(Xc)
    Pc = Xc @ Rcw.T
    Pc[..., 1] += float(sol['h_cam'])
    leg = 0.5 * sum(float(np.median(np.linalg.norm(Pc[:, kn] - Pc[:, hp], axis=-1) + np.linalg.norm(Pc[:, an] - Pc[:, kn], axis=-1)))
                    for hp, kn, an in ((LHIP, LKNEE, LANK), (RHIP, RKNEE, RANK)))
    sc = rig.leg_len / leg
    Pc *= sc
    cam_pos = np.array([0.0, float(sol['h_cam']) * sc, 0.0])
    img_all, wld_all = load_pose(vid)
    wld = np.nanmedian(wld_all, 0)[:T30] @ Rcw.T
    img2 = np.nanmedian(img_all, 0)[:T30, :, :2] * [IMG_W, IMG_H]
    eyes = img2[:, LEYE] - img2[:, REYE]                      # the eye line in the image: head roll (he looks at the camera)
    roll30 = np.degrees(np.arctan2(eyes[:, 1], eyes[:, 0]))
    o = 0.5 * (Pc[:10, LANK] + Pc[:10, RANK]).mean(0); o[1] = 0
    Pc -= o; cam_pos -= o
    raw = Pc.copy()
    Pf = adaptive_lp(Pc, SRC_FPS)
    P60, tn = resample(Pf, SRC_FPS, FPS)
    W60, _ = resample(lowpass(wld, 6.0, SRC_FPS), SRC_FPS, FPS)
    T = len(P60)
    rl = s.rest_landmarks()

    def trunk(Pq):
        midhip = (Pq[:, LHIP] + Pq[:, RHIP]) / 2; midsh = (Pq[:, LSH] + Pq[:, RSH]) / 2
        sp = unit(midsh - midhip)
        return frame(Pq[:, LHIP] - Pq[:, RHIP], sp), frame(Pq[:, LSH] - Pq[:, RSH], sp), midhip
    Fp, Fc, midhip = trunk(P60)
    Fpr, Fcr, midhip_r = trunk(rl[None])
    Dp = adaptive_rot(Fp @ tr(Fpr), FPS, 3.0, 10.0)
    Dc = adaptive_rot(Fc @ tr(Fcr), FPS, 3.5, 12.0)
    lm = rig.lm
    Fh = frame(W60[:, LEAR] - W60[:, REAR], (W60[:, LEYE] + W60[:, REYE]) / 2 - (W60[:, LMOUTH] + W60[:, RMOUTH]) / 2)
    Fhr = frame(lm['ear_l'] - lm['ear_r'], (lm['eye_l'] + lm['eye_r']) / 2 - lm['mouth'])
    Dh = smooth_rotations(Fh @ Fhr.T, 4.0, FPS)
    root = midhip + mv(Dp, s.head['Hips'] - midhip_r[0])
    root = adaptive_lp(root[:, None], FPS, 3.0, 9.0, 0.15, 0.8)[:, 0]
    P = dict(pel=root, Rp=Dp, Rc=tr(Dp) @ Dc, Rh=tr(Dc) @ Dh, shr=np.zeros((T, 2)))
    ch = rig.chain(P)
    aux = {'head_roll': resample(lowpass(roll30[:, None], 3.0, SRC_FPS), SRC_FPS, FPS)[0][:, 0]}
    sides = (('Left', LSH, LEL, LWR, LINDEX, LPINKY, LHIP, LKNEE, LANK, LHEEL, LTOE),
             ('Right', RSH, REL, RWR, RINDEX, RPINKY, RHIP, RKNEE, RANK, RHEEL, RTOE))
    for side, sh, el, wr, idx, pk, hip, kn, an, heel, toe in sides:
        c = side[0]; a = rig.arm[side]
        d1 = unit(P60[:, el] - P60[:, sh]); d2 = unit(P60[:, wr] - P60[:, el])
        wabs = a['l1'] * d1 + a['l2'] * d2
        hs = lowpass(np.cross(d1, d2), 7.0, FPS)
        P['wr' + c] = mv(tr(Dc), wabs)
        P['po' + c] = mv(tr(Dc), np.cross(unit(wabs), unit(hs)))
        Fhd = frame((P60[:, idx] + P60[:, pk]) / 2 - P60[:, wr], P60[:, idx] - P60[:, pk])
        Fhdr = frame((rl[idx] + rl[pk]) / 2 - rl[wr], rl[idx] - rl[pk])
        Dhand = smooth_rotations(Fhd @ Fhdr.T, 6.0, FPS)
        Dfa = frame(d2, unit(hs)) @ a['F2'].T
        rel = R.from_matrix(tr(Dfa) @ Dhand).as_rotvec()        # the wrist never bends more than 50 degrees
        ang = np.linalg.norm(rel, axis=1)
        rel = rel * np.minimum(1.0, np.radians(50) / np.maximum(ang, 1e-6))[:, None]
        P['Rh' + c] = tr(Dc) @ (Dfa @ R.from_rotvec(rel).as_matrix())
        aux['wrist' + c] = ch['sh0'][side] + wabs
        l = rig.leg[side]
        e1 = unit(P60[:, kn] - P60[:, hip]); e2 = unit(P60[:, an] - P60[:, kn])
        hipc = root + mv(Dp, s.head[side + 'UpLeg'] - s.head['Hips'])
        A = hipc + l['l1'] * e1 + l['l2'] * e2
        f = unit(P60[:, toe] - P60[:, heel])
        fb = unit(np.cross(f, e2)) * 0.6 + unit(P60[:, LHIP] - P60[:, RHIP]) * 0.4
        hsl = lowpass(np.cross(e1, e2), 7.0, FPS) + 0.12 * fb
        P['kn' + c] = np.cross(unit(A - hipc), unit(hsl))
        fr = unit(rl[toe] - rl[heel])
        yaw = np.degrees(np.unwrap(np.arctan2(f[:, 0], f[:, 2])) - np.arctan2(fr[0], fr[2]))
        pitch = np.degrees(-np.arcsin(np.clip(f[:, 1], -1, 1)))
        aux['A' + c] = A
        aux['yaw' + c] = lowpass(yaw, 5.0, FPS)
        aux['pitch' + c] = lowpass(pitch, 5.0, FPS)
        P['an' + c] = A.copy(); P['Rf' + c] = eul(aux['yaw' + c], aux['pitch' + c]); P['toe' + c] = np.zeros(T)
        P['fg' + c] = np.repeat(rig.fg('relaxed')[None], T, 0)
    vr = np.linalg.norm(np.gradient(raw[:, RWR], axis=0), axis=1) * SRC_FPS
    vf = np.linalg.norm(np.gradient(Pf[:, RWR], axis=0), axis=1) * SRC_FPS
    return dict(P=P, aux=aux, raw=raw, filt=Pf, tn=tn, cam_pos=cam_pos, Rcw=Rcw, T=T, scale=sc, speed_raw=vr, speed_filtered=vf)


def make_stance(rig, mt, fa, fb):
    """Frame 0 of the idle: mean pose of the standing part of a video, feet flat, cap pinched in the right hand."""
    sl = slice(2 * fa, 2 * fb + 1)
    P1 = p_mean(mt['P'], sl)
    yaws = {}
    for side in ('Left', 'Right'):
        c = side[0]
        xz = mt['aux']['A' + c][sl][:, [0, 2]].mean(0)
        yw = float(np.median(mt['aux']['yaw' + c][sl]))
        an, Rf = rig.foot_flat(side, xz, yw)
        P1['an' + c] = an[None]; P1['Rf' + c] = Rf[None]; P1['toe' + c] = np.zeros(1)
        yaws[c] = yw
    P1['fgR'] = rig.fg('pinch')[None]; P1['fgL'] = rig.fg('relaxed')[None]
    rig.fix_reach(P1, smooth_hz=None)
    aim_head(rig, P1)
    return dict(P=P1, yaw=yaws)


def locks_from_source(v, side, f0, Tm):
    out = []
    for a, b, kind in v['contacts'][side[0]]:
        a2, b2 = 2 * (a - f0), 2 * (b - f0)
        if b2 < 0 or a2 > Tm - 1:
            continue
        out.append(dict(a=max(a2, 0), b=min(b2, Tm - 1), kind=kind))
    return out


def recovery_feet(rig, idle, aux, v, f0, Tm, T, plan):
    """Foot tracks for the capture plus the steps back to the stance.
    plan[side] = list of (kind, start, end) after the capture: ('land', t0, t1) the swinging foot comes down
    where it was heading, ('step', t0, t1) a step back to the stance placement."""
    s = rig.s
    out = {}; locks = {}
    for side in ('Left', 'Right'):
        c = side[0]
        ah = s.head[side + 'Foot'][1]
        A = np.zeros((T, 3)); yaw = np.zeros(T); pitch = np.zeros(T)
        A[:Tm] = aux['A' + c]; yaw[:Tm] = aux['yaw' + c]; pitch[:Tm] = aux['pitch' + c]
        lk = locks_from_source(v, side, f0, Tm)
        p0xz = idle['P']['an' + c][0, [0, 2]]; p0yaw = idle['yaw'][c]
        p0an = np.array([p0xz[0], ah, p0xz[1]])
        if lk and lk[0]['a'] == 0 and lk[0]['kind'] == 'flat':
            lk[0]['pos'] = p0xz; lk[0]['yaw'] = p0yaw          # start exactly on the stance placement
        cur = Tm - 1
        planted = bool(lk) and lk[-1]['b'] >= Tm - 1
        for kind, t0, t1 in plan[side]:
            if kind == 'land':
                pe = A[cur].copy(); ve = A[cur] - A[cur - 1]
                n = t1 - cur
                land = np.array([pe[0] + ve[0] * n * 0.5, ah, pe[2] + ve[2] * n * 0.5])
                A[cur + 1:t1 + 1] = step_arc(pe, land, n, h=0.0, v0=ve)
                u = np.arange(1, n + 1) / float(n)
                yaw[cur + 1:t1 + 1] = yaw[cur]; pitch[cur + 1:t1 + 1] = pitch[cur] * (1 - sstep(u))
                lk.append(dict(a=t1, b=t1, kind='flat', pos=land[[0, 2]], yaw=float(yaw[cur])))
                cur = t1; planted = True
                continue
            hy = float(yaw[cur]); hp = float(pitch[cur])
            if planted and lk[-1]['kind'] == 'flat':            # stays where it stands until the step starts
                last = lk[-1]
                if last.get('pos') is None:
                    sl = slice(last['a'], min(last['b'], Tm - 1) + 1)
                    last['pos'] = np.median(A[sl][:, [0, 2]], axis=0); last['yaw'] = float(np.median(yaw[sl]))
                A[cur + 1:t0 + 1] = [last['pos'][0], ah, last['pos'][1]]
                hy = last['yaw']; hp = 0.0
                yaw[cur + 1:t0 + 1] = hy; pitch[cur + 1:t0 + 1] = 0.0
                last['b'] = t0
            else:
                A[cur + 1:t0 + 1] = A[cur]; yaw[cur + 1:t0 + 1] = hy; pitch[cur + 1:t0 + 1] = hp
                if planted:
                    lk[-1]['b'] = t0
            n = t1 - t0
            u = np.arange(1, n + 1) / float(n)
            A[t0 + 1:t1 + 1] = step_arc(A[t0].copy(), p0an, n, h=plan.get('h', 0.07))
            yaw[t0 + 1:t1 + 1] = hy + (p0yaw - hy) * sstep(u)
            pitch[t0 + 1:t1 + 1] = hp * (1 - sstep(u * 2.5)) + 12.0 * np.sin(2 * np.pi * u)      # heel leads, toe lands
            A[t1 + 1:] = p0an; yaw[t1 + 1:] = p0yaw; pitch[t1 + 1:] = 0.0
            lk.append(dict(a=t1, b=T - 1, kind='flat', pos=p0xz, yaw=p0yaw))
            cur = t1; planted = True
        an, Rf, toe, lk = foot_track(rig, side, A, yaw, pitch, lk)
        out[c] = (an, Rf, toe); locks[side] = lk
    return out, locks


# --------------------------------------------------------------------------------------
# pitches
# --------------------------------------------------------------------------------------
def build_pitch(name, rig, idle, mt, vid, f0, f1):
    v = VIDEOS[vid]; s = rig.s
    P0 = idle['P']
    i0, i1 = 2 * f0, min(2 * f1, mt['T'] - 1)
    Pm = p_slice(mt['P'], slice(i0, i1 + 1))
    Tm = p_len(Pm)
    aux = {k: a[i0:i1 + 1] for k, a in mt['aux'].items()}
    # recovery: the right foot lands, the left steps back, the right steps back, settle
    hR = float(aux['AR'][-1, 1] - s.head['RightFoot'][1])
    tRl = Tm - 1 + int(np.clip(round(FPS * (0.09 + 0.45 * hR)), 6, 16))
    tL0 = tRl + 5; tL1 = tL0 + int(0.40 * FPS)
    tR0 = tL1 + 3; tR1 = tR0 + int(0.38 * FPS)
    T = tR1 + int(0.42 * FPS) + 1
    T += (T - 1) % 2
    plan = dict(Left=[('step', tL0, tL1)], Right=[('land', Tm - 1, tRl), ('step', tR0, tR1)], h=0.075)

    def assemble(k_rel):
        Pc_ = p_copy(Pm)
        fr = np.arange(Tm)
        w_open = sstep((fr - k_rel) / 5.0)
        w_relax = sstep((fr - k_rel - 8) / 24.0)
        Pc_['fgR'] = rig.fg('pinch')[None] * (1 - w_open)[:, None] + rig.fg('open')[None] * (w_open * (1 - w_relax))[:, None] \
            + rig.fg('relaxed')[None] * (w_open * w_relax)[:, None]
        Pc_['fgL'] = np.repeat(rig.fg('relaxed', 0.75, 'fist', 0.25)[None], Tm, 0)
        tail = p_repeat(P0, T - (Tm - 1))
        P = p_concat([p_slice(Pc_, slice(0, Tm - 1)), {k: tail[k] for k in Pc_}])
        P = p_inertialize(P, P0, P0, 0.35, keys=BODY)
        pe = Pm['pel'][-1]
        u = sstep5(np.arange(T - (Tm - 1)) / float(tR1 - (Tm - 1)))
        tp = pe + (P0['pel'][0] - pe) * u[:, None]
        tp[:, 1] = P0['pel'][0, 1] - 0.03 * np.sin(np.pi * u) ** 2
        P['pel'][Tm - 1:] = tp
        P = p_inertialize(P, p_frame(Pm, Tm - 2), p_frame(Pc_, Tm - 1), {'pel': 0.45, '*': 0.62}, keys=BODY, start=Tm - 1, zeta=0.72)
        feet, locks = recovery_feet(rig, idle, aux, v, f0, Tm, T, plan)
        for c in 'LR':
            P['an' + c], P['Rf' + c], P['toe' + c] = feet[c]
        rig.fix_reach(P)
        fr = np.arange(T)
        roll = np.zeros(T); roll[:Tm] = aux['head_roll']; roll[Tm:] = roll[Tm - 1]
        aim_head(rig, P, roll * sstep(fr / (0.35 * FPS)) * (1 - sstep((fr - (Tm - 1)) / (0.6 * FPS))))
        return P, locks

    def pinch(bk):
        return bk['heads']['RightHand'] + mv(bk['Rd']['RightHand'], rig.pinch_rest - s.head['RightHand'])

    def toward(pp):          # speed of the pinch point toward the batter's strike zone (10 m ahead)
        vel = np.gradient(pp, axis=0) * FPS
        return (vel * unit(np.array([0.0, 0.7, 10.0]) - pp)).sum(-1), vel

    P, locks = assemble(int(np.argmax(np.gradient(aux['wristR'][:, 2]))))
    bk = rig.bake(P)
    k_plant = [l for l in locks['Left'] if l['kind'] == 'flat'][1]['a']
    k0 = max(0, k_plant - 6); k1 = min(Tm - 1, k0 + int(0.9 * FPS))
    kr = k0 + int(np.argmax(toward(pinch(bk))[0][k0:k1]))      # release: the hand moves fastest toward the target
    P, locks = assemble(kr)
    bk = rig.bake(P)
    pp = pinch(bk)
    fwd, vel = toward(pp)
    sp = np.linalg.norm(vel, axis=1)
    t_rel = peak_time(fwd, kr) / FPS
    kc = kr                                       # arm acceleration: from the last moment the hand moves back to the release
    while kc > 1 and vel[kc, 2] > 0.15:
        kc -= 1
    k_peak = int(np.argmax(bk['heads']['LeftLeg'][:k_plant + 1, 1]))
    tog = v['together'][0]
    piv = bk['heads']['RightFoot'][0]; pl = bk['heads']['LeftFoot'][min(k_plant + 4, Tm - 1)]
    ev = dict(t_set=round(max(0.0, (tog[0] + 3 - f0) / SRC_FPS), 3), t_leg_peak=round(k_peak / FPS, 3), t_foot_plant=round(k_plant / FPS, 3),
              t_release=round(t_rel, 3), release_frame=round(t_rel * FPS, 2), leg_peak_frame=int(k_peak), foot_plant_frame=int(k_plant),
              t_end_follow=round((Tm - 1) / FPS, 3), t_recover=round((Tm - 1) / FPS, 3),
              release_pos=r3(resample_track(pp, FPS, np.array([t_rel]))[0]), release_dir=r3(unit(vel[kr])),
              release_speed=round(float(sp[kr]), 2), t_peak_hand_speed=round(float(np.argmax(sp[k0:k1]) + k0) / FPS, 3), stride=r3([pl[0] - piv[0], 0.0, pl[2] - piv[2]]),
              stride_length=round(float(np.hypot(pl[0] - piv[0], pl[2] - piv[2])), 3), plant_pos=r3(pl))
    tt = np.arange(ev['t_foot_plant'] - 0.25, t_rel + 0.15 + 1e-6, 1 / 120.0)
    track = resample_track(pp, FPS, tt)
    raw_pk = float(mt['speed_raw'][f0:f1 + 1].max()); fil_pk = float(mt['speed_filtered'][f0:f1 + 1].max())
    hip_over = bk['root'][k_peak, [0, 2]] - bk['heads']['RightFoot'][k_peak, [0, 2]]
    meta = dict(fps=60, loop=False, source='IMG_%s.mov' % vid, source_id=vid, idle=IDLE, events=ev,
                hand_track=[dict(t=round(float(a), 4), pos=r3(b)) for a, b in zip(tt, track)],
                measured=dict(arm_accel_time=round((kr - kc) / FPS, 3), leg_peak_to_release=round(t_rel - k_peak / FPS, 3),
                              plant_to_release=round(t_rel - k_plant / FPS, 3),
                              peak_hand_speed_raw=round(raw_pk, 2), peak_hand_speed_filtered=round(fil_pk, 2),
                              peak_speed_ratio=round(fil_pk / raw_pk, 3),
                              hips_to_pivot_foot_at_leg_peak=round(float(np.linalg.norm(hip_over)), 3),
                              note='times from the 30 fps reference video; speeds are wrist speeds in character scale (m/s)'),
                props='cap', preview_angle=40.0,
                face=[[0.0, {}], [ev['t_leg_peak'], {'browDown': 0.5, 'squint': 0.2}], [max(0.0, t_rel - 0.12), {'grit': 1.0, 'browDown': 0.9, 'squint': 0.7}],
                      [t_rel + 0.10, {'grit': 0.6, 'browDown': 0.5, 'mouthOpen': 0.3}], [t_rel + 0.45, {'mouthOpen': 0.25, 'browUp': 0.3}],
                      [round((T - 1) / FPS, 3), {}]],
                note='after t_end_follow the pitcher walks two steps back to the stance; cut there to skip them')
    src_t = np.full(T, np.nan); src_t[:Tm] = mt['tn'][i0:i1 + 1]
    save_clip(name, rig, P, meta, bk=bk, src_times=src_t, cam_pos=mt['cam_pos'], cam_R=mt['Rcw'], focal=FOCAL)
    check_feet(rig, bk, locks, name)
    log(name, 'frames', T, {k: x for k, x in ev.items() if k.startswith('t_')}, 'stride %.2f' % ev['stride_length'],
        'release', ev['release_pos'], 'dir', ev['release_dir'], 'speed %.1f' % ev['release_speed'],
        'peak speed ratio %.2f' % (fil_pk / raw_pk), 'arm accel %.3fs' % ((kr - kc) / FPS), 'hips-pivot at leg peak %.3f' % np.linalg.norm(hip_over))
    return P


def build_pitch_idle(rig, idle, L=4.8):
    """Waiting on the line: weight shifts, breathing, shakes the throwing wrist loose, eyes on the batter."""
    T = int(round(L * FPS)) + 1
    t = np.arange(T) / FPS
    P = p_repeat(idle['P'], T)
    w = 2 * np.pi / L
    sway = np.sin(w * t); br = np.sin(2 * w * t - 0.6)
    P['pel'] = P['pel'] + np.stack([0.016 * sway, -0.004 * (1 - np.cos(2 * w * t)) / 2 + 0.002 * br, 0.004 * (np.sin(w * t + 1.2) - np.sin(1.2))], axis=1)
    P['Rp'] = P['Rp'] @ eul(1.2 * (np.sin(w * t + 0.5) - np.sin(0.5)), 0.0, -1.6 * sway)
    P['Rc'] = P['Rc'] @ eul(-1.0 * (np.sin(w * t + 0.5) - np.sin(0.5)), -0.9 * (br - br[0]), 1.3 * sway)
    P['shr'] = P['shr'] + (0.018 * (br - br[0]) / 2)[:, None]
    look = eul(1.6 * (np.sin(2 * w * t + 2.0) - np.sin(2.0)), 1.2 * np.sin(w * t) + 0.6 * np.sin(3 * w * t), 0.8 * np.sin(w * t))
    t0, dur = 1.5, 1.25                    # shake the throwing wrist loose
    env = np.where((t > t0) & (t < t0 + dur), np.sin(np.pi * (t - t0) / dur) ** 2, 0.0)
    hd = rig.hand['Right']
    P['wrR'] = P['wrR'] + env[:, None] * np.array([-0.03, 0.07, 0.07])
    shake = rot(hd['k'], np.radians(24) * env * np.sin(2 * np.pi * 5.0 * (t - t0))) @ rot(hd['i'], np.radians(16) * env * np.sin(2 * np.pi * 5.0 * (t - t0) + 1.3))
    P['RhR'] = P['RhR'] @ shake
    P['wrL'] = P['wrL'] + (0.006 * (br - br[0]))[:, None] * np.array([0.3, 1.0, 0.2])
    rig.fix_reach(P)
    aim_head(rig, P, look=look)
    meta = dict(fps=30, loop=True, idle=IDLE, events={}, props='cap', preview_angle=30.0,
                face=[[0.0, {}], [1.4, {'squint': 0.3, 'browDown': 0.3}], [2.9, {'smirkL': 0.4}], [L, {}]])
    bk = save_clip(IDLE, rig, P, meta)
    check_feet(rig, bk, {sd: [dict(a=0, b=T - 1, kind='flat')] for sd in ('Left', 'Right')}, IDLE)


# --------------------------------------------------------------------------------------
def measure_swing(mt, vid, f0, f1):
    """Timings of a mimed swing (30 fps reference): start of the hands' forward motion -> fastest point (contact)."""
    raw = mt['raw']; fl = mt['filt']
    g = 0.5 * (fl[:, LWR] + fl[:, RWR])
    sp = np.linalg.norm(np.gradient(g, axis=0), axis=1) * SRC_FPS
    kp = f0 + int(np.argmax(sp[f0:f1 + 1]))
    k = kp
    while k > f0 and sp[k] > 0.15 * sp[kp]:
        k -= 1
    a = max(f0, k - 18)
    k_load = a + int(np.argmin(g[a:k + 1, 0])) if k > a else k
    tc = peak_time(sp, kp)
    graw = 0.5 * (raw[:, LWR] + raw[:, RWR])
    return dict(source='IMG_%s.mov' % vid, t_load_to_contact=round((tc - k_load) / SRC_FPS, 3), swing_time=round((tc - k) / SRC_FPS, 3),
                contact_frame=round(float(tc), 1), peak_hands_speed=round(float(sp[kp]), 2),
                hands_at_contact=r3(graw[kp]), hands_in_stance=r3(graw[f0:f0 + 6].mean(0)),
                front_foot_stride=round(float(fl[kp, LANK, 0] - fl[f0, LANK, 0]), 3))


def save_stances(st):
    d = {}
    for nm, idle in st.items():
        for k, v in idle['P'].items():
            d['%s|%s' % (nm, k)] = v
        d['%s|yaw' % nm] = np.array([idle['yaw']['L'], idle['yaw']['R']])
    np.savez(os.path.join(C.WORK, 'clips', '_stances.npz'), **d)


def load_stances():
    d = np.load(os.path.join(C.WORK, 'clips', '_stances.npz'))
    out = {}
    for key in d.files:
        nm, k = key.split('|')
        out.setdefault(nm, dict(P={}, yaw={}))
        if k == 'yaw':
            out[nm]['yaw'] = {'L': float(d[key][0]), 'R': float(d[key][1])}
        else:
            out[nm]['P'][k] = d[key]
    return out


def main():
    skel = M.Skeleton(os.path.join(C.WORK, 'chars', 'chamo_skeleton.json'))
    rig = G.Rig(skel)
    cdir = os.path.join(C.WORK, 'clips')
    os.makedirs(cdir, exist_ok=True)
    for f in os.listdir(cdir):              # clips of earlier versions that are no longer built
        if not f.startswith('_'):
            os.remove(os.path.join(cdir, f))
    mt = {vid: mocap_tracks(vid, rig) for vid in VIDEOS}
    for vid in VIDEOS:
        log(vid, 'scale %.3f' % mt[vid]['scale'], 'frames60', mt[vid]['T'], 'cam', np.round(mt[vid]['cam_pos'], 2))
    pitch = make_stance(rig, mt['2753'], 4, 20)
    save_stances(dict(pitch=pitch))
    build_pitch_idle(rig, pitch)
    build_pitch('pitch_yo_a', rig, pitch, mt['2753'], '2753', 20, 99)
    build_pitch('pitch_yo_b', rig, pitch, mt['2754'], '2754', 20, 92)
    ref = dict(swing_a=measure_swing(mt['2756'], '2756', 30, 73), swing_b=measure_swing(mt['2755'], '2755', 24, 51),
               note='mimed swings without a stick, right-handed; x = toward the pitcher, z = toward the plate, origin between the feet at the start')
    C.save_json(os.path.join(cdir, '_reference.json'), dict(reference_swings=ref), indent=1)
    log('swings', ref['swing_a'], ref['swing_b'])


if __name__ == '__main__':
    main()
