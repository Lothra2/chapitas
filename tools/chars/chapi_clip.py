"""Clip assembly helpers shared by 02_retarget.py (captured clips) and 02b_keyed.py (keyed clips):
foot tracks with ground locks, two hands on the stick, checks and the clip files in work/clips.
"""
import os
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import CubicSpline
import chapi_common as C
import chapi_mocap as M
from chapi_mocap import unit, lowpass
from chapi_rig import *

HAND_GAP = 0.085          # distance between the centres of the two fists on the stick
KNOB_BELOW = 0.06         # knob end below the centre of the bottom hand
STICK_LEN = 1.15


def log(*a):
    print('[clip]', *a, flush=True)


# --------------------------------------------------------------------------------------
# feet
# --------------------------------------------------------------------------------------
def _fill(nominal, target, locked):
    """nominal + offset, where offset = target - nominal on locked frames and eases between locks."""
    T = len(nominal)
    off = np.where(locked.reshape((T,) + (1,) * (nominal.ndim - 1)), np.nan_to_num(target) - nominal, 0.0)
    idx = np.nonzero(locked)[0]
    if len(idx) == 0:
        return nominal.copy()
    t = 0
    while t < T:
        if locked[t]:
            t += 1
            continue
        g0 = t
        while t < T and not locked[t]:
            t += 1
        g1 = t - 1
        l = g0 - 1; r = g1 + 1
        ol = off[l] if l >= 0 else off[r]
        orr = off[r] if r < T else off[l]
        u = sstep((np.arange(g0, g1 + 1) - l) / float(r - l)) if (l >= 0 and r < T) else np.zeros(g1 - g0 + 1)
        u = u.reshape((-1,) + (1,) * (nominal.ndim - 1))
        off[g0:g1 + 1] = ol + (orr - ol) * u
    return nominal + off


def foot_track(rig, side, A, yaw, pitch, locks):
    """A (T,3): nominal ankle path. yaw, pitch (T,): nominal foot angles in degrees (pitch > 0 = heel up).
    locks: dicts(a, b, kind='flat'|'toe', pos=(x, z) or None, yaw=deg or None); frames a..b inclusive.
    Returns ankle (T,3), foot rotation (T,3,3), toe bend (T,), and the resolved locks."""
    s = rig.s
    T = len(A)
    offb = s.head[side + 'ToeBase'] - s.head[side + 'Foot']
    ah = s.head[side + 'Foot'][1]
    tgt = np.full((T, 3), np.nan); ty = np.full(T, np.nan); tp = np.full(T, np.nan)
    prev = None
    out_locks = []
    for lk in sorted(locks, key=lambda l: l['a']):
        a = max(0, int(lk['a'])); b = min(T - 1, int(lk['b']))
        if b < a:
            continue
        sl = slice(a, b + 1); n = b - a + 1
        if lk['kind'] == 'flat':
            xz = lk.get('pos')
            if xz is None:
                xz = np.median(A[sl][:, [0, 2]], axis=0)
            yw = lk.get('yaw')
            if yw is None:
                yw = float(np.median(yaw[sl]))
            tgt[sl] = [xz[0], ah, xz[1]]; ty[sl] = yw; tp[sl] = 0.0
            prev = dict(a=a, b=b, kind='flat', ball=np.array([xz[0], ah, xz[1]]) + eul(yw) @ offb, yaw=yw, pos=(float(xz[0]), float(xz[1])))
        else:
            if prev is not None and a - prev['b'] <= 4:
                ball = prev['ball']; y0 = prev['yaw']
            else:
                Rn = eul(yaw[sl], np.maximum(pitch[sl], 0))
                ball = np.median(A[sl] + mv(Rn, offb), axis=0); ball[1] = ah + offb[1]; y0 = float(yaw[a])
            k = sstep(np.arange(n) / 8.0)
            yw = y0 + (yaw[sl] - yaw[a])
            pt = np.maximum(pitch[sl], 0.0) * k if lk.get('pitch') is None else np.broadcast_to(np.asarray(lk['pitch'], float), (n,))
            Rf = eul(yw, pt)
            tgt[sl] = ball[None] - mv(Rf, offb); ty[sl] = yw; tp[sl] = pt
            prev = dict(a=a, b=b, kind='toe', ball=ball, yaw=float(yw[-1]))
        out_locks.append(prev)
    locked = ~np.isnan(ty)
    an = _fill(A, tgt, locked)
    yv = _fill(yaw, ty, locked)
    pv = _fill(pitch, tp, locked)
    Rf = eul(yv, pv)
    # keep the sole above the ground while the foot is free
    heel = np.array([0.0, -ah, -0.055])
    ball_y = an[:, 1] + mv(Rf, offb)[:, 1] - (ah + offb[1])
    heel_y = an[:, 1] + mv(Rf, heel)[:, 1]
    lift = np.maximum(0.0, np.maximum(-ball_y, -heel_y))
    lift[locked] = 0.0
    an[:, 1] += lift
    tipv = s.tail[side + 'ToeBase'] - s.head[side + 'ToeBase']
    for _ in range(2):          # the toes too: they point down when the foot leaves the ground
        ball_y = an[:, 1] + mv(Rf, offb)[:, 1] - (ah + offb[1])
        toe = np.radians(np.clip(pv, 0, 50)) * (1 - sstep(ball_y, 0.0, 0.05))
        tip_y = an[:, 1] + mv(Rf, offb)[:, 1] + mv(Rf @ rot(X, -toe), tipv)[:, 1] - s.tail[side + 'ToeBase'][1]
        lift = np.maximum(0.0, -tip_y)
        lift[locked] = 0.0
        an[:, 1] += lift
    return an, Rf, toe, out_locks


def step_arc(p0, p1, n, h=0.07, v0=None):
    """Ankle path of a step from p0 to p1 over n frames (arrives with zero velocity); v0 = start velocity per frame."""
    s = (np.arange(1, n + 1) / float(n))[:, None]
    if v0 is None:
        u = sstep5(s)
        p = p0 + (p1 - p0) * u
    else:
        m0 = np.asarray(v0, float) * n
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1; h10 = s ** 3 - 2 * s ** 2 + s; h01 = -2 * s ** 3 + 3 * s ** 2
        p = h00 * p0 + h10 * m0 + h01 * p1
    p[:, 1] += h * np.sin(np.pi * s[:, 0]) ** 1.5
    return p


def default_knee(P, side):
    """Knee bend direction for authored frames: mostly where the foot points, a little outwards."""
    c = side[0]
    sg = 1.0 if side == 'Left' else -1.0
    f = mv(P['Rf' + c], Z); f[:, 1] = 0
    g = mv(P['Rp'], Z); g[:, 1] = 0
    return unit(unit(f) * 0.65 + unit(g) * 0.35 + sg * 0.08 * mv(P['Rp'], X))


# --------------------------------------------------------------------------------------
# two hands on the stick
# --------------------------------------------------------------------------------------
def stick_dir(psi_deg, eps_deg):
    """Unit vector from heading psi (0 = +Z, 90 = +X, toward the pitcher for a right-handed batter)
    and elevation eps."""
    p = np.radians(psi_deg); e = np.radians(eps_deg)
    return np.stack([np.sin(p) * np.cos(e), np.sin(e), np.cos(p) * np.cos(e)], axis=-1)


def bat_hands(rig, P):
    """Put both hands on the stick. P['bg']: point between the two fists and P['bd']: stick direction
    (bottom/left hand -> top/right hand), both in the chest frame (bg relative to the chest joint).
    Fills wrL/wrR/RhL/RhR."""
    ch = rig.chain(P)
    Rc = ch['Rc']
    g = ch['pos']['Spine2'] + mv(Rc, P['bg'])
    d = unit(mv(Rc, P['bd']))
    for side, sg in (('Right', 1.0), ('Left', -1.0)):
        c = side[0]; a = rig.arm[side]; hd = rig.hand[side]
        ctr = g + sg * 0.5 * HAND_GAP * d
        ref = ch['sh0'][side]
        for _ in range(3):
            v = ctr - ref
            i_w = unit(v - (v * d).sum(-1, keepdims=True) * d)
            p_w = np.cross(d, i_w) if side == 'Right' else np.cross(i_w, d)
            Rh = np.stack([i_w, d, p_w], axis=-1) @ hd['H'].T
            wr = ctr - mv(Rh, hd['grip'] - hd['wrist'])
            mid, end, n, bp = ik2(ch['sh0'][side], wr, a['l1'], a['l2'], mv(Rc, P['po' + c]))
            ref = mid
        P['wr' + c] = mv(tr(Rc), wr - ch['sh0'][side])
        P['Rh' + c] = tr(Rc) @ Rh
    return P


def stick_world(rig, bk):
    """Stick from the baked hands: grip centres of both hands -> (mid point, direction, knob)."""
    s = rig.s
    cR = bk['heads']['RightHand'] + mv(bk['Rd']['RightHand'], rig.hand['Right']['grip'] - s.head['RightHand'])
    cL = bk['heads']['LeftHand'] + mv(bk['Rd']['LeftHand'], rig.hand['Left']['grip'] - s.head['LeftHand'])
    d = unit(cR - cL)
    return (cR + cL) / 2, d, cL - d * KNOB_BELOW


# --------------------------------------------------------------------------------------
def p_mean(P, sl):
    out = {}
    for k, v in P.items():
        if k in ROT_KEYS:
            q = M.quat_continuity(R.from_matrix(v[sl]).as_quat()).mean(0)
            out[k] = R.from_quat(q / np.linalg.norm(q)).as_matrix()[None]
        else:
            out[k] = v[sl].mean(0, keepdims=True)
    return out


def yaw_of(Rm):
    f = mv(Rm, Z)
    return np.unwrap(np.arctan2(f[..., 0], f[..., 2]))


def resample_track(x, fps_in, t):
    """Cubic resampling of a (T,k) track at times t (seconds)."""
    ts = np.arange(len(x)) / fps_in
    return CubicSpline(ts, x, axis=0)(np.clip(t, ts[0], ts[-1]))


def check_feet(rig, bk, locks, label=''):
    """Print the worst slide of locked feet and the lowest sole point (m)."""
    s = rig.s
    worst = 0.0
    low = 1.0
    for side in ('Left', 'Right'):
        ball = bk['heads'][side + 'ToeBase']
        an = bk['heads'][side + 'Foot']
        tip = bk['heads'][side + 'ToeBase'] + mv(bk['Rd'][side + 'ToeBase'], s.tail[side + 'ToeBase'] - s.head[side + 'ToeBase'])
        heel = an + mv(bk['Rd'][side + 'Foot'], np.array([0.0, -s.head[side + 'Foot'][1], -0.055]))
        low = min(low, float((ball[:, 1] - s.head[side + 'ToeBase'][1]).min()), float(heel[:, 1].min()), float((tip[:, 1] - s.tail[side + 'ToeBase'][1]).min()))
        for lk in locks.get(side, []):
            p = ball if lk['kind'] == 'toe' else an
            seg = p[lk['a']:lk['b'] + 1]
            if len(seg) > 1:
                worst = max(worst, float(np.linalg.norm(seg - seg[0], axis=1).max()))
    log('%s foot check: max slide of locked feet %.1f mm, lowest sole point %.1f mm' % (label, worst * 1000, low * 1000))
    return worst, low


def save_clip(name, rig, P, meta, bk=None, **extra):
    """Write work/clips/<name>.npz (60 fps internal tracks) and <name>.json (metadata, events in seconds)."""
    bk = bk or rig.bake(P)
    T = p_len(P)
    meta = dict(meta)
    meta['name'] = name
    meta.setdefault('fps', 60)
    meta.setdefault('loop', False)
    meta['duration'] = round((T - 1) / FPS, 4)
    meta['frames'] = int((T - 1) * meta['fps'] / FPS) + 1
    os.makedirs(os.path.join(C.WORK, 'clips'), exist_ok=True)
    s = rig.s
    pts = {n: bk['heads'][n] for n in s.order}             # joint positions + a few points for the 2D overlay check
    for side in ('Left', 'Right'):
        b = side + 'HandMiddle3'
        pts[side + 'Tip'] = bk['heads'][b] + mv(bk['Rd'][b], s.tail[b] - s.head[b])
        b = side + 'ToeBase'
        pts[side + 'ToeTip'] = bk['heads'][b] + mv(bk['Rd'][b], s.tail[b] - s.head[b])
    for k in ('head_top', 'eye_l', 'eye_r', 'chin'):
        if k in rig.lm:
            pts[k] = bk['heads']['Head'] + mv(bk['Rd']['Head'], rig.lm[k] - s.head['Head'])
    pts['pinch'] = bk['heads']['RightHand'] + mv(bk['Rd']['RightHand'], rig.pinch_rest - s.head['RightHand'])
    np.savez_compressed(os.path.join(C.WORK, 'clips', name + '.npz'),
                        quats=bk['quats'].astype(np.float32), loc=bk['loc'].astype(np.float32),
                        root=bk['root'].astype(np.float32), gltf=bk['gltf'].astype(np.float32),
                        bones=np.array(rig.s.order), fps=FPS,
                        pts=np.stack(list(pts.values()), axis=1).astype(np.float32), pts_names=np.array(list(pts.keys())), **extra)
    C.save_json(os.path.join(C.WORK, 'clips', name + '.json'), meta, indent=1)
    return bk


def r3(v):
    return [round(float(x), 4) for x in np.asarray(v).ravel()]


def rr(a, nd=4):
    return np.round(np.asarray(a, float), nd).tolist()
