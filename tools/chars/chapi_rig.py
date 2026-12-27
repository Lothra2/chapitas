"""Control rig for the shared skeleton: a pose is described by a few controls ("P" tracks) and solved
to bone rotations with analytic IK.  Used by the mocap stage (02_retarget.py) and the keyed clips
(02b_keyed.py), so captured and authored motion share feet locking, fingers and transitions.

P tracks (dict of per-frame arrays, char space: +Y up, +Z forward, +X = character's left)
  pel (T,3)      Hips joint position                Rp (T,3,3)  pelvis rotation (world delta from rest)
  Rc  (T,3,3)    chest rotation relative to pelvis  Rh (T,3,3)  head rotation relative to chest
  wrL/wrR (T,3)  wrist, relative to the shoulder joint, in the chest frame
  poL/poR (T,3)  elbow bend direction (pole), chest frame
  RhL/RhR        hand rotation relative to the chest
  anL/anR (T,3)  ankle joint (world)    RfL/RfR foot rotation (world delta)    toeL/toeR toe bend (rad)
  knL/knR (T,3)  knee bend direction (world)
  fgL/fgR (T,n)  finger preset weights (PRESETS order)        shr (T,2) clavicle shrug L/R (rad)
  hun (T,2)      rounding of the upper back (rad): forward, and to the character's left.  The upper chest, the
                 neck and the head go with it; the shoulders and the arms stay where Rc puts them.

A bone's world orientation is  M_b = Rd_b @ Rest_b ; solve() returns the Rd of every bone.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import PchipInterpolator
import chapi_mocap as M
from chapi_mocap import unit, frame, slerp_mats, lowpass, twist_angle, quat_continuity

FPS = 60.0
X, Y, Z = np.eye(3)
PRESETS = ['relaxed', 'open', 'fist', 'grip', 'pinch', 'point', 'bottle', 'cup', 'release']
FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
ROT_KEYS = ['Rp', 'Rc', 'Rh', 'RhL', 'RhR', 'RfL', 'RfR']
BODY_KEYS = ['pel', 'Rp', 'Rc', 'Rh', 'wrL', 'wrR', 'poL', 'poR', 'RhL', 'RhR', 'fgL', 'fgR', 'shr', 'hun']
FOOT_KEYS = ['anL', 'anR', 'RfL', 'RfR', 'toeL', 'toeR', 'knL', 'knR']

# finger presets: flexion of the three joints (deg, added to the relaxed rest pose) and spread
#            index            middle           ring             pinky            spread  thumb(opp, f1, f2, f3)
_FP = {
    'relaxed': ((14, 20, 12), (18, 24, 14), (22, 28, 16), (26, 30, 18), 0, (12, 6, 10, 12)),
    'open':    ((-8, -6, -4), (-8, -6, -4), (-8, -6, -4), (-6, -6, -4), 7, (-6, -8, -4, -4)),
    'fist':    ((74, 92, 62), (78, 96, 64), (80, 96, 64), (82, 94, 62), -2, (38, 22, 38, 52)),
    'grip':    ((64, 84, 50), (68, 88, 52), (72, 88, 54), (76, 88, 54), -2, (34, 16, 30, 40)),
    'pinch':   ((50, 42, 22), (46, 46, 24), (76, 88, 56), (80, 90, 58), -2, (30, 0, 20, 20)),
    'point':   ((-4, -2, -2), (78, 96, 64), (80, 96, 64), (82, 94, 62), 0, (38, 22, 38, 52)),
    'bottle':  ((44, 56, 34), (46, 58, 36), (48, 58, 36), (52, 58, 36), 0, (40, 8, 20, 20)),
    'cup':     ((22, 26, 16), (24, 28, 18), (26, 28, 18), (30, 28, 18), -4, (6, 14, 10, 10)),
    # the pinch just opened: thumb, index and middle let go, ring and little finger stay half closed
    'release': ((6, 10, 6),   (12, 16, 8),  (46, 56, 34), (54, 60, 36), 1, (4, -4, 6, 6)),
}


def mv(A, v):
    return np.einsum('...ij,...j->...i', A, v)


def tr(A):
    return np.swapaxes(A, -1, -2)


def rot(axis, ang):
    """Rotation matrices about `axis` by `ang` (radians); either may be per-frame."""
    ang = np.asarray(ang, float)
    return R.from_rotvec(unit(axis) * ang[..., None]).as_matrix()


def eul(yaw=0.0, pitch=0.0, roll=0.0):
    """Degrees. yaw > 0 turns to the character's left (+X), pitch > 0 leans forward / looks down,
    roll > 0 leans to the character's left."""
    yaw, pitch, roll = np.broadcast_arrays(np.asarray(yaw, float), np.asarray(pitch, float), np.asarray(roll, float))
    if yaw.ndim == 0:
        return R.from_euler('YXZ', [float(yaw), float(pitch), -float(roll)], degrees=True).as_matrix()
    ang = np.stack([yaw.ravel(), pitch.ravel(), -roll.ravel()], axis=1)
    return R.from_euler('YXZ', ang, degrees=True).as_matrix().reshape(yaw.shape + (3, 3))


def sstep(x, a=0.0, b=1.0):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def sstep5(x, a=0.0, b=1.0):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def ik2(a, t, l1, l2, pole):
    """Two-bone IK. a, t, pole: (T,3). Returns mid joint, clamped end, axis a->t, bend direction."""
    d = t - a
    dist = np.linalg.norm(d, axis=-1)
    n = d / np.maximum(dist, 1e-6)[:, None]
    dc = np.clip(dist, abs(l1 - l2) + 0.01, (l1 + l2) * 0.9993)
    ca = np.clip((l1 * l1 + dc * dc - l2 * l2) / (2 * l1 * dc), -1, 1)
    sa = np.sqrt(np.maximum(0.0, 1 - ca * ca))
    bp = pole - (pole * n).sum(-1, keepdims=True) * n
    nb = np.linalg.norm(bp, axis=-1)
    bad = nb < 1e-4
    if bad.any():
        alt = np.cross(n, X)
        bp = np.where(bad[:, None], alt, bp)
        nb = np.linalg.norm(bp, axis=-1)
    bp = bp / nb[:, None]
    mid = a + n * (l1 * ca)[:, None] + bp * (l1 * sa)[:, None]
    end = a + n * dc[:, None]
    return mid, end, n, bp


# --------------------------------------------------------------------------------------
# P track helpers
# --------------------------------------------------------------------------------------
def p_len(P):
    return len(P['pel'])


def p_slice(P, sl):
    return {k: v[sl].copy() for k, v in P.items()}


def p_frame(P, i):
    return {k: v[i:i + 1].copy() for k, v in P.items()} if i != -1 else {k: v[-1:].copy() for k, v in P.items()}


def p_repeat(P1, T):
    return {k: np.repeat(v[:1], T, axis=0) for k, v in P1.items()}


def p_concat(parts):
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def p_copy(P):
    return {k: v.copy() for k, v in P.items()}


def p_blend(A, B, w, keys=None):
    """A*(1-w) + B*w, w scalar or (T,). Rotations are slerped."""
    T = p_len(A)
    w = np.broadcast_to(np.asarray(w, float), (T,)).copy()
    out = {}
    for k in A:
        if keys is not None and k not in keys:
            out[k] = A[k].copy()
        elif k in ROT_KEYS:
            out[k] = slerp_mats(A[k], B[k], w)
        else:
            ww = w.reshape((T,) + (1,) * (A[k].ndim - 1))
            out[k] = A[k] * (1 - ww) + B[k] * ww
    return out


def _spring(x0, v0, t, tb, zeta):
    """Offset decaying from x0 (with initial velocity v0) to exactly zero at tb. x0, v0: (n,), t: (T,)."""
    w = 4.6 / (zeta * tb)
    wd = w * np.sqrt(max(1e-6, 1 - zeta * zeta))
    e = np.exp(-zeta * w * t)[:, None]
    y = e * (x0[None] * np.cos(wd * t)[:, None] + ((v0 + zeta * w * x0) / wd)[None] * np.sin(wd * t)[:, None])
    return y * (1 - sstep(t, 0.65 * tb, tb))[:, None]


def p_inertialize(P, src_prev, src_last, tb, fps=FPS, zeta=0.8, keys=None, start=0, vmax=(12.0, 3.0)):
    """Make P continue smoothly from a source motion: the source's last state (and velocity) is turned
    into an offset that decays like a damped spring over `tb` seconds, starting at frame `start`.
    P[start] becomes exactly src_last.  vmax = (rad/s, m/s) caps on the carried velocity."""
    out = {k: v.copy() for k, v in P.items()}
    for k in P:
        if keys is not None and k not in keys:
            continue
        tb_k = tb.get(k, tb.get('*', 0.4)) if isinstance(tb, dict) else tb
        n = min(int(round(tb_k * fps)) + 1, p_len(P) - start)
        t = np.arange(n) / fps
        nx = min(start + 1, p_len(P) - 1)
        if k in ROT_KEYS:
            tgt0 = R.from_matrix(P[k][start]); tgt1 = R.from_matrix(P[k][nx])
            s1 = R.from_matrix(src_last[k][0]); s0 = R.from_matrix(src_prev[k][0])
            x0 = (s1 * tgt0.inv()).as_rotvec()
            v0 = ((s1 * s0.inv()).as_rotvec() - (tgt1 * tgt0.inv()).as_rotvec()) * fps
            v0 = v0 * min(1.0, vmax[0] / max(np.linalg.norm(v0), 1e-9))
            off = _spring(x0, v0, t, tb_k, zeta)
            out[k][start:start + n] = (R.from_rotvec(off) * R.from_matrix(P[k][start:start + n])).as_matrix()
        else:
            sh = P[k][start].shape
            x0 = (src_last[k][0] - P[k][start]).ravel()
            v0 = ((src_last[k][0] - src_prev[k][0]) - (P[k][nx] - P[k][start])).ravel() * fps
            v0 = v0 * min(1.0, vmax[1] / max(np.linalg.norm(v0), 1e-9))
            off = _spring(x0, v0, t, tb_k, zeta)
            out[k][start:start + n] = P[k][start:start + n] + off.reshape((n,) + sh)
    return out


def p_keys(times, poses, T, fps=FPS, lag=None, loop=None, keys=None):
    """Interpolate single-frame poses (P dicts with T=1) through time with monotone cubics.
    lag: dict key -> seconds of delay (overlap).  loop: clip length in seconds for cyclic clips."""
    times = np.asarray(times, float)
    tt = np.arange(T) / fps
    lag = lag or {}
    out = {}
    for k in poses[0]:
        if keys is not None and k not in keys:
            continue
        v = np.concatenate([p[k] for p in poses], axis=0)
        ts = times
        if k in ROT_KEYS:
            v = quat_continuity(R.from_matrix(v).as_quat())
        if loop:
            ts = np.concatenate([times[:-1] - loop, times, times[1:] + loop])
            v = np.concatenate([v[:-1], v, v[1:]], axis=0)
            if k in ROT_KEYS:
                v = quat_continuity(v)
        te = tt - lag.get(k, 0.0)
        te = np.mod(te, loop) if loop else np.clip(te, ts[0], ts[-1])
        y = PchipInterpolator(ts, v, axis=0)(te)
        if k in ROT_KEYS:
            y = R.from_quat(y / np.linalg.norm(y, axis=1, keepdims=True)).as_matrix()
        out[k] = y
    return out


def p_filter(P, cutoff, fps=FPS, keys=None):
    out = {k: v.copy() for k, v in P.items()}
    for k in P:
        if keys is not None and k not in keys:
            continue
        if k in ROT_KEYS:
            out[k] = M.smooth_rotations(P[k], cutoff, fps)
        else:
            out[k] = lowpass(P[k], cutoff, fps)
    return out


# --------------------------------------------------------------------------------------
class Rig:
    def __init__(self, skel):
        self.s = s = skel
        h = s.head
        self.lm = {k: (M.B2C @ np.array(v)) for k, v in s.extra.items() if hasattr(v, '__len__')}
        self.arm = {}; self.leg = {}; self.hand = {}
        for side in ('Left', 'Right'):
            sh, el, wr = h[side + 'Arm'], h[side + 'ForeArm'], h[side + 'Hand']
            d1, d2 = unit(el - sh), unit(wr - el)
            hr = np.cross(d1, d2)
            bend = np.degrees(np.arcsin(min(1.0, np.linalg.norm(hr))))
            if bend < 1.5:      # straight rest arm: elbows flex forward
                hr = np.cross(d1, d1 + 0.05 * Z)
            hr = unit(hr)
            self.arm[side] = dict(l1=float(np.linalg.norm(el - sh)), l2=float(np.linalg.norm(wr - el)),
                                  F1=frame(d1, hr), F2=frame(d2, hr), d2=d2, bend=bend, hinge=hr)
            hp, kn, an = h[side + 'UpLeg'], h[side + 'Leg'], h[side + 'Foot']
            d1, d2 = unit(kn - hp), unit(an - kn)
            self.leg[side] = dict(l1=float(np.linalg.norm(kn - hp)), l2=float(np.linalg.norm(an - kn)),
                                  F1=frame(d1, X), F2=frame(d2, X))
            i = unit(h[side + 'HandMiddle1'] - wr)
            k = h[side + 'HandIndex1'] - h[side + 'HandPinky1']
            k = unit(k - (k @ i) * i)
            p = np.cross(k, i) if side == 'Right' else np.cross(i, k)
            kc = (h[side + 'HandIndex1'] + h[side + 'HandPinky1']) / 2
            self.hand[side] = dict(i=i, k=k, p=p, H=np.stack([i, k, p], axis=1), wrist=wr,
                                   palm=wr + (kc - wr) * 0.62 + p * 0.012,
                                   grip=wr + (kc - wr) * 0.80 + p * 0.030,
                                   tip=s.tail[side + 'HandMiddle3'])
        self.ankle_h = float((h['LeftFoot'][1] + h['RightFoot'][1]) / 2)
        self.ball_h = float((h['LeftToeBase'][1] + h['RightToeBase'][1]) / 2)
        self.leg_len = self.leg['Left']['l1'] + self.leg['Left']['l2']
        self._fingers()
        self.pinch_rest = self._pinch_point()

    # ---- fingers ---------------------------------------------------------------------
    def _finger_locals(self, side, spec):
        """dict bone -> local rotation (3x3, rest axes, relative to the hand) for one preset spec."""
        s = self.s; h = s.head; hd = self.hand[side]
        out = {}
        spread_sign = -1.0 if side == 'Right' else 1.0
        spr = {'Index': 1.0, 'Middle': 0.3, 'Ring': -0.4, 'Pinky': -1.0}
        for fi, f in enumerate(('Index', 'Middle', 'Ring', 'Pinky')):
            b = [side + 'Hand' + f + str(j) for j in (1, 2, 3)]
            d = unit(h[b[1]] - h[b[0]])
            ax = unit(np.cross(d, hd['p']))
            a = np.radians(spec[fi])
            L1 = rot(hd['p'], spread_sign * np.radians(spec[4]) * spr[f]) @ rot(ax, a[0])
            L2 = L1 @ rot(ax, a[1])
            L3 = L2 @ rot(ax, a[2])
            out[b[0]], out[b[1]], out[b[2]] = L1, L2, L3
        b = [side + 'HandThumb' + str(j) for j in (1, 2, 3)]
        t = unit(h[b[1]] - h[b[0]])
        a_t = unit(np.cross(hd['k'], t)); a_o = unit(np.cross(t, hd['p']))
        opp, f1, f2, f3 = np.radians(spec[5])
        L1 = rot(a_o, opp) @ rot(a_t, f1)
        L2 = L1 @ rot(a_t, f2)
        L3 = L2 @ rot(a_t, f3)
        out[b[0]], out[b[1]], out[b[2]] = L1, L2, L3
        return out

    def _fingers(self):
        self.fbones = {}; self.fq = {}
        for side in ('Left', 'Right'):
            bones = [side + 'Hand' + f + str(j) for f in FINGERS for j in (1, 2, 3)]
            self.fbones[side] = bones
            loc = [self._finger_locals(side, _FP[p]) for p in PRESETS]
            q = np.zeros((len(bones), len(PRESETS), 4))
            for bi, b in enumerate(bones):
                qq = R.from_matrix(np.stack([l[b] for l in loc])).as_quat()
                for j in range(1, len(qq)):
                    if qq[j] @ qq[0] < 0:
                        qq[j] = -qq[j]
                q[bi] = qq
            self.fq[side] = q

    def fg(self, *names_weights):
        """Finger preset weights: fg('grip') or fg('pinch', 0.7, 'open', 0.3)."""
        w = np.zeros(len(PRESETS))
        if len(names_weights) == 1:
            w[PRESETS.index(names_weights[0])] = 1.0
        else:
            for n, x in zip(names_weights[0::2], names_weights[1::2]):
                w[PRESETS.index(n)] += x
        return w / w.sum()

    def finger_tip(self, side, finger, preset):
        """Rest-space position (rigid with the hand) of a finger tip in a preset pose."""
        s = self.s
        loc = self._finger_locals(side, _FP[preset])
        b = [side + 'Hand' + finger + str(j) for j in (1, 2, 3)]
        p = s.head[b[0]].copy()
        p = p + loc[b[0]] @ (s.head[b[1]] - s.head[b[0]])
        p = p + loc[b[1]] @ (s.head[b[2]] - s.head[b[1]])
        return p + loc[b[2]] @ (s.tail[b[2]] - s.head[b[2]])

    def _pinch_point(self):
        """Rest-space point (rigid with RightHand) between thumb tip and index/middle tips in the pinch pose."""
        tt, ti, tm = (self.finger_tip('Right', f, 'pinch') for f in ('Thumb', 'Index', 'Middle'))
        self.pinch_gap = float(np.linalg.norm(tt - (ti + tm) / 2))
        return (tt + (ti + tm) / 2) / 2

    def sockets(self):
        """Attachment data in bone-local coordinates (= glTF node space of the hand bones)."""
        s = self.s
        out = {}
        for side in ('Left', 'Right'):
            hd = self.hand[side]; Rr = s.rest[side + 'Hand']; w = hd['wrist']
            out[side + 'Hand'] = dict(stick_point=[float(x) for x in Rr.T @ (hd['grip'] - w)],
                                      stick_axis=[float(x) for x in Rr.T @ hd['k']],
                                      palm_normal=[float(x) for x in Rr.T @ hd['p']],
                                      fingers_dir=[float(x) for x in Rr.T @ hd['i']])
        out['RightHand']['pinch_point'] = [float(x) for x in s.rest['RightHand'].T @ (self.pinch_rest - self.hand['Right']['wrist'])]
        out['stick_radius'] = 0.012
        return out

    # ---- body chain ------------------------------------------------------------------
    def chain(self, P):
        """Spine FK: absolute rotations and the joints the arms / head hang from.
        The arms hang from the chest as Rc gives it (cl, sh0).  `hun` rounds the upper back on top of that: the
        upper chest carries the neck and the head forward, and solve() turns the clavicles back so that the
        shoulders stay where they were (cl2 = where the clavicles start on the rounded chest)."""
        s = self.s
        Rp = P['Rp']; Rc = Rp @ P['Rc']; Rh = Rc @ P['Rh']
        Rd = {'Hips': Rp, 'Spine': slerp_mats(Rp, Rc, 0.3), 'Spine1': slerp_mats(Rp, Rc, 0.65), 'Spine2': Rc}
        pos = {'Hips': P['pel']}
        for b in ('Spine', 'Spine1', 'Spine2'):
            par = s.parent[b]
            pos[b] = pos[par] + mv(Rd[par], s.head[b] - s.head[par])
        sh0 = {}; cl = {}
        for side in ('Left', 'Right'):
            cl[side] = pos['Spine2'] + mv(Rc, s.head[side + 'Shoulder'] - s.head['Spine2'])
            sh0[side] = cl[side] + mv(Rc, s.head[side + 'Arm'] - s.head[side + 'Shoulder'])
        out = dict(Rp=Rp, Rc=Rc, Rh=Rh, Rd=Rd, pos=pos, sh0=sh0, cl=cl)
        hun = P.get('hun')
        Rc2 = Rc
        if hun is not None and np.any(hun):
            Rd['Spine1'] = Rd['Spine1'] @ rot(X, 0.35 * hun[:, 0]) @ rot(Z, -0.35 * hun[:, 1])
            Rd['Spine2'] = Rc2 = Rc @ rot(X, hun[:, 0]) @ rot(Z, -hun[:, 1])
            pos['Spine2'] = pos['Spine1'] + mv(Rd['Spine1'], s.head['Spine2'] - s.head['Spine1'])
            out['cl2'] = {side: pos['Spine2'] + mv(Rc2, s.head[side + 'Shoulder'] - s.head['Spine2']) for side in ('Left', 'Right')}
        Rd['Neck'] = slerp_mats(Rc2, Rh, 0.45); Rd['Head'] = Rh
        for b in ('Neck', 'Head'):
            par = s.parent[b]
            pos[b] = pos[par] + mv(Rd[par], s.head[b] - s.head[par])
        return out

    def solve(self, P, twist_share=0.5, fa=None):
        """P tracks -> (Rd dict bone -> (T,3,3), root (T,3)).
        fa: optional dict, filled with the rotation of each forearm before any twist (side -> (T,3,3)): a hand
        with that rotation continues the forearm with the wrist straight and the thumb up."""
        s = self.s
        ch = self.chain(P)
        Rp, Rc = ch['Rp'], ch['Rc']
        Rd = dict(ch['Rd']); pos = ch['pos']
        for si, side in enumerate(('Left', 'Right')):
            c = side[0]; sg = 1.0 if side == 'Left' else -1.0
            a = self.arm[side]
            wr = P['wr' + c]
            wr_abs = ch['sh0'][side] + mv(Rc, wr)
            u = unit(wr)
            reach = np.clip(np.linalg.norm(wr, axis=-1) / (a['l1'] + a['l2']), 0, 1)
            elev = np.clip(u[:, 1] - 0.15, 0, 1) * np.radians(24) * np.clip(reach * 1.2, 0, 1) + P['shr'][:, si]
            prot = np.clip(u[:, 2] - 0.35, 0, 1) * np.radians(16) * reach
            Lc = rot(Z, sg * elev) @ rot(Y, -sg * prot)
            Rd[side + 'Shoulder'] = Rc @ Lc
            shp = ch['cl'][side] + mv(Rd[side + 'Shoulder'], s.head[side + 'Arm'] - s.head[side + 'Shoulder'])
            if 'cl2' in ch:      # rounded upper back: the clavicle turns back and the shoulder stays where it was
                Rd[side + 'Shoulder'] = M.rot_between(shp - ch['cl'][side], shp - ch['cl2'][side]) @ Rd[side + 'Shoulder']
                sh2 = ch['cl2'][side] + mv(Rd[side + 'Shoulder'], s.head[side + 'Arm'] - s.head[side + 'Shoulder'])
                wr_abs = wr_abs + (sh2 - shp)       # (to within 2 cm: the clavicle keeps its length) and the arm goes with it
                shp = sh2
            mid, end, n, bp = ik2(shp, wr_abs, a['l1'], a['l2'], mv(Rc, P['po' + c]))
            hinge = unit(np.cross(bp, n))
            Rd[side + 'Arm'] = frame(mid - shp, hinge) @ a['F1'].T
            Rfa = frame(end - mid, hinge) @ a['F2'].T
            if fa is not None:
                fa[side] = Rfa
            Rhand = Rc @ P['Rh' + c]
            tw = np.clip(twist_angle(tr(Rfa) @ Rhand, a['d2']), -2.4, 2.4)
            Rd[side + 'ForeArm'] = Rfa @ rot(a['d2'], twist_share * tw)
            Rd[side + 'Hand'] = Rhand
            # fingers
            w = P['fg' + c]
            q = np.einsum('tp,bpq->tbq', w, self.fq[side])
            q /= np.linalg.norm(q, axis=-1, keepdims=True)
            for bi, b in enumerate(self.fbones[side]):
                Rd[b] = Rhand @ R.from_quat(q[:, bi]).as_matrix()
            # legs
            l = self.leg[side]
            hp = pos['Hips'] + mv(Rp, s.head[side + 'UpLeg'] - s.head['Hips'])
            mid, end, n, bp = ik2(hp, P['an' + c], l['l1'], l['l2'], P['kn' + c])
            hinge = unit(np.cross(bp, n))
            Rd[side + 'UpLeg'] = frame(mid - hp, hinge) @ l['F1'].T
            Rd[side + 'Leg'] = frame(end - mid, hinge) @ l['F2'].T
            Rd[side + 'Foot'] = P['Rf' + c]
            Rd[side + 'ToeBase'] = P['Rf' + c] @ rot(X, -P['toe' + c])
        for nme in s.order:
            if nme not in Rd:
                Rd[nme] = Rd[s.parent[nme]]
        return Rd, P['pel'].copy()

    # ---- pose construction -----------------------------------------------------------
    def rest_pose(self):
        """P (T=1) that reproduces the rest pose."""
        s = self.s; I = np.eye(3)[None]
        P = dict(pel=s.head['Hips'][None].copy(), Rp=I.copy(), Rc=I.copy(), Rh=I.copy(), shr=np.zeros((1, 2)), hun=np.zeros((1, 2)))
        for side in ('Left', 'Right'):
            c = side[0]; a = self.arm[side]
            P['wr' + c] = (s.head[side + 'Hand'] - s.head[side + 'Arm'])[None].copy()
            n = unit(P['wr' + c][0])
            P['po' + c] = np.cross(n, a['hinge'])[None]
            P['Rh' + c] = I.copy()
            P['an' + c] = s.head[side + 'Foot'][None].copy()
            P['Rf' + c] = I.copy()
            P['toe' + c] = np.zeros(1)
            P['kn' + c] = Z[None].copy()
            P['fg' + c] = self.fg('relaxed')[None]
        return P

    def hand_abs(self, side, i, p):
        """World hand rotation (delta) from fingers direction i and palm normal p."""
        i = unit(i); p = np.asarray(p, float); p = unit(p - (p * i).sum(-1, keepdims=True) * i)
        k = np.cross(i, p) if side == 'Right' else np.cross(p, i)
        Hw = np.stack([i, k, p], axis=-1)
        return Hw @ self.hand[side]['H'].T

    def set_hand(self, P, side, pos, fwd, palm, space='chest', at='wrist', pole=None, ch=None):
        """Place a hand. pos/fwd/palm given in `space` (chest | head | pelvis | world); `at` names the point of
        the hand that goes to pos (wrist | palm | grip | tip).  Modifies P (any T) in place."""
        ch = ch or self.chain(P)
        c = side[0]; T = p_len(P)
        if space == 'chest':
            Rs, o = ch['Rc'], ch['pos']['Spine2']
        elif space == 'head':
            Rs, o = ch['Rh'], ch['pos']['Head']
        elif space == 'pelvis':
            Rs, o = ch['Rp'], ch['pos']['Hips']
        else:
            Rs, o = np.repeat(np.eye(3)[None], T, 0), np.zeros((T, 3))
        pos = np.broadcast_to(np.asarray(pos, float), (T, 3)); fwd = np.broadcast_to(np.asarray(fwd, float), (T, 3))
        palm = np.broadcast_to(np.asarray(palm, float), (T, 3))
        Rh = self.hand_abs(side, mv(Rs, fwd), mv(Rs, palm))
        tgt = o + mv(Rs, pos)
        hd = self.hand[side]
        wr = tgt - mv(Rh, hd[at] - hd['wrist'])
        P['wr' + c] = mv(tr(ch['Rc']), wr - ch['sh0'][side])
        P['Rh' + c] = tr(ch['Rc']) @ Rh
        if pole is not None:
            pole = np.broadcast_to(np.asarray(pole, float), (T, 3))
            P['po' + c] = mv(tr(ch['Rc']), mv(Rs, pole))
        return P

    def hand_world(self, P, side, ch=None):
        ch = ch or self.chain(P)
        c = side[0]
        return ch['sh0'][side] + mv(ch['Rc'], P['wr' + c]), ch['Rc'] @ P['Rh' + c]

    # ---- feet ------------------------------------------------------------------------
    def foot_flat(self, side, xz, yaw_deg=0.0):
        """(ankle position, foot rotation) of a flat foot whose ankle is above xz."""
        return np.array([xz[0], self.s.head[side + 'Foot'][1], xz[1]]), eul(yaw_deg)

    def foot_on_ball(self, side, xz, yaw_deg, pitch_deg):
        """Heel lifted by pitch_deg while the ball of the foot stays where it is for the flat foot at xz."""
        s = self.s
        a0, R0 = self.foot_flat(side, xz, yaw_deg)
        off = s.head[side + 'ToeBase'] - s.head[side + 'Foot']
        ball = a0 + mv(R0, off)
        Rf = R0 @ rot(X, np.radians(pitch_deg))
        return ball - mv(Rf, off), Rf

    def fix_reach(self, P, iters=4, smooth_hz=6.0, fps=FPS, limit=0.992):
        """Move the pelvis so that both ankles stay within reach of the hips (smoothed over time)."""
        s = self.s
        pel = P['pel'].copy()
        for _ in range(iters):
            corr = np.zeros_like(pel)
            for side in ('Left', 'Right'):
                hp = pel + mv(P['Rp'], s.head[side + 'UpLeg'] - s.head['Hips'])
                d = P['an' + side[0]] - hp
                dist = np.linalg.norm(d, axis=-1)
                ex = np.maximum(0.0, dist - limit * (self.leg[side]['l1'] + self.leg[side]['l2']))
                corr += d / np.maximum(dist, 1e-6)[:, None] * ex[:, None]
            if p_len(P) > 12 and smooth_hz:
                corr = lowpass(corr, smooth_hz, fps)
            pel = pel + corr
        P['pel'] = pel
        return P

    # ---- output ----------------------------------------------------------------------
    def bake(self, P):
        """Solve and convert: returns dict with Rd, root, joint positions, Blender pose basis and glTF locals."""
        s = self.s
        Rd, root = self.solve(P)
        heads = s.fk(Rd, root)
        B = s.pose_basis(Rd)
        quats = np.stack([quat_continuity(R.from_matrix(B[n]).as_quat()) for n in s.order], axis=1)
        loc = (root - s.head['Hips']) @ s.rest['Hips']
        gl = []
        for n in s.order:
            p = s.parent[n]
            m = Rd[n] @ s.rest[n] if p is None else s.rest[p].T @ tr(Rd[p]) @ Rd[n] @ s.rest[n]
            gl.append(quat_continuity(R.from_matrix(m).as_quat()))
        return dict(Rd=Rd, root=root, heads=heads, quats=quats, loc=loc, gltf=np.stack(gl, axis=1))
