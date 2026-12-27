"""Math for turning cleaned 3D landmarks into bone rotations for the shared skeleton.

Conventions
-----------
* "char space": +Y up, character faces +Z, character's left is +X (same as the glTF output).
* Blender armature space: Z up, character faces -Y.   char = (x, z, -y)_blender
* A bone's world orientation at time t is  M_b(t) = Rd_b(t) @ Rest_b  where Rd_b is the world-space
  "delta" rotation taking the rest pose segment to the captured segment.  Rd_b is built from a segment
  frame computed the same way on the rest skeleton and on the captured landmarks.
* Blender pose basis for bone b with parent p:   B_b = Rest_b^T @ Rd_p^T @ Rd_b @ Rest_b
"""
import json, os
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.interpolate import CubicSpline

B2C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)   # blender -> char
C2B = B2C.T

# MediaPipe pose landmark indices
NOSE, LEYE, REYE, LEAR, REAR, LMOUTH, RMOUTH = 0, 2, 5, 7, 8, 9, 10
LSH, RSH, LEL, REL, LWR, RWR = 11, 12, 13, 14, 15, 16
LPINKY, RPINKY, LINDEX, RINDEX, LTHUMB, RTHUMB = 17, 18, 19, 20, 21, 22
LHIP, RHIP, LKNEE, RKNEE, LANK, RANK, LHEEL, RHEEL, LTOE, RTOE = 23, 24, 25, 26, 27, 28, 29, 30, 31, 32


def unit(v, axis=-1, eps=1e-9):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, eps)


def frame(primary, hint):
    """Orthonormal right-handed frames, columns (a1, a2, a3): a1 = primary, a2 = hint orthogonalised."""
    a1 = unit(primary)
    h = np.asarray(hint, float)
    a2 = unit(h - (h * a1).sum(-1, keepdims=True) * a1)
    a3 = np.cross(a1, a2)
    return np.stack([a1, a2, a3], axis=-1)


def lowpass(x, cutoff_hz, fps, order=2):
    """Zero-phase Butterworth along axis 0."""
    if cutoff_hz is None or cutoff_hz >= fps * 0.5:
        return x
    b, a = butter(order, cutoff_hz / (fps * 0.5))
    pad = min(3 * max(len(a), len(b)), x.shape[0] - 1)
    return filtfilt(b, a, x, axis=0, padlen=pad)


def resample(x, src_fps, dst_fps, t0=None, t1=None):
    """Cubic-spline resampling along axis 0. Returns (new_x, new_times_in_seconds_from_source_start)."""
    n = x.shape[0]
    ts = np.arange(n) / src_fps
    t0 = ts[0] if t0 is None else t0
    t1 = ts[-1] if t1 is None else t1
    m = int(round((t1 - t0) * dst_fps)) + 1
    tn = t0 + np.arange(m) / dst_fps
    return CubicSpline(ts, x, axis=0)(tn), tn


def quat_continuity(q):
    """Flip signs so consecutive quaternions (xyzw rows) stay in the same hemisphere."""
    q = np.array(q, float)
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def smooth_rotations(Rm, cutoff_hz, fps):
    """Low-pass a sequence of rotation matrices (T,3,3) via quaternion filtering + renormalisation."""
    q = quat_continuity(R.from_matrix(Rm).as_quat())
    q = lowpass(q, cutoff_hz, fps)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return R.from_quat(q).as_matrix()


def slerp_mats(Ra, Rb, w):
    """Per-frame slerp between two rotation-matrix sequences (T,3,3); w scalar or (T,)."""
    ra, rb = R.from_matrix(Ra), R.from_matrix(Rb)
    rel = (ra.inv() * rb).as_rotvec()
    w = np.asarray(w, float)
    if w.ndim == 0:
        w = np.full(len(rel), float(w))
    return (ra * R.from_rotvec(rel * w[:, None])).as_matrix()


def rot_between(a, b):
    """Shortest-arc rotation matrices taking unit vectors a -> b (T,3)."""
    a = unit(a); b = unit(b)
    v = np.cross(a, b)
    c = (a * b).sum(-1)
    s = np.linalg.norm(v, axis=-1)
    ang = np.arctan2(s, c)
    axis = v / np.maximum(s, 1e-9)[..., None]
    return R.from_rotvec(axis * ang[..., None]).as_matrix()


def axis_angle(axis, ang):
    axis = unit(axis)
    ang = np.asarray(ang, float)
    return R.from_rotvec(axis * ang[..., None]).as_matrix()


def twist_angle(Rm, axis):
    """Twist (radians) of rotation(s) Rm (T,3,3) about unit axis (3,) or (T,3): swing-twist decomposition."""
    q = R.from_matrix(Rm).as_quat()      # xyzw
    axis = np.broadcast_to(unit(axis), q[:, :3].shape)
    p = (q[:, :3] * axis).sum(-1)
    return 2.0 * np.arctan2(p, q[:, 3])


class Skeleton:
    """Rest pose of the shared skeleton (from work/chars/<name>_skeleton.json), in char space."""

    def __init__(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        self.order = d['order']
        self.parent = {n: d['bones'][n]['parent'] for n in self.order}
        self.head = {n: B2C @ np.array(d['bones'][n]['head']) for n in self.order}
        self.tail = {n: B2C @ np.array(d['bones'][n]['tail']) for n in self.order}
        self.rest = {n: B2C @ np.array(d['bones'][n]['matrix']) for n in self.order}   # columns = bone axes in char space
        self.length = {n: d['bones'][n]['length'] for n in self.order}
        self.height = d['height']
        self.hips_height = d['hips_height']
        self.extra = d.get('landmarks', {})
        self.children = {n: [] for n in self.order}
        for n in self.order:
            if self.parent[n]:
                self.children[self.parent[n]].append(n)

    # ---- virtual landmarks of the rest pose (33 x 3, NaN where undefined) + segment frames
    def rest_landmarks(self):
        P = np.full((33, 3), np.nan)
        h = self.head
        P[LSH], P[RSH] = h['LeftArm'], h['RightArm']
        P[LEL], P[REL] = h['LeftForeArm'], h['RightForeArm']
        P[LWR], P[RWR] = h['LeftHand'], h['RightHand']
        P[LINDEX], P[RINDEX] = h['LeftHandIndex1'], h['RightHandIndex1']
        P[LPINKY], P[RPINKY] = h['LeftHandPinky1'], h['RightHandPinky1']
        P[LTHUMB], P[RTHUMB] = h['LeftHandThumb2'], h['RightHandThumb2']
        P[LHIP], P[RHIP] = h['LeftUpLeg'], h['RightUpLeg']
        P[LKNEE], P[RKNEE] = h['LeftLeg'], h['RightLeg']
        P[LANK], P[RANK] = h['LeftFoot'], h['RightFoot']
        for side, heel, toe in (('Left', LHEEL, LTOE), ('Right', RHEEL, RTOE)):
            a = h[side + 'Foot']; tip = self.tail[side + 'ToeBase']
            f = tip - a; f[1] = 0; f = unit(f)
            P[heel] = np.array([a[0], 0.0, a[2]]) - f * 0.055
            P[toe] = np.array([tip[0], 0.0, tip[2]])
        return P

    def fk(self, Rd, root_pos):
        """World joint (bone head) positions. Rd: dict bone -> (T,3,3) world delta rotations.
        root_pos: (T,3) world position of the Hips head. Returns dict bone -> (T,3)."""
        out = {'Hips': np.asarray(root_pos, float)}
        for n in self.order:
            p = self.parent[n]
            if p is None:
                continue
            off = self.head[n] - self.head[p]
            out[n] = out[p] + Rd[p] @ off
        return out

    def point(self, Rd, heads, bone, rest_point):
        """World trajectory of a point rigidly attached to `bone` (given in rest char space)."""
        return heads[bone] + Rd[bone] @ (np.asarray(rest_point, float) - self.head[bone])

    def pose_basis(self, Rd):
        """Blender pose-basis rotation matrices per bone: B = Rest^T Rd_p^T Rd_b Rest."""
        out = {}
        for n in self.order:
            p = self.parent[n]
            Rb = Rd[n]
            rel = Rb if p is None else np.swapaxes(Rd[p], -1, -2) @ Rb
            out[n] = self.rest[n].T @ rel @ self.rest[n]
        return out
