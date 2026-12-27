"""Likeness warp shared by 03_characters.py (applies it) and 03b_likeness.py (measures it).

The warp is a displacement field in head-local coordinates (metres, origin between the eye centres,
x = character's left, y = back of the head, z = up): control points on the face surface with a measured
displacement each, interpolated with a linear radial basis function, fading out away from the control
points.  Around each eye the field is a rigid translation, so that the lids and the eyeball keep their
relation (blinks stay exact), optionally with a uniform scale about the eye centre; teeth and tongue are
moved as rigid blocks by the caller."""
import numpy as np


def sstep(x, lo, hi):
    t = np.clip((np.asarray(x, float) - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


class Warp:
    def __init__(self, src, disp, smoothing=1e-3, fade0=0.02, fade1=0.07, eyes=None, eye_r0=0.014, eye_r1=0.023, eye_scale=1.0):
        from scipy.interpolate import RBFInterpolator
        from scipy.spatial import cKDTree
        self.src = np.asarray(src, float); self.disp = np.asarray(disp, float)
        self.fade0, self.fade1 = float(fade0), float(fade1)
        self.rbf = RBFInterpolator(self.src, self.disp, kernel='linear', smoothing=float(smoothing))
        self.tree = cKDTree(self.src)
        self.eyes = None if eyes is None else np.asarray(eyes, float).reshape(-1, 3)
        self.eye_r0, self.eye_r1 = float(eye_r0), float(eye_r1)
        self.eye_scale = float(eye_scale)       # size of the eye blocks (ball, lids, lashes together)
        self.eye_d = None if self.eyes is None else self.raw(self.eyes)

    @classmethod
    def load(cls, path):
        w = np.load(path)
        return cls(w['src'], w['disp'], float(w['smoothing']), float(w['fade0']), float(w['fade1']),
                   w['eyes'] if 'eyes' in w.files else None,
                   float(w['eye_r0']) if 'eye_r0' in w.files else 0.014, float(w['eye_r1']) if 'eye_r1' in w.files else 0.023)

    def save(self, path, smoothing, **extra):
        np.savez(path, src=self.src, disp=self.disp, smoothing=smoothing, fade0=self.fade0, fade1=self.fade1,
                 eyes=self.eyes if self.eyes is not None else np.zeros((0, 3)), eye_r0=self.eye_r0, eye_r1=self.eye_r1, **extra)

    def raw(self, loc):
        loc = np.asarray(loc, float).reshape(-1, 3)
        out = np.zeros_like(loc)
        dist = self.tree.query(loc)[0]
        sel = np.nonzero(dist < self.fade1)[0]
        if len(sel):
            out[sel] = self.rbf(loc[sel]) * (1.0 - sstep(dist[sel], self.fade0, self.fade1))[:, None]
        return out

    def __call__(self, loc):
        loc = np.asarray(loc, float).reshape(-1, 3)
        d = self.raw(loc)
        if self.eyes is not None and len(self.eyes):
            for k in range(len(self.eyes)):
                r = np.linalg.norm(loc - self.eyes[k], axis=1)
                w = (1.0 - sstep(r, self.eye_r0, self.eye_r1))[:, None]
                d = d * (1 - w) + (self.eye_d[k] + (self.eye_scale - 1.0) * (loc - self.eyes[k])) * w
        return d
