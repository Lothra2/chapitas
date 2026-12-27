#!/usr/bin/env python3
"""Stage 03b: likeness of the character 'yo', measured on reference face crops (everything stays local).

  python3 03_characters.py yo --base     the head before this stage    -> work/likeness/yo_base.blend
  python3 03b_likeness.py yo             measurements                  -> work/likeness/yo.json, yo_warp.npz
  python3 03_characters.py yo            final character (reads the two files)

Only numbers are taken from the reference images: the geometry of the face-mesh landmarks (shape of the
face), a few colours, the outline of hairline, eyebrows and beard, and the position of a mole.  No pixel
of the reference footage is copied into a texture.

Inputs, none of them in the repository: CHAPI_FACE_DIR (default work/likeness/ref) with crops
<video>_<frame>.png, their 478 face-mesh landmarks <video>_<frame>.npy (x, y in crop pixels, z in the
same scale) and <video>.json (frame, yaw, pitch, sharpness, face width), and the MediaPipe face
landmarker model in models/face_landmarker.task.

Method for the shape: the same landmark detector looks at the reference crops and at renders of the head
in the same pose; the difference between the two landmark sets (aligned, averaged over frames) is the
displacement the head needs.  It is applied as a smooth warp (chapi_like.Warp) and the loop is repeated
until renders and references agree.
"""
import os, sys, glob, json, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chapi_common as C
import chapi_like as LK

REF = os.environ.get('CHAPI_FACE_DIR', os.path.join(C.WORK, 'likeness', 'ref'))
MODEL = os.environ.get('CHAPI_FACE_MODEL', os.path.join(HERE, 'models', 'face_landmarker.task'))
MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
LIKE = os.path.join(C.WORK, 'likeness')

# ---- face-mesh landmark groups ("right"/"left" are the person's: the right eye is on the left of the image)
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LIPS_OUT = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_IN = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
BROW_R_LOW, BROW_R_UP = [46, 53, 52, 65, 55], [70, 63, 105, 66, 107]          # outer -> inner
BROW_L_LOW, BROW_L_UP = [276, 283, 282, 295, 285], [300, 293, 334, 296, 336]
IRIS_R, IRIS_L = [468, 469, 470, 471, 472], [473, 474, 475, 476, 477]
N_MESH = 468

RES = 576             # render size for the detector
FOCAL = 4000.0        # px: with the camera 2 m away the face is about 290 px wide
D_CAM = 2.0
B0 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float).T      # columns: camera right, down, forward for the frontal view
DEPTH_GAIN = 0.7      # the detector's depth is less reliable than its image coordinates


def log(*a):
    print('[03b]', *a, flush=True)


# --------------------------------------------------------------------------------------
# small maths
# --------------------------------------------------------------------------------------
def fit_sim(A, B, w=None):
    """Similarity (s, R, t) with s * R @ a + t ~ b (weighted least squares, proper rotation)."""
    A = np.asarray(A, float); B = np.asarray(B, float)
    w = np.ones(len(A)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    ma = (A * w[:, None]).sum(0); mb = (B * w[:, None]).sum(0)
    A0 = A - ma; B0_ = B - mb
    H = (A0 * w[:, None]).T @ B0_
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    Dm = np.diag([1.0] * (A.shape[1] - 1) + [d])
    R = Vt.T @ Dm @ U.T
    s = float((S * np.diag(Dm)).sum() / (w[:, None] * A0 ** 2).sum())
    return s, R, mb - s * R @ ma


def apply_sim(tr, A):
    s, R, t = tr
    return s * np.asarray(A, float) @ R.T + t


def rigid_weights():
    w = np.ones(N_MESH)
    w[LIPS_OUT + LIPS_IN + EYE_R + EYE_L] = 0.0
    return w


def control_ids():
    drop = set(LIPS_IN + EYE_R + EYE_L)
    return np.array([i for i in range(N_MESH) if i not in drop])


def mirror_map(M0):
    """Index of the mirrored landmark for each landmark (found on the symmetric model)."""
    from scipy.spatial import cKDTree
    mid = M0[[1, 4, 6, 10, 152, 168, 9, 2, 0, 17], 0].mean()
    refl = M0[:N_MESH].copy(); refl[:, 0] = 2 * mid - refl[:, 0]
    return cKDTree(M0[:N_MESH]).query(refl)[1]


# --------------------------------------------------------------------------------------
# reference frames
# --------------------------------------------------------------------------------------
def load_frames():
    rows = []
    for jf in sorted(glob.glob(os.path.join(REF, '*.json'))):
        tag = os.path.basename(jf)[:-5]
        for r in C.load_json(jf):
            p = os.path.join(REF, '%s_%03d' % (tag, r['f']))
            if os.path.exists(p + '.npy') and os.path.exists(p + '.png'):
                rows.append(dict(tag=tag, f=r['f'], yaw=r['yaw'], pitch=r['pitch'], sharp=r['sharp'], w=r['w'], path=p, key='%s_%03d' % (tag, r['f'])))
    return rows


def select_frames(rows, n=18, min_w=250, min_sharp=180):
    """Sharp, large faces, spread over the head angles that occur."""
    ok = [r for r in rows if r['w'] >= min_w and r['sharp'] >= min_sharp]
    ok.sort(key=lambda r: -r['sharp'] * r['w'])
    out = []; bins = {}
    for r in ok:
        b = (r['tag'], int(round(r['yaw'] / 6.0)), int(round(r['pitch'] / 8.0)))
        if bins.get(b, 0) >= 2:
            continue
        bins[b] = bins.get(b, 0) + 1
        out.append(r)
        if len(out) >= n:
            break
    return out


# --------------------------------------------------------------------------------------
# the head model: render in a given pose, detect, ray casts
# --------------------------------------------------------------------------------------
class Head:
    def __init__(self, name):
        import bpy
        from mathutils.bvhtree import BVHTree
        import chapi_render as RR
        self.bpy = bpy; self.BVHTree = BVHTree; self.RR = RR
        bpy.ops.wm.open_mainfile(filepath=os.path.join(LIKE, name + '_base.blend'))
        rig = bpy.data.objects[name]
        self.eyes = np.array([rig.data.bones['LeftEye'].head_local, rig.data.bones['RightEye'].head_local], float)
        self.mid = self.eyes.mean(0)
        self.center = self.mid + np.array([0.0, 0.02, -0.03])
        self.sc = RR.setup_scene(res=(RES, RES), samples=12, ground=False)
        hair = bpy.data.objects.get('hair')
        if hair is not None:
            hair.hide_render = True
        self.objs = [bpy.data.objects[n] for n in ('head', 'body')]
        self.base = [self.get_co(o) for o in self.objs]
        self.warp = None
        self.build_bvh()

    def get_co(self, o):
        a = np.empty(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get('co', a)
        return a.reshape(-1, 3)

    def set_co(self, o, co):
        flat = np.asarray(co, float).ravel()
        if o.data.shape_keys:
            o.data.shape_keys.key_blocks[0].data.foreach_set('co', flat)
        o.data.vertices.foreach_set('co', flat)
        o.data.update()

    def apply(self, warp):
        self.warp = warp
        self.mid_fit = self.mid if warp is None else self.mid + warp.eye_d.mean(0)
        for o, b in zip(self.objs, self.base):
            self.set_co(o, b if warp is None else b + warp(b - self.mid))
        self.build_bvh()

    def build_bvh(self):
        o = self.objs[0]
        co = self.get_co(o)
        skin = [i for i, s in enumerate(o.material_slots) if s.material and s.material.name.endswith('_skin')][0]
        polys = [p.vertices[:] for p in o.data.polygons if p.material_index == skin]
        self.skin_bvh = self.BVHTree.FromPolygons([tuple(c) for c in co], polys)

    def camera(self, Rh):
        """Camera basis (columns right, down, forward) and position that show the head rotated by Rh."""
        B = B0 @ Rh.T
        return B, self.center - D_CAM * B[:, 2]

    def render(self, Rh, path):
        from mathutils import Matrix
        B, pos = self.camera(Rh)
        M = np.eye(4); M[:3, 0] = B[:, 0]; M[:3, 1] = -B[:, 1]; M[:3, 2] = -B[:, 2]; M[:3, 3] = pos
        cam = self.sc.camera
        cam.matrix_world = Matrix(M.tolist())
        cam.data.sensor_fit = 'VERTICAL'
        cam.data.angle = 2 * math.atan((RES / 2) / FOCAL)
        cam.data.clip_start = 0.1; cam.data.clip_end = 20
        self.RR.render(path)
        import cv2
        return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

    def cast(self, Rh, px):
        """Ray casts through render pixels: returns (points (n,3) world, hit mask)."""
        from mathutils import Vector
        B, pos = self.camera(Rh)
        out = np.zeros((len(px), 3)); ok = np.zeros(len(px), bool)
        for i, (u, v) in enumerate(np.asarray(px, float)[:, :2]):
            d = B @ np.array([(u - RES / 2) / FOCAL, (v - RES / 2) / FOCAL, 1.0])
            hit = self.skin_bvh.ray_cast(Vector(pos), Vector(d / np.linalg.norm(d)), 10.0)
            if hit[0] is not None:
                out[i] = hit[0]; ok[i] = True
        return out, ok

    def project(self, Rh, p):
        B, pos = self.camera(Rh)
        q = (np.asarray(p, float) - pos) @ B
        return np.stack([FOCAL * q[:, 0] / q[:, 2] + RES / 2, FOCAL * q[:, 1] / q[:, 2] + RES / 2], axis=1), q[:, 2]


class Detector:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mpy
        from mediapipe.tasks.python import vision
        if not os.path.exists(MODEL):
            import subprocess
            os.makedirs(os.path.dirname(MODEL), exist_ok=True)
            subprocess.check_call(['curl', '-sS', '-L', '-o', MODEL, MODEL_URL])
        self.mp = mp
        opts = vision.FaceLandmarkerOptions(base_options=mpy.BaseOptions(model_asset_path=MODEL), num_faces=1,
                                            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
        self.det = vision.FaceLandmarker.create_from_options(opts)

    def close(self):
        self.det.close()

    def __call__(self, rgb):
        r = self.det.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not r.face_landmarks:
            return None
        h, w = rgb.shape[:2]
        return np.array([[l.x * w, l.y * h, l.z * w] for l in r.face_landmarks[0]])


# --------------------------------------------------------------------------------------
# shape: closed loop between reference landmarks and renders of the head
# --------------------------------------------------------------------------------------
def calm_mouth(step, src, ids):
    """The lips keep position, width and fullness from the measurement but not their curvature: the
    reference frames are taken in the middle of an effort (corners pulled down), the neutral face is not."""
    k = np.array([i in set(LIPS_OUT) for i in ids])
    if k.sum() < 8:
        return step
    x = src[k, 0]; z = src[k, 2] - src[k, 2].mean()
    out = step.copy()
    a = float((step[k, 0] * x).sum() / (x * x).sum())                       # width
    b, c = np.linalg.lstsq(np.stack([np.ones(k.sum()), z], 1), step[k, 2], rcond=None)[0]      # height, fullness
    out[k, 0] = a * x
    out[k, 2] = b + c * z
    out[k, 1] = step[k, 1].mean()
    return out


def measure_shape(head, det, frames, iters=3, smoothing=2e-3, verbose=True, reuse=None):
    tmp = os.path.join(LIKE, 'tmp_render.jpg')
    wr = rigid_weights()
    head.apply(None)
    M0 = det(head.render(np.eye(3), tmp))
    assert M0 is not None, 'no face found on the frontal render'
    mir = mirror_map(M0)
    ids = control_ids()
    pts, ok = head.cast(np.eye(3), M0[ids])
    ids = ids[ok]; src = pts[ok] - head.mid
    depth = float(np.median((pts[ok] - head.camera(np.eye(3))[1]) @ B0[:, 2]))
    mpp = depth / FOCAL
    log('control points', len(ids), 'metres per px %.5f' % mpp, 'frames', len(frames))
    for fr in frames:
        L = np.load(fr['path'] + '.npy')[:, :3].astype(float)
        fr['L'] = L
        fr['to_canon'] = fit_sim(L[:N_MESH], M0[:N_MESH], wr)
        fr['Rh'] = fr['to_canon'][1].T                     # head rotation of the reference frame (camera axes)
        fr['canon'] = apply_sim(fr['to_canon'], L[:N_MESH])
    if reuse is not None and os.path.exists(reuse):
        w = np.load(reuse)
        warp = LK.Warp.load(reuse)
        head.apply(warp)
        for fr in frames[:6]:
            fr['M'] = det(head.render(fr['Rh'], tmp))
        return dict(src=w['src'], disp=w['disp'], warp=warp, ids=w['ids'], M0=M0, mpp=mpp, hist=[], smoothing=float(w['smoothing']))
    disp = np.zeros((len(ids), 3))
    warp = None
    hist = []
    for it in range(iters + 1):
        head.apply(warp)
        D = []; wts = []
        for fr in frames:
            M = det(head.render(fr['Rh'], tmp))
            if M is None:
                continue
            fr['M'] = M
            Mc = apply_sim(fit_sim(M[:N_MESH], M0[:N_MESH], wr), M[:N_MESH])
            D.append(fr['canon'] - Mc); wts.append(fr['sharp'] * fr['w'])
        D = np.array(D)
        Dm = np.median(D, axis=0)
        noise = float(np.median(np.abs(D - Dm[None]), axis=(0, 2)).mean() * mpp * 1000)
        sym = Dm[mir].copy(); sym[:, 0] *= -1
        Dm = 0.8 * 0.5 * (Dm + sym) + 0.2 * Dm
        rms = float(np.sqrt((Dm[ids][:, :2] ** 2).sum(1).mean()) * mpp * 1000)
        mx = float(np.sqrt((Dm[ids][:, :2] ** 2).sum(1)).max() * mpp * 1000)
        hist.append(rms)
        if verbose:
            log('  pass %d: faces %d/%d, landmark difference in the image plane rms %.2f mm, max %.2f mm (frame scatter %.2f mm)' % (
                it, len(D), len(frames), rms, mx, noise))
        if it == iters:
            break
        step = np.stack([Dm[ids, 0], Dm[ids, 2] * DEPTH_GAIN, -Dm[ids, 1]], axis=1) * mpp
        disp = calm_mouth(disp + (1.0 if it == 0 else 0.8) * step, src, ids)
        n = np.linalg.norm(disp, axis=1, keepdims=True)
        disp = disp * np.minimum(1.0, 0.016 / np.maximum(n, 1e-9))        # never more than 16 mm
        warp = LK.Warp(src, disp, smoothing=smoothing, fade0=0.02, fade1=0.07, eyes=head.eyes - head.mid)
    return dict(src=src, disp=disp, warp=warp, ids=ids, M0=M0, mpp=mpp, hist=hist, smoothing=smoothing)


def check_sheet(head, det, frames, path, n=4):
    """Reference crops next to renders of the head in the same pose (local file, never published)."""
    import cv2
    tiles = []
    best = sorted(frames, key=lambda r: -r['sharp'] * r['w'])[:n]
    for fr in best:
        ref = cv2.cvtColor(cv2.imread(fr['path'] + '.png'), cv2.COLOR_BGR2RGB)
        ren = head.render(fr['Rh'], os.path.join(LIKE, 'tmp_render.jpg'))
        M = det(ren)
        # bring the render to the scale / roll / position of the reference crop
        if M is not None:
            s, R, t = fit_sim(M[:N_MESH, :2], fr['L'][:N_MESH, :2])
            A = np.hstack([s * R, t[:, None]])
            ren = cv2.warpAffine(ren, A, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(150, 160, 170))
        else:
            ren = cv2.resize(ren, (ref.shape[1], ref.shape[0]))
        both = np.hstack([ref, ren])
        k = 520.0 / both.shape[0]
        tiles.append(cv2.resize(both, (int(both.shape[1] * k), 520)))
    w = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, w - t.shape[1]), (0, 0))) for t in tiles]
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    w = max(r.shape[1] for r in rows)
    sheet = np.vstack([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    log('wrote', path)



# --------------------------------------------------------------------------------------
# measurements in the reference images (numbers only)
# --------------------------------------------------------------------------------------
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def scene_linear(rgb8):
    """Relative scene-linear RGB of a reference crop: inverse of the sRGB curve and of the highlight
    compression lum * (1 + lum/4) / (1 + lum) that was applied when the crops were made."""
    s = rgb8.astype(np.float32) / 255.0
    v = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    lv = (v @ LUMA) / 1.15
    lum = 2.0 * (-(1.0 - lv) + np.sqrt((1.0 - lv) ** 2 + lv))
    t = np.where(lum > 1e-6, lv / np.maximum(lum, 1e-6), 1.0)
    return v / (1.15 * np.maximum(t, 1e-3))[..., None]


def to_srgb(lin):
    lin = np.clip(np.asarray(lin, float), 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def from_srgb(s):
    s = np.asarray(s, float)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def face_axes(L):
    """Origin between the eyes, unit vector along the eye line (toward the person's left = image right),
    unit vector toward the forehead, distance between the outer eye corners (px)."""
    c = L[[33, 133, 362, 263], :2].mean(0)
    ex = L[263, :2] - L[33, :2]
    iod = float(np.linalg.norm(ex)); ex = ex / iod
    up = L[10, :2] - L[152, :2]
    up = up - (up @ ex) * ex
    return c, ex, up / np.linalg.norm(up), iod


def bilinear(img, pts):
    import cv2
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.remap(img, pts[..., 0], pts[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(len(pts), -1)


def disc_median(lin, valid, centers, r):
    """Median colour of the valid pixels inside discs of radius r around the centres."""
    h, w = lin.shape[:2]
    m = np.zeros((h, w), bool)
    yy, xx = np.mgrid[0:h, 0:w]
    for cx, cy in centers:
        if -r < cx < w + r and -r < cy < h + r:
            m |= (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
    m &= valid
    if m.sum() < 30:
        return None
    return np.median(lin[m], axis=0)


def zone_sets(M0):
    """Landmark sets of the skin zones, picked by their place on the frontal model face."""
    c, ex, up, iod = face_axes(M0)
    P = M0[:N_MESH, :2] - c
    u = P @ ex / iod; v = -(P @ up) / iod                  # v grows toward the chin
    vs, vt, vm, vb, vc = (float(v[i]) for i in (2, 0, 13, 17, 152))      # under the nose, top of the upper lip, mouth, under the lower lip, chin
    au = np.abs(u)
    z = dict(clean=(au > 0.18) & (au < 0.46) & (v > 0.20) & (v < 0.40),
             lip=(au < 0.22) & (v > vs + 0.015) & (v < vt - 0.01),
             chin=(au < 0.18) & (v > vb + 0.05) & (v < vc - 0.05),
             jaw=(au > 0.30) & (au < 0.62) & (v > vm) & (v < vc - 0.04),
             cheek=(au > 0.34) & (au < 0.62) & (v > vs) & (v < vm),
             forehead=(au < 0.35) & (v < -0.38) & (v > -0.62))
    drop = set(LIPS_OUT + LIPS_IN)
    return {k: [int(i) for i in np.nonzero(m)[0] if i not in drop] for k, m in z.items()}


def measure_colours(frames, zones):
    """Colour ratios (scene-linear, relative to the clean skin of the same frame), medians over the frames."""
    import cv2
    acc = {}
    for fr in frames:
        img = cv2.cvtColor(cv2.imread(fr['path'] + '.png'), cv2.COLOR_BGR2RGB)
        L = fr['L']
        c, ex, up, iod = face_axes(L)
        lin = scene_linear(img)
        valid = img.max(axis=2) < 250
        skin = disc_median(lin, valid, L[zones['clean'], :2], 0.035 * iod)
        if skin is None:
            continue
        h, w = img.shape[:2]
        # the T-shirt: grey pixels under the chin (white balance reference)
        yy, xx = np.mgrid[0:h, 0:w]
        dn = -((xx - c[0]) * up[0] + (yy - c[1]) * up[1]) / iod
        sat = (img.max(2).astype(np.float32) - img.min(2)) / np.maximum(img.max(2), 1)
        mshirt = (dn > 1.75) & (sat < 0.10) & (img.mean(2) > 110) & valid
        if mshirt.sum() > 400:
            acc.setdefault('shirt', []).append(np.median(lin[mshirt], axis=0) / skin)
        for k in ('lip', 'chin', 'jaw', 'cheek', 'forehead'):
            col = disc_median(lin, valid, L[zones[k], :2], 0.032 * iod)
            if col is not None:
                acc.setdefault(k, []).append(col / skin)
        # lips: between the outer and the inner contour
        mk = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mk, [np.round(L[LIPS_OUT, :2]).astype(np.int32)], 1)
        cv2.fillPoly(mk, [np.round(L[LIPS_IN, :2]).astype(np.int32)], 0)
        mk = cv2.erode(mk, np.ones((3, 3), np.uint8)) > 0
        if (mk & valid).sum() > 60:
            acc.setdefault('lips', []).append(np.median(lin[mk & valid], axis=0) / skin)
        # hair: the darker half of a band above the forehead
        up_d = -dn
        lat = np.abs((xx - c[0]) * ex[0] + (yy - c[1]) * ex[1]) / iod
        mh = (up_d > 0.95) & (up_d < 1.2) & (lat < 0.3)
        if mh.sum() > 200:
            lum = lin[mh] @ LUMA
            acc.setdefault('hair', []).append(np.median(lin[mh][lum <= np.median(lum)], axis=0) / skin)
        # irises: lower half of the ring between pupil and limbus, without the highlights
        for ring in (IRIS_R, IRIS_L):
            ctr = L[ring[0], :2]; rad = float(np.linalg.norm(L[ring[1:], :2] - ctr, axis=1).mean())
            rr = np.hypot(xx - ctr[0], yy - ctr[1])
            below = -((xx - ctr[0]) * up[0] + (yy - ctr[1]) * up[1]) > 0.1 * rad
            mi = (rr > 0.5 * rad) & (rr < 0.85 * rad) & below
            if mi.sum() > 25:
                lum = lin[mi] @ LUMA
                acc.setdefault('iris', []).append(np.median(lin[mi][lum <= np.percentile(lum, 70)], axis=0) / skin)
    return {k: np.median(np.array(v), axis=0) for k, v in acc.items()}, {k: len(v) for k, v in acc.items()}


def photo_to_head(head, fr, px):
    """Points of a reference crop (px) -> points on the surface of the fitted head (head-local metres,
    origin between the eyes of the fitted head).  Returns (points, hit mask)."""
    wr = rigid_weights()
    tr = fit_sim(fr['L'][:N_MESH, :2], fr['M'][:N_MESH, :2], wr)
    pts, ok = head.cast(fr['Rh'], apply_sim(tr, np.asarray(px, float)[:, :2]))
    return pts - head.mid_fit, ok


def profile(lum, p0, d, n, half=2, side=None):
    """Luminance along a line from p0 in direction d (n samples, 1 px apart), averaged across the line."""
    t = np.arange(n, dtype=np.float32)
    side = np.array([-d[1], d[0]]) if side is None else side
    acc = 0
    for k in range(-half, half + 1):
        acc = acc + bilinear(lum, p0[None] + t[:, None] * d[None] + k * side[None])[:, 0]
    return acc / (2 * half + 1)


def measure_hairline(head, frames):
    """Height of the hairline above the eye line at lateral stations (head-local metres)."""
    import cv2
    from scipy.ndimage import gaussian_filter1d
    pts = []
    for fr in frames:
        if fr.get('M') is None:
            continue
        img = cv2.cvtColor(cv2.imread(fr['path'] + '.png'), cv2.COLOR_BGR2RGB)
        lum = (scene_linear(img) @ LUMA).astype(np.float32)
        L = fr['L']
        c, ex, up, iod = face_axes(L)
        for u in np.linspace(-0.66, 0.66, 23):
            p0 = c + u * iod * ex + 0.30 * iod * up
            n = int(1.05 * iod)
            pr = gaussian_filter1d(profile(lum, p0, up, n, half=3, side=ex), 2.0)
            skin = float(np.median(pr[:int(0.12 * iod)]))
            dark = float(np.percentile(pr, 8))
            if dark > 0.5 * skin:
                continue                                    # no hair on this line (outside the crop / background)
            below = pr < 0.5 * (skin + dark)
            run = 0
            for k in range(len(pr)):
                run = run + 1 if below[k] else 0
                if run >= max(5, int(0.05 * iod)):
                    hit, ok = photo_to_head(head, fr, (p0 + (k - run + 1) * up)[None])
                    if ok[0]:
                        pts.append(hit[0])
                    break
    return np.array(pts)


def measure_brows(head, frames):
    """Brow band per station: (|x|, centre height above the eyes, thickness), head-local metres."""
    import cv2
    from scipy.ndimage import gaussian_filter1d
    rows = []
    for fr in frames:
        if fr.get('M') is None:
            continue
        img = cv2.cvtColor(cv2.imread(fr['path'] + '.png'), cv2.COLOR_BGR2RGB)
        lum = (scene_linear(img) @ LUMA).astype(np.float32)
        L = fr['L']
        c, ex, up, iod = face_axes(L)
        for low, upp, sgn in ((BROW_R_LOW, BROW_R_UP, -1.0), (BROW_L_LOW, BROW_L_UP, 1.0)):
            mid = 0.5 * (L[low, :2] + L[upp, :2])            # outer -> inner
            along = (mid[0] - mid[-1]); along /= np.linalg.norm(along)       # toward the outer end
            length = float(np.linalg.norm(mid[0] - mid[-1]))
            for t in np.linspace(-0.18, 1.12, 14):
                p = mid[-1] + along * t * length
                # centre line of the landmarks at this station
                k = np.clip(t, 0, 1) * 4.0
                i0 = int(min(np.floor(k), 3)); f = k - i0
                ctr = mid[4 - i0] * (1 - f) + mid[3 - i0] * f + along * (t - np.clip(t, 0, 1)) * length
                half = int(0.17 * iod)
                pr = gaussian_filter1d(profile(lum, ctr - half * up, up, 2 * half + 1, half=2, side=along), 1.2)
                skin = float(np.percentile(pr, 85)); dark = float(pr.min())
                if dark > 0.62 * skin:
                    continue                                 # no brow at this station
                thr = 0.5 * (skin + dark)
                km = int(np.argmin(pr))
                a = km
                while a > 0 and pr[a - 1] < thr:
                    a -= 1
                b = km
                while b < len(pr) - 1 and pr[b + 1] < thr:
                    b += 1
                if b - a < 2 or a == 0 or b == len(pr) - 1:
                    continue
                e = np.array([ctr + (a - half) * up, ctr + (b - half) * up])
                hit, ok = photo_to_head(head, fr, e)
                if ok.all():
                    rows.append((sgn, float(t), abs(float(hit[:, 0].mean())), float(hit[:, 2].mean()), float(np.linalg.norm(hit[1] - hit[0])), float(dark / skin)))
    return np.array(rows)


def measure_mole(head, frames):
    """A small dark spot on the cheek that shows at the same place in several frames (head-local metres)."""
    import cv2
    cands = []
    for fr in frames:
        if fr.get('M') is None:
            continue
        img = cv2.cvtColor(cv2.imread(fr['path'] + '.png'), cv2.COLOR_BGR2RGB)
        lum = (scene_linear(img) @ LUMA).astype(np.float32)
        L = fr['L']
        c, ex, up, iod = face_axes(L)
        s1 = max(1.0, 0.008 * iod)
        dog = cv2.GaussianBlur(lum, (0, 0), s1) - cv2.GaussianBlur(lum, (0, 0), 3.2 * s1)
        dog = dog / np.maximum(cv2.GaussianBlur(lum, (0, 0), 3.2 * s1), 1e-4)
        h, w = lum.shape
        yy, xx = np.mgrid[0:h, 0:w]
        u = ((xx - c[0]) * ex[0] + (yy - c[1]) * ex[1]) / iod
        v = -((xx - c[0]) * up[0] + (yy - c[1]) * up[1]) / iod
        region = (np.abs(u) > 0.16) & (np.abs(u) < 0.62) & (v > 0.14) & (v < 0.52)
        resp = np.where(region, -dog, 0)
        for _ in range(4):
            k = int(np.argmax(resp))
            y, x = divmod(k, w)
            if resp[y, x] < 0.05:
                break
            hit, ok = photo_to_head(head, fr, np.array([[x, y]], float))
            if ok[0]:
                cands.append((hit[0, 0], hit[0, 2], float(resp[y, x]), fr['key']))
            cv2.circle(resp, (x, y), int(0.05 * iod), 0, -1)
    if not cands:
        return None, cands
    P = np.array([[a, b] for a, b, _, _ in cands])
    best = None
    for i in range(len(P)):
        near = np.linalg.norm(P - P[i], axis=1) < 0.004
        keys = set(cands[j][3] for j in np.nonzero(near)[0])
        score = len(keys) + 0.01 * sum(cands[j][2] for j in np.nonzero(near)[0])
        if best is None or score > best[0]:
            best = (score, P[near].mean(0), len(keys))
    return (best[1], best[2]), cands


def solve_stubble(ratio, dark, grey=(0.80, 1.15, 1.6)):
    """Share of dark and of grey hairs that explains a zone colour (relative to clean skin, scene-linear)."""
    from scipy.optimize import nnls
    A = np.stack([np.asarray(dark, float) - 1.0, np.asarray(grey, float) - 1.0], axis=1)
    x, _ = nnls(A, np.asarray(ratio, float) - 1.0)
    return float(x[0]), float(x[1])


def main():
    name = ([a for a in sys.argv[1:] if not a.startswith('-')] or ['yo'])[0]
    rows = load_frames()
    assert rows, 'no reference crops in %s (set CHAPI_FACE_DIR)' % REF
    frames = select_frames(rows)
    log('reference frames:', ' '.join(r['key'] for r in frames))
    head = Head(name)
    det = Detector()
    wpath = os.path.join(LIKE, name + '_warp.npz')
    shape = measure_shape(head, det, frames, reuse=wpath if '--reuse' in sys.argv else None)
    head.apply(shape['warp'])
    if shape['hist']:
        shape['warp'].save(wpath, shape['smoothing'], ids=shape['ids'])
    d = np.linalg.norm(shape['disp'], axis=1) * 1000
    log('warp: %d control points, displacement mean %.1f mm, p90 %.1f mm, max %.1f mm' % (len(d), d.mean(), np.percentile(d, 90), d.max()))
    np.set_printoptions(precision=3, suppress=True)

    # ---- colours
    zones = zone_sets(shape['M0'])
    col, cnt = measure_colours(frames, zones)
    log('colour ratios to clean skin (frames):', {k: (np.round(v, 3).tolist(), cnt[k]) for k, v in col.items()})
    SHIRT = 0.47                         # reflectance taken for the light grey T-shirt of the reference
    skin_lin = SHIRT / col['shirt'] if 'shirt' in col else from_srgb(np.array([199, 164, 140]) / 255.0)
    lum = float(skin_lin @ LUMA)
    skin_lin = skin_lin * np.clip(lum, 0.30, 0.42) / lum
    skin_rgb = [int(round(x * 255)) for x in to_srgb(skin_lin)]
    lip_rgb = [int(round(x * 255)) for x in to_srgb(skin_lin * col['lips'])]
    hair_lin = skin_lin * col['hair']
    iris = [float(x) for x in np.clip(to_srgb(skin_lin * col['iris'] * 1.6), 0.03, 0.4)]
    stub = {k: solve_stubble(col[k], col['hair']) for k in ('lip', 'chin', 'jaw', 'cheek')}
    log('skin', skin_rgb, 'lips', lip_rgb, 'hair (linear)', np.round(hair_lin, 4), 'iris', np.round(iris, 3))
    log('beard zones (dark share, grey share):', {k: (round(a, 3), round(b, 3)) for k, (a, b) in stub.items()})

    # ---- outlines on the sharpest frames
    sharp = [fr for fr in frames[:6] if fr.get('M') is not None]
    hl = measure_hairline(head, sharp)
    br = measure_brows(head, sharp)
    mole, cands = measure_mole(head, sharp)
    out = dict(skin_rgb=skin_rgb, lip_rgb=lip_rgb, iris=iris, measured={})
    paint = {}
    if len(hl):
        ax = np.abs(hl[:, 0])
        centre = float(np.median(hl[ax < 0.014][:, 2]))
        st = []
        for a in np.arange(0.0, 0.075, 0.008):
            m = (ax >= a) & (ax < a + 0.008)
            if m.sum() >= 3:
                st.append((a + 0.004, float(np.median(hl[m][:, 2])), float(np.median(hl[m][:, 1])), int(m.sum())))
        log('hairline: centre %.1f mm above the eyes; stations (|x| mm, height mm, depth mm, n):' % (centre * 1000),
            [(round(a * 1000), round(b * 1000, 1), round(c * 1000, 1), n) for a, b, c, n in st])
        out['measured']['hairline'] = [[a, b, c] for a, b, c, n in st]
        paint['hairline_abs'] = centre
        side = [(a, b) for a, b, c, n in st if 0.018 < a < 0.06]
        if side:
            a, b = max(side, key=lambda q: q[1])
            if b - centre > 0.004:
                paint['temples_abs'] = [float(b - centre), float(a), 0.014]
    if len(br):
        st = []
        for t0 in np.linspace(-0.18, 1.12, 14):
            m = np.abs(br[:, 1] - t0) < 0.03
            if m.sum() >= 3:
                st.append((float(t0), float(np.median(br[m][:, 2])), float(np.median(br[m][:, 3])), float(np.median(br[m][:, 4])), float(np.median(br[m][:, 5])), int(m.sum())))
        log('brows (station, |x| mm, height above eyes mm, thickness mm, darkness, n):',
            [(round(t, 2), round(x * 1000, 1), round(z * 1000, 1), round(th * 1000, 1), round(dk, 2), n) for t, x, z, th, dk, n in st])
        out['measured']['brows'] = [list(q[:5]) for q in st]
        if len(st) >= 4:
            xs = np.array([q[1] for q in st]); zs = np.array([q[2] for q in st]); th = np.array([q[3] for q in st])
            o = np.argsort(xs); xs, zs, th = xs[o], zs[o], th[o]
            paint['brows'] = dict(line=dict(x0=float(xs[0] - 0.002), x1=float(xs[-1] + 0.003), poly=[float(v) for v in np.polyfit(xs, zs, 2)],
                                            thick=[float(v) for v in np.polyfit(xs, th * 0.5, 1)]), density=0.95, shade=0.85)
    if mole is not None:
        log('mole: x %.1f mm, %.1f mm below the eyes, seen in %d frames' % (mole[0][0] * 1000, -mole[0][1] * 1000, mole[1]))
        if mole[1] >= 2:
            out['moles_m'] = [[float(mole[0][0]), float(-mole[0][1]), 0.0016]]
    log('mole candidates:', [(round(a * 1000, 1), round(-b * 1000, 1), round(c, 2), k) for a, b, c, k in cands])
    dens = {k: a + b for k, (a, b) in stub.items()}
    top = max(dens.values()) or 1.0
    grey = sum(b for a, b in stub.values()) / max(sum(dens.values()), 1e-6)
    paint.update(stubble=float(np.clip(1.6 * top, 0.3, 0.8)), stubble_hairs=0.30, stubble_grey=float(np.clip(1.4 * grey, 0.15, 0.8)),
                 stubble_zones={k: float(np.clip(v / top, 0.2, 1.2)) for k, v in dens.items()},
                 stubble_grey_zones={k: float(np.clip(b / max(a + b, 1e-6) / max(grey, 1e-6), 0.4, 2.0)) for k, (a, b) in stub.items()},
                 hair_color=[float(x) for x in np.clip(to_srgb(hair_lin) * 0.9, 0.03, 0.2)])
    out['paint'] = paint
    out['measured'].update(colour_ratios={k: v.tolist() for k, v in col.items()}, beard={k: list(v) for k, v in stub.items()},
                           frames=[fr['key'] for fr in frames], fit_mm=shape['hist'])
    C.save_json(os.path.join(LIKE, name + '.json'), out, indent=1)
    log('wrote', os.path.join(LIKE, name + '.json'))
    if '--sheet' in sys.argv or shape['hist']:
        check_sheet(head, det, frames, os.path.join(C.PREVIEWS, 'like_%s_shape.jpg' % name))
    det.close()


if __name__ == '__main__':
    main()
