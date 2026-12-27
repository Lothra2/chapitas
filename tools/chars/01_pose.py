#!/usr/bin/env python3
"""Stage 01: markerless pose capture from the four source videos.

  python3 01_pose.py            # extract frames (if missing) + run MediaPipe pose (+hands)
  python3 01_pose.py --force    # redo everything

Outputs (all local, git-ignored):
  work/frames/<id>/f_%04d.jpg   tone-mapped SDR portrait frames (2160x3840)
  work/pose/<id>.npz            raw landmarks for several estimator passes (see below)

The footage is private: nothing here leaves the machine.
"""
import os, sys, subprocess, glob, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, 'work')
MODELS = os.path.join(HERE, 'models')
VID_DIR = '/root/.claude/uploads/e7b30787-81d1-5774-a178-2dad7c6c3e76'
VIDEOS = {
    '2753': 'cd367c20-IMG_2753.mov',   # pitch A
    '2754': '4605ef5e-IMG_2754.mov',   # pitch B
    '2755': 'f09b9b0d-IMG_2755.mov',   # swing B (short)
    '2756': '09e95ce6-IMG_2756.mov',   # swing A (full)
}
POSE_URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task'
HAND_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'
POSE_W, POSE_H = 1080, 1920          # resolution fed to the pose model


def ensure_models():
    os.makedirs(MODELS, exist_ok=True)
    for url in (POSE_URL, HAND_URL):
        dst = os.path.join(MODELS, os.path.basename(url))
        if not os.path.exists(dst):
            subprocess.check_call(['curl', '-sS', '-L', '-o', dst, url])


def extract_frames(vid, force=False):
    out = os.path.join(WORK, 'frames', vid)
    if os.path.isdir(out) and glob.glob(os.path.join(out, 'f_*.jpg')) and not force:
        return out
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, 'f_*.jpg')):
        os.remove(f)
    src = os.path.join(VID_DIR, VIDEOS[vid])
    # HLG (arib-std-b67, bt2020) -> SDR bt709. ffmpeg applies the -90 rotation itself.
    vf = ('zscale=t=linear:npl=100,format=gbrpf32le,tonemap=hable:desat=0,'
          'zscale=p=bt709:t=bt709:m=bt709:r=tv,format=yuv420p')
    subprocess.check_call(['ffmpeg', '-v', 'error', '-y', '-i', src, '-vf', vf,
                           '-q:v', '2', '-start_number', '0', os.path.join(out, 'f_%04d.jpg')])
    return out


def load_frames(vid):
    files = sorted(glob.glob(os.path.join(WORK, 'frames', vid, 'f_*.jpg')))
    return files


def run_pose(vid, force=False):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    dst = os.path.join(WORK, 'pose', vid + '.npz')
    if os.path.exists(dst) and not force:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    files = load_frames(vid)
    T = len(files)
    frames = []
    for f in files:
        im = cv2.imread(f, cv2.IMREAD_COLOR)
        assert im.shape[0] > im.shape[1], 'frames must be portrait'
        im = cv2.resize(im, (POSE_W, POSE_H), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    base = mpp.BaseOptions(model_asset_path=os.path.join(MODELS, 'pose_landmarker_heavy.task'))

    # landmark index permutation for a mirrored image (left<->right)
    perm = np.arange(33)
    pairs = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
             (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
    for a, b in pairs:
        perm[a], perm[b] = b, a

    def one_pass(mode, reverse=False, flip=False):
        img = np.full((T, 33, 5), np.nan, np.float32)    # x,y (normalised), z, visibility, presence
        wld = np.full((T, 33, 3), np.nan, np.float32)    # metres, hip centred, x right(image), y down, z away
        if mode == 'video':
            opts = vision.PoseLandmarkerOptions(base_options=base, running_mode=vision.RunningMode.VIDEO,
                                                num_poses=1, min_pose_detection_confidence=0.3,
                                                min_pose_presence_confidence=0.3, min_tracking_confidence=0.3)
        else:
            opts = vision.PoseLandmarkerOptions(base_options=base, running_mode=vision.RunningMode.IMAGE,
                                                num_poses=1, min_pose_detection_confidence=0.3,
                                                min_pose_presence_confidence=0.3)
        order = list(range(T))[::-1] if reverse else list(range(T))
        with vision.PoseLandmarker.create_from_options(opts) as lm:
            for k, t in enumerate(order):
                fr = frames[t]
                if flip:
                    fr = np.ascontiguousarray(fr[:, ::-1])
                mpi = mp.Image(image_format=mp.ImageFormat.SRGB, data=fr)
                res = lm.detect_for_video(mpi, int(k * 1000 / 30)) if mode == 'video' else lm.detect(mpi)
                if not res.pose_landmarks:
                    continue
                a = np.array([[p.x, p.y, p.z, p.visibility, p.presence] for p in res.pose_landmarks[0]], np.float32)
                w = np.array([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]], np.float32)
                if flip:
                    a[:, 0] = 1.0 - a[:, 0]
                    w[:, 0] = -w[:, 0]
                    a = a[perm]
                    w = w[perm]
                img[t] = a
                wld[t] = w
        return img, wld

    passes = [('video', False, False), ('video', True, False), ('image', False, False),
              ('video', False, True), ('video', True, True), ('image', False, True)]
    imgs, wlds, names = [], [], []
    for mode, rev, flip in passes:
        t0 = time.time()
        a, w = one_pass(mode, rev, flip)
        imgs.append(a); wlds.append(w)
        names.append('%s%s%s' % (mode, '_rev' if rev else '', '_flip' if flip else ''))
        print('  %s %-16s %5.1fs  detected %d/%d' % (vid, names[-1], time.time() - t0,
                                                   int(np.isfinite(a[:, 0, 0]).sum()), T), flush=True)
    np.savez_compressed(dst, img=np.stack(imgs), world=np.stack(wlds), names=np.array(names),
                        size=np.array([POSE_W, POSE_H]), fps=30.0)
    return dst


def run_hands(vid, force=False):
    """Hand landmarker on crops around each wrist (full resolution) for hand orientation."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    dst = os.path.join(WORK, 'pose', vid + '_hands.npz')
    if os.path.exists(dst) and not force:
        return dst
    pose = np.load(os.path.join(WORK, 'pose', vid + '.npz'))
    img = np.nanmedian(pose['img'], axis=0)      # (T,33,5)
    files = load_frames(vid)
    T = len(files)
    base = mpp.BaseOptions(model_asset_path=os.path.join(MODELS, 'hand_landmarker.task'))
    opts = vision.HandLandmarkerOptions(base_options=base, running_mode=vision.RunningMode.IMAGE, num_hands=2,
                                        min_hand_detection_confidence=0.2, min_hand_presence_confidence=0.2)
    # per side: 21 image landmarks in full-frame normalised coords (+z), 21 world, score
    himg = np.full((2, T, 21, 3), np.nan, np.float32)
    hwld = np.full((2, T, 21, 3), np.nan, np.float32)
    hscore = np.zeros((2, T), np.float32)
    with vision.HandLandmarker.create_from_options(opts) as lm:
        for t, f in enumerate(files):
            if not np.isfinite(img[t, 0, 0]):
                continue
            full = cv2.cvtColor(cv2.imread(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            H, W = full.shape[:2]
            sh = np.hypot((img[t, 11, 0] - img[t, 12, 0]) * W, (img[t, 11, 1] - img[t, 12, 1]) * H)
            hip = np.hypot((img[t, 11, 0] - img[t, 23, 0]) * W, (img[t, 11, 1] - img[t, 23, 1]) * H)
            half = int(max(sh, hip * 0.6, 120) * 0.75)
            for s, (wi, ii) in enumerate(((15, 19), (16, 20))):    # 0 = left hand, 1 = right hand
                cx = (img[t, wi, 0] * 0.4 + img[t, ii, 0] * 0.6) * W
                cy = (img[t, wi, 1] * 0.4 + img[t, ii, 1] * 0.6) * H
                x0, y0 = int(cx - half), int(cy - half)
                x1, y1 = x0 + 2 * half, y0 + 2 * half
                pad = np.zeros((2 * half, 2 * half, 3), np.uint8)
                sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
                if sx1 <= sx0 or sy1 <= sy0:
                    continue
                pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = full[sy0:sy1, sx0:sx1]
                res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(pad)))
                if not res.hand_landmarks:
                    continue
                # choose the detection whose wrist is closest to the pose wrist
                best, bd = None, 1e9
                for k, h in enumerate(res.hand_landmarks):
                    px = h[0].x * 2 * half + x0
                    py = h[0].y * 2 * half + y0
                    d = np.hypot(px - img[t, wi, 0] * W, py - img[t, wi, 1] * H)
                    if d < bd:
                        bd, best = d, k
                if bd > half * 0.8:
                    continue
                h = res.hand_landmarks[best]
                himg[s, t] = [[(p.x * 2 * half + x0) / W, (p.y * 2 * half + y0) / H, p.z * 2 * half / W] for p in h]
                hwld[s, t] = [[p.x, p.y, p.z] for p in res.hand_world_landmarks[best]]
                hscore[s, t] = res.handedness[best][0].score
    print('  %s hands: left %d/%d  right %d/%d' % (vid, int((hscore[0] > 0).sum()), T, int((hscore[1] > 0).sum()), T), flush=True)
    np.savez_compressed(dst, img=himg, world=hwld, score=hscore)
    return dst


def main():
    force = '--force' in sys.argv
    only = [a for a in sys.argv[1:] if not a.startswith('--')]
    ensure_models()
    for vid in VIDEOS:
        if only and vid not in only:
            continue
        extract_frames(vid, force)
        print(vid, 'frames:', len(load_frames(vid)), flush=True)
        run_pose(vid, force)
        if '--nohands' not in sys.argv:
            run_hands(vid, force)


if __name__ == '__main__':
    main()
