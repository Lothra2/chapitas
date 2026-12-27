"""Debug: which triangle is under a pixel of a preview camera?  python3 pick.py <view|px,py,pz,lx,ly,lz,vfov> x,y [x,y ...]  (pixels of a 960x443 preview)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from common import *
import stage_export

CAMS = dict(batter=CAM_BATTER, pitcher=CAM_PITCHER,
            fly=dict(pos=(-1.0, 9.0, -4.0), look=(1.0, 2.0, -30.0), vfov=55.0), flyback=dict(pos=(1.0, 8.0, -30.0), look=(-0.5, 1.0, 0.0), vfov=55.0),
            left=dict(pos=(-2.6, 1.6, -12.0), look=(3.9, 2.2, -16.0), vfov=60.0), right=dict(pos=(2.6, 1.6, -14.0), look=(-3.9, 2.4, -9.0), vfov=60.0),
            high=dict(pos=(6.0, 16.0, 16.0), look=(0.0, 0.0, -22.0), vfov=50.0), back=dict(pos=(1.5, 2.2, 9.0), look=(0.0, 1.2, -6.0), vfov=45.0))
a = sys.argv[1]
if a in CAMS:
    cam = CAMS[a]
else:
    v = [float(x) for x in a.split(",")]; cam = dict(pos=v[0:3], look=v[3:6], vfov=v[6])
W, H = 960, 443
B = stage_export.load_build(); mb = B["mb"]
Pall = []; Tall = []; info = []; off = 0
for key, g in mb.groups.items():
    P, UV, COL, CH, ST, BORROW, T = g.arrays()
    if len(T) == 0:
        continue
    Pall.append(P); Tall.append(T + off); off += len(P); info += [key] * len(T)
P = np.concatenate(Pall); T = np.concatenate(Tall)
bvh = BVHTree.FromPolygons([Vector(p) for p in P], [tuple(int(i) for i in t) for t in T], epsilon=0.0)
eye = np.array(g2b(cam["pos"]), float); look = np.array(g2b(cam["look"]), float)
f = look - eye; f /= np.linalg.norm(f)
r = np.cross(f, (0, 0, 1)); r /= np.linalg.norm(r); u = np.cross(r, f)
th = math.tan(math.radians(cam["vfov"]) / 2)
for pix in sys.argv[2:]:
    x, y = [float(q) for q in pix.split(",")]
    d = f + r * ((x + 0.5) / W * 2 - 1) * th * W / H + u * (1 - (y + 0.5) / H * 2) * th
    d /= np.linalg.norm(d)
    o = Vector(eye)
    for k in range(3):
        hit = bvh.ray_cast(o, Vector(d), 500.0)
        if hit[0] is None:
            print(pix, "-> nothing"); break
        i = hit[2]
        n = np.cross(P[T[i, 1]] - P[T[i, 0]], P[T[i, 2]] - P[T[i, 0]]); n /= max(np.linalg.norm(n), 1e-12)
        print(pix, "hit", k, info[i], "at", np.round(np.array(hit[0]), 2).tolist(), "n", np.round(n, 2).tolist(), "BACK" if n @ d > 0 else "front")
        o = hit[0] + Vector(d) * 0.002

if len(sys.argv) == 2:
    # scan mode: every 2nd pixel; first opaque hit that is a back face of a single sided material
    import matlib
    from collections import defaultdict
    cnt = defaultdict(int); ex = {}
    tot = 0
    for y in range(0, H, 2):
        for x in range(0, W, 2):
            d = f + r * ((x + 0.5) / W * 2 - 1) * th * W / H + u * (1 - (y + 0.5) / H * 2) * th
            d /= np.linalg.norm(d)
            o = Vector(eye)
            for k in range(6):
                hit = bvh.ray_cast(o, Vector(d), 500.0)
                if hit[0] is None:
                    break
                i = hit[2]; key = info[i]; m = matlib.MATS.get(key[1], {})
                if m.get("alpha") == "BLEND":
                    o = hit[0] + Vector(d) * 0.002; continue
                n = np.cross(P[T[i, 1]] - P[T[i, 0]], P[T[i, 2]] - P[T[i, 0]])
                if n @ d > 0 and not m.get("double"):
                    cnt[key] += 1; tot += 1
                    ex.setdefault(key, []).append((x, y, np.round(np.array(hit[0]), 2).tolist(), np.round(n / max(np.linalg.norm(n), 1e-12), 2).tolist()))
                break
    print("scan", a, ": back-facing first hits: %.3f %% of pixels" % (100.0 * tot / ((H // 2 + 1) * (W // 2))))
    for key, c in sorted(cnt.items(), key=lambda kv: -kv[1]):
        print("  ", key, c, "px;", ex[key][:: max(1, len(ex[key]) // 5)][:5])
