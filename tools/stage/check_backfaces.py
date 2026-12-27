"""Winding check for three.js (single sided materials are back-face culled there).
A triangle is reported when its BACK side has an unobstructed line of sight to a viewpoint of the playable / camera
volume (the street corridor and the air above it).  Uses Blender's BVH for the occlusion rays."""
import os, sys, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from common import *
import matlib, stage_export

B = stage_export.load_build()
mb = B["mb"]
Pall = []; Tall = []; info = []; off = 0
for key, g in mb.groups.items():
    P, UV, COL, CH, ST, BORROW, T = g.arrays()
    if len(T) == 0:
        continue
    m = matlib.MATS.get(key[1], {})
    Pall.append(P); Tall.append(T + off); off += len(P)
    info += [(key, bool(m.get("double")) or key[1].startswith("backdrop"))] * len(T)
P = np.concatenate(Pall); T = np.concatenate(Tall)
bvh = BVHTree.FromPolygons([Vector(p) for p in P], [tuple(int(i) for i in t) for t in T], epsilon=0.0)
c = P[T].mean(1)
n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
area = np.linalg.norm(n, axis=1) / 2
n = n / np.maximum(2 * area[:, None], 1e-12)
views = [g2b(CAM_BATTER["pos"]), g2b(CAM_PITCHER["pos"])]
if len(sys.argv) > 1 and sys.argv[1] == "cams":
    # only the preview cameras (game coordinates px,py,pz;...)
    views += [g2b(v) for v in ((-1.0, 9.0, -4.0), (1.0, 8.0, -30.0), (-2.6, 1.6, -12.0), (2.6, 1.6, -14.0), (6.0, 16.0, 16.0), (1.5, 2.2, 9.0))]
else:
    for x in (-2.6, 0.0, 2.6):
        for d in list(range(-6, 52, 5)):
            for h in (1.3, 3.0, 7.0, 14.0):
                views.append((x, float(d), h))
MAXLIST = int(sys.argv[2]) if len(sys.argv) > 2 else 6
views = np.array(views, float)
single = np.array([not i[1] for i in info]) & (area > 2e-3)
bad = np.zeros(len(T), bool); seen_from = {}
t0 = time.time()
for vi, v in enumerate(views):
    dv = v[None, :] - c
    dist = np.linalg.norm(dv, axis=1)
    back = (np.einsum("ij,ij->i", dv, n) < -0.02 * dist) & single & ~bad
    idx = np.where(back)[0]
    vv = Vector(v)
    for i in idx:
        d = Vector(dv[i] / dist[i])
        o = Vector(c[i]) + d * 0.0005
        hit = bvh.ray_cast(o, d, dist[i] - 0.0005)
        if hit[0] is None:
            bad[i] = True; seen_from[i] = vi
print("checked", int(single.sum()), "single sided tris from", len(views), "viewpoints in", round(time.time() - t0, 1), "s")
rep = {}
for i in np.where(bad)[0]:
    k = info[i][0]
    r = rep.setdefault(k, [0, 0.0, []])
    r[0] += 1; r[1] += area[i]
    if len(r[2]) < MAXLIST:
        r[2].append((np.round(c[i], 2).tolist(), np.round(n[i], 2).tolist(), np.round(views[seen_from[i]], 1).tolist(), round(float(area[i]), 3)))
tot = 0.0
for k, r in sorted(rep.items(), key=lambda kv: -kv[1][1]):
    print(f"{k}: {r[0]} tris, {r[1]:.2f} m2")
    for e in r[2]:
        print("     c", e[0], "n", e[1], "seen from", e[2], "area", e[3])
    tot += r[1]
print("TOTAL back-facing visible area: %.2f m2 in %d tris" % (tot, int(bad.sum())))
