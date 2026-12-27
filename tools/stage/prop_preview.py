"""Render close-ups of the exported prop GLBs (re-imported through Blender's glTF importer), lit by the stage sky + sun.
Usage: python3 prop_preview.py gavera chapa ... [--samples 64] [--scale 0.5] [--view front|back|top]"""
import os, sys, math, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
import bpy
from mathutils import Vector
from common import *
import bl, matlib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--view", default="front")
    ap.add_argument("--exposure", type=float, default=1.3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--node", default="")
    ap.add_argument("--rot", type=float, default=0.0, help="spin about the vertical axis, degrees")
    ap.add_argument("--tilt", type=float, default=0.0)
    ap.add_argument("--sub", default="", help="x0,x1 fractions of the bounding box along X to frame")
    ap.add_argument("--vfov", type=float, default=26.0)
    a = ap.parse_args()
    sky = load_json(os.path.join(WORK, "sky.json"))
    for name in a.names:
        sc = bl.reset()
        bl.cycles(sc, samples=a.samples, denoise=True)
        bl.setup_world(sc, os.path.join(OUT_STAGE, "sky.hdr"))
        bl.setup_sun(sc, sky["sun_color"])
        bpy.ops.import_scene.gltf(filepath=os.path.join(OUT_PROPS, name + ".glb"))
        obs = [o for o in sc.objects if o.type == "MESH"]
        if a.node:
            for o in obs:
                if o.name != a.node:
                    bpy.data.objects.remove(o)
            obs = [o for o in sc.objects if o.type == "MESH"]
        tris = {o.name: sum(len(p.vertices) - 2 for p in o.data.polygons) for o in obs}
        # several nodes in one file (chapa hi / lo): spread them along X
        obs.sort(key=lambda o: o.name)
        for o in obs:
            o.rotation_mode = 'XYZ'
            o.rotation_euler = (math.radians(a.tilt), 0, math.radians(a.rot))
        bpy.context.view_layer.update()
        x = 0.0
        for o in obs:
            bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
            w = max(b.x for b in bb) - min(b.x for b in bb)
            o.location.x += x - min(b.x for b in bb)
            x += w * 1.25
        bpy.context.view_layer.update()
        pts = np.array([list(o.matrix_world @ Vector(c)) for o in obs for c in o.bound_box])
        lo, hi = pts.min(0), pts.max(0)
        for o in obs:
            o.location.z -= lo[2]
        hi[2] -= lo[2]; lo[2] = 0
        full_rad = float(np.linalg.norm(hi - lo)) / 2
        if a.sub:
            f0, f1 = [float(v) for v in a.sub.split(",")]
            x0, x1 = lo[0] + (hi[0] - lo[0]) * f0, lo[0] + (hi[0] - lo[0]) * f1
            lo = lo.copy(); hi = hi.copy(); lo[0], hi[0] = x0, x1
        ctr = (lo + hi) / 2; rad = float(np.linalg.norm(hi - lo)) / 2
        # ground
        s = 1.0 / matlib.MATS["road"]["tile"]
        g = max(full_rad * 3, rad * 14)
        gp = np.array([[-g, -g, 0], [g, -g, 0], [g, g, 0], [-g, g, 0]]) + [ctr[0], ctr[1], 0]
        bl.mesh_object("ground", gp, [[0, 1, 2], [0, 2, 3]], UV=gp[:, :2] * s, COL=np.ones((4, 4)), mat=matlib.blender_material("road"), smooth=False)
        vfov = a.vfov
        dist = rad / math.sin(math.radians(vfov / 2)) * 1.08
        d = dict(front=(0.55, -1.0, 0.42), back=(-0.6, 1.0, 0.5), top=(0.25, -0.6, 1.0), low=(0.7, -1.0, 0.12), side=(1.0, -0.25, 0.3))[a.view]
        d = np.array(d) / np.linalg.norm(d)
        pos = ctr + d * dist
        cam = dict(pos=b2g(pos), look=b2g(ctr), vfov=vfov)
        res = (int(1920 * a.scale), int(886 * a.scale))
        co = bl.camera(sc, cam, "cam", res)
        out = os.path.join(PREV, f"prop_{name}{a.tag}.png")
        bl.render(sc, co, out, a.exposure)
        print("rendered", out, tris)


if __name__ == "__main__":
    main()
