"""Quick Cycles previews of the stage from the gameplay cameras (and optional extra views)."""
import os, sys, math, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
import bpy
from common import *
import bl, scene, stage_export

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--exposure", type=float, default=1.0, help="stops")
    ap.add_argument("--views", default="batter,pitcher")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    B = stage_export.load_build()
    sc, obs, sun = scene.make(B["mb"], None, samples=a.samples)
    res = (int(PREVIEW_RES[0] * a.scale), int(PREVIEW_RES[1] * a.scale))
    extra = dict(
        top=dict(pos=(0.0, 70.0, -18.0), look=(0.0, 0.0, -18.01), vfov=50.0),
        back=dict(pos=(1.5, 2.2, 9.0), look=(0.0, 1.2, -6.0), vfov=45.0),
        side=dict(pos=(3.3, 1.6, -3.0), look=(-3.9, 1.5, 2.0), vfov=55.0),
        far=dict(pos=(0.0, 1.6, -30.0), look=(0.0, 3.0, -56.0), vfov=40.0),
        high=dict(pos=(6.0, 16.0, 16.0), look=(0.0, 0.0, -22.0), vfov=50.0),
        bodega=dict(pos=(1.8, 1.5, -1.5), look=(-3.9, 1.4, 2.4), vfov=50.0),
    )
    cams = dict(batter=CAM_BATTER, pitcher=CAM_PITCHER, **extra)
    for v in a.views.split(","):
        t = time.time()
        co = bl.camera(sc, cams[v], v, res)
        out = os.path.join(PREV, f"wip_{v}{a.tag}.png")
        bl.render(sc, co, out, exposure=a.exposure)
        print("rendered", out, round(time.time() - t, 1), "s")

main()
