"""Isolated preview of the procedural sedan on a patch of road (fast iteration)."""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
from common import *
from meshkit import MB
import bl, scene, matlib, stage_car, stage_build
import layout as LY

mb = MB(); meta = stage_build.Meta()
C = LY.CAR
mb.set(node="calle", mat="road", lm=0, uvs=matlib.uvs("road"))
mb.quad((C["x"] - 14, C["d"] - 14, 0), (C["x"] + 14, C["d"] - 14, 0), (C["x"] + 14, C["d"] + 14, 0), (C["x"] - 14, C["d"] + 14, 0))
stage_car.build_car(mb, meta)
print(mb.stats(), {k: sum(len(t) for t in g.T) for k, g in mb.groups.items()})
samples = int(sys.argv[1]) if len(sys.argv) > 1 else 48
views = sys.argv[2].split(",") if len(sys.argv) > 2 else ["a", "b"]
sc, obs, sun = scene.make(mb, None, samples=samples)
x, d = C["x"], C["d"]
cams = dict(a=dict(pos=(x + 3.4, 1.35, -(d - 4.6)), look=(x, 0.6, -d), vfov=26.0),          # front three quarter (street side)
            b=dict(pos=(x + 4.2, 1.5, -(d + 3.6)), look=(x, 0.6, -d), vfov=26.0),          # rear three quarter
            c=dict(pos=(x + 5.5, 1.1, -d), look=(x, 0.65, -d), vfov=24.0),                 # side
            d=dict(pos=(x + 2.0, 4.5, -(d - 4.0)), look=(x, 0.5, -d), vfov=30.0),          # high
            e=dict(pos=(0.35, 1.25, 2.9), look=(x, 0.7, -d), vfov=8.0))                    # from the batter camera, zoomed
for v in views:
    co = bl.camera(sc, cams[v], v, (960, 443))
    bl.render(sc, co, os.path.join(PREV, f"car_{v}.png"), exposure=0.6)
    print("rendered", v)
