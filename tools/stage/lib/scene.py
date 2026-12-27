"""Create the Blender scene (objects, materials, sky, sun) from the procedural stage build."""
import os, math
import numpy as np
import bpy
from common import *
import bl, matlib


def make(mb, lmuv=None, sky=None, sun_color=None, with_sun=True, with_sky=True, samples=64):
    sc = bl.reset()
    bl.cycles(sc, samples=samples)
    obs = bl.objects_from_builder(mb, lmuv)
    for key, ob in obs.items():
        if key[0] == "backdrop":
            # an unlit matte far away: it never shades the stage, but its glow is part of the light arriving from the valley
            ob.visible_shadow = False
    skyj = {}
    p = os.path.join(WORK, "sky.json")
    if os.path.exists(p):
        skyj = load_json(p)
    if with_sky:
        bl.setup_world(sc, sky or os.path.join(OUT_STAGE, "sky.hdr"), 1.0)
    else:
        w = bpy.data.worlds.new("black"); sc.world = w
        w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    sun = None
    if with_sun:
        sun = bl.setup_sun(sc, sun_color or skyj.get("sun_color", (1.0, 0.8, 0.5)))
    return sc, obs, sun
