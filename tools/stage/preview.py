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
    ap.add_argument("--backface", action="store_true", help="debug: flat grey front faces, magenta back faces (winding check)")
    ap.add_argument("--cam", default="", help="custom camera: px,py,pz,lx,ly,lz,vfov (game coordinates)")
    ap.add_argument("--final", action="store_true", help="write previews/<view>_view.png at full size (1920x886), path traced")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    B = stage_export.load_build()
    sc, obs, sun = scene.make(B["mb"], None, samples=a.samples)
    if DARK:                                            # at night the picture is made of lamps: the baked ones and the key lamp of the game
        scene.lamps(sc, B["meta"])
        if NIGHT and getattr(B["meta"], "farol", None):
            scene.lamp(sc, scene.farol_lamp(B["meta"].farol))
        elif sun is not None and getattr(B["meta"], "alcance", None):
            sun = scene.beam(sc, sun, B["meta"].alcance)
        for key, ob in obs.items():
            if scene.is_source(key[1]):
                ob.visible_shadow = False
                ob.visible_diffuse = False
    if a.final:
        a.scale = 1.0
    res = (int(PREVIEW_RES[0] * a.scale), int(PREVIEW_RES[1] * a.scale))
    extra = dict(
        top=dict(pos=(0.0, 70.0, -18.0), look=(0.0, 0.0, -18.01), vfov=50.0),
        back=dict(pos=(1.5, 2.2, 9.0), look=(0.0, 1.2, -6.0), vfov=45.0),
        side=dict(pos=(3.3, 1.6, -3.0), look=(-3.9, 1.5, 2.0), vfov=55.0),
        far=dict(pos=(0.0, 1.6, -30.0), look=(0.0, 3.0, -56.0), vfov=40.0),
        high=dict(pos=(6.0, 16.0, 16.0), look=(0.0, 0.0, -22.0), vfov=50.0),
        bodega=dict(pos=(1.8, 1.5, -1.5), look=(-3.9, 1.4, 2.4), vfov=50.0),
        fly=dict(pos=(-1.0, 9.0, -4.0), look=(1.0, 2.0, -30.0), vfov=55.0),
        flyback=dict(pos=(1.0, 8.0, -30.0), look=(-0.5, 1.0, 0.0), vfov=55.0),
        left=dict(pos=(-2.6, 1.6, -12.0), look=(3.9, 2.2, -16.0), vfov=60.0),
        right=dict(pos=(2.6, 1.6, -14.0), look=(-3.9, 2.4, -9.0), vfov=60.0),
    )
    cams = dict(batter=CAM_BATTER, pitcher=CAM_PITCHER, **extra)
    cams.update(stage_cams())
    if a.cam:
        v = [float(x) for x in a.cam.split(",")]
        cams["custom"] = dict(pos=tuple(v[0:3]), look=tuple(v[3:6]), vfov=v[6])
    if a.backface:
        dbg = bpy.data.materials.new("dbg"); dbg.use_nodes = True
        nt = dbg.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial"); geo = nt.nodes.new("ShaderNodeNewGeometry")
        # emission only, no light transport: front = grey shaded by the facing ratio, back = flat magenta
        lw = nt.nodes.new("ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value = 0.5
        ramp = nt.nodes.new("ShaderNodeMapRange"); ramp.inputs["From Min"].default_value = 0.0; ramp.inputs["From Max"].default_value = 1.0
        ramp.inputs["To Min"].default_value = 0.75; ramp.inputs["To Max"].default_value = 0.15
        nt.links.new(lw.outputs["Facing"], ramp.inputs["Value"])
        e1 = nt.nodes.new("ShaderNodeEmission"); nt.links.new(ramp.outputs[0], e1.inputs["Strength"])
        e2 = nt.nodes.new("ShaderNodeEmission"); e2.inputs["Color"].default_value = (1, 0, 1, 1); e2.inputs["Strength"].default_value = 1.0
        mx = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(geo.outputs["Backfacing"], mx.inputs[0]); nt.links.new(e1.outputs[0], mx.inputs[1]); nt.links.new(e2.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs["Surface"])
        import matlib
        for key, ob in obs.items():
            m = matlib.MATS.get(key[1], {})
            if m.get("double") or m.get("alpha"):
                continue
            ob.data.materials.clear(); ob.data.materials.append(dbg)
    for v in a.views.split(","):
        t = time.time()
        co = bl.camera(sc, cams[v], v, res)
        out = os.path.join(PREV, f"{v}_view{a.tag}.png" if a.final else f"wip_{v}{a.tag}.png")
        bl.render(sc, co, out, exposure=a.exposure)
        print("rendered", out, round(time.time() - t, 1), "s")
        if a.backface:
            import numpy as np
            from PIL import Image
            im = np.asarray(Image.open(out).convert("RGB")).astype(np.float32) / 255.0
            mag = (im[..., 0] > 0.35) & (im[..., 2] > 0.35) & (im[..., 1] < 0.4 * np.minimum(im[..., 0], im[..., 2]))
            print("   back-facing pixels in view '%s': %.3f %%" % (v, 100.0 * mag.mean()))

main()
