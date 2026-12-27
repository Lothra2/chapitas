"""Step: validate the published stage the way the game sees it.

Imports public/assets/stage/lasminas/stage.glb into an empty Blender scene (nothing of the build pipeline is reused),
prints what is in it (triangles, materials, textures, UV sets, `lm` extras) and renders "game emulation" pictures:

    radiance = albedo * decoded_lightmap(uv1)            <- the baked part (lightMap with intensity PI * Lmax)
             + albedo * direct sun (with shadows)         <- what the directional light adds at run time

so a wrong UV flip, a wrong encoding or a wrong `lm` index shows up immediately, and it can be compared with the path
traced previews.  Specular, the IBL reflections and the game fog are not part of this check.

    python3 emulate.py [--views batter,pitcher] [--scale 0.5] [--tag ""] [--nosun] [--lmonly]
"""
import os, sys, math, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
import bpy
from common import *
import bl


def import_stage(path):
    sc = bl.reset()
    bpy.ops.import_scene.gltf(filepath=path)
    return sc


def report(J):
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    tris = 0
    lm_count = {0: 0, 1: 0, None: 0}
    problems = []
    rows = []
    for o in sorted(meshes, key=lambda o: o.name):
        me = o.data
        me.calc_loop_triangles()
        nt = len(me.loop_triangles); tris += nt
        lm = o.get("lm", me.get("lm"))
        uvn = [l.name for l in me.uv_layers]
        mat = me.materials[0] if me.materials else None
        tex = []
        if mat and mat.node_tree:
            tex = sorted({n.image.name for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image})
        lm_count[lm if lm in (0, 1) else None] += 1
        if lm in (0, 1) and len(uvn) < 1:
            problems.append("%s: lm extra but no uv set" % o.name)
        if lm in (0, 1):
            uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[-1].data.foreach_get("uv", uv)
            if uv.min() < -1e-4 or uv.max() > 1 + 1e-4:
                problems.append("%s: lightmap uv outside 0..1 (%.3f .. %.3f)" % (o.name, uv.min(), uv.max()))
        rows.append((o.name, nt, mat.name if mat else "-", len(uvn), lm, len(tex)))
    imgs = [i for i in bpy.data.images if i.size[0] > 0]
    print("GLB re-import: %d meshes, %d triangles, %d materials, %d images" % (len(meshes), tris, len({r[2] for r in rows}), len(imgs)))
    print("  lightmapped meshes: atlas 0: %d, atlas 1: %d, without lightmap: %d" % (lm_count[0], lm_count[1], lm_count[None]))
    print("  images:", ", ".join(sorted("%s %dx%d" % (i.name, i.size[0], i.size[1]) for i in imgs))[:1500])
    if os.environ.get("EMU_VERBOSE"):
        for r in rows:
            print("   %-40s tris %6d  mat %-18s uv sets %d  lm %s  textures %d" % r)
    for p in problems:
        print("  PROBLEM:", p)
    print("  problems:", len(problems))
    return meshes


def emu_material(mat, lm_img, Lmax, ambient, uvname, sun_on=True, lm_only=False):
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if bsdf is None or out is None:
        return mat                                      # unlit (backdrop): leave as imported
    if bsdf.inputs["Emission Strength"].default_value > 0 and max(bsdf.inputs["Emission Color"].default_value[:3]) > 0 and not bsdf.inputs["Emission Color"].is_linked:
        if tuple(bsdf.inputs["Emission Color"].default_value[:3]) != (1.0, 1.0, 1.0) or bsdf.inputs["Emission Strength"].default_value != 1.0:
            return mat                                  # a lamp
    m = mat.copy(); nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
    bc = bsdf.inputs["Base Color"]
    if bc.is_linked:
        albedo = bc.links[0].from_socket
    else:
        rgb = nt.nodes.new("ShaderNodeRGB"); rgb.outputs[0].default_value = bc.default_value; albedo = rgb.outputs[0]
    if lm_only:
        w = nt.nodes.new("ShaderNodeRGB"); w.outputs[0].default_value = (0.6, 0.6, 0.6, 1); albedo = w.outputs[0]
    if lm_img is not None:
        uvn = nt.nodes.new("ShaderNodeUVMap"); uvn.uv_map = uvname
        tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = lm_img; tex.extension = "EXTEND"; tex.interpolation = "Linear"
        nt.links.new(uvn.outputs[0], tex.inputs["Vector"])
        sc = nt.nodes.new("ShaderNodeMix"); sc.data_type = "RGBA"; sc.blend_type = "MULTIPLY"; sc.inputs[0].default_value = 1.0
        nt.links.new(tex.outputs["Color"], sc.inputs[6]); sc.inputs[7].default_value = (Lmax, Lmax, Lmax, 1)
        L = sc.outputs[2]
    else:
        rgb = nt.nodes.new("ShaderNodeRGB"); rgb.outputs[0].default_value = (*ambient, 1); L = rgb.outputs[0]
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs[0].default_value = 1.0
    nt.links.new(albedo, mul.inputs[6]); nt.links.new(L, mul.inputs[7])
    em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 1.0
    nt.links.new(mul.outputs[2], em.inputs["Color"])
    surf = em.outputs[0]
    if sun_on:
        df = nt.nodes.new("ShaderNodeBsdfDiffuse")
        nt.links.new(albedo, df.inputs["Color"])
        if bsdf.inputs["Normal"].is_linked and not lm_only:
            nt.links.new(bsdf.inputs["Normal"].links[0].from_socket, df.inputs["Normal"])
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(em.outputs[0], add.inputs[0]); nt.links.new(df.outputs[0], add.inputs[1])
        surf = add.outputs[0]
    al = bsdf.inputs["Alpha"]
    if al.is_linked or al.default_value < 0.999:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader")
        if al.is_linked:
            nt.links.new(al.links[0].from_socket, mx.inputs[0])
        else:
            mx.inputs[0].default_value = al.default_value
        nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(surf, mx.inputs[2])
        surf = mx.outputs[0]
    nt.links.new(surf, out.inputs["Surface"])
    return m


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="batter,pitcher")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--exposure", type=float, default=None, help="stops; default: log2(exposure_hint) of stage.json")
    ap.add_argument("--nosun", action="store_true")
    ap.add_argument("--lmonly", action="store_true", help="grey albedo: shows the lightmap alone")
    ap.add_argument("--cam", default="")
    ap.add_argument("--norender", action="store_true")
    a = ap.parse_args()
    J = load_json(os.path.join(OUT_STAGE, "stage.json"))
    sc = import_stage(os.path.join(OUT_STAGE, J["files"][0]))
    meshes = report(J)
    if a.norender:
        return
    lmj = J["lightmaps"]
    Lmax = lmj["Lmax"]
    imgs = []
    for f in lmj["files"]:
        im = bpy.data.images.load(os.path.join(OUT_STAGE, f)); im.colorspace_settings.name = "sRGB"; im.alpha_mode = "NONE"
        imgs.append(im)
    amb = J.get("probes_info", {}).get("mean_ambient_radiance", [0.1, 0.1, 0.12])
    cache = {}
    for o in meshes:
        me = o.data
        lm = o.get("lm", me.get("lm"))
        lm = int(lm) if lm in (0, 1) else None
        for i, mat in enumerate(me.materials):
            key = (mat.name, lm)
            if key not in cache:
                uvname = me.uv_layers[-1].name if (lm is not None and len(me.uv_layers)) else ""
                cache[key] = emu_material(mat, imgs[lm] if lm is not None else None, Lmax, amb, uvname, sun_on=not a.nosun, lm_only=a.lmonly)
            me.materials[i] = cache[key]
        if any(m.name.startswith("backdrop") for m in me.materials):
            o.visible_shadow = False
    # sky for camera rays only; the sun is the only light
    bl.cycles(sc, samples=12, denoise=True, bounces=0)
    sc.cycles.max_bounces = 0; sc.cycles.diffuse_bounces = 0; sc.cycles.glossy_bounces = 0; sc.cycles.transparent_max_bounces = 12
    w = bl.setup_world(sc, os.path.join(OUT_STAGE, J["sky"]), 1.0)
    nt = w.node_tree
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    lp = nt.nodes.new("ShaderNodeLightPath")
    nt.links.new(lp.outputs["Is Camera Ray"], bg.inputs["Strength"])
    if not a.nosun:
        sun = bl.setup_sun(sc, J["sun"]["color"], J["sun"]["intensity"])
    res = (int(PREVIEW_RES[0] * a.scale), int(PREVIEW_RES[1] * a.scale))
    cams = dict(J["cameras"])
    cams.update(far=dict(pos=(0.0, 1.6, -30.0), look=(0.0, 3.0, -56.0), vfov=40.0), bodega=dict(pos=(1.8, 1.5, -1.5), look=(-3.9, 1.4, 2.4), vfov=50.0),
                high=dict(pos=(6.0, 16.0, 16.0), look=(0.0, 0.0, -22.0), vfov=50.0), left=dict(pos=(-2.6, 1.6, -12.0), look=(3.9, 2.2, -16.0), vfov=60.0),
                right=dict(pos=(2.6, 1.6, -14.0), look=(-3.9, 2.4, -9.0), vfov=60.0), fly=dict(pos=(-1.0, 9.0, -4.0), look=(1.0, 2.0, -30.0), vfov=55.0))
    if a.cam:
        v = [float(x) for x in a.cam.split(",")]
        cams["custom"] = dict(pos=tuple(v[0:3]), look=tuple(v[3:6]), vfov=v[6])
    expo = a.exposure if a.exposure is not None else math.log2(J.get("exposure_hint", 2.0))
    for v in a.views.split(","):
        t = time.time()
        co = bl.camera(sc, cams[v], v, res)
        out = os.path.join(PREV, f"emu_{v}{a.tag}.png")
        bl.render(sc, co, out, exposure=expo)
        print("rendered", out, round(time.time() - t, 1), "s")


if __name__ == "__main__":
    main()
