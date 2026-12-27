"""Blender (bpy) helpers: scene reset, objects from the mesh kit, world / sun, cameras, Cycles settings."""
import os, math
import numpy as np
import bpy
from mathutils import Vector, Matrix
from common import *
import matlib
from meshkit import compute_normals


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    return sc


def cycles(sc, samples=64, denoise=True, bounces=6, threads=3):
    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.device = "CPU"
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.02
    c.use_denoising = denoise
    try:
        c.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    c.max_bounces = bounces
    c.diffuse_bounces = min(4, bounces)
    c.glossy_bounces = 3
    c.transmission_bounces = 4
    c.transparent_max_bounces = 8
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.sample_clamp_indirect = 8.0
    sc.render.threads_mode = "FIXED"
    sc.render.threads = threads
    sc.render.use_persistent_data = True
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "None"
    return c


def mesh_object(name, P, T, UV=None, UV1=None, COL=None, mat=None, smooth=True, collection=None, N=None):
    me = bpy.data.meshes.new(name)
    P = np.asarray(P, np.float32); T = np.asarray(T, np.int32)
    me.vertices.add(len(P)); me.vertices.foreach_set("co", P.reshape(-1))
    me.loops.add(len(T) * 3); me.loops.foreach_set("vertex_index", T.reshape(-1))
    me.polygons.add(len(T))
    me.polygons.foreach_set("loop_start", np.arange(0, len(T) * 3, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(T), 3, dtype=np.int32))
    me.update(calc_edges=True)
    li = T.reshape(-1)
    if UV is not None:
        uvl = me.uv_layers.new(name="UVMap")
        uvl.data.foreach_set("uv", np.asarray(UV, np.float32)[li].reshape(-1))
    if UV1 is not None:
        uvl = me.uv_layers.new(name="UVMap_lm")
        uvl.data.foreach_set("uv", np.asarray(UV1, np.float32)[li].reshape(-1))
    if COL is not None:
        ca = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        ca.data.foreach_set("color", np.asarray(COL, np.float32).reshape(-1))
    me.polygons.foreach_set("use_smooth", np.full(len(T), smooth, dtype=bool))
    if N is not None:                                   # authored shading normals (foliage cards)
        me.normals_split_custom_set_from_vertices(np.asarray(N, np.float32).tolist())
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    if mat is not None:
        me.materials.append(mat)
    return ob


def objects_from_builder(mb, lmuv=None, texdir=None):
    """One Blender object per group. lmuv: dict group key -> (n,2) lightmap uv array."""
    obs = {}
    for key, g in mb.groups.items():
        P, UV, COL, CH, ST, BORROW, T = g.arrays()
        if len(T) == 0:
            continue
        name = f"{g.node}__{g.mat}" + (f"__lm{g.lm}" if g.lm >= 0 else "")
        mat = matlib.blender_material(g.mat, texdir)
        Nc = (getattr(g, "extras", None) or {}).get("N")
        if Nc:
            Nc = np.concatenate(Nc)
            Nc = Nc / np.maximum(np.linalg.norm(Nc, axis=1, keepdims=True), 1e-20) if len(Nc) == len(P) else None
        ob = mesh_object(name, P, T, UV, None if lmuv is None else lmuv.get(key), COL, mat, N=Nc if Nc is not None and len(Nc) else None)
        ob["node"] = g.node
        if g.lm >= 0:
            ob["lm"] = g.lm
        obs[key] = ob
    return obs


def setup_world(sc, sky_path, strength=1.0):
    """Sky in the three.js equirect convention.  With game (x, y, z) = Blender (x, z, -y) the two lookups are identical:
    three.js u = atan2(z, x) / 2pi + 0.5, Blender u = 0.5 - atan2(Y, X) / 2pi with Y = -z.  So: no rotation.
    (Checked against a numpy lookup in the three.js convention: the gold side of the sky is toward game +Z.)"""
    w = bpy.data.worlds.new("sky")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(sky_path, check_existing=True)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, 0)
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs[0], out.inputs["Surface"])
    return w


def setup_sun(sc, color, strength=SUN_STRENGTH, angle_deg=0.53):
    d = sun_dir_blender()
    li = bpy.data.lights.new("sol", "SUN")
    li.energy = strength
    li.color = color
    li.angle = math.radians(angle_deg)
    ob = bpy.data.objects.new("sol", li)
    sc.collection.objects.link(ob)
    # sun lamp shines along its local -Z; orient so that -Z points away from the sun (= -d)
    z = Vector(d).normalized()
    ob.rotation_euler = z.to_track_quat("Z", "Y").to_euler()
    return ob


def camera(sc, cam, name="cam", res=PREVIEW_RES):
    pos = Vector(g2b(cam["pos"])); look = Vector(g2b(cam["look"]))
    cd = bpy.data.cameras.new(name)
    cd.sensor_fit = "VERTICAL"
    cd.angle_y = math.radians(cam["vfov"])
    cd.clip_start = 0.05; cd.clip_end = 5000
    ob = bpy.data.objects.new(name, cd)
    sc.collection.objects.link(ob)
    ob.location = pos
    ob.rotation_euler = (look - pos).to_track_quat("-Z", "Y").to_euler()
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    return ob


def render(sc, cam_ob, path, exposure=0.0, fmt="PNG"):
    sc.camera = cam_ob
    sc.view_settings.exposure = exposure
    sc.render.image_settings.file_format = fmt
    if fmt == "OPEN_EXR":
        sc.render.image_settings.color_depth = "32"
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def read_image(path):
    """Read any image Blender can load (EXR/HDR/PNG/WebP) as float32 RGBA, row 0 = top."""
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return a.reshape(h, w, 4)[::-1].copy()
