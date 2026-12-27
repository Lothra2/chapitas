"""Small Cycles/CPU preview-render helpers (headless bpy)."""
import bpy, math, os
from mathutils import Vector, Matrix


def setup_scene(res=(540, 960), samples=24, bg=(0.55, 0.60, 0.66), ground=True, engine='CYCLES'):
    sc = bpy.context.scene
    sc.render.engine = engine
    if engine == 'CYCLES':
        sc.cycles.device = 'CPU'
        sc.cycles.samples = samples
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.adaptive_threshold = 0.05
        sc.cycles.max_bounces = 3
        sc.cycles.diffuse_bounces = 2
        sc.cycles.glossy_bounces = 1
        sc.cycles.transparent_max_bounces = 6
        sc.cycles.use_denoising = True
        try:
            sc.cycles.denoiser = 'OPENIMAGEDENOISE'
        except Exception:
            sc.cycles.use_denoising = False
    sc.render.threads_mode = 'FIXED'
    sc.render.threads = 4
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'JPEG'
    sc.render.image_settings.quality = 90
    sc.render.film_transparent = False
    sc.view_settings.view_transform = 'Standard'
    try:
        sc.view_settings.look = 'None'
    except Exception:
        pass
    w = bpy.data.worlds.get('PreviewWorld') or bpy.data.worlds.new('PreviewWorld')
    w.use_nodes = True
    nt = w.node_tree
    bgn = nt.nodes.get('Background')
    bgn.inputs[0].default_value = (bg[0], bg[1], bg[2], 1)
    bgn.inputs[1].default_value = 1.0
    sc.world = w
    # key + fill
    for name, rot, energy in (('PrevSun', (math.radians(52), 0, math.radians(35)), 3.2),
                              ('PrevFill', (math.radians(60), 0, math.radians(-140)), 1.0)):
        if name not in bpy.data.objects:
            ld = bpy.data.lights.new(name, 'SUN')
            ob = bpy.data.objects.new(name, ld)
            sc.collection.objects.link(ob)
        ob = bpy.data.objects[name]
        ob.data.energy = energy
        ob.data.angle = math.radians(6)
        ob.rotation_euler = rot
    if ground and 'PrevGround' not in bpy.data.objects:
        me = bpy.data.meshes.new('PrevGround')
        s = 30.0
        me.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
        ob = bpy.data.objects.new('PrevGround', me)
        sc.collection.objects.link(ob)
        m = bpy.data.materials.new('PrevGroundMat')
        m.use_nodes = True
        b = m.node_tree.nodes.get('Principled BSDF')
        b.inputs['Base Color'].default_value = (0.42, 0.42, 0.40, 1)
        b.inputs['Roughness'].default_value = 0.9
        # checker so that foot sliding is visible
        ch = m.node_tree.nodes.new('ShaderNodeTexChecker')
        ch.inputs['Scale'].default_value = 60.0     # 60 squares over 60 m -> 0.5 m squares (uv 0..1 not set; use object coords)
        tc = m.node_tree.nodes.new('ShaderNodeTexCoord')
        mp = m.node_tree.nodes.new('ShaderNodeMapping')
        m.node_tree.links.new(tc.outputs['Object'], mp.inputs['Vector'])
        mp.inputs['Scale'].default_value = (1 / 60.0, 1 / 60.0, 1 / 60.0)
        m.node_tree.links.new(mp.outputs['Vector'], ch.inputs['Vector'])
        ch.inputs['Color1'].default_value = (0.46, 0.46, 0.44, 1)
        ch.inputs['Color2'].default_value = (0.36, 0.36, 0.35, 1)
        ch.inputs['Scale'].default_value = 120.0
        m.node_tree.links.new(ch.outputs['Color'], b.inputs['Base Color'])
        me.materials.append(m)
    cam = bpy.data.objects.get('PrevCam')
    if cam is None:
        cd = bpy.data.cameras.new('PrevCam')
        cam = bpy.data.objects.new('PrevCam', cd)
        sc.collection.objects.link(cam)
    sc.camera = cam
    return sc


def look_at(cam, eye, target, fov_deg=None, sensor_fit='VERTICAL'):
    eye = Vector(eye); target = Vector(target)
    d = (target - eye).normalized()
    rot = d.to_track_quat('-Z', 'Y')
    cam.matrix_world = Matrix.Translation(eye) @ rot.to_matrix().to_4x4()
    if fov_deg is not None:
        cam.data.sensor_fit = sensor_fit
        cam.data.angle = math.radians(fov_deg)
    cam.data.clip_start = 0.05
    cam.data.clip_end = 200


def render(path):
    sc = bpy.context.scene
    sc.render.filepath = path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.render.render(write_still=True)
    return path
