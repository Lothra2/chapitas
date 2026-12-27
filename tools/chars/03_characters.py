#!/usr/bin/env python3
"""Stage 03: build the three rigged characters with MPFB2 (MakeHuman for Blender), headless.

  python3 03_characters.py [chamo goleo gian]

Per character it writes
  work/chars/<name>.blend           final cleaned character (meshes + armature, shared bone names)
  work/chars/<name>_skeleton.json   rest pose of the skeleton + body landmarks (used by the animation stages)
  work/tex/<name>/*.png             processed textures referenced by the .blend

Objects in the .blend (all skinned to the armature <name>):
  body    skin below the neck (faces hidden by clothes removed)
  head    skin of head + neck, eyes, teeth, tongue, eyebrows, eyelashes; carries the 12 face morphs
  hair    hair / cap / moustache cards (detail atlas material)
  top, bottom, shoes
Materials (5): <name>_skin, <name>_top, <name>_bottom, <name>_shoes, <name>_detail (alpha-masked atlas)
"""
import bpy, bmesh, os, sys, math, json, time
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chapi_common as C

D = None  # MPFB user data dir (set in main)
MPFB_DATA = None

MORPH_NAMES = ['blinkL', 'blinkR', 'browUp', 'browDown', 'squint', 'smile', 'smirkL', 'mouthOpen', 'mouthWide', 'mouthO', 'frown', 'grit']

# Neutral face "with attitude" baked into the base mesh (ARKit face units, fractions)
ATTITUDE = {'eyeBlinkLeft': 0.17, 'eyeBlinkRight': 0.17, 'eyeSquintLeft': 0.18, 'eyeSquintRight': 0.18,
            'browDownLeft': 0.20, 'browDownRight': 0.20, 'mouthPressLeft': 0.12, 'mouthPressRight': 0.12}

# The 12 runtime morph targets as combinations of ARKit face units
MORPHS = {
    'blinkL': {'eyeBlinkLeft': 0.83},
    'blinkR': {'eyeBlinkRight': 0.83},
    'browUp': {'browInnerUp': 0.85, 'browOuterUpLeft': 1.0, 'browOuterUpRight': 1.0, 'eyeWideLeft': 0.35, 'eyeWideRight': 0.35,
               'browDownLeft': -0.2, 'browDownRight': -0.2},
    'browDown': {'browDownLeft': 0.95, 'browDownRight': 0.95, 'noseSneerLeft': 0.3, 'noseSneerRight': 0.3},
    'squint': {'eyeSquintLeft': 0.62, 'eyeSquintRight': 0.62, 'cheekSquintLeft': 0.65, 'cheekSquintRight': 0.65,
               'eyeBlinkLeft': 0.06, 'eyeBlinkRight': 0.06},
    'smile': {'mouthSmileLeft': 0.9, 'mouthSmileRight': 0.9, 'cheekSquintLeft': 0.4, 'cheekSquintRight': 0.4,
              'mouthDimpleLeft': 0.2, 'mouthDimpleRight': 0.2, 'mouthPressLeft': -0.12, 'mouthPressRight': -0.12},
    'smirkL': {'mouthSmileLeft': 0.9, 'mouthDimpleLeft': 0.4, 'mouthLeft': 0.3, 'cheekSquintLeft': 0.35, 'mouthPressRight': 0.25},
    'mouthOpen': {'jawOpen': 0.6},
    'mouthWide': {'jawOpen': 0.9, 'mouthStretchLeft': 0.4, 'mouthStretchRight': 0.4, 'mouthUpperUpLeft': 0.55, 'mouthUpperUpRight': 0.55,
                  'mouthLowerDownLeft': 0.45, 'mouthLowerDownRight': 0.45, 'mouthSmileLeft': 0.25, 'mouthSmileRight': 0.25},
    'mouthO': {'mouthFunnel': 0.75, 'mouthPucker': 0.55, 'jawOpen': 0.2},
    'frown': {'mouthFrownLeft': 0.95, 'mouthFrownRight': 0.95, 'mouthShrugLower': 0.4, 'browInnerUp': 0.3},
    'grit': {'jawOpen': 0.05, 'mouthStretchLeft': 0.7, 'mouthStretchRight': 0.7, 'mouthUpperUpLeft': 0.8, 'mouthUpperUpRight': 0.8,
             'mouthLowerDownLeft': 0.9, 'mouthLowerDownRight': 0.9, 'noseSneerLeft': 0.45, 'noseSneerRight': 0.45,
             'cheekSquintLeft': 0.3, 'cheekSquintRight': 0.3},
}

# detail atlas layout: role -> (u0, v0, u1, v1)
ATLAS = {
    'hair': (0.0, 0.0, 0.5, 1.0),
    'hat': (0.5, 0.5, 1.0, 1.0),
    'eyes': (0.5, 0.25, 0.75, 0.5),
    'teeth': (0.75, 0.25, 1.0, 0.5),
    'eyebrows': (0.5, 0.0, 0.75, 0.25),
    'eyelashes': (0.75, 0.0, 0.875, 0.25),
    'tongue': (0.875, 0.0, 1.0, 0.25),
}
ATLAS_SIZE = 1024

# --------------------------------------------------------------------------------------
# character specifications
# --------------------------------------------------------------------------------------
CL = 'clothes/'
SPECS = {
    'chamo': dict(
        height=1.78,
        macro=dict(gender=1.0, age=0.54, muscle=0.66, weight=0.55, proportions=0.62, height=0.55,
                   race=dict(asian=0.14, caucasian=0.66, african=0.20)),
        details={'head/head-oval': 0.35, 'chin/chin-prominent-incr': 0.3, 'chin/chin-width-incr': 0.2, 'nose/nose-hump-incr': 0.25,
                 'nose/nose-scale-horiz-incr': 0.15, 'cheek/l-cheek-bones-incr': 0.3, 'cheek/r-cheek-bones-incr': 0.3,
                 'mouth/mouth-scale-horiz-incr': 0.2, 'eyebrows/eyebrows-trans-down': 0.3, 'forehead/forehead-scale-vert-incr': 0.2},
        skin='skins/toigo_light_skin_male_bronze/toigo_light_skin_male_bronze.mhmat',
        skin_tint=(1.0, 0.93, 0.84), skin_gain=0.97,
        paint=dict(stubble=0.50, buzz=0.55, moustache=0.0, hair_color=(0.10, 0.08, 0.07)),
        eyes='brown',
        eyebrows=('eyebrows/eyebrow001/eyebrow001.mhclo', dict(tint=(0.5, 0.42, 0.38))),
        hair=('hair/short01/short01.mhclo', dict(tint=(0.55, 0.50, 0.47), desat=0.5)),
        clothes=[
            (CL + 'elvs_crude_t-shirt_male/elvs_crude_t-shirt_male.mhclo',
             dict(slot='top', tint=(0.74, 0.76, 0.79), desat=1.0, heather=0.06)),
            (CL + 'mindfront_male_swimming_trunks_01/mindfront_male_swimming_trunks_01.mhclo',
             dict(slot='bottom', recolor=(0.085, 0.105, 0.19), detail=0.5)),
            (CL + 'elvs_male_flip_flop_sandals1/elvs_male_flip_flop_sandals1.mhclo',
             dict(slot='shoes', recolor=(0.10, 0.10, 0.11), detail=0.5, decimate=3200, keep_feet=True)),
        ],
    ),
    'goleo': dict(
        height=1.70,
        macro=dict(gender=1.0, age=0.56, muscle=0.58, weight=0.86, proportions=0.42, height=0.42,
                   race=dict(asian=0.22, caucasian=0.36, african=0.42)),
        details={'head/head-round': 0.55, 'head/head-fat-incr': 0.45, 'neck/neck-scale-horiz-incr': 0.5, 'neck/neck-double-incr': 0.25,
                 'nose/nose-width2-incr': 0.5, 'nose/nose-nostrils-width-incr': 0.45, 'nose/nose-scale-vert-decr': 0.2,
                 'mouth/mouth-lowerlip-volume-incr': 0.4, 'mouth/mouth-upperlip-volume-incr': 0.3,
                 'cheek/l-cheek-volume-incr': 0.5, 'cheek/r-cheek-volume-incr': 0.5, 'chin/chin-width-incr': 0.45,
                 'stomach/stomach-pregnant-incr': 0.22, 'torso/torso-scale-depth-incr': 0.25, 'eyebrows/eyebrows-trans-down': 0.4},
        skin='skins/young_asian_male/young_asian_male.mhmat',
        skin_tint=(0.80, 0.62, 0.50), skin_gain=0.98,
        paint=dict(stubble=0.30, buzz=0.80, moustache=0.75, hair_color=(0.05, 0.04, 0.035)),
        eyes='brown',
        eyebrows=('eyebrows/eyebrow006/eyebrow006.mhclo', dict(tint=(0.25, 0.2, 0.18))),
        hair=None,
        hat=(CL + 'toigo_maga_hat/toigo_maga_hat.mhclo', dict(flat=(0.07, 0.09, 0.16), decimate=1600)),
        clothes=[
            (CL + 'elvs_crude_t-shirt_male/elvs_crude_t-shirt_male.mhclo',
             dict(slot='top', stripes=[(0.80, 0.10, 0.09), (0.80, 0.10, 0.09), (0.93, 0.90, 0.84), (0.10, 0.13, 0.30)], stripe_h=0.035)),
            (CL + 'elvs_male_swim_shorts1/elvs_male_swim_shorts1.mhclo',
             dict(slot='bottom', recolor=(0.36, 0.33, 0.25), detail=0.35)),
            (CL + 'punkduck_comfortable_sneakers/punkduck_comfortable_sneakers.mhclo',
             dict(slot='shoes', relight=((0.86, 0.85, 0.82), 0.35))),
        ],
    ),
    'gian': dict(
        height=1.88,
        macro=dict(gender=1.0, age=0.47, muscle=0.50, weight=0.36, proportions=0.72, height=0.72,
                   race=dict(asian=0.06, caucasian=0.88, african=0.06)),
        details={'head/head-rectangular': 0.4, 'head/head-scale-horiz-decr': 0.2, 'chin/chin-triangle': 0.3, 'nose/nose-scale-vert-incr': 0.3,
                 'nose/nose-point-up': 0.2, 'nose/nose-width2-decr': 0.3, 'cheek/l-cheek-bones-incr': 0.4, 'cheek/r-cheek-bones-incr': 0.4,
                 'cheek/l-cheek-volume-decr': 0.4, 'cheek/r-cheek-volume-decr': 0.4, 'mouth/mouth-scale-horiz-decr': 0.15,
                 'neck/neck-scale-vert-incr': 0.3, 'ears/l-ear-wing-incr': 0.25, 'ears/r-ear-wing-incr': 0.25},
        skin='skins/young_caucasian_male/young_caucasian_male.mhmat',
        skin_tint=(1.0, 0.95, 0.90), skin_gain=1.0,
        paint=dict(stubble=0.14, buzz=0.0, moustache=0.0, hair_color=(0.09, 0.07, 0.06)),
        eyes='brownlight',
        eyebrows=('eyebrows/eyebrow003/eyebrow003.mhclo', dict(tint=(0.4, 0.33, 0.3))),
        hair=('hair/culturalibre_hair_05/culturalibre_hair_05.mhclo', dict(tint=(0.42, 0.36, 0.33), desat=0.5, decimate=3600)),
        clothes=[
            (CL + 'namuhekam_male_polo_shirt/namuhekam_male_polo_shirt.mhclo',
             dict(slot='top', tint=(0.95, 0.97, 1.0), desat=0.3)),
            (CL + 'punkduck_male_classic_jeans/punkduck_male_classic_jeans.mhclo',
             dict(slot='bottom', relight=((0.46, 0.58, 0.74), 0.55))),
            (CL + 'punkduck_comfortable_sneakers/punkduck_comfortable_sneakers.mhclo',
             dict(slot='shoes', relight=((0.20, 0.22, 0.27), 0.5))),
        ],
    ),
}


# --------------------------------------------------------------------------------------
def log(*a):
    print('[03]', *a, flush=True)


def activate(obj):
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def tri_count(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def coords(obj):
    a = np.empty(len(obj.data.vertices) * 3, np.float64)
    obj.data.vertices.foreach_get('co', a)
    return a.reshape(-1, 3)


def set_coords(obj, co):
    obj.data.vertices.foreach_set('co', np.asarray(co, np.float64).ravel())
    obj.data.update()


def vnormals(obj):
    a = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertex_normals.foreach_get('vector', a)
    return a.reshape(-1, 3).astype(np.float64)


def group_indices(obj, gname):
    g = obj.vertex_groups.get(gname)
    if g is None:
        return np.zeros(0, int)
    gi = g.index
    return np.array([v.index for v in obj.data.vertices if any(ge.group == gi and ge.weight > 0.5 for ge in v.groups)], int)


def apply_modifier(obj, name):
    activate(obj)
    bpy.ops.object.modifier_move_to_index(modifier=name, index=0)
    bpy.ops.object.modifier_apply(modifier=name)


def decimate_to(obj, target_tris):
    n = tri_count(obj)
    if n <= target_tris:
        return
    m = obj.modifiers.new('Decimate', 'DECIMATE')
    m.ratio = target_tris / float(n)
    m.use_collapse_triangulate = False
    apply_modifier(obj, m.name)
    log('  decimated', obj.name, n, '->', tri_count(obj))


def delete_verts(obj, mask):
    """Delete the vertices where mask is True."""
    if not mask.any():
        return
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(mask)[0]], context='VERTS')
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def delete_faces(obj, fmask):
    if not fmask.any():
        return
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.nonzero(fmask)[0]], context='FACES')
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context='VERTS')
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


# --------------------------------------------------------------------------------------
# textures / materials
# --------------------------------------------------------------------------------------
def find_image(mat, label):
    if mat is None or mat.node_tree is None:
        return None
    for n in mat.node_tree.nodes:
        if n.type == 'TEX_IMAGE' and n.image and n.label == label:
            return bpy.path.abspath(n.image.filepath)
    return None


def load_rgba(src, size=None):
    from PIL import Image
    im = Image.open(src).convert('RGBA')
    if size and max(im.size) != size:
        im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im).astype(np.float32) / 255.0


def save_png(arr, dst, alpha=False):
    from PIL import Image
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    a = (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(a, 'RGBA').convert('RGBA' if alpha else 'RGB').save(dst)
    return dst


def recolor_rgb(rgb, opts):
    """Colour operations on an RGB float image (H,W,3)."""
    lum = (rgb * np.array([0.299, 0.587, 0.114], np.float32)).sum(axis=2, keepdims=True)
    if opts.get('desat'):
        rgb = rgb * (1 - opts['desat']) + lum * opts['desat']
    if opts.get('tint') is not None:
        rgb = rgb * np.array(opts['tint'], np.float32)
    if opts.get('recolor') is not None:
        # solid colour modulated by the normalised fabric detail of the source
        m = float(np.median(lum[lum > 0.02])) if (lum > 0.02).any() else 0.5
        det = np.clip(lum / max(m, 1e-3), 0.45, 1.6)
        k = opts.get('detail', 0.5)
        rgb = np.array(opts['recolor'], np.float32) * (1 - k + k * det)
    if opts.get('relight') is not None:
        # dark source -> lighter fabric: map luminance range to [colour*lo, colour]
        col, lo = opts['relight']
        p1, p99 = np.percentile(lum, 2), np.percentile(lum, 98)
        t = np.clip((lum - p1) / max(p99 - p1, 1e-3), 0, 1)
        rgb = np.array(col, np.float32) * (lo + (1 - lo) * t ** 0.6)
    if opts.get('flat') is not None:
        rng = np.random.default_rng(7)
        noise = rng.normal(0, 0.035, rgb.shape[:2] + (1,)).astype(np.float32)
        rgb = np.array(opts['flat'], np.float32) * (1.0 + noise)
    if opts.get('heather'):
        rng = np.random.default_rng(3)
        noise = rng.normal(0, opts['heather'], rgb.shape[:2] + (1,)).astype(np.float32)
        rgb = rgb * (1.0 + noise)
    return np.clip(rgb * opts.get('gain', 1.0), 0, 1)


def bump_to_normal(src, size, strength=2.0):
    a = load_rgba(src, size)
    h = a[..., :3].mean(axis=2)
    dx = np.roll(h, -1, 1) - np.roll(h, 1, 1)
    dy = np.roll(h, -1, 0) - np.roll(h, 1, 0)
    n = np.dstack([-dx * strength, dy * strength, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.dstack([n * 0.5 + 0.5, np.ones_like(h)])


def make_material(name, base=None, normal=None, alpha_clip=False, rough=0.8, color=(0.8, 0.8, 0.8), double_sided=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes.get('Principled BSDF')
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = 0.0
    b.inputs['Base Color'].default_value = (color[0], color[1], color[2], 1)
    try:
        b.inputs['Specular IOR Level'].default_value = 0.35
    except Exception:
        pass
    if base:
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(base, check_existing=True)
        t.location = (-520, 300)
        nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
        if alpha_clip:
            # alpha -> (alpha > 0.4): exported as glTF alphaMode MASK
            mt = nt.nodes.new('ShaderNodeMath')
            mt.operation = 'GREATER_THAN'
            mt.inputs[1].default_value = 0.4
            mt.location = (-240, 120)
            nt.links.new(t.outputs['Alpha'], mt.inputs[0])
            nt.links.new(mt.outputs[0], b.inputs['Alpha'])
            try:
                m.blend_method = 'CLIP'
                m.alpha_threshold = 0.4
            except Exception:
                pass
            try:
                m.surface_render_method = 'DITHERED'
            except Exception:
                pass
    if normal:
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(normal, check_existing=True)
        t.image.colorspace_settings.name = 'Non-Color'
        t.location = (-760, -100)
        nm = nt.nodes.new('ShaderNodeNormalMap')
        nm.location = (-300, -100)
        nm.inputs['Strength'].default_value = 0.8
        nt.links.new(t.outputs['Color'], nm.inputs['Color'])
        nt.links.new(nm.outputs['Normal'], b.inputs['Normal'])
    m.use_backface_culling = not double_sided
    return m


def set_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def uv_array(obj):
    uvl = obj.data.uv_layers.active
    a = np.empty(len(obj.data.loops) * 2, np.float32)
    uvl.data.foreach_get('uv', a)
    return a.reshape(-1, 2)


def remap_uv(obj, rect, size=ATLAS_SIZE, pad=2.0):
    """Move the UVs of obj (assumed inside 0..1) into the atlas rectangle."""
    u0, v0, u1, v1 = rect
    p = pad / size
    uv = uv_array(obj)
    uv = uv - np.floor(uv.min(axis=0) + 1e-6) if (uv.min() < -1e-4 or uv.max() > 1 + 1e-4) else uv
    uv = np.clip(uv, 0, 1)
    uv[:, 0] = (u0 + p) + uv[:, 0] * (u1 - u0 - 2 * p)
    uv[:, 1] = (v0 + p) + uv[:, 1] * (v1 - v0 - 2 * p)
    obj.data.uv_layers.active.data.foreach_set('uv', uv.ravel())


def paint_face_weights(obj, face_w, size, blur):
    """Rasterise per-face weights (F,) of obj into a UV-space mask (size x size, v up -> image row 0 = top)."""
    import cv2
    me = obj.data
    uv = uv_array(obj)
    mask = np.zeros((size, size), np.float32)
    for p in me.polygons:
        w = face_w[p.index]
        if w <= 0.01:
            continue
        pts = uv[p.loop_start:p.loop_start + p.loop_total].copy()
        pts[:, 1] = 1.0 - pts[:, 1]
        cv2.fillConvexPoly(mask, np.round(pts * size).astype(np.int32), float(w))
    if blur > 0:
        k = int(blur) * 2 + 1
        grown = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        mask = cv2.GaussianBlur(grown, (k, k), blur * 0.5)
    return mask


# --------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------
def hide_under(target, covers, max_dist=0.07, rings=1, shrink=0.004, delete=True):
    """Remove faces of `target` that lie completely under the `covers` meshes (plus a safety margin of
    `rings` vertex rings that is kept and pushed slightly inwards)."""
    me = target.data
    co = coords(target)
    nrm = vnormals(target)
    nv = len(co)
    trees = []
    for c in covers:
        trees.append(BVHTree.FromPolygons([v.co[:] for v in c.data.vertices], [p.vertices[:] for p in c.data.polygons]))
    covered = np.zeros(nv, bool)
    for i in range(nv):
        n = Vector(nrm[i])
        o = Vector(co[i]) + n * 0.0015
        for t in trees:
            loc, hn, idx, dist = t.ray_cast(o, n, max_dist)
            if loc is not None and hn.dot(n) > 0.2:
                covered[i] = True
                break
    edges = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get('vertices', edges)
    edges = edges.reshape(-1, 2)
    safe = covered.copy()
    for _ in range(rings):
        bad = ~safe
        nb = np.zeros(nv, bool)
        np.logical_or.at(nb, edges[:, 0], bad[edges[:, 1]])
        np.logical_or.at(nb, edges[:, 1], bad[edges[:, 0]])
        safe &= ~nb
    if shrink:
        co2 = co.copy()
        co2[covered] -= nrm[covered] * shrink
        set_coords(target, co2)
    nf = 0
    if delete:
        fmask = np.array([all(safe[v] for v in p.vertices) for p in me.polygons], bool)
        nf = int(fmask.sum())
        delete_faces(target, fmask)
    log('  hide_under %-7s covered verts %d, faces removed %d' % (target.name, int(covered.sum()), nf))


def transfer_morphs(obj, src_co, deltas, names):
    """Add shape keys `names` to obj; deltas come from the nearest vertex of the original mesh (src_co)."""
    co = coords(obj)
    kd = KDTree(len(src_co))
    for i, p in enumerate(src_co):
        kd.insert(p, i)
    kd.balance()
    idx = np.array([kd.find(p)[1] for p in co], int)
    if obj.data.shape_keys is None:
        obj.shape_key_add(name='Basis', from_mix=False)
    for n in names:
        k = obj.shape_key_add(name=n, from_mix=False)
        d = deltas.get(n)
        if d is not None:
            k.data.foreach_set('co', (co + d[idx]).ravel())
        k.value = 0.0


def clean_weights(obj, rig, fallback='Head'):
    """Keep only deform-bone groups, max 4 influences, normalised."""
    names = set(b.name for b in rig.data.bones)
    for g in list(obj.vertex_groups):
        if g.name not in names:
            obj.vertex_groups.remove(g)
    if not obj.vertex_groups:
        g = obj.vertex_groups.new(name=fallback)
        g.add(list(range(len(obj.data.vertices))), 1.0, 'REPLACE')
    gidx = {g.index: g for g in obj.vertex_groups}
    fb = obj.vertex_groups.get(fallback) or obj.vertex_groups.new(name=fallback)
    gidx[fb.index] = fb
    for v in obj.data.vertices:
        ws = sorted([(ge.weight, ge.group) for ge in v.groups if ge.weight > 1e-4], reverse=True)
        keep = ws[:4]
        tot = sum(w for w, _ in keep)
        for ge in list(v.groups):
            gidx[ge.group].remove([v.index])
        if tot <= 0:
            fb.add([v.index], 1.0, 'REPLACE')
            continue
        for w, gi in keep:
            gidx[gi].add([v.index], w / tot, 'REPLACE')
    for m in list(obj.modifiers):
        if m.type != 'ARMATURE':
            obj.modifiers.remove(m)
    if not any(m.type == 'ARMATURE' for m in obj.modifiers):
        m = obj.modifiers.new('Armature', 'ARMATURE')
    for m in obj.modifiers:
        if m.type == 'ARMATURE':
            m.object = rig


# --------------------------------------------------------------------------------------
def build(name):
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService
    from bl_ext.user_default.mpfb.services.faceservice import FaceService
    spec = SPECS[name]
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    C.ensure_mpfb(); C.quiet_mpfb()
    texdir = os.path.join(C.WORK, 'tex', name)
    os.makedirs(texdir, exist_ok=True)

    macro = TargetService.get_default_macro_info_dict()
    macro.update({k: v for k, v in spec['macro'].items()})
    bm = HumanService.create_human(mask_helpers=True, detailed_helpers=True, extra_vertex_groups=True,
                                   feet_on_ground=True, scale=0.1, macro_detail_dict=macro)
    for tgt, w in spec.get('details', {}).items():
        p = os.path.join(MPFB_DATA, 'targets', tgt + '.target.gz')
        if not os.path.exists(p):
            log('  missing target', tgt)
            continue
        TargetService.load_target(bm, p, weight=w, name=os.path.basename(tgt))
    rig = HumanService.add_builtin_rig(bm, 'mixamo', import_weights=True)
    HumanService.set_character_skin(os.path.join(D, spec['skin']), bm, skin_type='MAKESKIN', material_instances=False)

    parts = {}   # role -> (object, options)

    def add(rel, kind, role, opts=None):
        o = HumanService.add_mhclo_asset(os.path.join(D, rel), bm, asset_type=kind, subdiv_levels=0, material_type='MAKESKIN')
        o['chapi_role'] = role
        o['chapi_src'] = rel
        parts[role] = (o, dict(opts or {}))
        return o

    add('eyes/low-poly/low-poly.mhclo', 'Eyes', 'eyes')
    add(spec['eyebrows'][0], 'Eyebrows', 'eyebrows', spec['eyebrows'][1])
    add('eyelashes/eyelashes01/eyelashes01.mhclo', 'Eyelashes', 'eyelashes')
    add('teeth/teeth_base/teeth_base.mhclo', 'Teeth', 'teeth')
    add('tongue/tongue01/tongue01.mhclo', 'Tongue', 'tongue')
    if spec.get('hair'):
        add(spec['hair'][0], 'Hair', 'hair', spec['hair'][1])
    if spec.get('hat'):
        add(spec['hat'][0], 'Clothes', 'hat', spec['hat'][1])
    for rel, opts in spec['clothes']:
        add(rel, 'Clothes', opts['slot'], opts)
    log(name, 'assembled in %.1fs' % (time.time() - t0))

    # ---- bake modelling targets, then load the ARKit face units and fold them into our own morph set
    TargetService.bake_targets(bm)
    FaceService.load_targets(bm, load_microsoft_visemes=False, load_meta_visemes=False, load_arkit_faceunits=True)
    FaceService.interpolate_targets(bm)
    morph_src = {}   # role -> (coords after attitude, {morph: delta})
    face_roles = ['body', 'eyebrows', 'eyelashes', 'teeth', 'tongue']
    objs = {'body': bm}
    objs.update({r: parts[r][0] for r in parts})
    for role in list(objs.keys()):
        o = objs[role]
        sk = o.data.shape_keys
        if sk is None:
            continue
        nv = len(o.data.vertices)
        basis = np.empty(nv * 3, np.float64)
        sk.key_blocks['Basis'].data.foreach_get('co', basis)
        basis = basis.reshape(-1, 3)
        units = {}
        for kb in sk.key_blocks:
            if kb.name == 'Basis':
                continue
            a = np.empty(nv * 3, np.float64)
            kb.data.foreach_get('co', a)
            units[kb.name] = a.reshape(-1, 3) - basis

        def combo(rec):
            out = np.zeros((nv, 3))
            for k, w in rec.items():
                if k in units:
                    out += w * units[k]
            return out
        new_basis = basis + (combo(ATTITUDE) if role in face_roles else 0.0)
        activate(o)
        bpy.ops.object.shape_key_remove(all=True, apply_mix=False)
        set_coords(o, new_basis)
        if role in face_roles:
            morph_src[role] = (new_basis.copy(), {mn: combo(rec) for mn, rec in MORPHS.items()})
    log('  face units folded into', len(MORPHS), 'morphs for', sorted(morph_src.keys()))

    # ---- landmarks (before helper geometry is removed)
    co_full = coords(bm)
    lm = {}
    for key, g in (('eye_l', 'joint-l-eye'), ('eye_r', 'joint-r-eye'), ('mouth_joint', 'joint-mouth'), ('head_joint', 'joint-head')):
        idx = group_indices(bm, g)
        if len(idx):
            lm[key] = co_full[idx].mean(axis=0)
    lips = group_indices(bm, 'lips')

    # ---- paint stubble / buzz cut / moustache into the skin texture (needs full topology + UVs)
    skin_src = find_image(bm.material_slots[0].material, 'Diffuse Texture')
    skin = load_rgba(skin_src, 2048)
    skin_rgb = recolor_rgb(skin[..., :3], dict(tint=spec.get('skin_tint'), gain=spec.get('skin_gain', 1.0)))
    skin_rgb = paint_skin(bm, skin_rgb, spec.get('paint', {}), lm, lips, co_full)
    skin_png = save_png(np.dstack([skin_rgb, np.ones(skin_rgb.shape[:2], np.float32)]), os.path.join(texdir, 'skin.png'))

    # ---- drop helper geometry and the faces MakeHuman marks as hidden by clothes
    body_idx = set(group_indices(bm, 'body').tolist())
    kill = np.array([i not in body_idx for i in range(len(bm.data.vertices))], bool)
    for m in [m for m in bm.modifiers if m.type == 'MASK']:
        if m.vertex_group and m.vertex_group != 'body':
            gi = group_indices(bm, m.vertex_group)
            role_hint = m.vertex_group.lower()
            if 'flip_flop' in role_hint or 'sandal' in role_hint:
                continue
            kill[gi] = True
    for m in [m for m in bm.modifiers if m.type == 'MASK']:
        bm.modifiers.remove(m)
    delete_verts(bm, kill)
    bm.name = 'body'

    # ---- per-part geometry fixes
    for role, (o, opts) in parts.items():
        for m in [m for m in o.modifiers if m.type not in ('ARMATURE',)]:
            o.modifiers.remove(m)
        if opts.get('decimate'):
            decimate_to(o, opts['decimate'])
        o.name = role
    teeth = parts['teeth'][0]
    tco = coords(teeth)
    back = tco[:, 1] > tco[:, 1].min() + 0.036
    morph_src['teeth'] = (morph_src['teeth'][0][~back], {k: d[~back] for k, d in morph_src['teeth'][1].items()})
    delete_verts(teeth, back)
    # body faces under clothes
    covers = [parts[r][0] for r in ('top', 'bottom') if r in parts]
    if not parts['shoes'][1].get('keep_feet'):
        covers.append(parts['shoes'][0])
    hide_under(bm, covers)
    if 'top' in parts and 'bottom' in parts:
        hide_under(parts['bottom'][0], [parts['top'][0]], rings=1, shrink=0.004)
    if 'hat' in parts and 'hair' in parts:
        hide_under(parts['hair'][0], [parts['hat'][0]], rings=1, shrink=0.002)

    # ---- eye bones
    eyes = parts['eyes'][0]
    eco = coords(eyes)
    eye_c = {'Left': eco[eco[:, 0] > 0].mean(axis=0), 'Right': eco[eco[:, 0] < 0].mean(axis=0)}
    for s in ('Left', 'Right'):
        c = eye_c[s]
        c[1] = eco[:, 1].max() - 0.0085 * 1.0      # centre of the eyeball sphere (mesh is a front cap)
    activate(rig)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = rig.data.edit_bones
    for s in ('Left', 'Right'):
        b = eb.new('mixamorig:%sEye' % s)
        b.head = Vector(eye_c[s])
        b.tail = Vector(eye_c[s]) + Vector((0, 0, 0.03))
        b.parent = eb['mixamorig:Head']
        b.use_connect = False
        b.use_deform = True
        b.align_roll(Vector((0, -1, 0)))
    bpy.ops.object.mode_set(mode='OBJECT')
    for g in list(eyes.vertex_groups):
        eyes.vertex_groups.remove(g)
    gl = eyes.vertex_groups.new(name='mixamorig:LeftEye')
    gr = eyes.vertex_groups.new(name='mixamorig:RightEye')
    gl.add([int(i) for i in np.nonzero(eco[:, 0] > 0)[0]], 1.0, 'REPLACE')
    gr.add([int(i) for i in np.nonzero(eco[:, 0] <= 0)[0]], 1.0, 'REPLACE')

    # ---- split the head off the body (it carries the morph targets)
    neck = rig.data.bones['mixamorig:Neck'].head_local
    z_cut = neck.z - 0.012
    bco = coords(bm)
    me = bm.data
    # smooth normals are frozen before the split so that the seam does not show
    vn = vnormals(bm)
    att = me.attributes.new('chapi_vn', 'FLOAT_VECTOR', 'POINT')
    att.data.foreach_set('vector', vn.astype(np.float32).ravel())
    fhead = np.array([all(bco[v][2] > z_cut for v in p.vertices) for p in me.polygons], bool)
    activate(bm)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_mode(type='FACE')
    bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.object.mode_set(mode='OBJECT')
    me.polygons.foreach_set('select', fhead)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.separate(type='SELECTED')
    bpy.ops.object.mode_set(mode='OBJECT')
    head = [o for o in bpy.context.selected_objects if o != bm][0]
    head.name = 'head'
    for o in (bm, head):
        a = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.attributes['chapi_vn'].data.foreach_get('vector', a)
        o.data.normals_split_custom_set_from_vertices([tuple(x) for x in a.reshape(-1, 3)])
        o.data.attributes.remove(o.data.attributes['chapi_vn'])

    # ---- morph targets on the head parts (fade to zero at the neck cut so the seam never opens)
    src_co, deltas = morph_src['body']
    fade = np.clip((src_co[:, 2] - z_cut) / 0.035, 0, 1)
    fade = fade * fade * (3 - 2 * fade)
    deltas = {k: d * fade[:, None] for k, d in deltas.items()}
    transfer_morphs(head, src_co, deltas, MORPH_NAMES)
    for role in ('eyebrows', 'eyelashes', 'teeth', 'tongue'):
        sco, dl = morph_src.get(role, (coords(parts[role][0]), {}))
        transfer_morphs(parts[role][0], sco, dl, MORPH_NAMES)
    transfer_morphs(eyes, coords(eyes), {}, MORPH_NAMES)

    # ---- textures + materials
    mats = {}
    mats['skin'] = make_material(name + '_skin', base=skin_png, rough=0.58)
    set_material(bm, mats['skin'])
    set_material(head, mats['skin'])
    atlas = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 4), np.float32)
    atlas[..., :3] = 0.5
    for role, (o, opts) in parts.items():
        mat = o.material_slots[0].material if o.material_slots else None
        base = find_image(mat, 'Diffuse Texture')
        bump = find_image(mat, 'Bumpmap Texture')
        nrm = find_image(mat, 'Normalmap Texture')
        if role == 'eyes':
            base = os.path.join(D, 'eyes', 'materials', spec.get('eyes', 'brown') + '_eye.png')
        if role in ATLAS:
            u0, v0, u1, v1 = ATLAS[role]
            w, h = int(round((u1 - u0) * ATLAS_SIZE)), int(round((v1 - v0) * ATLAS_SIZE))
            from PIL import Image
            if base:
                im = Image.open(base).convert('RGBA').resize((w, h), Image.LANCZOS)
                a = np.asarray(im).astype(np.float32) / 255.0
            else:
                a = np.ones((h, w, 4), np.float32) * 0.6
            a[..., :3] = recolor_rgb(a[..., :3], opts)
            if role == 'teeth':
                a[..., :3] = np.clip(a[..., :3] * 1.25, 0, 1)
            if role not in ('hair', 'eyebrows', 'eyelashes'):
                a[..., 3] = 1.0
            elif role == 'eyelashes':
                a[..., :3] *= 0.35
            y0 = int(round((1 - v1) * ATLAS_SIZE)); x0 = int(round(u0 * ATLAS_SIZE))
            atlas[y0:y0 + h, x0:x0 + w] = a
            if o.data.uv_layers.active is None:
                o.data.uv_layers.new(name='UVMap')
            remap_uv(o, ATLAS[role])
            continue
        size = 1024
        base_png = None
        if opts.get('stripes'):
            base_png = stripes_texture(o, opts, os.path.join(texdir, role + '.png'), size, base)
        elif base:
            a = load_rgba(base, size)
            a[..., :3] = recolor_rgb(a[..., :3], opts)
            base_png = save_png(a, os.path.join(texdir, role + '.png'))
        nrm_png = None
        if nrm:
            nrm_png = save_png(load_rgba(nrm, 512), os.path.join(texdir, role + '_n.png'))
        elif bump and 'nrm' in os.path.basename(bump).lower():
            nrm_png = save_png(load_rgba(bump, 512), os.path.join(texdir, role + '_n.png'))
        elif bump and role in ('top', 'bottom'):
            nrm_png = save_png(bump_to_normal(bump, 512), os.path.join(texdir, role + '_n.png'))
        rough = {'shoes': 0.7}.get(role, 0.88)
        mats[role] = make_material(name + '_' + role, base=base_png, normal=nrm_png, rough=rough, double_sided=role in ('top', 'bottom'))
        set_material(o, mats[role])
    atlas_png = save_png(atlas, os.path.join(texdir, 'detail.png'), alpha=True)
    mats['detail'] = make_material(name + '_detail', base=atlas_png, alpha_clip=True, rough=0.55, double_sided=True)
    for role in ATLAS:
        if role in parts:
            set_material(parts[role][0], mats['detail'])

    # ---- join: head skin + face parts -> 'head';  hair + hat -> 'hair'
    def join(dst, others):
        others = [o for o in others if o is not None]
        if not others:
            return dst
        for o in [dst] + others:
            if o.data.uv_layers.active:
                o.data.uv_layers.active.name = 'UVMap'
        bpy.ops.object.select_all(action='DESELECT')
        for o in others:
            o.select_set(True)
        dst.select_set(True)
        bpy.context.view_layer.objects.active = dst
        bpy.ops.object.join()
        return dst
    head = join(head, [parts[r][0] for r in ('eyes', 'teeth', 'tongue', 'eyebrows', 'eyelashes')])
    hair = None
    if 'hair' in parts or 'hat' in parts:
        hs = [parts[r][0] for r in ('hair', 'hat') if r in parts]
        hair = join(hs[0], hs[1:])
        hair.name = 'hair'
    meshes = [bm, head] + ([hair] if hair else []) + [parts[r][0] for r in ('top', 'bottom', 'shoes')]
    for o in meshes:
        for sl in o.material_slots:
            pass
        for p in o.data.polygons:
            p.use_smooth = True

    # ---- skeleton: rename to the shared names, real-world scale, clean weights
    for b in rig.data.bones:
        if b.name.startswith('mixamorig:'):
            b.name = b.name[len('mixamorig:'):]
    rig.name = name
    rig.data.name = name + '_skeleton'
    for o in meshes:
        for g in o.vertex_groups:
            if g.name.startswith('mixamorig:'):
                g.name = g.name[len('mixamorig:'):]
    allco = np.concatenate([coords(o) for o in (bm, head)])
    s = spec['height'] / (allco[:, 2].max() - min(coords(o)[:, 2].min() for o in meshes))
    S = Matrix.Scale(s, 4)
    for o in meshes:
        o.data.transform(o.matrix_world, shape_keys=True)
        o.matrix_world = Matrix.Identity(4)
        o.data.transform(S, shape_keys=True)
        o.data.update()
    rig.data.transform(S)
    rig.matrix_world = Matrix.Identity(4)
    for o in meshes:
        o.parent = rig
        o.matrix_parent_inverse = Matrix.Identity(4)
        clean_weights(o, rig)
    zmin = min(coords(o)[:, 2].min() for o in meshes)
    lf = rig.data.bones['LeftFoot'].head_local
    rf = rig.data.bones['RightFoot'].head_local
    T = Matrix.Translation(Vector((-(lf.x + rf.x) / 2, 0.0, -zmin)))
    for o in meshes:
        o.data.transform(T, shape_keys=True)
        o.data.update()
    rig.data.transform(T)
    bpy.context.view_layer.update()
    for k in list(lm.keys()):
        lm[k] = np.array(T @ (S @ Vector(lm[k])))

    total = sum(tri_count(o) for o in meshes)
    for o in meshes:
        log('  %-8s verts %6d tris %6d  keys %d' % (o.name, len(o.data.vertices), tri_count(o),
                                                    len(o.data.shape_keys.key_blocks) - 1 if o.data.shape_keys else 0))
    hmax = max(coords(o)[:, 2].max() for o in (bm, head))
    log(name, 'total tris', total, 'height %.3f' % hmax, 'materials', len(set(sl.material.name for o in meshes for sl in o.material_slots)))

    os.makedirs(os.path.join(C.WORK, 'chars'), exist_ok=True)
    export_skeleton_json(rig, meshes, head, lm, os.path.join(C.WORK, 'chars', name + '_skeleton.json'))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(C.WORK, 'chars', name + '.blend'))
    log(name, 'done in %.1fs' % (time.time() - t0))


def stripes_texture(obj, opts, dst, size, base):
    """Horizontal stripes (in world height) rasterised into the garment's UV space."""
    import cv2
    me = obj.data
    co = coords(obj)
    uv = uv_array(obj)
    cols = np.array(opts['stripes'], np.float32)
    h = opts.get('stripe_h', 0.04)
    img = np.zeros((size, size, 3), np.float32)
    img[:] = cols[0]
    for p in me.polygons:
        z = np.mean([co[v][2] for v in p.vertices])
        c = cols[int(math.floor(z / h)) % len(cols)]
        pts = uv[p.loop_start:p.loop_start + p.loop_total].copy()
        pts[:, 1] = 1.0 - pts[:, 1]
        cv2.fillConvexPoly(img, np.round(pts * size).astype(np.int32), (float(c[0]), float(c[1]), float(c[2])))
    img = cv2.dilate(img, np.ones((5, 5), np.uint8))
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    if base:
        a = load_rgba(base, size)
        lum = a[..., :3].mean(axis=2, keepdims=True)
        m = float(np.median(lum))
        img = img * np.clip(0.55 + 0.45 * lum / max(m, 1e-3), 0.6, 1.15)
    rng = np.random.default_rng(5)
    img = img * (1 + rng.normal(0, 0.03, (size, size, 1)).astype(np.float32))
    return save_png(np.dstack([img, np.ones((size, size), np.float32)]), dst)


def paint_skin(bm, rgb, paint, lm, lips_idx, co):
    """Darken stubble / buzz-cut / moustache regions of the skin texture. Regions are defined geometrically
    on the head (Blender space: x left, -y front, z up) and rasterised through the body UVs."""
    if not paint or not (paint.get('stubble') or paint.get('buzz') or paint.get('moustache')):
        return rgb
    import cv2
    me = bm.data
    size = rgb.shape[0]
    eye = (lm['eye_l'] + lm['eye_r']) / 2
    lipc = co[lips_idx].mean(axis=0)
    lip_top = co[lips_idx][:, 2].max(); lip_bot = co[lips_idx][:, 2].min()
    lip_w = co[lips_idx][:, 0].max()
    head_top = co[group_indices(bm, 'body')][:, 2].max()
    hc = np.array([0.0, eye[1] + 0.085, eye[2]])          # approx. centre of the skull
    lipset = set(lips_idx.tolist())
    nf = len(me.polygons)
    w_st = np.zeros(nf, np.float32); w_bz = np.zeros(nf, np.float32); w_mo = np.zeros(nf, np.float32)
    for p in me.polygons:
        c = np.mean([co[v] for v in p.vertices], axis=0)
        if c[2] < eye[2] - 0.20 or c[2] > head_top + 0.01:
            continue
        if any(v in lipset for v in p.vertices):
            continue
        x, y, z = abs(c[0]), c[1], c[2]
        front = (hc[1] - y)                      # >0 towards the face
        # --- buzz cut: above a hairline plane running from the forehead to the nape
        zf = eye[2] + 0.062                      # hairline above the brow at the front
        zn = eye[2] - 0.055                      # nape at the back
        t = np.clip((front + 0.09) / 0.18, 0, 1)             # 0 at the back .. 1 at the front
        hairline = zn + (zf - zn) * t ** 1.6
        side = np.clip((x - 0.045) / 0.03, 0, 1)             # temples: hairline comes down in front of the ear
        hairline -= side * np.clip((front - 0.0) / 0.05, 0, 1) * 0.0
        if z > hairline and not (front > 0.055 and z < eye[2] + 0.075 and x < 0.06):
            w_bz[p.index] = min(1.0, (z - hairline) / 0.012)
        # --- stubble: jaw, chin, upper lip, upper neck (upper edge rises from the mouth corner to the ear lobe)
        upper = lip_top + 0.014 + np.clip((x - lip_w) / 0.05, 0, 1) * 0.034
        lower = lip_bot - 0.085
        if lower < z < upper and front > 0.005:
            wv = 1.0
            if z > lip_top - 0.004 and x < lip_w + 0.004 and front > 0.07 and z > lip_top + 0.016:
                wv = 0.0
            w_st[p.index] = wv * np.clip((z - lower) / 0.04, 0, 1) * np.clip((upper - z) / 0.012, 0, 1)
        # --- moustache
        if lip_top - 0.002 < z < lip_top + 0.017 and x < lip_w + 0.012 and front > 0.075:
            w_mo[p.index] = 1.0
    hair_col = np.array(paint.get('hair_color', (0.08, 0.07, 0.06)), np.float32)
    rng = np.random.default_rng(11)
    speck = rng.random((size, size)).astype(np.float32)
    speck = cv2.GaussianBlur(speck, (3, 3), 0.6)
    speck = np.clip((speck - 0.35) * 3.0, 0, 1)
    for wts, amount, blur, grain in ((w_bz, paint.get('buzz', 0), 9, 0.3), (w_st, paint.get('stubble', 0), 13, 0.3),
                                     (w_mo, paint.get('moustache', 0), 4, 0.25)):
        if amount <= 0:
            continue
        m = paint_face_weights(bm, wts, size, blur)
        m = (np.clip(m, 0, 1) * amount * (1 - grain + grain * speck))[..., None]
        shade = rgb * 0.42 + hair_col * 0.30
        rgb = rgb * (1 - m) + shade * m
    return rgb


def export_skeleton_json(rig, meshes, head, lm, path):
    """Rest pose in Blender armature space (Z up, character faces -Y) + surface landmarks."""
    bones = {}
    for b in rig.data.bones:
        bones[b.name] = dict(parent=b.parent.name if b.parent else None,
                             head=list(b.head_local), tail=list(b.tail_local),
                             matrix=[list(r) for r in b.matrix_local.to_3x3()],
                             length=b.length)
    allco = np.concatenate([coords(o) for o in meshes])
    hco = coords(head)
    B = rig.data.bones
    land = {k: [float(x) for x in v] for k, v in lm.items()}
    eye = (np.array(land['eye_l']) + np.array(land['eye_r'])) / 2

    def front_at(z, halfw=0.03, band=0.02):
        m = (np.abs(allco[:, 2] - z) < band) & (np.abs(allco[:, 0]) < halfw)
        return [0.0, float(allco[m][:, 1].min()), float(z)] if m.any() else [0.0, -0.1, float(z)]

    def side_at(z, band=0.025, ymin=-0.2, ymax=0.2):
        m = (np.abs(allco[:, 2] - z) < band) & (allco[:, 1] > ymin) & (allco[:, 1] < ymax) & (np.abs(allco[:, 0]) < 0.30)
        return float(allco[m][:, 0].max()) if m.any() else 0.18
    land['head_top'] = [0.0, float(hco[hco[:, 2] > hco[:, 2].max() - 0.003][:, 1].mean()), float(allco[:, 2].max())]
    nose = hco[np.argmin(hco[:, 1] + 50 * np.abs(hco[:, 0]) + 5 * np.abs(hco[:, 2] - (eye[2] - 0.045)))]
    land['nose'] = [0.0, float(nose[1]), float(nose[2])]
    mz = eye[2] - 0.072
    land['mouth'] = front_at(mz, 0.012, 0.008)
    land['chin'] = front_at(eye[2] - 0.118, 0.012, 0.01)
    earm = (np.abs(hco[:, 2] - (eye[2] - 0.012)) < 0.02) & (hco[:, 1] > eye[1] + 0.06)
    ex = float(np.abs(hco[earm][:, 0]).max()) if earm.any() else 0.075
    ey = float(hco[earm][np.argmax(np.abs(hco[earm][:, 0]))][1]) if earm.any() else eye[1] + 0.09
    land['ear_l'] = [ex, ey, float(eye[2] - 0.012)]
    land['ear_r'] = [-ex, ey, float(eye[2] - 0.012)]
    land['belly'] = front_at(B['Spine'].head_local.z)
    land['chest'] = front_at((B['Spine2'].head_local.z + B['Spine2'].tail_local.z) / 2)
    land['sternum'] = front_at(B['Spine2'].tail_local.z - 0.05)
    hz = B['Hips'].head_local.z
    land['hip_side'] = [side_at(hz + 0.03, ymin=-0.12, ymax=0.12), float(B['Hips'].head_local.y), float(hz + 0.03)]
    land['waist_side'] = [side_at(B['Spine'].head_local.z + 0.03, ymin=-0.12, ymax=0.12), float(B['Spine'].head_local.y), float(B['Spine'].head_local.z + 0.03)]
    kz = B['LeftLeg'].head_local
    m = (np.abs(allco[:, 2] - kz.z) < 0.02) & (np.abs(allco[:, 0] - kz.x) < 0.04)
    land['knee_l_front'] = [float(kz.x), float(allco[m][:, 1].min()) if m.any() else float(kz.y - 0.06), float(kz.z)]
    tz = (B['LeftUpLeg'].head_local.z + kz.z) / 2
    m = (np.abs(allco[:, 2] - tz) < 0.02) & (np.abs(allco[:, 0] - (B['LeftUpLeg'].head_local.x + kz.x) / 2) < 0.04)
    land['thigh_l_front'] = [float((B['LeftUpLeg'].head_local.x + kz.x) / 2), float(allco[m][:, 1].min()) if m.any() else -0.08, float(tz)]
    info = dict(bones=bones, order=[b.name for b in rig.data.bones],
                height=float(allco[:, 2].max()),
                hips_height=float(rig.data.bones['Hips'].head_local.z),
                landmarks=land)
    C.save_json(path, info, indent=1)


def main():
    global D, MPFB_DATA
    names = [a for a in sys.argv[1:] if not a.startswith('-')] or list(SPECS.keys())
    D = C.ensure_mpfb()
    MPFB_DATA = os.path.join(bpy.utils.user_resource('EXTENSIONS'), 'user_default', 'mpfb', 'data')
    for n in names:
        build(n)


if __name__ == '__main__':
    main()
