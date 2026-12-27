#!/usr/bin/env python3
"""Stage 03: build the rigged characters with MPFB2 (MakeHuman for Blender), headless.

  python3 03_characters.py [chamo goleo gian yo]

Per character it writes
  work/chars/<name>.blend           final cleaned character (meshes + armature, shared bone names)
  work/chars/<name>_skeleton.json   rest pose of the skeleton + body landmarks (used by the animation stages)
  work/tex/<name>/*.png             processed textures referenced by the .blend

Objects in the .blend (all skinned to the armature <name>):
  body    skin below the neck (faces hidden by clothes removed)
  head    skin of head + neck, eyes, teeth, tongue, eyebrows, eyelashes; carries the 12 face morphs
  hair    hair cards or cap (detail atlas material), optional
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
import chapi_skin as SK

D = None  # MPFB user data dir (set in main)
MPFB_DATA = None

MORPH_NAMES = ['blinkL', 'blinkR', 'browUp', 'browDown', 'squint', 'smile', 'smirkL', 'mouthOpen', 'mouthWide', 'mouthO', 'frown', 'grit']

# Neutral face baked into the base mesh (ARKit face units): awake eyes, slightly set brow.
EYE_WIDE = 0.38
BROW_SET = 0.26
ATTITUDE = {'eyeWideLeft': EYE_WIDE, 'eyeWideRight': EYE_WIDE, 'browDownLeft': BROW_SET, 'browDownRight': BROW_SET,
            'mouthSmileLeft': 0.10, 'mouthSmileRight': 0.07, 'mouthPressLeft': 0.10, 'mouthPressRight': 0.10}

# The 12 runtime morph targets as combinations of ARKit face units
MORPHS = {
    'blinkL': {'eyeBlinkLeft': 1.0, 'eyeWideLeft': -EYE_WIDE},
    'blinkR': {'eyeBlinkRight': 1.0, 'eyeWideRight': -EYE_WIDE},
    'browUp': {'browInnerUp': 0.85, 'browOuterUpLeft': 1.0, 'browOuterUpRight': 1.0, 'eyeWideLeft': 0.3, 'eyeWideRight': 0.3,
               'browDownLeft': -BROW_SET, 'browDownRight': -BROW_SET},
    'browDown': {'browDownLeft': 1.0 - BROW_SET, 'browDownRight': 1.0 - BROW_SET, 'noseSneerLeft': 0.25, 'noseSneerRight': 0.25},
    'squint': {'eyeSquintLeft': 0.45, 'eyeSquintRight': 0.45, 'cheekSquintLeft': 0.6, 'cheekSquintRight': 0.6,
               'eyeWideLeft': -0.2, 'eyeWideRight': -0.2},
    'smile': {'mouthSmileLeft': 1.0, 'mouthSmileRight': 1.0, 'cheekSquintLeft': 0.55, 'cheekSquintRight': 0.55,
              'mouthUpperUpLeft': 0.32, 'mouthUpperUpRight': 0.32, 'mouthDimpleLeft': 0.25, 'mouthDimpleRight': 0.25,
              'jawOpen': 0.07, 'eyeSquintLeft': 0.18, 'eyeSquintRight': 0.18},
    'smirkL': {'mouthSmileLeft': 0.95, 'mouthDimpleLeft': 0.35, 'mouthLeft': 0.25, 'cheekSquintLeft': 0.4,
               'mouthUpperUpLeft': 0.2, 'mouthPressRight': 0.2},
    'mouthOpen': {'jawOpen': 0.55, 'mouthUpperUpLeft': 0.85, 'mouthUpperUpRight': 0.85},
    'mouthWide': {'jawOpen': 0.9, 'mouthStretchLeft': 0.4, 'mouthStretchRight': 0.4, 'mouthUpperUpLeft': 0.62, 'mouthUpperUpRight': 0.62,
                  'mouthLowerDownLeft': 0.45, 'mouthLowerDownRight': 0.45, 'mouthSmileLeft': 0.25, 'mouthSmileRight': 0.25},
    'mouthO': {'mouthFunnel': 0.75, 'mouthPucker': 0.55, 'jawOpen': 0.2},
    'frown': {'mouthFrownLeft': 0.95, 'mouthFrownRight': 0.95, 'mouthShrugLower': 0.4, 'browInnerUp': 0.3},
    'grit': {'jawOpen': 0.04, 'mouthStretchLeft': 0.7, 'mouthStretchRight': 0.7, 'mouthUpperUpLeft': 0.85, 'mouthUpperUpRight': 0.85,
             'mouthLowerDownLeft': 0.9, 'mouthLowerDownRight': 0.9, 'noseSneerLeft': 0.4, 'noseSneerRight': 0.4,
             'cheekSquintLeft': 0.25, 'cheekSquintRight': 0.25},
}
# combinations that must stay clean (lids never pass the eyeball); the correction goes on the last morph
COMBOS = [('browDown', 'squint'), ('smile', 'squint'), ('blinkL', 'squint'), ('blinkR', 'squint'),
          ('grit', 'browDown', 'squint'), ('squint', 'blinkL'), ('squint', 'blinkR'), ('smile', 'blinkL'), ('smile', 'blinkR')]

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
        macro=dict(gender=1.0, age=0.52, muscle=0.66, weight=0.55, proportions=0.62, height=0.55,
                   race=dict(asian=0.14, caucasian=0.66, african=0.20)),
        details={'head/head-oval': 0.35, 'chin/chin-prominent-incr': 0.3, 'chin/chin-width-incr': 0.2, 'nose/nose-hump-incr': 0.25,
                 'nose/nose-scale-horiz-incr': 0.15, 'cheek/l-cheek-bones-incr': 0.3, 'cheek/r-cheek-bones-incr': 0.3,
                 'mouth/mouth-scale-horiz-incr': 0.2, 'forehead/forehead-scale-vert-decr': 0.3},
        skin='skins/toigo_light_skin_male_bronze/toigo_light_skin_male_bronze.mhmat',
        skin_rgb=(172, 122, 92),
        paint=dict(scalp=0.92, hairline_drop=0.016, fade=0.25, stubble=0.40, stubble_hairs=0.16, moustache=0.0, hair_color=(0.075, 0.06, 0.05),
                   brows=dict(thick=0.0040, straight=0.35, tilt=0.003, lift=0.0025, density=0.9)),
        iris=(0.20, 0.115, 0.06),
        eyebrows=('eyebrows/eyebrow009/eyebrow009.mhclo', dict(tint=(0.42, 0.36, 0.33))),
        hair=None,
        hat=(CL + 'toigo_maga_hat/toigo_maga_hat.mhclo', dict(flat=(0.11, 0.19, 0.40), decimate=1500, backwards=True)),
        clothes=[
            (CL + 'drednicolson_short-tail_camo_tee/drednicolson_short-tail_camo_tee.mhclo',
             dict(slot='top', flat=(0.60, 0.61, 0.64), heather=0.06, lengthen=True)),
            (CL + 'mindfront_male_swimming_trunks_01/mindfront_male_swimming_trunks_01.mhclo',
             dict(slot='bottom', recolor=(0.085, 0.105, 0.19), detail=0.5)),
            (CL + 'elvs_male_flip_flop_sandals1/elvs_male_flip_flop_sandals1.mhclo',
             dict(slot='shoes', recolor=(0.10, 0.10, 0.11), detail=0.5, decimate=2400, keep_feet=True)),
        ],
    ),
    'goleo': dict(
        height=1.70,
        macro=dict(gender=1.0, age=0.55, muscle=0.70, weight=0.92, proportions=0.40, height=0.42,
                   race=dict(asian=0.20, caucasian=0.34, african=0.46)),
        details={'head/head-round': 0.55, 'head/head-fat-incr': 0.45, 'neck/neck-scale-horiz-incr': 0.6, 'neck/neck-double-incr': 0.2,
                 'nose/nose-width2-incr': 0.5, 'nose/nose-nostrils-width-incr': 0.45, 'nose/nose-scale-vert-decr': 0.2,
                 'mouth/mouth-lowerlip-volume-incr': 0.4, 'mouth/mouth-upperlip-volume-incr': 0.3,
                 'cheek/l-cheek-volume-incr': 0.5, 'cheek/r-cheek-volume-incr': 0.5, 'chin/chin-width-incr': 0.45,
                 'stomach/stomach-pregnant-incr': 0.20, 'torso/torso-scale-depth-incr': 0.3, 'torso/torso-scale-horiz-incr': 0.3,
                 'torso/torso-muscle-pectoral-incr': 0.3},
        skin='skins/young_african_male/young_african_male.mhmat',
        skin_rgb=(122, 82, 58),
        paint=dict(scalp=0.80, hairline_drop=0.012, fade=0.65, stubble=0.30, moustache=0.5, hair_color=(0.04, 0.035, 0.03)),
        iris=(0.14, 0.08, 0.045),
        eyebrows=('eyebrows/mindfront_eyebrows_06/mindfront_eyebrows_06.mhclo', dict(tint=(0.6, 0.55, 0.5))),
        hair=None,
        clothes=[
            (CL + 'drednicolson_short-tail_camo_tee/drednicolson_short-tail_camo_tee.mhclo',
             dict(slot='top', stripes=[(0.74, 0.09, 0.08), (0.74, 0.09, 0.08), (0.90, 0.87, 0.80), (0.10, 0.13, 0.30)], stripe_h=0.035, lengthen=True)),
            (CL + 'elvs_male_swim_shorts1/elvs_male_swim_shorts1.mhclo',
             dict(slot='bottom', recolor=(0.36, 0.33, 0.25), detail=0.35)),
            (CL + 'punkduck_comfortable_sneakers/punkduck_comfortable_sneakers.mhclo',
             dict(slot='shoes', relight=((0.86, 0.85, 0.82), 0.35))),
        ],
    ),
    'gian': dict(
        height=1.88,
        macro=dict(gender=1.0, age=0.47, muscle=0.46, weight=0.30, proportions=0.74, height=0.72,
                   race=dict(asian=0.10, caucasian=0.62, african=0.28)),
        details={'head/head-rectangular': 0.4, 'head/head-scale-horiz-decr': 0.2, 'chin/chin-triangle': 0.3, 'nose/nose-scale-vert-incr': 0.3,
                 'nose/nose-point-up': 0.2, 'nose/nose-width2-decr': 0.3, 'cheek/l-cheek-bones-incr': 0.4, 'cheek/r-cheek-bones-incr': 0.4,
                 'cheek/l-cheek-volume-decr': 0.4, 'cheek/r-cheek-volume-decr': 0.4, 'mouth/mouth-scale-horiz-decr': 0.15,
                 'neck/neck-scale-vert-incr': 0.3, 'ears/l-ear-wing-incr': 0.25, 'ears/r-ear-wing-incr': 0.25},
        skin='skins/young_caucasian_male/young_caucasian_male.mhmat',
        skin_rgb=(148, 102, 74),
        paint=dict(scalp=0.75, hairline_drop=0.012, fade=0.35, stubble=0.14, moustache=0.0, hair_color=(0.05, 0.04, 0.035)),
        iris=(0.26, 0.16, 0.07),
        eyebrows=('eyebrows/mindfront_eyebrows_10/mindfront_eyebrows_10.mhclo', dict(tint=(0.6, 0.55, 0.5))),
        hair=('hair/culturalibre_hair_06/culturalibre_hair_06.mhclo', dict(recolor=(0.055, 0.047, 0.042), detail=0.9, decimate=3000)),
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
# 'yo': the likeness character (local only, never committed): same build as chamo with the face of the
# reference footage (see 03b_likeness.py), short hair, sneakers.
SPECS['yo'] = dict(SPECS['chamo'])
SPECS['yo'].update(
    height=1.80,
    macro=dict(gender=1.0, age=0.56, muscle=0.64, weight=0.56, proportions=0.60, height=0.58,
               race=dict(asian=0.08, caucasian=0.84, african=0.08)),
    details={'head/head-oval': 0.30, 'chin/chin-width-incr': 0.25, 'forehead/forehead-scale-vert-incr': 0.2, 'neck/neck-scale-horiz-incr': 0.85, 'neck/neck-scale-depth-incr': 0.35},
    hat=None, hair_lift=0.012,
    attitude={'eyeWideLeft': 0.52, 'eyeWideRight': 0.52, 'mouthSmileLeft': 0.2, 'mouthSmileRight': 0.17},
    hair=('hair/short01/short01.mhclo', dict(recolor=(0.07, 0.06, 0.055), detail=0.85)),
    paint=dict(scalp=1.0, hairline_drop=0.008, fade=0.12, stubble=0.0, moustache=0.0, hair_color=(0.075, 0.06, 0.05)),
    clothes=[
        (CL + 'drednicolson_short-tail_camo_tee/drednicolson_short-tail_camo_tee.mhclo',
         dict(slot='top', flat=(0.50, 0.51, 0.53), heather=0.075, lengthen=True)),
        (CL + 'mindfront_male_swimming_trunks_01/mindfront_male_swimming_trunks_01.mhclo',
         dict(slot='bottom', recolor=(0.06, 0.07, 0.10), detail=0.5)),
        (CL + 'punkduck_comfortable_sneakers/punkduck_comfortable_sneakers.mhclo',
         dict(slot='shoes', relight=((0.80, 0.80, 0.78), 0.4))),
    ],
)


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
        # melange yarn: fine light/dark fibres, slightly longer along the knit rows
        import cv2
        rng = np.random.default_rng(3)
        h, w = rgb.shape[:2]
        n1 = rng.normal(0, 1, (h, w)).astype(np.float32)
        n2 = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=2.2, sigmaY=0.6) * 2.0
        n3 = cv2.resize(rng.normal(0, 1, (h // 16, w // 16)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * 0.10
        noise = (0.55 * n1 + 0.75 * n2 + n3)[..., None] * opts['heather']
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
        for gi in [ge.group for ge in v.groups]:
            gidx[gi].remove([v.index])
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
# overrides / additions to the helpers above
# --------------------------------------------------------------------------------------
def make_material(name, base=None, normal=None, orm=None, alpha_clip=False, rough=0.8, color=(0.8, 0.8, 0.8), double_sided=False):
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
            mt = nt.nodes.new('ShaderNodeMath')      # alpha > 0.4  ->  glTF alphaMode MASK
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
    if orm:
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(orm, check_existing=True)
        t.image.colorspace_settings.name = 'Non-Color'
        t.location = (-760, 20)
        sp = nt.nodes.new('ShaderNodeSeparateColor')
        sp.location = (-460, 20)
        nt.links.new(t.outputs['Color'], sp.inputs[0])
        nt.links.new(sp.outputs[1], b.inputs['Roughness'])
        nt.links.new(sp.outputs[2], b.inputs['Metallic'])
    if normal:
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(normal, check_existing=True)
        t.image.colorspace_settings.name = 'Non-Color'
        t.location = (-760, -260)
        nm = nt.nodes.new('ShaderNodeNormalMap')
        nm.location = (-300, -260)
        nm.inputs['Strength'].default_value = 0.8
        nt.links.new(t.outputs['Color'], nm.inputs['Color'])
        nt.links.new(nm.outputs['Normal'], b.inputs['Normal'])
    m.use_backface_culling = not double_sided
    return m


def body_regions(obj):
    """Per-vertex body region from the dominant bone: 0 torso/head, 1/2 left/right arm, 3/4 left/right leg."""
    names = [g.name.replace('mixamorig:', '') for g in obj.vertex_groups]

    def reg(n):
        arm = ('Arm' in n or 'Hand' in n)
        leg = ('Leg' in n or 'Foot' in n or 'Toe' in n)
        if n.startswith('Left'):
            return 1 if arm else 3 if leg else 0
        if n.startswith('Right'):
            return 2 if arm else 4 if leg else 0
        return 0
    out = np.zeros(len(obj.data.vertices), int)
    for v in obj.data.vertices:
        best = None
        for g in v.groups:
            if best is None or g.weight > best.weight:
                best = g
        out[v.index] = reg(names[best.group]) if best is not None else 0
    return out


def hide_under(target, covers, max_dist=0.07, span=0.02, inset=-0.0015, min_island=40, delete=True):
    """Delete the part of `target` that lies under the `covers`, keeping a strip of it under every cloth edge.
    covers: [(mesh, keep, keep_limb, push, push_limb)]: `keep` = width (m, measured along the surface) of the
    strip kept below the cloth edge on the torso, `keep_limb` inside sleeves and leg openings; the strip is
    pushed inwards, from 0 at the edge to `push` at `span` and deeper, so it stays under the cloth when the
    body bends.  A limb is only ever hidden by cloth of the same limb (a sleeve), never by the cloth of the
    torso next to it.  Stores the depth below the edge in the vertex attribute chapi_cov (depth + 1, 0 = bare)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra, connected_components
    me = target.data
    co = coords(target)
    nrm = vnormals(target)
    nv = len(co)
    treg = body_regions(target)
    trees = []
    for c, keep, keep_limb, push, push_limb in covers:
        creg = body_regions(c)
        freg = np.array([creg[p.vertices[0]] for p in c.data.polygons], int)
        trees.append((BVHTree.FromPolygons([v.co[:] for v in c.data.vertices], [p.vertices[:] for p in c.data.polygons]), freg))
    covered = np.zeros(nv, bool)
    which = np.zeros(nv, int)
    for i in range(nv):
        n = Vector(nrm[i])
        o = Vector(co[i]) - n * inset
        r = treg[i]
        for ci, (t, freg) in enumerate(trees):
            loc, hn, idx, dist = t.ray_cast(o, n, max_dist + max(inset, 0))
            if loc is None or abs(hn.dot(n)) < 0.2:
                continue
            fr = freg[idx]
            if (r == 0) or (fr == r) or (r in (3, 4) and fr == 0):
                covered[i] = True; which[i] = ci
                break
    edges = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get('vertices', edges)
    edges = edges.reshape(-1, 2)
    elen = np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1)
    # clean the mask: small islands are ray-cast accidents
    for val in (True, False):
        m = covered == val
        ok = m[edges[:, 0]] & m[edges[:, 1]]
        g = coo_matrix((np.ones(int(ok.sum())), (edges[ok, 0], edges[ok, 1])), shape=(nv, nv))
        ncomp, lab = connected_components(g, directed=False)
        size = np.bincount(lab, minlength=ncomp)
        small = m & (size[lab] < min_island)
        if val:
            covered[small] = False
        else:
            covered[small] = True
            # their cover: the one of a covered neighbour
            for _ in range(8):
                for e0, e1 in ((0, 1), (1, 0)):
                    src = covered[edges[:, e0]] & ~small[edges[:, e0]]
                    which[edges[src, e1]] = np.where(small[edges[src, e1]], which[edges[src, e0]], which[edges[src, e1]])
    bare = np.nonzero(~covered)[0]
    g = coo_matrix((np.r_[elen, elen], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(nv, nv)).tocsr()
    depth = dijkstra(g, indices=bare, min_only=True) if len(bare) else np.full(nv, 1e3)
    depth[~np.isfinite(depth)] = 1e3
    limb = treg > 0
    keep = np.array([c[1] for c in covers])[which]; keep_l = np.array([c[2] for c in covers])[which]
    push = np.array([c[3] for c in covers])[which]; push_l = np.array([c[4] for c in covers])[which]
    keep = np.where(limb, keep_l, keep); push = np.where(limb, push_l, push)
    t = np.clip(depth / span, 0, 1)
    amount = np.where(covered, push * t * t * (3 - 2 * t), 0.0)
    set_coords(target, co - nrm * amount[:, None])
    att = me.attributes.get('chapi_cov') or me.attributes.new('chapi_cov', 'FLOAT', 'POINT')
    att.data.foreach_set('value', np.where(covered, depth + 1.0, 0.0).astype(np.float32))
    nf = 0
    if delete:
        deep = covered & (depth > keep)
        fmask = np.array([all(deep[v] for v in p.vertices) for p in me.polygons], bool)
        nf = int(fmask.sum())
        delete_faces(target, fmask)
    log('  hide_under %-7s covered verts %d, strip verts %d, faces removed %d' % (target.name, int(covered.sum()), int((covered & (depth <= keep)).sum()), nf))



def cap_lids(src_co, deltas, centers, radius, margin=0.0003):
    """Keep eyelid vertices outside the eyeball spheres along the whole 0..1 path of every morph and at the
    full value of the listed combinations."""
    near = np.zeros(len(src_co), bool)
    for c in centers:
        near |= np.linalg.norm(src_co - c, axis=1) < radius * 2.0
    idx = np.nonzero(near)[0]
    base = src_co[idx]
    # never ask for more clearance than the neutral face has
    lim = np.stack([np.minimum(np.linalg.norm(base - c, axis=1), radius + margin) for c in centers], axis=0)

    def push(p):
        """Correction (n,3) that moves points p out of the spheres."""
        out = np.zeros_like(p)
        for k, c in enumerate(centers):
            v = p - c
            d = np.linalg.norm(v, axis=1)
            m = d < lim[k] - 1e-6
            out[m] += v[m] / np.maximum(d[m, None], 1e-9) * (lim[k][m] - d[m])[:, None]
        return out
    stats = {}
    for n, d in deltas.items():
        tot = 0.0
        for _ in range(3):
            for t in (0.4, 0.7, 1.0):
                corr = push(base + t * d[idx])
                tot = max(tot, float(np.linalg.norm(corr, axis=1).max()) if len(idx) else 0.0)
                d[idx] += corr / t
        stats[n] = tot
    for combo in COMBOS:
        if not all(n in deltas for n in combo):
            continue
        tot = 0.0
        for _ in range(2):
            for t in (0.5, 1.0):
                corr = push(base + t * sum(deltas[n][idx] for n in combo))
                tot = max(tot, float(np.linalg.norm(corr, axis=1).max()) if len(idx) else 0.0)
                deltas[combo[-1]][idx] += corr / t
        stats['+'.join(combo)] = tot
    return stats


def weld(obj, dist=0.0002):
    """Merge the coincident vertices along the sewing seams of a garment (the UV seams stay): one set of
    skin weights per position, so a seam can never open when the body bends."""
    b = bmesh.new()
    b.from_mesh(obj.data)
    n0 = len(b.verts)
    bmesh.ops.remove_doubles(b, verts=b.verts, dist=dist)
    b.to_mesh(obj.data)
    b.free()
    obj.data.update()
    if len(obj.data.vertices) != n0:
        log('  weld %s: %d -> %d verts' % (obj.name, n0, len(obj.data.vertices)))


def smooth_weights(obj, iters=3, lam=0.5):
    """Relax the skin weights of a garment over its own surface: the cloth then bends over a wider band
    than the skin under it (armhole, waist) instead of folding along one row of faces."""
    me = obj.data
    names = [g.name for g in obj.vertex_groups]
    nv = len(me.vertices)
    W = np.zeros((nv, len(names)))
    for v in me.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    ed = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get('vertices', ed)
    ed = ed.reshape(-1, 2)
    cnt = np.zeros(nv)
    np.add.at(cnt, ed[:, 0], 1); np.add.at(cnt, ed[:, 1], 1)
    for _ in range(iters):
        acc = np.zeros_like(W)
        np.add.at(acc, ed[:, 0], W[ed[:, 1]]); np.add.at(acc, ed[:, 1], W[ed[:, 0]])
        W = (1 - lam) * W + lam * acc / np.maximum(cnt, 1)[:, None]
    for gi, g in enumerate(obj.vertex_groups):
        g.remove(list(range(nv)))
        for i in np.nonzero(W[:, gi] > 1e-3)[0]:
            g.add([int(i)], float(W[i, gi]), 'REPLACE')


def surface_weights(body, pts):
    """Skin weights of the body surface at the points nearest to pts: [{group name: weight}]."""
    from mathutils.interpolate import poly_3d_calc
    me = body.data
    names = [g.name for g in body.vertex_groups]
    W = np.zeros((len(me.vertices), len(names)))
    for v in me.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    tree = BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons])
    out = []
    for p in pts:
        loc, n, idx, d = tree.find_nearest(Vector(p))
        vs = list(me.polygons[idx].vertices)
        bw = poly_3d_calc([me.vertices[v].co for v in vs], loc)
        w = sum(b * W[v] for b, v in zip(bw, vs))
        out.append({names[k]: float(w[k]) for k in np.nonzero(w > 1e-4)[0]})
    return out


def lengthen_top(top, body, under, rig, band=0.24, clear=0.008):
    """Lower the hem of a short shirt to the hip joint: the lower band is stretched downwards, kept clear
    of the body and of the garments under it, and takes its skin weights from the body surface below."""
    co = coords(top)
    z_hem = float(co[:, 2].min())
    z_goal = float(rig.data.bones['mixamorig:LeftUpLeg'].head_local.z) - 0.02
    drop = z_hem - z_goal
    if drop < 0.015:
        return
    u = np.clip((z_hem + band - co[:, 2]) / band, 0, 1)
    new = co.copy()
    new[:, 2] -= drop * u
    verts, polys, base = [], [], 0
    for o in [body] + list(under):
        c = coords(o)
        verts.append(c)
        polys += [tuple(base + v for v in p.vertices) for p in o.data.polygons]
        base += len(c)
    tree = BVHTree.FromPolygons([tuple(v) for v in np.concatenate(verts)], polys)
    moved = np.nonzero(u > 0)[0]
    ed = np.empty(len(top.data.edges) * 2, np.int64)
    top.data.edges.foreach_get('vertices', ed)
    ed = ed.reshape(-1, 2)
    for it in range(5):
        for i in moved:
            loc, n, idx, d = tree.find_nearest(Vector(new[i]))
            sd = (Vector(new[i]) - loc).dot(n)
            need = 0.003 + clear * u[i]
            if sd < need:
                q = loc + n * need
                new[i] = (q.x, q.y, new[i][2])
        if it < 4:      # relax sideways so the band hangs smoothly
            acc = np.zeros_like(new); cnt = np.zeros(len(new))
            np.add.at(acc, ed[:, 0], new[ed[:, 1]]); np.add.at(acc, ed[:, 1], new[ed[:, 0]])
            np.add.at(cnt, ed[:, 0], 1); np.add.at(cnt, ed[:, 1], 1)
            avg = acc / np.maximum(cnt, 1)[:, None]
            k = (0.5 * u)[:, None]
            new[:, :2] = new[:, :2] * (1 - k) + avg[:, :2] * k
    set_coords(top, new)
    sw = surface_weights(body, new[moved])
    groups = {g.name: g for g in top.vertex_groups}
    gname = {g.index: g.name for g in top.vertex_groups}
    for i, bw in zip(moved, sw):
        own = {gname[g.group]: g.weight for g in top.data.vertices[i].groups}
        mix = {}
        for k, w in own.items():
            mix[k] = mix.get(k, 0.0) + (1 - u[i]) * w
        for k, w in bw.items():
            mix[k] = mix.get(k, 0.0) + u[i] * w
        for g in top.vertex_groups:
            g.remove([int(i)])
        for k, w in mix.items():
            if w > 1e-4:
                (groups.get(k) or groups.setdefault(k, top.vertex_groups.new(name=k))).add([int(i)], w, 'REPLACE')
    log('  lengthen_top: hem lowered %.3f m (%d verts)' % (drop, len(moved)))


def trim_hair(hair, body, line, eye_mid, lift=0.0):
    """Front of a hair shell to a measured hairline: (|x|, z) stations, same space as the mesh.  Faces that
    reach under the line are removed (the painted scalp draws the hairline itself) and the front is swept up
    by 'lift' (extra distance from the skull at the rim, fading over 6 cm toward the crown)."""
    co = coords(hair)
    bco = coords(body)
    tree = BVHTree.FromPolygons([tuple(v) for v in bco], [p.vertices[:] for p in body.data.polygons])
    lx = np.array([q[0] for q in line]); lz = np.array([q[1] for q in line])
    x = np.abs(co[:, 0] - eye_mid[0]); front = (eye_mid[1] + 0.085) - co[:, 1]
    hl = np.interp(x, lx, lz) + 0.002          # the rim of the shell sits just inside the painted hair
    w = SK.sstep(front, 0.0, 0.03) * (1 - SK.sstep(x, lx[-1] - 0.004, lx[-1] + 0.012))
    below = (co[:, 2] < hl) & (w > 0.5)
    fdel = np.array([all(below[v] for v in p.vertices) for p in hair.data.polygons], bool)
    for i in np.nonzero(w > 0.02)[0]:
        p = Vector(co[i])
        q, n, _, d0 = tree.find_nearest(p)
        if q is None:
            continue
        out = (p - q).normalized() if d0 > 1e-5 else n
        if below[i]:
            # the rim: up to the line, at its old distance from the skull, so that the edge of the shell is a smooth curve
            t = Vector((p.x, p.y, hl[i]))
            q2, n2, _, _ = tree.find_nearest(t)
            if q2 is not None:
                o2 = (t - q2).normalized() if (t - q2).length > 1e-6 else n2
                p = q2 + o2 * max(d0, 0.002)
                out = o2
        rise = max(p.z - hl[i], 0.0)
        co[i] = np.array(p) + np.array(out) * lift * w[i] * float(np.exp(-rise / 0.06))
    set_coords(hair, co)
    if fdel.any():
        delete_faces(hair, fdel)
    log('  hair shell: %d faces under the hairline removed, front lifted %.0f mm' % (int(fdel.sum()), lift * 1000))


def fit_hat(hat, body, backwards):
    """Optionally turn the cap backwards (180 deg about the vertical axis of the skull) and keep it just
    outside the scalp."""
    co = coords(hat)
    bco = coords(body)
    top = bco[bco[:, 2] > bco[:, 2].max() - 0.10]
    cy = (top[:, 1].min() + top[:, 1].max()) / 2
    if backwards:
        co[:, 0] = -co[:, 0]
        co[:, 1] = 2 * cy - co[:, 1]
    tree = BVHTree.FromPolygons([v.co[:] for v in body.data.vertices], [p.vertices[:] for p in body.data.polygons])
    for _ in range(3):
        for i in range(len(co)):
            hit = tree.find_nearest(Vector(co[i]), 0.035)
            if hit[0] is None:
                continue
            loc, n, idx, dist = hit
            side = (Vector(co[i]) - loc).dot(n)
            if side < 0.004:
                co[i] = np.array(loc + n * 0.004)
            elif 0.009 < side < 0.022:
                co[i] = np.array(loc + n * (0.006 + (side - 0.009) * 0.5))
    set_coords(hat, co)


# --------------------------------------------------------------------------------------
def build(name, base_only=False):
    """base_only=True: the character before the likeness stage (no warp, no measured paint), saved to
    work/likeness/<name>_base.blend: 03b_likeness.py measures its face landmarks there."""
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService
    from bl_ext.user_default.mpfb.services.faceservice import FaceService
    spec = dict(SPECS[name])
    like_json = os.path.join(C.WORK, 'likeness', name + '.json')
    like_npz = os.path.join(C.WORK, 'likeness', name + '_warp.npz')
    if base_only:
        like_json = like_npz = os.path.join(C.WORK, 'likeness', '_none_')
    if os.path.exists(like_json):
        over = C.load_json(like_json)
        spec['paint'] = dict(spec['paint'], **over.get('paint', {}))
        for k in ('skin_rgb', 'iris', 'lip_rgb'):
            if k in over:
                spec[k] = over[k]
        spec['like'] = over
        if spec.get('hair') and spec['paint'].get('hair_color'):      # the shell in the measured hair colour
            spec['hair'] = (spec['hair'][0], dict(spec['hair'][1], recolor=tuple(spec['paint']['hair_color'])))
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    C.ensure_mpfb(); C.quiet_mpfb()
    texdir = os.path.join(C.WORK, 'tex', name + ('_base' if base_only else ''))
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
    att = dict(ATTITUDE, **spec.get('attitude', {}))          # a character may hold its neutral face differently
    morphs = {k: dict(v) for k, v in MORPHS.items()}
    morphs['blinkL']['eyeWideLeft'] = -att['eyeWideLeft']; morphs['blinkR']['eyeWideRight'] = -att['eyeWideRight']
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
        new_basis = basis + (combo(att) if role in face_roles else 0.0)
        activate(o)
        bpy.ops.object.shape_key_remove(all=True, apply_mix=False)
        set_coords(o, new_basis)
        if role in face_roles:
            morph_src[role] = (new_basis.copy(), {mn: combo(rec) for mn, rec in morphs.items()})

    # ---- landmarks (before helper geometry is removed)
    co_full = coords(bm)
    lm = {}
    for key, g in (('eye_l', 'joint-l-eye'), ('eye_r', 'joint-r-eye'), ('mouth_joint', 'joint-mouth'), ('head_joint', 'joint-head')):
        idx = group_indices(bm, g)
        if len(idx):
            lm[key] = co_full[idx].mean(axis=0)
    eco = coords(parts['eyes'][0])
    eye_c = {'Left': lm['eye_l'].copy(), 'Right': lm['eye_r'].copy()}
    # the eyeball is made 6% smaller: linear lid morphs travel along chords and would cut through it otherwise
    for sgn, key in ((1, 'Left'), (-1, 'Right')):
        mk = eco[:, 0] * sgn > 0
        eco[mk] = eye_c[key] + (eco[mk] - eye_c[key]) * 0.94
    set_coords(parts['eyes'][0], eco)
    eye_rad = float(np.mean([np.linalg.norm(eco[eco[:, 0] > 0] - eye_c['Left'], axis=1).mean(),
                             np.linalg.norm(eco[eco[:, 0] < 0] - eye_c['Right'], axis=1).mean()]))
    for role in ('body', 'eyelashes'):
        st = cap_lids(morph_src[role][0], morph_src[role][1], [eye_c['Left'], eye_c['Right']], eye_rad)
        if role == 'body':
            log('  lid cap (max correction, mm):', {k: round(v * 1000, 2) for k, v in st.items() if v > 5e-5})

    # ---- final scale is known now (needed by the likeness warp, applied in original MPFB space)
    body_idx_arr = group_indices(bm, 'body')
    allz = np.concatenate([co_full[body_idx_arr][:, 2]] + [coords(o)[:, 2] for r, o in objs.items() if r != 'body'])
    s_final = spec['height'] / (co_full[body_idx_arr][:, 2].max() - allz.min())
    if os.path.exists(like_npz):
        import chapi_like as LK
        W = LK.Warp.load(like_npz)
        W.eye_scale = float((spec.get('like', {}).get('metric') or {}).get('eye_scale', 1.0))
        mid = (lm['eye_l'] + lm['eye_r']) / 2

        def warp(co):
            return W((np.asarray(co, float) - mid) * s_final) / s_final
        lipv = co_full[group_indices(bm, 'lips')]
        lip_mid = 0.5 * (lipv[:, 2].max() + lipv[:, 2].min())
        d_up = warp(lipv[lipv[:, 2] > lip_mid]).mean(axis=0)       # teeth and tongue are rigid blocks that follow the lips
        d_lo = warp(lipv[lipv[:, 2] <= lip_mid]).mean(axis=0)
        for role, o in objs.items():
            if role in ('top', 'bottom', 'shoes'):
                continue
            co = coords(o)
            if role == 'eyes':
                for k in range(len(W.eyes)):
                    key = 'Left' if W.eyes[k][0] > 0 else 'Right'
                    d = W.eye_d[k] / s_final
                    sel = (co[:, 0] > 0) if key == 'Left' else (co[:, 0] <= 0)
                    co[sel] = eye_c[key] + (co[sel] - eye_c[key]) * W.eye_scale + d
                    eye_c[key] = eye_c[key] + d
            elif role in ('teeth', 'tongue'):
                dsp = np.tile(d_lo, (len(co), 1))
                if role == 'teeth':
                    fixed = np.linalg.norm(morph_src['teeth'][1]['mouthWide'], axis=1) < 1e-4       # the upper row
                    dsp[fixed] = d_up
                co = co + dsp
                morph_src[role] = (morph_src[role][0] + dsp, morph_src[role][1])
            else:
                dsp = warp(co)
                if role in morph_src:
                    # a morph target is a shape of the warped face: its deltas go through the same field
                    b0, dl = morph_src[role]
                    w0 = warp(b0)
                    nd = {}
                    for mn, d in dl.items():
                        idx = np.nonzero(np.abs(d).max(axis=1) > 1e-7)[0]
                        d2 = d.copy()
                        if len(idx):
                            d2[idx] = d[idx] + warp(b0[idx] + d[idx]) - w0[idx]
                        nd[mn] = d2
                    morph_src[role] = (b0 + w0, nd)
                co = co + dsp
            set_coords(o, co)
        lm['eye_l'], lm['eye_r'] = eye_c['Left'].copy(), eye_c['Right'].copy()
        eye_rad *= W.eye_scale
        co_full = coords(bm)
        log('  likeness warp applied (%d control points, eye size x%.3f)' % (len(W.src), W.eye_scale))
    lips = group_indices(bm, 'lips')

    # ---- skin texture: tone, variation, painted hair / stubble, inner mouth, roughness
    skin_src = find_image(bm.material_slots[0].material, 'Diffuse Texture')
    skin = load_rgba(skin_src, 2048)
    me = bm.data
    gw = np.zeros((len(me.vertices), 4), np.float32)
    for k, g in enumerate(('lips', 'scalp', 'ears')):
        gi = group_indices(bm, g)
        gw[gi, k] = 1.0
    body_set = set(body_idx_arr.tolist())
    polys = [(p.loop_start, p.loop_total) for p in me.polygons if all(v in body_set for v in p.vertices)]
    # inside of the mouth: vertices that see the back of the face when looking forward
    lz0, lz1 = co_full[lips][:, 2].min(), co_full[lips][:, 2].max()
    lyf, lxw = co_full[lips][:, 1].min(), co_full[lips][:, 0].max()
    ftree = BVHTree.FromPolygons([v.co[:] for v in me.vertices],
                                 [p.vertices[:] for p in me.polygons if all(v in body_set for v in p.vertices)])
    for i in body_idx_arr:
        c = co_full[i]
        if abs(c[0]) < lxw + 0.012 and lz0 - 0.035 < c[2] < lz1 + 0.012 and lyf + 0.003 < c[1] < lyf + 0.09 and gw[i, 0] < 0.5:
            hit = ftree.ray_cast(Vector(c) + Vector((0, -0.0012, 0)), Vector((0, -1, 0)), 0.07)
            if hit[0] is not None:
                gw[i, 3] = 1.0
    lv = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get('vertex_index', lv)
    PM, cov = SK.raster(uv_array(bm), lv, polys, np.concatenate([co_full.astype(np.float32), gw], axis=1), 1024)
    eye_mid = (lm['eye_l'] + lm['eye_r']) / 2
    hv = co_full[body_idx_arr]
    hv = hv[hv[:, 2] > eye_mid[2] - 0.2]
    nose_i = np.argmin(hv[:, 1] + 50 * np.abs(hv[:, 0]) + 5 * np.abs(hv[:, 2] - (eye_mid[2] - 0.045)))
    sc_idx = group_indices(bm, 'scalp')
    scv = co_full[sc_idx]
    fr = scv[(np.abs(scv[:, 0]) < 0.02) & (scv[:, 1] < eye_mid[1] + 0.085 - 0.05)]
    B = rig.data.bones
    kn = np.array(B['mixamorig:LeftLeg'].head_local); el = np.array(B['mixamorig:LeftForeArm'].head_local)
    info = dict(eye=np.array([abs(lm['eye_l'][0]), eye_mid[1], eye_mid[2]]), lip_top=float(co_full[lips][:, 2].max()),
                lip_bot=float(co_full[lips][:, 2].min()), lip_w=float(co_full[lips][:, 0].max()), lip_front=float(co_full[lips][:, 1].min()),
                nose_z=float(hv[nose_i][2]), hairline_z=float(fr[:, 2].min()) if len(fr) else float(eye_mid[2] + 0.07),
                dark_blobs=[(kn[0], kn[1] - 0.05, kn[2], 0.055), (el[0], el[1] + 0.03, el[2], 0.045)])
    ebc = coords(parts['eyebrows'][0])
    ebc = ebc[ebc[:, 0] > 0]
    bx0, bx1 = float(np.percentile(ebc[:, 0], 3)), float(np.percentile(ebc[:, 0], 97))
    info['brow'] = dict(x0=bx0, x1=bx1, poly=[float(v) for v in np.polyfit(ebc[:, 0], ebc[:, 2], 2)],
                        ypoly=[float(v) for v in np.polyfit(ebc[:, 0], ebc[:, 1], 2)])
    met = spec.get('like', {}).get('metric') or {}
    if met:       # measured in head-local metres (origin between the eye centres) -> the space the painter works in
        sc = 1.0 / s_final; ex, ez = float(eye_mid[0]), float(eye_mid[2])
        pt = dict(spec['paint'])
        if met.get('hairline'):
            pt['hairline_line'] = [(a * sc, ez + b * sc) for a, b in met['hairline']]
        if met.get('brow'):
            b = met['brow']
            pt['brows'] = dict(pt.get('brows') or {}, line=dict(x0=b['x0'] * sc, x1=b['x1'] * sc, pts=[(a * sc, ez + h * sc, t * sc) for a, h, t in b['pts']]))
        if met.get('moles'):
            pt['moles'] = [(ex + mx * sc, ez - mz * sc, r * sc) for mx, mz, r in met['moles']]
        if met.get('beard_top'):
            # the measured points are where the beard reaches half density; toward the nose it ends under the nostrils,
            # toward the ears it climbs to the sideburns (not visible in the near-frontal reference: assumed)
            bt = sorted(met['beard_top'])
            line = [(0.0, info['lip_top'] + 0.014), (max(info['lip_w'] * 0.8, 0.012), info['lip_top'] + 0.014)]
            line += [(a * sc, ez - b * sc + 0.016) for a, b in bt]
            xl = bt[-1][0] * sc
            line += [(xl + 0.014, ez - 0.044 * sc), (xl + 0.024, ez - 0.016 * sc), (xl + 0.032, ez + 0.012 * sc)]
            pt['stubble_line'] = [q for i, q in enumerate(line) if i == 0 or q[0] > line[i - 1][0]]
        spec['paint'] = pt
    skin_rgb, rough = SK.paint_skin(skin[..., :3], PM[..., :3], cov, PM[..., 3:7], info, spec)
    if spec['paint'].get('brows'):                # painted brows: the eyebrow cards are not used
        bpy.data.objects.remove(parts.pop('eyebrows')[0], do_unlink=True)
        morph_src.pop('eyebrows', None)
    skin_png = save_png(np.dstack([skin_rgb, np.ones(skin_rgb.shape[:2], np.float32)]), os.path.join(texdir, 'skin.png'))
    import cv2
    r512 = cv2.resize(rough, (512, 512), interpolation=cv2.INTER_AREA)
    orm = np.dstack([np.ones_like(r512), r512, np.zeros_like(r512), np.ones_like(r512)])
    orm_png = save_png(orm, os.path.join(texdir, 'skin_orm.png'))

    # ---- drop helper geometry and the faces MakeHuman marks as hidden by clothes
    kill = np.array([i not in body_set for i in range(len(bm.data.vertices))], bool)
    # (the delete groups that come with the clothes are not used: hide_under decides what is hidden)
    for m in [m for m in bm.modifiers if m.type == 'MASK']:
        bm.modifiers.remove(m)
    delete_verts(bm, kill)
    bm.name = 'body'

    # ---- per-part geometry fixes
    if 'hair' in parts and spec['paint'].get('hairline_line'):
        trim_hair(parts['hair'][0], bm, spec['paint']['hairline_line'], eye_mid, spec.get('hair_lift', 0.0) / s_final)
    for role, (o, opts) in parts.items():
        for m in [m for m in o.modifiers if m.type not in ('ARMATURE',)]:
            o.modifiers.remove(m)
        if role in ('top', 'bottom', 'shoes', 'hat'):
            weld(o)
        if opts.get('decimate'):
            decimate_to(o, opts['decimate'])
        o.name = role
    teeth = parts['teeth'][0]
    tco = coords(teeth)
    upper = np.linalg.norm(morph_src['teeth'][1]['mouthWide'], axis=1) < 1e-4      # the row that does not follow the jaw
    tco[upper, 2] -= 0.0017
    set_coords(teeth, tco)
    morph_src['teeth'] = (tco.copy(), morph_src['teeth'][1])
    back = tco[:, 1] > tco[:, 1].min() + 0.030
    morph_src['teeth'] = (morph_src['teeth'][0][~back], {k: d[~back] for k, d in morph_src['teeth'][1].items()})
    delete_verts(teeth, back)
    if 'hat' in parts:
        fit_hat(parts['hat'][0], bm, parts['hat'][1].get('backwards', False))
    if 'top' in parts and parts['top'][1].get('lengthen'):
        lengthen_top(parts['top'][0], bm, [parts[r][0] for r in ('bottom',) if r in parts], rig)
    for r in ('top', 'bottom'):
        if r in parts and parts[r][1].get('smooth_weights', 3 if r == 'top' else 0):
            smooth_weights(parts[r][0], parts[r][1].get('smooth_weights', 3))
    # (mesh, strip kept under the edge on the torso / inside sleeves and legs, push of the strip torso / limbs)
    covers = [(parts[r][0], 0.035, 0.05, 0.007, 0.003) for r in ('top', 'bottom') if r in parts]
    if not parts['shoes'][1].get('keep_feet'):
        covers.append((parts['shoes'][0], 0.012, 0.012, 0.004, 0.004))
    hide_under(bm, covers)
    if 'top' in parts and 'bottom' in parts:      # waistband under the shirt: pushed in, never deleted
        hide_under(parts['bottom'][0], [(parts['top'][0], 0.03, 0.03, 0.012, 0.012)], inset=0.02, delete=False)
        a = parts['bottom'][0].data.attributes.get('chapi_cov')
        if a is not None:
            parts['bottom'][0].data.attributes.remove(a)

    # ---- eye bones (rest orientation = world axes, so that +Z local looks forward in glTF)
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
    eyes = parts['eyes'][0]
    eco = coords(eyes)
    for g in list(eyes.vertex_groups):
        eyes.vertex_groups.remove(g)
    gl = eyes.vertex_groups.new(name='mixamorig:LeftEye')
    gr = eyes.vertex_groups.new(name='mixamorig:RightEye')
    gl.add([int(i) for i in np.nonzero(eco[:, 0] > 0)[0]], 1.0, 'REPLACE')
    gr.add([int(i) for i in np.nonzero(eco[:, 0] <= 0)[0]], 1.0, 'REPLACE')

    # ---- split the head off the body (it carries the morph targets); normals frozen so the seam is invisible
    neck = rig.data.bones['mixamorig:Neck'].head_local
    z_cut = neck.z - 0.012
    bco = coords(bm)
    me = bm.data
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
    for role in [r for r in ('eyebrows', 'eyelashes', 'teeth', 'tongue') if r in parts]:
        sco, dl = morph_src.get(role, (coords(parts[role][0]), {}))
        transfer_morphs(parts[role][0], sco, dl, MORPH_NAMES)
    transfer_morphs(eyes, coords(eyes), {}, MORPH_NAMES)

    # ---- textures + materials
    mats = {}
    mats['skin'] = make_material(name + '_skin', base=skin_png, orm=orm_png, rough=0.6)
    set_material(bm, mats['skin'])
    set_material(head, mats['skin'])
    atlas = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 4), np.float32)
    atlas[..., :3] = 0.5
    from PIL import Image
    for role, (o, opts) in parts.items():
        mat = o.material_slots[0].material if o.material_slots else None
        base = find_image(mat, 'Diffuse Texture')
        bump = find_image(mat, 'Bumpmap Texture')
        nrm = find_image(mat, 'Normalmap Texture')
        if role in ATLAS:
            u0, v0, u1, v1 = ATLAS[role]
            w, h = int(round((u1 - u0) * ATLAS_SIZE)), int(round((v1 - v0) * ATLAS_SIZE))
            if role == 'eyes':
                a = np.asarray(Image.fromarray((SK.eye_texture(512, spec.get('iris', (0.2, 0.115, 0.06))) * 255).astype(np.uint8), 'RGBA')
                               .resize((w, h), Image.LANCZOS)).astype(np.float32) / 255.0
            elif base:
                a = np.asarray(Image.open(base).convert('RGBA').resize((w, h), Image.LANCZOS)).astype(np.float32) / 255.0
            else:
                a = np.ones((h, w, 4), np.float32) * 0.6
            if role != 'eyes':
                a[..., :3] = recolor_rgb(a[..., :3], opts)
            if role == 'teeth':
                a[..., :3] = np.clip(a[..., :3] * np.array([1.5, 1.47, 1.38], np.float32) + 0.06, 0, 0.94)
            if role not in ('hair', 'eyebrows', 'eyelashes'):
                a[..., 3] = 1.0
            elif role == 'eyelashes':
                a[..., :3] *= 0.3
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
        rough_v = {'shoes': 0.7}.get(role, 0.88)
        mats[role] = make_material(name + '_' + role, base=base_png, normal=nrm_png, rough=rough_v, double_sided=role in ('top', 'bottom'))
        set_material(o, mats[role])
    atlas_png = save_png(atlas, os.path.join(texdir, 'detail.png'), alpha=True)
    mats['detail'] = make_material(name + '_detail', base=atlas_png, alpha_clip=True, rough=0.5, double_sided=True)
    for role in ATLAS:
        if role in parts:
            set_material(parts[role][0], mats['detail'])

    # ---- join: head skin + face parts -> 'head';  hair + hat -> 'hair'
    def join(dst, others):
        others = [o for o in others if o is not None]
        for o in [dst] + others:
            if o.data.uv_layers.active:
                o.data.uv_layers.active.name = 'UVMap'
        if not others:
            return dst
        bpy.ops.object.select_all(action='DESELECT')
        for o in others:
            o.select_set(True)
        dst.select_set(True)
        bpy.context.view_layer.objects.active = dst
        bpy.ops.object.join()
        return dst
    head = join(head, [parts[r][0] for r in ('eyes', 'teeth', 'tongue', 'eyebrows', 'eyelashes') if r in parts])
    hair = None
    hs = [parts[r][0] for r in ('hair', 'hat') if r in parts]
    if hs:
        hair = join(hs[0], hs[1:])
        hair.name = 'hair'
    meshes = [bm, head] + ([hair] if hair else []) + [parts[r][0] for r in ('top', 'bottom', 'shoes')]
    for o in meshes:
        o.data.name = name + '_' + o.name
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
    S = Matrix.Scale(s_final, 4)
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
    lm['eye_radius'] = eye_rad * s_final

    total = sum(tri_count(o) for o in meshes)
    for o in meshes:
        log('  %-8s verts %6d tris %6d  keys %d' % (o.name, len(o.data.vertices), tri_count(o),
                                                    len(o.data.shape_keys.key_blocks) - 1 if o.data.shape_keys else 0))
    hmax = max(coords(o)[:, 2].max() for o in (bm, head))
    log(name, 'total tris', total, 'height %.3f' % hmax, 'materials', len(set(sl.material.name for o in meshes for sl in o.material_slots)))

    if base_only:
        os.makedirs(os.path.join(C.WORK, 'likeness'), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(C.WORK, 'likeness', name + '_base.blend'))
        log(name, 'base done in %.1fs' % (time.time() - t0))
        return
    os.makedirs(os.path.join(C.WORK, 'chars'), exist_ok=True)
    export_skeleton_json(rig, meshes, head, lm, os.path.join(C.WORK, 'chars', name + '_skeleton.json'))
    import chapi_fit as FIT
    cov = [parts[r][0] for r in ('top', 'bottom') if r in parts] + ([] if parts['shoes'][1].get('keep_feet') else [parts['shoes'][0]])
    rep = FIT.refine(name, rig, os.path.join(C.WORK, 'chars', name + '_skeleton.json'), [bm, head], cov, log=log,
                     verbose=bool(os.environ.get('CHAPI_FIT_VERBOSE')))
    C.save_json(os.path.join(C.WORK, 'chars', name + '_fit.json'), rep, indent=1)
    for o in meshes:
        a = o.data.attributes.get('chapi_cov')
        if a is not None:
            o.data.attributes.remove(a)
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
    land = {k: ([float(x) for x in v] if hasattr(v, '__len__') else float(v)) for k, v in lm.items()}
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
    names = [a for a in sys.argv[1:] if not a.startswith('-')] or ['chamo', 'goleo', 'gian']
    D = C.ensure_mpfb()
    MPFB_DATA = os.path.join(bpy.utils.user_resource('EXTENSIONS'), 'user_default', 'mpfb', 'data')
    for n in names:
        build(n, base_only='--base' in sys.argv)


if __name__ == '__main__':
    main()
