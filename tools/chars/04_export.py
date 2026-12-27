#!/usr/bin/env python3
"""Stage 04: export runtime assets to public/assets/chars/ (every file is written to a temp name and renamed).

  python3 04_export.py [chars] [anims] [names...]      default: all characters that are built + animations

  <name>.glb     mesh + skeleton, no animations. Plain glTF 2.0 geometry, WebP textures, 4 skin influences
                 (8-bit normalised weights), 12 face morph targets on the head mesh stored as sparse accessors
                 (no morph normals).
  anims.glb      the skeleton of the main character (tiny dummy mesh) + every clip in work/clips as an animation.
                 Rotation tracks for the body and finger bones, translation only for Hips, no scale, no eye bones.
  anims.json     clip metadata and events, sockets, per-character hip heights, face morph list
  CREDITS.md     sources and licenses
"""
import bpy, os, sys, json, glob, struct
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chapi_common as C
import chapi_mocap as M
import chapi_rig as G

CHARS = ['chamo', 'yo', 'goleo', 'gian']
MAIN = 'chamo'
PRIVATE = ['yo']            # never committed (ignored by git on the game side)
MORPH_NAMES = ['blinkL', 'blinkR', 'browUp', 'browDown', 'squint', 'smile', 'smirkL', 'mouthOpen', 'mouthWide', 'mouthO', 'frown', 'grit']
WEBP_QUALITY = 80
FPS = 60

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
CTI = {np.dtype(v): k for k, v in CT.items()}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def log(*a):
    print('[04]', *a, flush=True)


# --------------------------------------------------------------------------------------
# GLB toolkit (pure python): decode every accessor, edit, rebuild the buffer
# --------------------------------------------------------------------------------------
def glb_load(path):
    with open(path, 'rb') as f:
        data = f.read()
    magic, version, length = struct.unpack_from('<4sII', data, 0)
    assert magic == b'glTF'
    off = 12; js = None; binc = b''
    while off < length:
        clen, ctype = struct.unpack_from('<I4s', data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == b'JSON':
            js = json.loads(chunk.decode('utf-8'))
        elif ctype == b'BIN\x00':
            binc = chunk
        off += 8 + clen
    return js, binc


def glb_save(path, js, binc):
    j = json.dumps(js, separators=(',', ':')).encode('utf-8')
    j += b' ' * ((4 - len(j) % 4) % 4)
    b = binc + b'\x00' * ((4 - len(binc) % 4) % 4)
    total = 12 + 8 + len(j) + (8 + len(b) if b else 0)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<I4s', len(j), b'JSON')); f.write(j)
        if b:
            f.write(struct.pack('<I4s', len(b), b'BIN\x00')); f.write(b)
    os.replace(tmp, path)


def acc_read(js, binc, i):
    a = js['accessors'][i]
    dt = np.dtype(CT[a['componentType']]); nc = NC[a['type']]
    if 'bufferView' not in a:
        return np.zeros((a['count'], nc), dt)
    bv = js['bufferViews'][a['bufferView']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    stride = bv.get('byteStride', dt.itemsize * nc)
    if stride == dt.itemsize * nc:
        return np.frombuffer(binc, dt, a['count'] * nc, off).reshape(a['count'], nc).copy()
    out = np.zeros((a['count'], nc), dt)
    for k in range(a['count']):
        out[k] = np.frombuffer(binc, dt, nc, off + k * stride)
    return out


class Packer:
    """Rebuilds bufferViews / the binary chunk from arrays."""

    def __init__(self):
        self.bin = bytearray(); self.views = []

    def view(self, raw, target=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(raw))
        if target:
            v['target'] = target
        self.bin.extend(raw)
        self.views.append(v)
        return len(self.views) - 1


SPARSE_EPS = 5e-5          # morph deltas under 0.05 mm are not stored


def glb_repack(js, binc, arrays=None, sparse=(), norm=()):
    """arrays: accessor index -> ndarray (decoded or replaced). sparse: accessor indices stored as sparse
    (zero base).  Returns (js, bin) with fresh bufferViews; unused accessors must have been removed before."""
    arrays = arrays if arrays is not None else {i: acc_read(js, binc, i) for i in range(len(js['accessors']))}
    idx_acc = set(); attr_acc = set()
    for m in js.get('meshes', []):
        for pr in m['primitives']:
            if 'indices' in pr:
                idx_acc.add(pr['indices'])
            attr_acc.update(pr['attributes'].values())
            for tg in pr.get('targets', []):
                attr_acc.update(tg.values())
    pk = Packer()
    for i, a in enumerate(js['accessors']):
        arr = arrays[i]
        a.pop('byteOffset', None); a.pop('bufferView', None); a.pop('sparse', None)
        a['componentType'] = CTI[arr.dtype]; a['count'] = int(arr.shape[0])
        if i in norm:
            a['normalized'] = True
        if i in sparse:
            nz = np.nonzero(np.abs(arr).max(axis=1) > SPARSE_EPS)[0]
            if len(nz) == 0:
                nz = np.array([0])
            it = np.uint16 if arr.shape[0] <= 65535 else np.uint32
            vi = pk.view(nz.astype(it).tobytes())
            vv = pk.view(np.ascontiguousarray(arr[nz]).tobytes())
            a['sparse'] = dict(count=int(len(nz)), indices=dict(bufferView=vi, componentType=CTI[np.dtype(it)]), values=dict(bufferView=vv))
        else:
            tgt = 34963 if i in idx_acc else (34962 if i in attr_acc else None)
            a['bufferView'] = pk.view(np.ascontiguousarray(arr).tobytes(), tgt)
        if a['type'] in ('VEC3', 'SCALAR') and arr.dtype == np.float32 and ('min' in a or i in sparse or a['type'] == 'SCALAR'):
            a['min'] = [float(x) for x in arr.min(axis=0)]; a['max'] = [float(x) for x in arr.max(axis=0)]
    for im in js.get('images', []):
        if 'bufferView' in im:
            bv = js['bufferViews'][im['bufferView']]
            raw = binc[bv.get('byteOffset', 0): bv.get('byteOffset', 0) + bv['byteLength']]
            im['bufferView'] = pk.view(raw)
    js['bufferViews'] = pk.views
    js['buffers'] = [dict(byteLength=len(pk.bin))]
    return js, bytes(pk.bin)


# --------------------------------------------------------------------------------------
def select_only(objs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def export_glb(path, objs, **kw):
    select_only(objs)
    args = dict(filepath=path, export_format='GLB', use_selection=True, export_yup=True,
                export_apply=False, export_skins=True, export_animations=False,
                export_morph=True, export_morph_normal=False, export_morph_tangent=False, export_tangents=False,
                export_try_sparse_sk=False, export_try_omit_sparse_sk=False,
                export_texcoords=True, export_normals=True, export_materials='EXPORT',
                export_vertex_color='MATERIAL', export_all_vertex_colors=False, export_active_vertex_color_when_no_material=False,
                export_image_format='WEBP', export_image_quality=WEBP_QUALITY,
                export_influence_nb=4, export_all_influences=False,
                export_def_bones=False, export_rest_position_armature=True,
                export_cameras=False, export_lights=False, export_extras=False,
                export_draco_mesh_compression_enable=False)
    args.update(kw)
    props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    bpy.ops.export_scene.gltf(**{k: v for k, v in args.items() if k in props})


def quantize_weights(w):
    """(N,4) float weights -> uint8 summing to exactly 255 per vertex."""
    w = np.clip(w.astype(np.float64), 0, None)
    s = w.sum(axis=1, keepdims=True); s[s <= 0] = 1
    x = w / s * 255.0
    q = np.floor(x).astype(np.int64)
    rem = 255 - q.sum(axis=1)
    order = np.argsort(-(x - q), axis=1)
    for k in range(4):
        add = (rem > k).astype(np.int64)
        q[np.arange(len(q)), order[:, k]] += add
    return q.astype(np.uint8)


def postprocess_character(path):
    js, binc = glb_load(path)
    arrays = {i: acc_read(js, binc, i) for i in range(len(js['accessors']))}
    sparse = set(); norm = set()
    for m in js['meshes']:
        for pr in m['primitives']:
            for tg in pr.get('targets', []):
                sparse.update(tg.values())
            wi = pr['attributes'].get('WEIGHTS_0')
            if wi is not None and arrays[wi].dtype == np.float32:
                arrays[wi] = quantize_weights(arrays[wi]); norm.add(wi)
            ci = pr['attributes'].get('COLOR_0')
            if ci is not None and arrays[ci].dtype == np.float32:       # garment linings: 8 bit is plenty
                c8 = np.round(np.clip(arrays[ci], 0, 1) * 255).astype(np.uint8)
                if c8.shape[1] == 3:        # four bytes per vertex: a stride every backend accepts
                    c8 = np.concatenate([c8, np.full((len(c8), 1), 255, np.uint8)], axis=1)
                    js['accessors'][ci]['type'] = 'VEC4'
                arrays[ci] = c8; norm.add(ci)
            ji = pr['attributes'].get('JOINTS_0')
            if ji is not None and wi is not None:
                jj = arrays[ji].copy(); jj[arrays[wi] == 0] = 0     # unused influences point at joint 0
                arrays[ji] = jj
        if any('targets' in pr for pr in m['primitives']):
            m.setdefault('extras', {})['targetNames'] = MORPH_NAMES
            m['weights'] = [0.0] * len(MORPH_NAMES)
    js.pop('animations', None)
    for mat in js.get('materials', []):          # plain metal-rough materials only
        ext = mat.get('extensions', {})
        ext.pop('KHR_materials_specular', None); ext.pop('KHR_materials_ior', None)
        if not ext:
            mat.pop('extensions', None)
    js['extensionsUsed'] = [e for e in js.get('extensionsUsed', []) if e not in ('KHR_materials_specular', 'KHR_materials_ior')]
    if not js['extensionsUsed']:
        js.pop('extensionsUsed')
    js, binc = glb_repack(js, binc, arrays, sparse, norm)
    glb_save(path, js, binc)
    return js


def export_character(name):
    src = os.path.join(C.WORK, 'chars', name + '.blend')
    if not os.path.exists(src):
        log('skip', name, '(not built)')
        return None
    bpy.ops.wm.open_mainfile(filepath=src)
    rig = bpy.data.objects[name]
    meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.parent == rig]
    for pb in rig.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0); pb.scale = (1, 1, 1)
    for o in meshes:
        if o.data.shape_keys:
            for kb in o.data.shape_keys.key_blocks:
                kb.value = 0.0
    os.makedirs(C.OUT, exist_ok=True)
    out = os.path.join(C.OUT, name + '.glb')
    tmp = os.path.join(C.WORK, 'tmp_' + name + '.glb')
    export_glb(tmp, [rig] + meshes)
    js = postprocess_character(tmp)
    os.replace(tmp, out) if os.path.dirname(tmp) == os.path.dirname(out) else _move(tmp, out)
    tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes)
    skel = M.Skeleton(os.path.join(C.WORK, 'chars', name + '_skeleton.json'))
    rg = G.Rig(skel)
    morph_meshes = [m['name'] for m in js['meshes'] if any('targets' in pr for pr in m['primitives'])]
    log(name, 'exported %.2f MB' % (os.path.getsize(out) / 1e6), 'tris', tris, 'materials', len(js['materials']),
        'textures', len(js.get('images', [])), 'morph meshes', morph_meshes)
    return dict(tris=tris, hips_height=round(float(skel.hips_height), 4), height=round(float(skel.height), 4),
                sockets=rg.sockets(), morph_meshes=morph_meshes,
                eye_radius=round(float(skel.extra.get('eye_radius', 0.0)), 4))


def _move(tmp, out):
    """Atomic publish across directories: copy next to the target, then rename."""
    import shutil
    t2 = out + '.tmp'
    shutil.copyfile(tmp, t2)
    os.replace(t2, out)
    os.remove(tmp)


# --------------------------------------------------------------------------------------
# animations
# --------------------------------------------------------------------------------------
def export_anims():
    src = os.path.join(C.WORK, 'chars', MAIN + '.blend')
    bpy.ops.wm.open_mainfile(filepath=src)
    sc = bpy.context.scene
    rig = bpy.data.objects[MAIN]
    for o in [o for o in bpy.data.objects if o.type == 'MESH']:
        bpy.data.objects.remove(o, do_unlink=True)
    for pb in rig.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0); pb.scale = (1, 1, 1)
    # tiny dummy mesh skinned to Hips (keeps the skin in the file)
    me = bpy.data.meshes.new('anims_dummy')
    h = rig.data.bones['Hips'].head_local
    me.from_pydata([(h.x - 0.01, h.y, h.z), (h.x + 0.01, h.y, h.z), (h.x, h.y, h.z + 0.01)], [], [(0, 1, 2)])
    dm = bpy.data.objects.new('anims_dummy', me)
    sc.collection.objects.link(dm)
    dm.parent = rig
    g = dm.vertex_groups.new(name='Hips'); g.add([0, 1, 2], 1.0, 'REPLACE')
    mod = dm.modifiers.new('Armature', 'ARMATURE'); mod.object = rig
    rig.name = 'rig'
    tmp = os.path.join(C.WORK, 'tmp_anims.glb')
    export_glb(tmp, [rig, dm], export_materials='NONE', export_morph=False)
    js, binc = glb_load(tmp)
    os.remove(tmp)
    arrays = {i: acc_read(js, binc, i) for i in range(len(js['accessors']))}
    node_of = {n.get('name'): i for i, n in enumerate(js['nodes'])}
    skel = M.Skeleton(os.path.join(C.WORK, 'chars', MAIN + '_skeleton.json'))
    order = list(skel.order)
    # the rest pose of the exported nodes must match the convention of the baked tracks
    from scipy.spatial.transform import Rotation as R
    worst = 0.0
    for b in C.BONES_ALL:
        p = skel.parent[b]
        m = skel.rest[b] if p is None else skel.rest[p].T @ skel.rest[b]
        q = np.array(js['nodes'][node_of[b]].get('rotation', [0, 0, 0, 1]), float)
        worst = max(worst, float(np.degrees((R.from_matrix(m).inv() * R.from_quat(q)).magnitude())))
    assert worst < 0.05, 'rest pose mismatch %.3f deg' % worst
    js['animations'] = []

    def add_acc(arr, typ):
        arrays[len(js['accessors'])] = arr
        js['accessors'].append(dict(componentType=CTI[arr.dtype], count=int(arr.shape[0]), type=typ))
        return len(js['accessors']) - 1
    clips = []
    for f in sorted(glob.glob(os.path.join(C.WORK, 'clips', '[!_]*.json'))):
        meta = C.load_json(f)
        name = meta['name']
        d = np.load(os.path.join(C.WORK, 'clips', name + '.npz'), allow_pickle=True)
        step = int(round(FPS / meta['fps']))
        q = d['gltf'][::step].astype(np.float32); root = d['root'][::step].astype(np.float32)
        bones = [str(b) for b in d['bones']]
        T = q.shape[0]
        t_full = add_acc((np.arange(T, dtype=np.float32) / np.float32(meta['fps'])).reshape(-1, 1), 'SCALAR')
        t_two = add_acc(np.array([[0.0], [(T - 1) / meta['fps']]], np.float32), 'SCALAR')
        an = dict(name=name, channels=[], samplers=[])
        nconst = 0
        for b in C.BONES_ALL:
            bi = bones.index(b)
            qq = q[:, bi]
            qq = qq / np.linalg.norm(qq, axis=1, keepdims=True)
            if np.abs(qq - qq[0]).max() < 2e-5:
                si = len(an['samplers'])
                an['samplers'].append(dict(input=t_two, output=add_acc(np.stack([qq[0], qq[0]]).astype(np.float32), 'VEC4'), interpolation='LINEAR'))
                nconst += 1
            else:
                si = len(an['samplers'])
                an['samplers'].append(dict(input=t_full, output=add_acc(qq.astype(np.float32), 'VEC4'), interpolation='LINEAR'))
            an['channels'].append(dict(sampler=si, target=dict(node=node_of[b], path='rotation')))
        si = len(an['samplers'])
        an['samplers'].append(dict(input=t_full, output=add_acc(root, 'VEC3'), interpolation='LINEAR'))
        an['channels'].append(dict(sampler=si, target=dict(node=node_of['Hips'], path='translation')))
        js['animations'].append(an)
        clips.append((name, T, meta['fps'], nconst))
    js, binc = glb_repack(js, binc, arrays)
    out = os.path.join(C.OUT, 'anims.glb')
    glb_save(out, js, binc)
    log('anims.glb %.2f MB' % (os.path.getsize(out) / 1e6), len(clips), 'clips; rest pose check %.4f deg' % worst)
    for c in clips:
        log('   %-22s %4d keys @%d fps, %d constant tracks' % c)
    return clips


def write_anims_json(char_info, clips_exported=True):
    path = os.path.join(C.OUT, 'anims.json')
    prev = C.load_json(path) if os.path.exists(path) else {}
    if clips_exported:
        clips = [C.load_json(f) for f in sorted(glob.glob(os.path.join(C.WORK, 'clips', '[!_]*.json')))]
    else:
        clips = prev.get('clips', [])          # anims.glb was not rewritten: its clip list stays as published
    chars = {k: v for k, v in prev.get('characters', {}).items() if k in CHARS}
    for k, v in (char_info or {}).items():
        if v:
            chars[k] = v
    extra = {}
    p = os.path.join(C.WORK, 'clips', '_reference.json')
    if os.path.exists(p):
        extra = C.load_json(p)
    data = dict(
        version=2, units='meters', up='+Y', forward='+Z', main_character=MAIN,
        skeleton=dict(bones=C.BONES_ALL + ['LeftEye', 'RightEye'], root='Hips',
                      rest_pose='MakeHuman default pose (A-pose: arms about 45 degrees down, elbows bent forward, relaxed fingers)',
                      animated='rotation of every bone except the eyes, translation of Hips only; scale Hips translation by hips_height / hips_height of the main character'),
        face=dict(morphs=MORPH_NAMES, eyes=dict(left='LeftEye', right='RightEye'),
                  eye_rest='eye bones have identity world rotation at rest: local +Z looks forward, +Y is up',
                  lod1_morphs=['blinkL', 'blinkR', 'mouthOpen', 'smile'],
                  mixes=dict(effort=dict(grit=1, browDown=1, squint=1), mock=dict(smirkL=1, browUp=1), shout=dict(mouthWide=1, browUp=1)),
                  note='clips carry an optional "face" list of [time, {morph: weight}] suggestions; morphs are not animated in anims.glb'),
        sockets_note='per character, in the local space of the hand bone node: stick_point + stick_axis (24 mm stick through the closed fist, axis points to the thumb side), '
                     'palm_normal, fingers_dir, and for RightHand the pinch_point between thumb, index and middle finger tips',
        characters=chars, clips=clips)
    data.update(extra)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, separators=(',', ':'))
    os.replace(tmp, path)
    log('anims.json', len(clips), 'clips, %.0f KB' % (os.path.getsize(path) / 1e3))


CREDITS = """# Character and animation credits

All characters were built for this game by the scripts in tools/chars from open assets. No image generation
service was used. Asset packs come from https://static.makehumancommunity.org/assets/assetpacks.html .

## Base mesh, rig, face
- MakeHuman base mesh, modelling targets and the Mixamo-compatible rig, through **MPFB2 2.0.18** (MakeHuman Plugin
  For Blender), https://static.makehumancommunity.org/mpfb.html . Assets: CC0 1.0. (MPFB code: GPLv3, used as a
  tool only.)
- **MakeHuman system assets** (pack makehuman_system_assets): eyes "low-poly", "eyelashes01", "teeth_base",
  "tongue01". CC0 1.0.
- Face units "faceunits01" by Mika Suominen, https://files.makehumancommunity.org/functional/faceunits01.zip ,
  CC0 1.0. The 12 runtime face morphs are combinations of these units.

## Skins (base textures; tone, redness, pores, stubble, eyebrows and hairline are painted by the scripts)
- "toigo light skin male bronze", pack skins02, CC0 1.0.
- "young african male" and "young caucasian male", MakeHuman system assets, CC0 1.0.

## Clothes
- T-shirt "short-tail camo tee" by DredNicolson, pack shirts03, CC BY. Only the mesh is used, lengthened; its
  texture is replaced by plain and striped neutral ones made by the scripts.
- Polo shirt "male polo shirt" by Namuhekam, pack shirts01, CC0 1.0. New neutral texture, painted buttons.
- Shorts "male swimming trunks 01" by Mindfront, pack pants03, CC BY 4.0. Recoloured.
- Shorts "male swim shorts 1" by Elvaerwyn, pack pants03, CC BY. Recoloured.
- Jeans "male classic jeans" by punkduck, pack pants02, CC BY 4.0. Recoloured.
- Sandals "male flip flop sandals 1" by Elvaerwyn, pack shoes02, CC BY. Recoloured, decimated.
- Sneakers "comfortable sneakers" by punkduck, pack shoes02, CC BY 3.0. Recoloured.
- Cap: mesh of "maga hat" (author field: MRT), pack hats01, CC0 1.0. Only the mesh is used, worn backwards, in a
  plain colour; the original texture is not used.

## Hair, eyebrows
- The hair is generated by the scripts (shell and strand cards); no hair asset is shipped.
- The eyebrows are painted into the skin texture. The eyebrow meshes "eyebrow009" (MakeHuman system assets, CC0 1.0)
  and "eyebrows 06" / "eyebrows 10" by Mindfront (pack eyebrows01, CC0 1.0) are only used to place them.

## Animation
- Pitching clips (names starting with pitch_): markerless motion capture of reference videos recorded for this
  project, measured with the MediaPipe Pose Landmarker "heavy" and Hand Landmarker models (Apache 2.0,
  https://ai.google.dev/edge/mediapipe/solutions/guide , used as measuring tools only), solved, cleaned and
  retargeted by the scripts in tools/chars, and completed by hand where an arm is hidden in the pictures.
- Head proportions were measured with the MediaPipe Face Landmarker model (Apache 2.0, measuring tool only).
"""


def write_credits():
    p = os.path.join(C.OUT, 'CREDITS.md')
    with open(p + '.tmp', 'w', encoding='utf-8') as f:
        f.write(CREDITS)
    os.replace(p + '.tmp', p)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    what = [a for a in args if a in ('chars', 'anims')] or ['chars', 'anims']
    names = [a for a in args if a in CHARS] or CHARS
    info = {}
    if 'chars' in what:
        for n in names:
            info[n] = export_character(n)
    anims = 'anims' in what and bool(glob.glob(os.path.join(C.WORK, 'clips', '[!_]*.json')))
    if anims:
        export_anims()
    write_anims_json(info, clips_exported=anims)
    write_credits()


if __name__ == '__main__':
    main()
