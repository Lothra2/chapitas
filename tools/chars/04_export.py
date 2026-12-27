#!/usr/bin/env python3
"""Stage 04: export runtime assets to public/assets/chars/.

  python3 04_export.py [chars] [anims]       (default: both)

  <name>.glb       mesh + skeleton, no animations (WebP textures, plain glTF geometry)
  anims.glb        the main character's skeleton (tiny dummy mesh) + every clip in work/clips as a glTF animation
  anims.json       clip metadata, events, sockets, per-character hip heights
"""
import bpy, os, sys, json, glob, struct, time
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chapi_common as C

CHARS = ['chamo', 'goleo', 'gian']
FPS = 60


def log(*a):
    print('[04]', *a, flush=True)


# --------------------------------------------------------------------------------------
# GLB post-processing helpers (pure python, no external deps)
# --------------------------------------------------------------------------------------
def read_glb(path):
    with open(path, 'rb') as f:
        data = f.read()
    magic, version, length = struct.unpack_from('<4sII', data, 0)
    assert magic == b'glTF'
    off = 12
    js = None; bin_chunk = b''
    while off < length:
        clen, ctype = struct.unpack_from('<I4s', data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == b'JSON':
            js = json.loads(chunk.decode('utf-8'))
        elif ctype == b'BIN\x00':
            bin_chunk = chunk
        off += 8 + clen
    return js, bin_chunk


def write_glb(path, js, bin_chunk):
    j = json.dumps(js, separators=(',', ':')).encode('utf-8')
    j += b' ' * ((4 - len(j) % 4) % 4)
    b = bin_chunk + b'\x00' * ((4 - len(bin_chunk) % 4) % 4)
    total = 12 + 8 + len(j) + (8 + len(b) if b else 0)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<I4s', len(j), b'JSON')); f.write(j)
        if b:
            f.write(struct.pack('<I4s', len(b), b'BIN\x00')); f.write(b)


def strip_anim_channels(path, keep_translation=('Hips',)):
    """Remove scale tracks and translation tracks of every bone except the pelvis; repack the buffer."""
    js, binc = read_glb(path)
    nodes = js['nodes']
    removed = 0
    for an in js.get('animations', []):
        keep = []
        for ch in an['channels']:
            p = ch['target']['path']; nm = nodes[ch['target']['node']].get('name', '')
            if p == 'scale' or (p == 'translation' and nm not in keep_translation):
                removed += 1
                continue
            keep.append(ch)
        an['channels'] = keep
    # garbage-collect samplers/accessors/bufferViews
    used_acc = set()
    for an in js.get('animations', []):
        used_s = sorted(set(ch['sampler'] for ch in an['channels']))
        remap = {s: i for i, s in enumerate(used_s)}
        an['samplers'] = [an['samplers'][s] for s in used_s]
        for ch in an['channels']:
            ch['sampler'] = remap[ch['sampler']]
        for s in an['samplers']:
            used_acc.add(s['input']); used_acc.add(s['output'])
    for m in js.get('meshes', []):
        for pr in m['primitives']:
            used_acc.update(pr['attributes'].values())
            if 'indices' in pr:
                used_acc.add(pr['indices'])
            for tg in pr.get('targets', []):
                used_acc.update(tg.values())
    for sk in js.get('skins', []):
        if 'inverseBindMatrices' in sk:
            used_acc.add(sk['inverseBindMatrices'])
    acc_map = {a: i for i, a in enumerate(sorted(used_acc))}
    new_acc = [js['accessors'][a] for a in sorted(used_acc)]
    used_bv = set(a['bufferView'] for a in new_acc if 'bufferView' in a)
    for im in js.get('images', []):
        if 'bufferView' in im:
            used_bv.add(im['bufferView'])
    bv_sorted = sorted(used_bv)
    bv_map = {}
    new_bv = []; new_bin = bytearray()
    for b in bv_sorted:
        bv = dict(js['bufferViews'][b])
        start = bv.get('byteOffset', 0)
        chunk = binc[start:start + bv['byteLength']]
        while len(new_bin) % 4:
            new_bin.append(0)
        bv['byteOffset'] = len(new_bin)
        new_bin.extend(chunk)
        bv_map[b] = len(new_bv)
        new_bv.append(bv)
    for a in new_acc:
        if 'bufferView' in a:
            a['bufferView'] = bv_map[a['bufferView']]
    for im in js.get('images', []):
        if 'bufferView' in im:
            im['bufferView'] = bv_map[im['bufferView']]
    js['accessors'] = new_acc
    js['bufferViews'] = new_bv
    for an in js.get('animations', []):
        for s in an['samplers']:
            s['input'] = acc_map[s['input']]; s['output'] = acc_map[s['output']]
    for m in js.get('meshes', []):
        for pr in m['primitives']:
            pr['attributes'] = {k: acc_map[v] for k, v in pr['attributes'].items()}
            if 'indices' in pr:
                pr['indices'] = acc_map[pr['indices']]
            if 'targets' in pr:
                pr['targets'] = [{k: acc_map[v] for k, v in tg.items()} for tg in pr['targets']]
    for sk in js.get('skins', []):
        if 'inverseBindMatrices' in sk:
            sk['inverseBindMatrices'] = acc_map[sk['inverseBindMatrices']]
    js['buffers'] = [{'byteLength': len(new_bin)}]
    write_glb(path, js, bytes(new_bin))
    return removed


# --------------------------------------------------------------------------------------
def select_only(objs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def export_glb(path, objs, animations=False, **kw):
    select_only(objs)
    args = dict(filepath=path, export_format='GLB', use_selection=True, export_yup=True,
                export_apply=False, export_skins=True, export_animations=animations,
                export_morph=True, export_morph_normal=False, export_tangents=False,
                export_texcoords=True, export_normals=True, export_materials='EXPORT',
                export_image_format='WEBP', export_image_quality=88,
                export_influence_nb=4, export_all_influences=False,
                export_def_bones=False, export_rest_position_armature=True,
                export_cameras=False, export_lights=False, export_extras=False,
                export_draco_mesh_compression_enable=False)
    if animations:
        args.update(export_animation_mode='NLA_TRACKS', export_force_sampling=True, export_frame_step=1,
                    export_optimize_animation_size=False, export_anim_slide_to_zero=False,
                    export_bake_animation=False, export_negative_frame='SLIDE',
                    export_reset_pose_bones=True, export_current_frame=False)
    args.update(kw)
    props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    args = {k: v for k, v in args.items() if k in props}
    bpy.ops.export_scene.gltf(**args)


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
    out = os.path.join(C.OUT, name + '.glb')
    os.makedirs(C.OUT, exist_ok=True)
    export_glb(out, [rig] + meshes, animations=False)
    tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes)
    log(name, 'exported', '%.2f MB' % (os.path.getsize(out) / 1e6), 'tris', tris)
    return dict(tris=tris, hips_height=float(rig.data.bones['Hips'].head_local.z),
                height=float(max((o.matrix_world @ v.co).z for o in meshes for v in o.data.vertices)))


# --------------------------------------------------------------------------------------
def new_action_fcurves(rig, name):
    """Create an action bound to the rig; returns (action, add_curve(data_path, index, group) -> fcurve)."""
    act = bpy.data.actions.new(name)
    if hasattr(act, 'slots'):
        slot = act.slots.new(id_type='OBJECT', name=rig.name)
        layer = act.layers.new('Layer')
        strip = layer.strips.new(type='KEYFRAME')
        cb = strip.channelbag(slot, ensure=True)

        def add(dp, idx, group):
            fc = cb.fcurves.new(dp, index=idx)
            g = cb.groups.get(group) or cb.groups.new(group)
            fc.group = g
            return fc
        return act, slot, add
    else:
        def add(dp, idx, group):
            return act.fcurves.new(dp, index=idx, action_group=group)
        return act, None, add


def fill(fc, frames, values):
    n = len(frames)
    fc.keyframe_points.add(n)
    co = np.empty(2 * n, np.float32)
    co[0::2] = frames; co[1::2] = values
    fc.keyframe_points.foreach_set('co', co)
    fc.keyframe_points.foreach_set('interpolation', np.full(n, 1, np.int32))   # LINEAR
    fc.update()


def load_clips(rig):
    """Create one action + NLA track per clip in work/clips. Returns list of clip names."""
    names = []
    rig.animation_data_create()
    for f in sorted(glob.glob(os.path.join(C.WORK, 'clips', '*.npz'))):
        name = os.path.splitext(os.path.basename(f))[0]
        d = np.load(f, allow_pickle=True)
        q = d['quats']; loc = d['loc']; bones = [str(b) for b in d['bones']]
        T = q.shape[0]
        frames = np.arange(T, dtype=np.float32)
        act, slot, add = new_action_fcurves(rig, name)
        for bi, b in enumerate(bones):
            if b not in rig.pose.bones:
                continue
            dp = 'pose.bones["%s"].rotation_quaternion' % b
            wxyz = q[:, bi][:, [3, 0, 1, 2]]
            for i in range(4):
                fill(add(dp, i, b), frames, wxyz[:, i])
            if b == 'Hips':
                dp = 'pose.bones["%s"].location' % b
                for i in range(3):
                    fill(add(dp, i, b), frames, loc[:, i])
        tr = rig.animation_data.nla_tracks.new()
        tr.name = name
        st = tr.strips.new(name, 0, act)
        if slot is not None:
            try:
                st.action_slot = slot
            except Exception as e:
                log('slot assign failed', e)
        st.action_frame_start = 0; st.action_frame_end = T - 1
        names.append((name, T))
    return names


def export_anims():
    src = os.path.join(C.WORK, 'chars', 'chamo.blend')
    bpy.ops.wm.open_mainfile(filepath=src)
    sc = bpy.context.scene
    sc.render.fps = FPS; sc.render.fps_base = 1.0
    rig = bpy.data.objects['chamo']
    for o in [o for o in bpy.data.objects if o.type == 'MESH']:
        bpy.data.objects.remove(o, do_unlink=True)
    for pb in rig.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    # tiny dummy mesh skinned to Hips (some loaders want a skin user)
    me = bpy.data.meshes.new('anims_dummy')
    h = rig.data.bones['Hips'].head_local
    me.from_pydata([(h.x - 0.01, h.y, h.z), (h.x + 0.01, h.y, h.z), (h.x, h.y, h.z + 0.01)], [], [(0, 1, 2)])
    dm = bpy.data.objects.new('anims_dummy', me)
    sc.collection.objects.link(dm)
    dm.parent = rig
    g = dm.vertex_groups.new(name='Hips'); g.add([0, 1, 2], 1.0, 'REPLACE')
    mod = dm.modifiers.new('Armature', 'ARMATURE'); mod.object = rig
    rig.name = 'rig'
    clips = load_clips(rig)
    sc.frame_start = 0
    sc.frame_end = max(t for _, t in clips) - 1
    out = os.path.join(C.OUT, 'anims.glb')
    export_glb(out, [rig, dm], animations=True)
    removed = strip_anim_channels(out)
    js, _ = read_glb(out)
    log('anims.glb', '%.2f MB' % (os.path.getsize(out) / 1e6), 'removed channels', removed,
        [(a['name'], len(a['channels'])) for a in js.get('animations', [])])
    return clips


def write_anims_json(char_info):
    clips = []
    for f in sorted(glob.glob(os.path.join(C.WORK, 'clips', '*.json'))):
        clips.append(C.load_json(f))
    path = os.path.join(C.OUT, 'anims.json')
    prev = C.load_json(path) if os.path.exists(path) else {}
    chars = prev.get('characters', {})
    for k, v in (char_info or {}).items():
        if v:
            chars.setdefault(k, {}).update(v)
    sock = os.path.join(C.WORK, 'chars', 'sockets.json')
    if os.path.exists(sock):
        for k, v in C.load_json(sock).items():
            chars.setdefault(k, {}).update(v)
    data = dict(version=1, fps=FPS, units='meters', up='+Y', forward='+Z',
                skeleton=dict(bones=C.BONES_ALL, root='Hips', rest_pose='A-pose (MakeHuman default: arms ~45 deg down, elbows slightly bent)'),
                characters=chars, clips=clips)
    C.save_json(path, data, indent=1)
    log('anims.json', len(clips), 'clips')


def main():
    what = [a for a in sys.argv[1:] if not a.startswith('-')] or ['chars', 'anims']
    info = {}
    if 'chars' in what:
        for n in CHARS:
            info[n] = export_character(n)
    if 'anims' in what:
        export_anims()
    write_anims_json(info)


if __name__ == '__main__':
    main()
