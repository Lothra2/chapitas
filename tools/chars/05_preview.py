#!/usr/bin/env python3
"""Stage 05: verification renders and GLB validation.

  python3 05_preview.py compare [clip ...]     source frame | retargeted main character from the reconstructed camera
                        [--char=yo --frames=a-b --step=2 --crop=x0,y0,x1,y1]   a stretch of source frames, cropped
  python3 05_preview.py sheet [clip ...] [--views=back,q45,side,front --char=yo --count=20 --frames=a-b --step=4]
                                               contact sheets (default views: back, q45, side; frames = clip frames)
  python3 05_preview.py overlay [clip ...] [--frames=a-b --crop=x0,y0,x1,y1 --cols=6 --w=360 --step=1]
                                               stick figure of the solved clip over the reference frames
  python3 05_preview.py chars [name ...]       turnarounds (rest + extreme poses)
  python3 05_preview.py faces [name ...]       face morph grid (neutral, 12 morphs, 3 mixes)
  python3 05_preview.py hands [name ...]       right hand close-ups: fist, bent wrist, twisted hand, pinch
  python3 05_preview.py clip [clip ...]        8-frame contact sheet per clip (three-quarter view)
  python3 05_preview.py validate               re-import every GLB in a fresh scene and print stats
"""
import bpy, os, sys, json, glob, math, time
import numpy as np
from mathutils import Matrix, Vector, Quaternion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chapi_common as C
import chapi_render as RR

C2B = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)    # char (Y up, +Z fwd) -> blender (Z up, -Y fwd)


def log(*a):
    print('[05]', *a, flush=True)


def open_char(name='chamo'):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(C.WORK, 'chars', name + '.blend'))
    rig = bpy.data.objects[name]
    for pb in rig.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    return rig


def load_clip(name):
    d = np.load(os.path.join(C.WORK, 'clips', name + '.npz'), allow_pickle=True)
    meta = C.load_json(os.path.join(C.WORK, 'clips', name + '.json'))
    return d, meta


def apply_pose(rig, clip, fi, loc_scale=1.0):
    q = clip['quats'][fi]; bones = [str(b) for b in clip['bones']]
    for bi, b in enumerate(bones):
        pb = rig.pose.bones.get(b)
        if pb is None:
            continue
        x, y, z, w = q[bi]
        pb.rotation_quaternion = (w, x, y, z)
        if b == 'Hips':
            pb.location = Vector(clip['loc'][fi]) * loc_scale
    bpy.context.view_layer.update()


def set_camera_from_char(cam, pos_char, R_c2w, focal, img_h):
    """Camera given in char space: pos (3,), R_c2w columns = camera x(right), y(down), z(forward) axes."""
    Rb = C2B @ np.column_stack([R_c2w[:, 0], -R_c2w[:, 1], -R_c2w[:, 2]])
    Mw = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            Mw[i][j] = Rb[i, j]
    p = C2B @ np.asarray(pos_char, float)
    Mw[0][3], Mw[1][3], Mw[2][3] = p
    cam.matrix_world = Mw
    cam.data.sensor_fit = 'VERTICAL'
    cam.data.angle = 2 * math.atan((img_h / 2) / focal)
    cam.data.clip_start = 0.05; cam.data.clip_end = 100


def tile(images, cols, labels=None, pad=4, bg=(30, 30, 30)):
    from PIL import Image, ImageDraw
    w = max(i.size[0] for i in images); h = max(i.size[1] for i in images)
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * (w + pad) + pad, rows * (h + pad) + pad), bg)
    dr = ImageDraw.Draw(sheet)
    for k, im in enumerate(images):
        x = pad + (k % cols) * (w + pad); y = pad + (k // cols) * (h + pad)
        sheet.paste(im, (x, y))
        if labels:
            dr.rectangle([x, y, x + 8 * len(labels[k]) + 6, y + 14], fill=(0, 0, 0))
            dr.text((x + 3, y + 1), labels[k], fill=(255, 255, 0))
    return sheet


def pick_frames(T, meta, n=12):
    idx = set(int(round(i)) for i in np.linspace(0, T - 1, n))
    for k, v in (meta.get('events') or {}).items():
        if k.startswith('t_') and isinstance(v, (int, float)):
            idx.add(int(np.clip(round(v * meta['fps']), 0, T - 1)))
    return sorted(idx)


def cmd_compare(names, char='chamo', span=None, step=1, crop=None):
    """span = (first, last) source frame, every `step`; crop = (x0, y0, x1, y1) in the 1080x1920 space."""
    from PIL import Image
    for name in names:
        clip, meta = load_clip(name)
        if 'cam_pos' not in clip.files:
            log('no camera for', name)
            continue
        rig = open_char(char)
        ls = 1.0
        if char != 'chamo':
            ls = C.load_json(os.path.join(C.WORK, 'chars', char + '_skeleton.json'))['hips_height'] / C.load_json(os.path.join(C.WORK, 'chars', 'chamo_skeleton.json'))['hips_height']
        sc = RR.setup_scene(res=(405, 720), samples=12)
        T = clip['quats'].shape[0]
        vid = meta['source_id']
        ok = np.nonzero(np.isfinite(clip['src_times']))[0]          # the part of the clip that follows the video
        frames = [f for f in pick_frames(int(ok[-1]) + 1, meta, 12) if np.isfinite(clip['src_times'][f])]
        if span:
            st = clip['src_times'] * 30.0
            frames = [int(ok[np.argmin(np.abs(st[ok] - sf))]) for sf in range(span[0], span[1] + 1, step)]
        tw, th = 405, 720
        if crop:                                                    # render only that part of the picture, larger
            x0, y0, x1, y1 = crop
            k = 720.0 / (y1 - y0) * 0.75
            sc.render.resolution_x, sc.render.resolution_y = int(round(1080 * k)), int(round(1920 * k))
            sc.render.use_border = True; sc.render.use_crop_to_border = True
            sc.render.border_min_x, sc.render.border_max_x = x0 / 1080.0, x1 / 1080.0
            sc.render.border_min_y, sc.render.border_max_y = 1 - y1 / 1920.0, 1 - y0 / 1920.0
            tw, th = int(round((x1 - x0) * k)), int(round((y1 - y0) * k))
        tiles, labels = [], []
        tmp = os.path.join(C.WORK, 'tmp_render_%s.jpg' % name)
        for fi in frames:
            apply_pose(rig, clip, fi, ls)
            set_camera_from_char(sc.camera, clip['cam_pos'], clip['cam_R'], float(clip['focal']), 1920)
            RR.render(tmp)
            r = Image.open(tmp).convert('RGB').resize((tw, th))
            sf = float(clip['src_times'][fi]) * 30.0
            src = Image.open(os.path.join(C.WORK, 'frames', vid, 'f_%04d.jpg' % int(round(sf)))).convert('RGB')
            if crop:
                q = src.size[0] / 1080.0
                src = src.crop((int(crop[0] * q), int(crop[1] * q), int(crop[2] * q), int(crop[3] * q)))
            src = src.resize((tw, th))
            both = Image.new('RGB', (2 * tw, th)); both.paste(src, (0, 0)); both.paste(r, (tw, 0))
            tiles.append(both)
            ev = [k for k, v in (meta.get('events') or {}).items() if k.startswith('t_') and isinstance(v, (int, float)) and int(round(v * meta['fps'])) == fi]
            labels.append('%s f%d (src %.1f) %s' % (name, fi, sf, ' '.join(ev)))
        out = os.path.join(C.PREVIEWS, 'compare_%s%s%s.jpg' % (name, '' if char == 'chamo' else '_' + char, '_%d-%d' % span if span else ''))
        tile(tiles, 4, labels).save(out, quality=85)
        sc.render.use_border = False; sc.render.use_crop_to_border = False
        log('wrote', out)


def cmd_overlay(names, frames=None, crop=None, cols=6, tile_w=360, step=1):
    """Stick figure of the solved clip drawn over the reference frames (2D check of the retarget).
    frames = (first, last) source frame; crop = (x0, y0, x1, y1) in the 1080x1920 space of the landmarks."""
    from PIL import Image, ImageDraw
    for name in names:
        clip, meta = load_clip(name)
        if 'cam_pos' not in clip.files or 'pts' not in clip.files:
            log('no camera or points for', name)
            continue
        vid = meta['source_id']
        nm = [str(x) for x in clip['pts_names']]
        P = clip['pts'].astype(float)
        cam = clip['cam_pos'].astype(float); Rc = clip['cam_R'].astype(float); focal = float(clip['focal'])
        q = (P - cam) @ Rc                      # camera space: x right, y down, z away
        uv = np.stack([540 + focal * q[..., 0] / q[..., 2], 960 + focal * q[..., 1] / q[..., 2]], axis=-1)
        st = clip['src_times'] * 30.0
        ok = np.nonzero(np.isfinite(st))[0]
        a, b = frames or (int(np.ceil(st[ok[0]])), int(np.floor(st[ok[-1]])))
        x0, y0, x1, y1 = crop or (0, 0, 1080, 1920)
        th = int(round(tile_w * (y1 - y0) / (x1 - x0)))
        k = tile_w / float(x1 - x0)
        segs = [(('RightArm', 'RightForeArm', 'RightHand', 'RightTip'), (255, 40, 40)), (('LeftArm', 'LeftForeArm', 'LeftHand', 'LeftTip'), (60, 120, 255)),
                (('RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase', 'RightToeTip'), (255, 160, 0)), (('LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'LeftToeTip'), (0, 220, 220)),
                (('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head', 'head_top'), (255, 255, 255)), (('LeftArm', 'RightArm'), (255, 255, 255)), (('LeftUpLeg', 'RightUpLeg'), (255, 255, 255))]
        tiles = []
        for sf in range(a, b + 1, step):
            fi = int(ok[np.argmin(np.abs(st[ok] - sf))])
            im = Image.open(os.path.join(C.WORK, 'frames', vid, 'f_%04d.jpg' % sf)).convert('RGB')
            sx = im.size[0] / 1080.0
            im = im.crop((int(x0 * sx), int(y0 * sx), int(x1 * sx), int(y1 * sx))).resize((tile_w, th))
            dr = ImageDraw.Draw(im)
            for chain, col in segs:
                pl = [((uv[fi, nm.index(c), 0] - x0) * k, (uv[fi, nm.index(c), 1] - y0) * k) for c in chain if c in nm]
                dr.line(pl, fill=col, width=2)
                for pt in pl:
                    dr.ellipse([pt[0] - 2, pt[1] - 2, pt[0] + 2, pt[1] + 2], outline=col)
            for c, col in (('pinch', (0, 255, 0)), ('eye_l', (255, 255, 0)), ('eye_r', (255, 255, 0))):
                if c in nm:
                    pt = ((uv[fi, nm.index(c), 0] - x0) * k, (uv[fi, nm.index(c), 1] - y0) * k)
                    dr.ellipse([pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3], fill=col)
            dr.rectangle([0, 0, 92, 13], fill=(0, 0, 0)); dr.text((2, 1), 'src %d  f%d' % (sf, fi), fill=(255, 255, 0))
            tiles.append(im)
        out = os.path.join(C.PREVIEWS, 'compare_overlay_%s.jpg' % name)
        tile(tiles, cols, pad=2).save(out, quality=88)
        log('wrote', out, len(tiles), 'frames')


def cmd_sheet(names, views=('back', 'q45', 'side'), char='chamo', count=15, rng=None, step=4):
    from PIL import Image
    for name in names:
        clip, meta = load_clip(name)
        rig = open_char(char)
        ls = 1.0
        if char != 'chamo':
            ls = C.load_json(os.path.join(C.WORK, 'chars', char + '_skeleton.json'))['hips_height'] / C.load_json(os.path.join(C.WORK, 'chars', 'chamo_skeleton.json'))['hips_height']
        sc = RR.setup_scene(res=(360, 480), samples=10)
        T = clip['quats'].shape[0]
        frames = pick_frames(T, meta, count)
        if rng:                                            # a stretch of clip frames instead
            frames = list(range(rng[0], min(rng[1], T - 1) + 1, step))
        root = clip['root']
        ctr = (root.min(0) + root.max(0)) / 2
        span = float(np.linalg.norm(root.max(0) - root.min(0)))
        dist = 3.6 + span
        for view in views:
            ang = {'back': 180.0, 'q45': 40.0, 'side': 90.0, 'front': 0.0}[view]
            # camera position in char space: angle measured from +Z (front) toward +X
            a = math.radians(ang)
            eye_c = np.array([ctr[0] + math.sin(a) * dist, 1.25, ctr[2] + math.cos(a) * dist])
            tgt_c = np.array([ctr[0], 0.95, ctr[2]])
            RR.look_at(sc.camera, C2B @ eye_c, C2B @ tgt_c, fov_deg=36)
            tiles, labels = [], []
            tmp = os.path.join(C.WORK, 'tmp_render_%s_%d.jpg' % (name, os.getpid()))
            for fi in frames:
                apply_pose(rig, clip, fi, ls)
                RR.render(tmp)
                tiles.append(Image.open(tmp).convert('RGB'))
                labels.append('f%d %.2fs' % (fi, fi / meta['fps']))
            out = os.path.join(C.PREVIEWS, 'sheet_%s_%s%s%s.jpg' % (name, view, '' if char == 'chamo' else '_' + char, '_%d-%d' % rng if rng else ''))
            tile(tiles, 5, labels).save(out, quality=85)
            log('wrote', out)


def cmd_validate():
    for f in sorted(glob.glob(os.path.join(C.OUT, '*.glb'))):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=f)
        arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
        meshes = [o for o in bpy.data.objects if o.type == 'MESH']
        tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes)
        mats = sorted(set(s.material.name for o in meshes for s in o.material_slots if s.material))
        imgs = [(i.name, tuple(i.size)) for i in bpy.data.images if i.size[0] > 0]
        print('==', os.path.basename(f), '%.2f MB' % (os.path.getsize(f) / 1e6))
        for a in arms:
            names = [b.name for b in a.data.bones]
            missing = [b for b in C.BONES_ALL if b not in names]
            extra = [b for b in names if b not in C.BONES_ALL]
            print('   armature', a.name, 'bones', len(names), 'missing', missing, 'extra', extra)
            print('   Hips rest head (blender, m):', tuple(round(x, 4) for x in (a.matrix_world @ a.data.bones['Hips'].head_local)))
        zmax = max([(o.matrix_world @ v.co).z for o in meshes for v in o.data.vertices] or [0])
        zmin = min([(o.matrix_world @ v.co).z for o in meshes for v in o.data.vertices] or [0])
        print('   meshes', [(o.name, len(o.data.vertices)) for o in meshes])
        print('   tris', tris, 'materials', len(mats), mats, 'z range %.3f..%.3f' % (zmin, zmax))
        print('   images', imgs)
        sk = [(o.name, [k.name for k in o.data.shape_keys.key_blocks]) for o in meshes if o.data.shape_keys]
        if sk:
            print('   morph targets', sk)
        maxinf = 0
        for o in meshes:
            for v in o.data.vertices:
                maxinf = max(maxinf, len([g for g in v.groups if g.weight > 0]))
        print('   max influences', maxinf)
        acts = [(a.name, round((a.frame_range[1] - a.frame_range[0]) / bpy.context.scene.render.fps, 3)) for a in bpy.data.actions]
        if acts:
            print('   animations (name, seconds @%dfps):' % bpy.context.scene.render.fps, acts)


MORPH_NAMES = ['blinkL', 'blinkR', 'browUp', 'browDown', 'squint', 'smile', 'smirkL', 'mouthOpen', 'mouthWide', 'mouthO', 'frown', 'grit']
MIXES = [('effort', {'grit': 1, 'browDown': 1, 'squint': 1}), ('mock', {'smirkL': 1, 'browUp': 1}), ('shout', {'mouthWide': 1, 'browUp': 1})]


def set_morphs(d):
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.data.shape_keys:
            for kb in o.data.shape_keys.key_blocks:
                if kb.name != 'Basis':
                    kb.value = float(d.get(kb.name, 0.0))


def cmd_faces(names):
    from PIL import Image
    for name in names:
        rig = open_char(name)
        sc = RR.setup_scene(res=(320, 384), samples=24, ground=False)
        hl = bpy.data.lights.new('PrevHead', 'SUN'); hl.energy = 1.6
        try:
            hl.use_shadow = False
        except Exception:
            pass
        ho = bpy.data.objects.new('PrevHead', hl); sc.collection.objects.link(ho)
        ho.rotation_euler = (math.radians(84), 0, math.radians(8))
        el = rig.data.bones['LeftEye'].head_local; er = rig.data.bones['RightEye'].head_local
        c = (el + er) / 2
        tests = [('neutral', {})] + [(m, {m: 1.0}) for m in MORPH_NAMES] + MIXES
        tiles, labels = [], []
        tmp = os.path.join(C.WORK, 'tmp_face_%s.jpg' % name)
        for label, d in tests:
            set_morphs(d)
            RR.look_at(sc.camera, (c.x + 0.10, c.y - 0.60, c.z - 0.01), (c.x, c.y + 0.02, c.z - 0.035), fov_deg=26)
            RR.render(tmp)
            tiles.append(Image.open(tmp).convert('RGB'))
            labels.append(label)
        out = os.path.join(C.PREVIEWS, 'faces_%s.jpg' % name)
        tile(tiles, 4, labels).save(out, quality=88)
        log('wrote', out)


def cmd_chars(names):
    """Turnaround: rest pose + two extreme poses (leg kick of pitch_yo_a, release of pitch_yo_b)."""
    from PIL import Image
    for name in names:
        rig = open_char(name)
        sk = C.load_json(os.path.join(C.WORK, 'chars', name + '_skeleton.json'))
        rk = C.load_json(os.path.join(C.WORK, 'chars', 'chamo_skeleton.json'))
        ls = sk['hips_height'] / rk['hips_height']
        sc = RR.setup_scene(res=(300, 500), samples=14)
        poses = [('rest', None, 0)]
        for clipname, ev in (('pitch_yo_a', 't_leg_peak'), ('pitch_yo_b', 't_release')):
            p = os.path.join(C.WORK, 'clips', clipname + '.npz')
            if os.path.exists(p):
                clip, meta = load_clip(clipname)
                t = (meta.get('events') or {}).get(ev, meta['duration'] * 0.5)
                poses.append((clipname, clip, int(round(t * meta['fps']))))
        tiles, labels = [], []
        tmp = os.path.join(C.WORK, 'tmp_char_%s.jpg' % name)
        for label, clip, fi in poses:
            if clip is not None:
                apply_pose(rig, clip, min(fi, clip['quats'].shape[0] - 1), ls)
                root = clip['root'][min(fi, clip['quats'].shape[0] - 1)] * ls
            else:
                root = np.array([0, sk['hips_height'], 0.0])
            for view, ang in (('front', 0.0), ('side', 90.0), ('back', 180.0), ('3/4', 40.0)):
                a = math.radians(ang)
                h = sk['height']
                eye_c = np.array([root[0] + math.sin(a) * 3.3, h * 0.62, root[2] + math.cos(a) * 3.3])
                tgt_c = np.array([root[0], h * 0.52, root[2]])
                RR.look_at(sc.camera, C2B @ eye_c, C2B @ tgt_c, fov_deg=36)
                RR.render(tmp)
                tiles.append(Image.open(tmp).convert('RGB'))
                labels.append('%s %s %s' % (name, label, view))
        out = os.path.join(C.PREVIEWS, 'char_%s.jpg' % name)
        tile(tiles, 4, labels).save(out, quality=86)
        log('wrote', out)


def cmd_hands(names):
    """Skin check of the right hand and forearm: closed fist, the fist with the wrist bent 40 degrees each way,
    the hand turned 80 degrees about its long axis (hand bone alone, then half of it on the forearm as the clips
    do) and the pinch of the pitching hand.  Two views per pose."""
    from PIL import Image
    import chapi_mocap as M, chapi_rig as G
    AX = dict(X=(1, 0, 0), Y=(0, 1, 0), Z=(0, 0, 1))
    tests = [('rest', 'relaxed', {}), ('fist', 'fist', {}),
             ('fist, wrist 40 X', 'fist', {'RightHand': ('X', 40)}), ('fist, wrist -40 X', 'fist', {'RightHand': ('X', -40)}),
             ('fist, wrist 40 Z', 'fist', {'RightHand': ('Z', 40)}), ('fist, wrist -40 Z', 'fist', {'RightHand': ('Z', -40)}),
             ('hand alone 80', 'relaxed', {'RightHand': ('Y', 80)}), ('hand alone -80', 'relaxed', {'RightHand': ('Y', -80)}),
             ('forearm 40 + hand 40', 'relaxed', {'RightForeArm': ('Y', 40), 'RightHand': ('Y', 40)}),
             ('forearm -40 + hand -40', 'relaxed', {'RightForeArm': ('Y', -40), 'RightHand': ('Y', -40)}),
             ('pinch', 'pinch', {}), ('pinch, wrist 40 X', 'pinch', {'RightHand': ('X', 40)})]
    for name in names:
        rig = open_char(name)
        skel = M.Skeleton(os.path.join(C.WORK, 'chars', name + '_skeleton.json')); rg = G.Rig(skel)
        sc = RR.setup_scene(res=(340, 340), samples=14)
        tmp = os.path.join(C.WORK, 'tmp_hand_%s.jpg' % name)
        tiles, labels = [], []
        for label, fingers, extra in tests:
            P = rg.rest_pose(); P['fgR'] = rg.fg(fingers)[None]
            bk = rg.bake(P)
            apply_pose(rig, dict(quats=bk['quats'], bones=np.array(skel.order), loc=bk['loc']), 0)
            for b, (ax, deg) in extra.items():
                pb = rig.pose.bones[b]
                pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(AX[ax], math.radians(deg))
            bpy.context.view_layer.update()
            w = bk['heads']['RightHand'][0]; e = bk['heads']['RightForeArm'][0]
            tgt = w + 0.12 * (w - e) / np.linalg.norm(w - e) - 0.25 * (w - e)
            for view, off in (('outside', (-0.50, 0.22, 0.52)), ('inside', (0.42, -0.10, 0.58))):
                RR.look_at(sc.camera, C2B @ (tgt + np.array(off)), C2B @ tgt, fov_deg=26)
                RR.render(tmp)
                tiles.append(Image.open(tmp).convert('RGB'))
                labels.append('%s, %s' % (label, view))
        out = os.path.join(C.PREVIEWS, 'hands_%s.jpg' % name)
        tile(tiles, 6, labels).save(out, quality=88)
        if os.path.exists(tmp):
            os.remove(tmp)
        log('wrote', out)


def cmd_clip(names, char='chamo', n=8):
    from PIL import Image
    rig = None
    for name in names:
        clip, meta = load_clip(name)
        if rig is None:
            rig = open_char(char)
            sc = RR.setup_scene(res=(300, 400), samples=10)
            add_props(rig)
        T = clip['quats'].shape[0]
        frames = [int(round(i)) for i in np.linspace(0, T - 1, n)]
        root = clip['root']
        ctr = (root.min(0) + root.max(0)) / 2
        span = float(np.linalg.norm((root.max(0) - root.min(0))[[0, 2]]))
        dist = 3.5 + span
        ang = math.radians(meta.get('preview_angle', 35.0))
        eye_c = np.array([ctr[0] + math.sin(ang) * dist, 1.3, ctr[2] + math.cos(ang) * dist])
        tgt_c = np.array([ctr[0], 0.9, ctr[2]])
        RR.look_at(sc.camera, C2B @ eye_c, C2B @ tgt_c, fov_deg=34)
        show_props(meta)
        tiles, labels = [], []
        tmp = os.path.join(C.WORK, 'tmp_clip_%s.jpg' % char)
        for fi in frames:
            apply_pose(rig, clip, fi)
            set_morphs(face_at(meta, fi / meta['fps']))
            RR.render(tmp)
            tiles.append(Image.open(tmp).convert('RGB'))
            labels.append('%s %.2fs' % (name, fi / meta['fps']))
        out = os.path.join(C.PREVIEWS, 'clip_%s.jpg' % name)
        tile(tiles, 8, labels).save(out, quality=84)
        log('wrote', out)


def face_at(meta, t):
    """Optional suggested face curve of a clip (list of [t, {morph: value}]) -> morph dict at time t."""
    keys = meta.get('face') or []
    if not keys:
        return {}
    ts = [k[0] for k in keys]
    if t <= ts[0]:
        return keys[0][1]
    if t >= ts[-1]:
        return keys[-1][1]
    i = max(j for j in range(len(ts)) if ts[j] <= t)
    a, b = keys[i], keys[i + 1]
    u = (t - a[0]) / max(b[0] - a[0], 1e-6)
    names = set(a[1]) | set(b[1])
    return {n: a[1].get(n, 0.0) * (1 - u) + b[1].get(n, 0.0) * u for n in names}


def add_props(rig):
    """Preview-only props: a 24 mm stick in the left hand socket and a cap in the right-hand pinch point."""
    p = os.path.join(C.OUT, 'anims.json')                    # the sockets as published by stage 04
    if not os.path.exists(p):
        return
    sk = C.load_json(p).get('characters', {}).get(rig.name, {}).get('sockets')
    if not sk:
        return
    mat = bpy.data.materials.new('PrevStick'); mat.use_nodes = True
    mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.75, 0.6, 0.35, 1)
    # stick: 1.15 m long, knob 0.06 m below the centre of the left fist, sticking out on the thumb side
    me = bpy.data.meshes.new('PrevStick')
    bm_ = __import__('bmesh').new()
    __import__('bmesh').ops.create_cone(bm_, cap_ends=True, segments=10, radius1=0.012, radius2=0.012, depth=1.15)
    bm_.to_mesh(me); bm_.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new('PrevStick', me)
    bpy.context.scene.collection.objects.link(ob)
    s = sk['LeftHand']
    place_in_bone(ob, rig, 'LeftHand', s['stick_point'], s['stick_axis'], along=1.15 / 2 - 0.06)
    me2 = bpy.data.meshes.new('PrevCap')
    bm_ = __import__('bmesh').new()
    __import__('bmesh').ops.create_cone(bm_, cap_ends=True, segments=12, radius1=0.0135, radius2=0.0135, depth=0.006)
    bm_.to_mesh(me2); bm_.free()
    m2 = bpy.data.materials.new('PrevCap'); m2.use_nodes = True
    m2.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.8, 0.7, 0.2, 1)
    m2.node_tree.nodes['Principled BSDF'].inputs['Metallic'].default_value = 0.9
    me2.materials.append(m2)
    ob2 = bpy.data.objects.new('PrevCap', me2)
    bpy.context.scene.collection.objects.link(ob2)
    s = sk['RightHand']
    place_in_bone(ob2, rig, 'RightHand', s['pinch_point'], s['palm_normal'], along=0.0)


def place_in_bone(ob, rig, bone, point, axis, along=0.0):
    """Parent ob to a bone. point/axis are given in glTF bone space (= Blender bone-local axes);
    the object's local Z (cone axis) is aligned with `axis` and its centre moved `along` the axis."""
    b = rig.data.bones[bone]
    ob.parent = rig
    ob.parent_type = 'BONE'
    ob.parent_bone = bone
    ax = Vector(axis).normalized()
    q = Vector((0, 0, 1)).rotation_difference(ax)
    M = Matrix.Translation(Vector(point) + ax * along) @ q.to_matrix().to_4x4()
    # bone-parented objects are relative to the bone TAIL: shift back by the bone length along local Y
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.matrix_basis = Matrix.Translation(Vector((0, -b.length, 0))) @ M


def show_props(meta):
    kind = meta.get('props', '')
    for n, k in (('PrevStick', 'stick'), ('PrevCap', 'cap')):
        o = bpy.data.objects.get(n)
        if o is not None:
            o.hide_render = k not in kind


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    cmd = args[0] if args else 'validate'
    rest = args[1:]
    all_clips = [os.path.splitext(os.path.basename(f))[0] for f in sorted(glob.glob(os.path.join(C.WORK, 'clips', '[!_]*.npz')))]
    char = ([a[7:] for a in sys.argv if a.startswith('--char=')] or ['chamo'])[0]
    opt = {a.split('=')[0][2:]: a.split('=')[1] for a in sys.argv if a.startswith('--') and '=' in a}
    fr = tuple(int(x) for x in opt['frames'].split('-')) if 'frames' in opt else None
    cr = tuple(int(x) for x in opt['crop'].split(',')) if 'crop' in opt else None
    if cmd == 'compare':
        cmd_compare(rest or all_clips, char, fr, int(opt.get('step', 1)), cr)
    elif cmd == 'overlay':
        cmd_overlay(rest or all_clips, fr, cr, int(opt.get('cols', 6)), int(opt.get('w', 360)), int(opt.get('step', 1)))
    elif cmd == 'sheet':
        views = [a[8:].split(',') for a in sys.argv if a.startswith('--views=')]
        cmd_sheet(rest or all_clips, *(views[:1] or [('back', 'q45', 'side')]), char=char, count=int(opt.get('count', 15)),
                  rng=fr, step=int(opt.get('step', 4)))
    elif cmd == 'validate':
        cmd_validate()
    elif cmd == 'faces':
        cmd_faces(rest or ['chamo', 'goleo', 'gian'])
    elif cmd == 'chars':
        cmd_chars(rest or ['chamo', 'goleo', 'gian'])
    elif cmd == 'hands':
        cmd_hands(rest or ['chamo', 'goleo', 'gian'])
    elif cmd == 'clip':
        cmd_clip(rest or all_clips)


if __name__ == '__main__':
    main()
