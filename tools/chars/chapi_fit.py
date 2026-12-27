"""Garment fit under deformation: a set of stress poses and a test that finds skin showing through cloth.
The poses are: hand-made stress poses, the poses of the game captured on its lab page (lab_poses.json, when it
is there) and the frames of the clips made for that character (work/clips/<..>_<name>_<..>.npz, when stage 02
has run: so build the characters, make the clips, and build the character of the clips once more).

The body keeps a strip of skin under every cloth edge (collar, sleeves, hem, leg openings); everything deeper
is deleted (03_characters.hide_under).  refine() poses the finished character in the stress poses, looks for
strip vertices that come out through the cloth (cloth found just below the skin along the inward normal) and
pushes them deeper in the rest pose, until none is left."""
import os, glob
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import chapi_mocap as M
import chapi_rig as G
from chapi_rig import eul, unit

LAB_POSES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab_poses.json')
CLIPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work', 'clips')
ATTR = 'chapi_cov'          # per-vertex float on the body: 1 + depth (m) below the nearest cloth edge, 0 = bare skin


def stress_poses(rig):
    """[(label, P)] single-frame control poses: the positions the game and the clips really reach."""
    h = rig.s.head
    shL = h['LeftArm'] - h['Spine2']; shR = h['RightArm'] - h['Spine2']

    def hang(Q, dl=(0.04, -0.50, 0.04), dr=(-0.04, -0.50, 0.04)):
        rig.set_hand(Q, 'Left', shL + np.array(dl), (0, -1, 0.1), (-1, 0, 0), pole=(0.3, 0, -1))
        rig.set_hand(Q, 'Right', shR + np.array(dr), (0, -1, 0.1), (1, 0, 0), pole=(-0.3, 0, -1))
        return Q
    out = []
    Q = rig.rest_pose(); Q['Rc'] = eul(60, 0, 0)[None]; hang(Q); out.append(('twist 60', Q))
    Q = rig.rest_pose(); Q['Rc'] = eul(-60, 0, 0)[None]; hang(Q); out.append(('twist -60', Q))
    Q = rig.rest_pose(); Q['Rp'] = eul(0, 14, 0)[None]; Q['Rc'] = eul(0, 18, 0)[None]; Q['pel'][0, 2] -= 0.08; hang(Q); out.append(('lean 32', Q))
    Q = rig.rest_pose()          # arms crossed in front of the chest, elbows bent to about 40 degrees
    rig.set_hand(Q, 'Right', shL + np.array([-0.10, -0.10, 0.24]), (1, 0.5, -0.2), (0, 0, -1), pole=(-0.3, -1, 0.3))
    rig.set_hand(Q, 'Left', shR + np.array([0.12, -0.20, 0.27]), (-1, 0.4, -0.2), (0, 0, -1), pole=(0.3, -1, 0.3))
    out.append(('arms across', Q))
    Q = rig.rest_pose()          # hands on the chest, elbows fully bent and out
    rig.set_hand(Q, 'Right', shR + np.array([0.10, -0.06, 0.17]), (1, 0.6, 0), (0, 0, -1), pole=(-1, -0.5, 0))
    rig.set_hand(Q, 'Left', shL + np.array([-0.10, -0.06, 0.17]), (-1, 0.6, 0), (0, 0, -1), pole=(1, -0.5, 0))
    out.append(('elbows 40', Q))
    Q = rig.rest_pose(); Q['pel'][0] += (0, -0.10, -0.06); Q['Rp'] = eul(-10, 12, 0)[None]; Q['Rc'] = eul(-28, 10, 0)[None]; Q['Rh'] = eul(70, -5, 0)[None]
    rig.set_hand(Q, 'Right', shR + np.array([0.05, 0.02, 0.20]), (0.2, 1, 0), (1, 0, 0), pole=(-0.6, -0.6, -0.5))
    rig.set_hand(Q, 'Left', shR + np.array([0.10, -0.06, 0.22]), (-0.3, 1, 0), (-1, 0, -0.2), pole=(0.3, -1, 0.3))
    Q['fgL'] = rig.fg('fist')[None]; Q['fgR'] = rig.fg('fist')[None]; Q['shr'][:] = 0.08
    out.append(('bat stance', Q))
    Q = rig.rest_pose(); Q['Rp'] = eul(35, 4, 0)[None]; Q['Rc'] = eul(30, 6, 0)[None]          # contact: both arms extended forward-left
    rig.set_hand(Q, 'Right', shL + np.array([0.10, -0.22, 0.46]), (0.5, -0.1, 1), (-1, 0, 0.3), pole=(-0.3, -1, 0))
    rig.set_hand(Q, 'Left', shL + np.array([0.06, -0.26, 0.42]), (0.3, -0.1, 1), (0.6, 0, -1), pole=(0.6, -1, 0))
    Q['fgL'] = rig.fg('fist')[None]; Q['fgR'] = rig.fg('fist')[None]
    out.append(('contact', Q))
    Q = rig.rest_pose(); Q['Rc'] = eul(35, -6, 0)[None]
    rig.set_hand(Q, 'Right', shL + np.array([0.02, 0.26, 0.10]), (0.5, 1, 0), (0, 0, -1), pole=(-0.3, 0.5, 1))
    rig.set_hand(Q, 'Left', shL + np.array([0.12, 0.30, 0.02]), (-0.3, 1, 0.2), (1, 0, 0.2), pole=(1, 0.3, 0.3))
    Q['fgL'] = rig.fg('fist')[None]; Q['fgR'] = rig.fg('fist')[None]
    out.append(('follow through', Q))
    Q = rig.rest_pose(); Q['pel'][0] += (0, -0.08, 0.10); Q['Rp'] = eul(-25, 5, 0)[None]; Q['Rc'] = eul(-40, -8, -6)[None]; Q['Rh'] = eul(60, 0, 0)[None]
    rig.set_hand(Q, 'Right', shR + np.array([-0.22, 0.22, -0.20]), (0, 1, -0.4), (0.3, 0, 1), pole=(-0.8, -0.2, -0.6))
    rig.set_hand(Q, 'Left', shL + np.array([0.10, -0.05, 0.36]), (0.3, 0, 1), (0, -1, 0), pole=(0.6, -0.8, 0))
    Q['anL'][0] += (0.0, 0, 0.55); Q['fgR'] = rig.fg('pinch')[None]
    out.append(('pitch cocked', Q))
    Q = rig.rest_pose(); Q['Rc'] = eul(0, 6, 0)[None]            # leg kick: left knee up to the waist
    hang(Q)
    Q['anL'][0] = Q['anL'][0] + np.array([-0.06, 0.50, 0.16]); Q['RfL'] = eul(0, 25, 0)[None]
    Q['knL'][0] = unit(np.array([0.15, 0.3, 1.0]))
    out.append(('leg kick', Q))
    Q = rig.rest_pose(); Q['pel'][0] += (0, -0.36, -0.12); Q['Rp'] = eul(0, 28, 0)[None]; Q['Rc'] = eul(0, 14, 0)[None]; Q['Rh'] = eul(0, -30, 0)[None]
    rig.set_hand(Q, 'Right', shR + np.array([0.02, -0.30, 0.36]), (0.2, -0.5, 1), (0, -1, -0.3), pole=(-1, -0.2, 0))
    rig.set_hand(Q, 'Left', shL + np.array([-0.02, -0.30, 0.36]), (-0.2, -0.5, 1), (0, -1, -0.3), pole=(1, -0.2, 0))
    Q['knL'][0] = unit(np.array([0.5, 0, 1])); Q['knR'][0] = unit(np.array([-0.5, 0, 1]))
    out.append(('deep crouch', Q))
    Q = rig.rest_pose()
    rig.set_hand(Q, 'Right', (-0.30, 0.52, 0.06), (0.1, 1, 0), (0, 0, 1), pole=(-1, 0, -0.3))
    rig.set_hand(Q, 'Left', (0.30, 0.52, 0.06), (-0.1, 1, 0), (0, 0, 1), pole=(1, 0, -0.3))
    out.append(('arms up', Q))
    Q = rig.rest_pose()          # arms pulled back behind the body
    rig.set_hand(Q, 'Right', shR + np.array([-0.10, -0.30, -0.30]), (0, -0.6, -1), (1, 0, 0), pole=(-0.4, 0.3, -1))
    rig.set_hand(Q, 'Left', shL + np.array([0.10, -0.30, -0.30]), (0, -0.6, -1), (-1, 0, 0), pole=(0.4, 0.3, -1))
    out.append(('arms back', Q))
    for lab, Q in out:
        rig.fix_reach(Q, smooth_hz=None)
    return out


def set_pose(rigobj, rig, Q):
    bk = rig.bake(Q)
    for bi, b in enumerate(rig.s.order):
        pb = rigobj.pose.bones.get(b)
        if pb is None:
            continue
        pb.rotation_mode = 'QUATERNION'
        x, y, z, w = bk['quats'][0][bi]
        pb.rotation_quaternion = (w, x, y, z)
        if b == 'Hips':
            pb.location = Vector(bk['loc'][0])
    bpy.context.view_layer.update()


def clip_poses(name, step=6, loop_step=30):
    """[(label, (bones, quats xyzw, hips location))] frames of the clips whose name carries the character's id."""
    out = []
    for f in sorted(glob.glob(os.path.join(CLIPS, '[!_]*.npz'))):
        cn = os.path.splitext(os.path.basename(f))[0]
        if name not in cn.split('_'):
            continue
        d = np.load(f, allow_pickle=True)
        bones = [str(b) for b in d['bones']]
        import json
        loop = bool(json.load(open(f[:-4] + '.json')).get('loop'))       # a loop hardly moves: fewer frames
        for fi in range(0, d['quats'].shape[0], loop_step if loop else step):
            out.append(('%s f%d' % (cn, fi), (bones, d['quats'][fi], d['loc'][fi])))
    return out


def set_clip_pose(rigobj, cp):
    bones, quats, loc = cp
    for pb in rigobj.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0)
    for b, q in zip(bones, quats):
        pb = rigobj.pose.bones.get(b)
        if pb is None:
            continue
        x, y, z, w = q
        pb.rotation_quaternion = (w, x, y, z)
        if b == 'Hips':
            pb.location = Vector(loc)
    bpy.context.view_layer.update()


def clear_pose(rigobj):
    for pb in rigobj.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0); pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()


def deformed(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    me = obj.evaluated_get(dg).data
    n = len(me.vertices)
    co = np.empty(n * 3); me.vertices.foreach_get('co', co)
    nr = np.empty(n * 3); me.vertices.foreach_get('normal', nr)
    return co.reshape(-1, 3), nr.reshape(-1, 3)


def rest_coords(obj):
    n = len(obj.data.vertices)
    sk = obj.data.shape_keys
    co = np.empty(n * 3)
    if sk:
        sk.key_blocks[0].data.foreach_get('co', co)
    else:
        obj.data.vertices.foreach_get('co', co)
    nr = np.empty(n * 3); obj.data.vertices.foreach_get('normal', nr)
    return co.reshape(-1, 3), nr.reshape(-1, 3)


def offset_verts(obj, delta):
    """Add delta (nv,3) to the mesh and to every shape key."""
    n = len(obj.data.vertices)
    sk = obj.data.shape_keys
    if sk:
        for kb in sk.key_blocks:
            a = np.empty(n * 3); kb.data.foreach_get('co', a)
            kb.data.foreach_set('co', (a.reshape(-1, 3) + delta).ravel())
    a = np.empty(n * 3); obj.data.vertices.foreach_get('co', a)
    obj.data.vertices.foreach_set('co', (a.reshape(-1, 3) + delta).ravel())
    obj.data.update()


def cover_attr(obj):
    a = obj.data.attributes.get(ATTR)
    if a is None:
        return None
    out = np.empty(len(obj.data.vertices), np.float32)
    a.data.foreach_get('value', out)
    return np.where(out > 0.5, out - 1.0, -1.0)      # stored as depth + 1, 0 = bare skin


def scan(skins, covers, reach=0.015, near=0.045):
    """Poke depth per vertex of every skin mesh in the current pose (0 = fine).
    Only the cloth that lies over that skin in the rest pose counts (within `near`): an arm pressed into the
    chest finds the front of the shirt under its skin too, and that is not skin coming through its sleeve."""
    cos, polys, rcs = [], [], []
    base = 0
    for c in covers:
        co, _ = deformed(c)
        rc, _ = rest_coords(c)
        cos.append(co)
        ps = [tuple(p.vertices) for p in c.data.polygons]
        rcs += [rc[list(q)].mean(0) for q in ps]
        polys += [tuple(base + v for v in q) for q in ps]
        base += len(co)
    rcs = np.array(rcs)
    tree = BVHTree.FromPolygons([tuple(p) for p in np.concatenate(cos)], polys)
    out = []
    for o, cov in skins:
        co, nr = deformed(o)
        rs, _ = rest_coords(o)
        d = np.zeros(len(co))
        for i in np.nonzero(cov >= 0)[0]:
            n = Vector(nr[i]); p = Vector(co[i])
            loc, hn, idx, dist = tree.ray_cast(p + n * 0.0008, -n, reach)
            # the cloth's outer side lies just under the skin, and it is the cloth that covers this skin
            if loc is not None and hn.dot(n) > 0.2 and np.linalg.norm(rcs[idx] - rs[i]) < near:
                d[i] = dist + 0.0008
        out.append(d)
    return out


def refine(name, rigobj, skel_path, skins, covers, iters=8, margin=0.003, max_push=0.03, log=print, verbose=False):
    """skins: meshes carrying the ATTR attribute (body, head). Pushes poking strip vertices inwards in the
    rest pose (never more than max_push, and less close to the cloth edge, where the skin has to come out).
    Returns the report of the last scan: {pose: [count, max depth mm]}."""
    rig = G.Rig(M.Skeleton(skel_path))
    poses = [(lab, Q, None, None) for lab, Q in stress_poses(rig)]
    if os.path.exists(LAB_POSES):          # the game's procedural batter and pitcher, captured on its lab page
        import json
        poses += [(lab, None, lp, None) for lab, lp in json.load(open(LAB_POSES)).items()]
    cps = clip_poses(name)                 # the clips made for this character
    poses += [(lab, None, None, cp) for lab, cp in cps]
    log('  fit poses: %d, of which %d clip frames' % (len(poses), len(cps)))
    sk = [(o, cover_attr(o)) for o in skins]
    sk = [(o, c) for o, c in sk if c is not None and (c >= 0).any()]
    done = [np.zeros(len(o.data.vertices)) for o, _ in sk]
    report = {}
    for it in range(iters + 1):
        worst = [np.zeros(len(o.data.vertices)) for o, _ in sk]
        report = {}
        for lab, Q, lp, cp in poses:
            if cp is not None:
                set_clip_pose(rigobj, cp)
            elif lp is None:
                set_pose(rigobj, rig, Q)
            else:
                set_local_pose(rigobj, lp)
            ds = scan(sk, covers)
            n = sum(int((d > 0).sum()) for d in ds); mx = max(float(d.max()) for d in ds) if ds else 0.0
            if n:
                report[lab] = [n, round(mx * 1000, 1)]
                if verbose:
                    for (o, cov), d in zip(sk, ds):
                        co, _ = rest_coords(o)
                        for i in np.nonzero(d > 0)[0][:6]:
                            log('     %-14s %s v%d rest (%.3f %.3f %.3f) below edge %.1f mm, out by %.1f mm' % (
                                lab, o.name, i, co[i][0], co[i][1], co[i][2], cov[i] * 1000, d[i] * 1000))
            for w, d in zip(worst, ds):
                np.maximum(w, d, out=w)
        clear_pose(rigobj)
        total = sum(int((w > 0).sum()) for w in worst)
        log('  fit pass %d: %d strip vertices come through the cloth %s' % (it, total, report if total else ''))
        if total == 0 or it == iters:
            break
        moved = 0.0
        for (o, cov), w, dn in zip(sk, worst, done):
            rc, nr = rest_coords(o)
            # close to a cloth edge the skin has to come out flush, so it may only sink a little there; inside
            # a shoe nobody sees it, and the ankle needs more when the foot rolls onto its toes
            k = np.where(rc[:, 2] < 0.13, 1.6, 0.6)
            room = np.clip(np.minimum(max_push, 0.002 + k * np.maximum(cov, 0)) - dn, 0, None)
            push = np.minimum(np.where(w > 0, w + margin, 0.0), room)
            # neighbours follow by half, so the strip stays smooth
            ed = np.empty(len(o.data.edges) * 2, np.int64); o.data.edges.foreach_get('vertices', ed); ed = ed.reshape(-1, 2)
            nb = np.zeros_like(push)
            np.maximum.at(nb, ed[:, 0], push[ed[:, 1]]); np.maximum.at(nb, ed[:, 1], push[ed[:, 0]])
            push = np.minimum(np.maximum(push, 0.5 * nb * (cov >= 0)), room)
            dn += push
            moved = max(moved, float(push.max()))
            offset_verts(o, -nr * push[:, None])
        if moved < 1e-5:
            break
    return report


# --------------------------------------------------------------------------------------
# poses of the game itself (procedural batter and pitcher), captured on the lab page as skinning matrices
# --------------------------------------------------------------------------------------
_C = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)      # Blender (x,y,z) -> glTF (x,z,-y)


def lab_to_local(rigobj, skin_mats):
    """{label: {bone: 16 floats, column-major, glTF space}} -> {label: {'q': {bone: (w,x,y,z)}, 'hips': (x,y,z)}}:
    pose-bone rotations relative to rest (the same for every character that shares the rest pose) and the
    translation of the hips in units of the rest hips height."""
    from mathutils import Matrix
    bones = rigobj.data.bones
    rest = {b.name: np.array(b.matrix_local) for b in bones}
    hh = float(bones['Hips'].head_local.z)
    out = {}
    for lab, mats in skin_mats.items():
        P = {}
        for b in bones:
            m = mats.get(b.name)
            if m is None:
                continue
            S = np.array(m, float).reshape(4, 4).T
            P[b.name] = np.linalg.inv(_C) @ S @ _C @ rest[b.name]
        q = {}; hips = (0.0, 0.0, 0.0)
        for b in bones:
            if b.name not in P:
                continue
            if b.parent is not None and b.parent.name in P:
                basis = np.linalg.inv(np.linalg.inv(rest[b.parent.name]) @ rest[b.name]) @ (np.linalg.inv(P[b.parent.name]) @ P[b.name])
            else:
                basis = np.linalg.inv(rest[b.name]) @ P[b.name]
            mq = Matrix(basis.tolist()).to_quaternion()
            q[b.name] = [round(v, 5) for v in mq]
            if b.name == 'Hips':
                hips = [round(float(v) / hh, 5) for v in basis[:3, 3]]
        out[lab] = {'q': q, 'hips': hips}
    return out


def set_local_pose(rigobj, pose):
    hh = float(rigobj.data.bones['Hips'].head_local.z)
    for pb in rigobj.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = pose['q'].get(pb.name, (1, 0, 0, 0))
        pb.location = Vector(pose['hips']) * hh if pb.name == 'Hips' else Vector((0, 0, 0))
    bpy.context.view_layer.update()


def crumple(obj, max_pairs=200000):
    """Number of pairs of faces of the mesh that cut each other in the current pose (faces that share a vertex
    do not count), and the vertices involved."""
    co, _ = deformed(obj)
    polys = [tuple(p.vertices) for p in obj.data.polygons]
    tree = BVHTree.FromPolygons([tuple(v) for v in co], polys, epsilon=0.0)
    pairs = tree.overlap(tree)
    bad = set(); n = 0
    for a, b in pairs:
        if a >= b:
            continue
        if set(polys[a]) & set(polys[b]):
            continue
        n += 1
        bad.update(polys[a]); bad.update(polys[b])
    return n, np.array(sorted(bad), int)


def flip_probe(obj, eps=0.002):
    """A copy of the mesh moved 2 mm along its rest normals, with the same weights: in a pose, the vector from a
    vertex to its copy is the direction the surface should be facing there."""
    me = obj.data.copy()
    dup = bpy.data.objects.new(obj.name + '_probe', me)
    bpy.context.scene.collection.objects.link(dup)
    dup.parent = obj.parent; dup.matrix_world = obj.matrix_world.copy()
    for m in obj.modifiers:
        if m.type == 'ARMATURE':
            dm = dup.modifiers.new('arm', 'ARMATURE'); dm.object = m.object
    n = len(me.vertices)
    co = np.empty(n * 3); me.vertices.foreach_get('co', co)
    nr = np.empty(n * 3); me.vertices.foreach_get('normal', nr)
    me.vertices.foreach_set('co', co + eps * nr)
    me.update()
    return dup


def flips(obj, probe):
    """Faces that are turned over in the current pose (their normal points against the direction the skinning
    gives the surface there): [face indices]."""
    co, _ = deformed(obj)
    cp, _ = deformed(probe)
    want = cp - co
    want /= np.maximum(np.linalg.norm(want, axis=1, keepdims=True), 1e-12)
    out = []
    for p in obj.data.polygons:
        vs = list(p.vertices)
        a, b, c = co[vs[0]], co[vs[1]], co[vs[2]]
        fn = np.cross(b - a, c - a)
        if len(vs) == 4:
            fn = fn + np.cross(c - a, co[vs[3]] - a)
        w = want[vs].mean(axis=0)
        if fn @ w < 0:
            out.append(p.index)
    return out
