#!/usr/bin/env python3
"""Stage 06: the crowd. Four light bodies (two men, two women) that the game draws many times.

  python3 06_gentio.py [h1 h2 m1 m2] [--ver]      default: the four moulds, then the pack; --ver renders a check sheet
  python3 06_gentio.py --empaca                   only the pack: after changing the motion or what they hold

Every mould is ONE mesh with ONE texture: skin, two hairstyles (or a cap), top, bottom, shoes, eyes and a plastic
cup. The clothes, the hair and the skin are neutral in the texture: the game gives each person its own colours.
Vertex attribute _ZONA (4 bytes): zone, ambient occlusion, stripe coordinate, painted hair on the scalp.
Zones: 0 skin, 1 hair A, 2 hair B, 3 top, 4 bottom, 5 shoes, 6 eyes, 7 cup.  The pack step adds what else fits in that hand:
13 and 14 a bottle of beer (glass, paper), 15 and 16 a can (paint, metal).  8 to 12 are rows that the game uses for the light.

Writes work/gentio/<name>.npz + .png and public/assets/gente/gentio.glb (geometry, WebP textures, rest joints).
"""
import bpy, bmesh, sys, os, math, json, struct, time, importlib.util
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chapi_common as C
import chapi_skin as SK

_s = importlib.util.spec_from_file_location('personajes', os.path.join(HERE, '03_characters.py'))
P3 = importlib.util.module_from_spec(_s); _s.loader.exec_module(P3)
coords, set_coords, tri_count, activate = P3.coords, P3.set_coords, P3.tri_count, P3.activate

OUT = os.path.abspath(os.path.join(HERE, '..', '..', 'public', 'assets', 'gente'))
WORK = os.path.join(C.WORK, 'gentio')
HUESOS = C.BONES_CORE
CL = 'clothes/'
ZONA = dict(skin=0, hairA=1, hairB=2, top=3, bottom=4, shoes=5, eyes=6, vaso=7)
W, H = 1024, 512
# where each part lives in the atlas, in pixels from the top left: x, y, width, height
RECT = dict(skin=(0, 0, 512, 512), top=(512, 0, 256, 256), bottom=(768, 0, 256, 256), hairA=(512, 256, 192, 256),
            hairB=(704, 256, 192, 256), shoes=(896, 256, 128, 128), eyes=(896, 384, 64, 64), vaso=(960, 384, 64, 64))

TENIS = CL + 'punkduck_comfortable_sneakers/punkduck_comfortable_sneakers.mhclo'
MOLDES = {
    'h1': dict(alto=1.76, macro=dict(gender=1.0, age=0.50, muscle=0.52, weight=0.46, proportions=0.6, height=0.55, race=dict(asian=.14, caucasian=.5, african=.36)),
               skin='skins/young_caucasian_male/young_caucasian_male.mhmat',
               hairA=('hair/short01/short01.mhclo', 'Hair', 620), hairB=(CL + 'toigo_maga_hat/toigo_maga_hat.mhclo', 'Clothes', 420),
               top=(CL + 'drednicolson_short-tail_camo_tee/drednicolson_short-tail_camo_tee.mhclo', dict(lengthen=True, liso=True)),
               bottom=(CL + 'punkduck_male_classic_jeans/punkduck_male_classic_jeans.mhclo', dict(corta=True))),
    'h2': dict(alto=1.73, macro=dict(gender=1.0, age=0.56, muscle=0.6, weight=0.80, proportions=0.45, height=0.5, race=dict(asian=.14, caucasian=.4, african=.46)),
               skin='skins/young_african_male/young_african_male.mhmat',
               hairA=('hair/short04/short04.mhclo', 'Hair', 620), hairB=('hair/afro01/afro01.mhclo', 'Hair', 620),
               top=(CL + 'namuhekam_male_polo_shirt/namuhekam_male_polo_shirt.mhclo', {}),
               bottom=(CL + 'cortu_cargo_pants/cortu_cargo_pants.mhclo', {})),
    'm1': dict(alto=1.64, macro=dict(gender=0.0, age=0.5, muscle=0.5, weight=0.48, proportions=0.6, height=0.5, race=dict(asian=.14, caucasian=.5, african=.36)),
               skin='skins/young_caucasian_female/young_caucasian_female.mhmat',
               hairA=('hair/long01/long01.mhclo', 'Hair', 900), hairB=('hair/ponytail01/ponytail01.mhclo', 'Hair', 760),
               top=(CL + 'toigo_basic_tucked_t-shirt/toigo_basic_tucked_t-shirt.mhclo', dict(liso=True, lengthen=True)),
               bottom=(CL + 'punkduck_female_tight_jeans/punkduck_female_tight_jeans.mhclo', dict(corta=True))),
    'm2': dict(alto=1.61, macro=dict(gender=0.0, age=0.5, muscle=0.5, weight=0.60, proportions=0.5, height=0.45, race=dict(asian=.1, caucasian=.35, african=.55)),
               skin='skins/young_african_female/young_african_female.mhmat',
               hairA=('hair/ponytail01/ponytail01.mhclo', 'Hair', 760), hairB=('hair/bob02/bob02.mhclo', 'Hair', 760),
               top=(CL + 'mindfront_tank_top_01/mindfront_tank_top_01.mhclo', dict(liso=True)),
               bottom=(CL + 'elvs_jeans_bootcut/elvs_jeans_bootcut.mhclo', dict(corta=True))),
}
TRIS = dict(piel=1340, top=460, bottom=460, shoes=170, eyes=44)


def log(*a):
    print('[06]', *a, flush=True)


# ------------------------------------------------------------------------------------------ geometry
def afloja_manos(rig, mallas):
    """The fingers rest half closed instead of flat, then that is the new rest pose."""
    B = rig.data.bones
    activate(rig); bpy.ops.object.mode_set(mode='POSE')
    for s, sx in (('Left', 1), ('Right', -1)):
        w = np.array(B['mixamorig:%sHand' % s].head_local)
        ix = np.array(B['mixamorig:%sHandIndex1' % s].head_local); pk = np.array(B['mixamorig:%sHandPinky1' % s].head_local)
        n = np.cross(ix - w, pk - w); n /= np.linalg.norm(n)
        # palm side: in the A pose the palm looks down and toward the thigh
        if n[2] > 0:
            n = -n
        for f, angs in (('Index', (20, 26, 16)), ('Middle', (27, 32, 20)), ('Ring', (33, 36, 22)), ('Pinky', (38, 38, 24)), ('Thumb', (8, 14, 14))):
            for k, a in enumerate(angs):
                pb = rig.pose.bones.get('mixamorig:%sHand%s%d' % (s, f, k + 1))
                if pb is None:
                    continue
                d = np.array(pb.tail) - np.array(pb.head); d /= np.linalg.norm(d)
                eje = np.cross(d, n if f != 'Thumb' else (pk - ix) / np.linalg.norm(pk - ix) * 0.6 + n * 0.6)
                if np.linalg.norm(eje) < 1e-4:
                    continue
                M = Matrix.Translation(pb.head) @ Matrix.Rotation(math.radians(a), 4, Vector(eje).normalized()) @ Matrix.Translation(-pb.head)
                pb.matrix = M @ pb.matrix
                bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode='OBJECT')
    for o in mallas:
        for m in list(o.modifiers):
            if m.type == 'ARMATURE':
                m.object = rig
                P3.apply_modifier(o, m.name)
    activate(rig); bpy.ops.object.mode_set(mode='POSE'); bpy.ops.pose.armature_apply(selected=False); bpy.ops.object.mode_set(mode='OBJECT')


def pesos(o, nombres):
    """(joints, weights) of the core skeleton: the fingers count as the hand, at most four each."""
    ix = {n: i for i, n in enumerate(nombres)}
    g = {}
    for vg in o.vertex_groups:
        n = vg.name.replace('mixamorig:', '')
        if n in ix:
            g[vg.index] = ix[n]
        elif 'Hand' in n:
            g[vg.index] = ix['LeftHand' if n.startswith('Left') else 'RightHand']
        elif n.endswith('Eye') or n.startswith('Head'):
            g[vg.index] = ix['Head']
        elif 'Toe' in n:
            g[vg.index] = ix['LeftToeBase' if n.startswith('Left') else 'RightToeBase']
    nv = len(o.data.vertices)
    J = np.zeros((nv, 4), np.uint8); Wt = np.zeros((nv, 4), np.float32)
    for v in o.data.vertices:
        acc = {}
        for ge in v.groups:
            b = g.get(ge.group)
            if b is not None and ge.weight > 1e-3:
                acc[b] = acc.get(b, 0) + ge.weight
        top = sorted(acc.items(), key=lambda q: -q[1])[:3]
        s = sum(w for _, w in top)
        if s <= 0:
            top, s = [(ix['Head'], 1.0)], 1.0
        for k, (b, w) in enumerate(top):
            J[v.index, k] = b; Wt[v.index, k] = w / s
    return J, Wt


def reduce(o, n):
    """Decimate keeping the borders of the uv islands and of the mesh as well as possible."""
    k = tri_count(o)
    if k <= n:
        return
    m = o.modifiers.new('d', 'DECIMATE')
    m.ratio = n / k
    m.use_collapse_triangulate = True
    P3.apply_modifier(o, m.name)


def despega(bottom, top, eje, hueco=0.013):
    """After simplifying, the big triangles of the shirt cut into the trousers: what is under the shirt goes in, seen from the axis of the body."""
    top.data.calc_loop_triangles()
    t = BVHTree.FromPolygons([v.co[:] for v in top.data.vertices], [tuple(q.vertices) for q in top.data.loop_triangles])
    ex, ey = eje
    ar = [tuple(e.vertices) for e in bottom.data.edges]
    for _ in range(6):
        co = coords(bottom); pide = np.zeros(len(co))

        def falta(p):
            d = Vector((p[0] - ex, p[1] - ey, 0)); r = d.length
            if r < 1e-4:
                return 0.0
            d /= r
            # the outermost layer of the shirt in that direction, coming from outside
            hit = t.ray_cast(Vector((ex, ey, p[2])) + d * 0.6, -d, 0.6)
            return 0.0 if hit[0] is None else max(0.0, r - ((0.6 - hit[3]) - hueco))
        for i, p in enumerate(co):
            pide[i] = max(pide[i], falta(p))
        for a, b in ar:
            for f in (.25, .5, .75):
                g = falta(co[a] * (1 - f) + co[b] * f)
                if g > 0:
                    pide[a] = max(pide[a], g * (1.2 - f)); pide[b] = max(pide[b], g * (.2 + f))
        if pide.max() < 5e-4:
            break
        d = co - np.array([ex, ey, 0]); d[:, 2] = 0
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        set_coords(bottom, co - d * np.minimum(pide, 0.05)[:, None])


def empaca_uv(o, peso_cara=None):
    """New uv layer with only what is left of the mesh, the face first."""
    me = o.data
    viejo = me.uv_layers.active.name
    nuevo = me.uv_layers.new(name='nuevo', do_init=True)
    me.uv_layers.active = nuevo
    activate(o); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode='OBJECT')
    if peso_cara is not None:
        # islands touched by the face are scaled up before packing
        import collections
        uvl = me.uv_layers['nuevo'].data
        padre = list(range(len(me.polygons)))

        def raiz(a):
            while padre[a] != a:
                padre[a] = padre[padre[a]]; a = padre[a]
            return a
        dueno = {}
        for p in me.polygons:
            for li in p.loop_indices:
                k = (me.loops[li].vertex_index, round(uvl[li].uv[0], 5), round(uvl[li].uv[1], 5))
                if k in dueno:
                    padre[raiz(p.index)] = raiz(dueno[k])
                else:
                    dueno[k] = p.index
        isla = collections.defaultdict(list)
        for p in me.polygons:
            isla[raiz(p.index)].append(p.index)
        for ps in isla.values():
            w = np.mean([peso_cara(np.mean([me.vertices[v].co[:] for v in me.polygons[i].vertices], axis=0)) for i in ps])
            for i in ps:
                for li in me.polygons[i].loop_indices:
                    uvl[li].uv = uvl[li].uv * w
    activate(o); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=False, margin=0.006)
    bpy.ops.object.mode_set(mode='OBJECT')
    return viejo, 'nuevo'


def uvs(o, capa):
    a = np.empty(len(o.data.loops) * 2, np.float32)
    o.data.uv_layers[capa].data.foreach_get('uv', a)
    return a.reshape(-1, 2)


def remuestrea(o, viejo, nuevo, src, w, h):
    """Moves a texture from the old uv layout to the new one."""
    import cv2
    S = 1024
    a = uvs(o, viejo); b = uvs(o, nuevo)
    polys = [(p.loop_start, p.loop_total) for p in o.data.polygons]
    M, cov = SK.raster(b, np.arange(len(b)), polys, a, S)
    hh, ww = src.shape[:2]
    lisa = cv2.GaussianBlur(src, (0, 0), 0.8)
    img = cv2.remap(lisa, (M[..., 0] * ww - .5).astype(np.float32), ((1 - M[..., 1]) * hh - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # bleed past the islands so that the mip levels do not pick the background
    c = cov.astype(np.uint8)
    for _ in range(40):
        if c.all():
            break
        k = np.ones((3, 3), np.uint8)
        d = cv2.dilate(c, k)
        borde = (d > 0) & (c == 0)
        s = cv2.blur(img * c[..., None], (3, 3)); q = cv2.blur(c.astype(np.float32), (3, 3))[..., None]
        img[borde] = (s / np.maximum(q, 1e-6))[borde]
        c = d
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------------------------------ textures
def neutro(rgb, media=0.62, contraste=1.0):
    """Cloth without colour: only its folds, seams and wear. The game multiplies it by the colour of each one."""
    l = rgb @ np.array([.3, .59, .11], np.float32)
    m = float(np.median(l[l > 0.02])) if (l > 0.02).any() else 0.5
    v = np.clip(1 + (l / max(m, 1e-3) - 1) * contraste, 0.25, 1.7)
    return np.repeat((np.clip(v * media, 0, 1))[..., None], 3, axis=2)


def pinta_cejas(skin, body, cejas, tex):
    """Draws the eyebrow cards on the skin texture."""
    import cv2
    S = skin.shape[0]
    me = body.data
    t = BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons])
    uvl = me.uv_layers.active.data
    m = np.zeros((S, S), np.float32)
    ct = tex[..., 3]
    ch, cw = ct.shape
    from mathutils.geometry import barycentric_transform, tessellate_polygon
    ce = cejas.data; cuv = ce.uv_layers.active.data
    for p in ce.polygons:
        vs = [ce.vertices[v].co for v in p.vertices]; us = [cuv[i].uv for i in p.loop_indices]
        for k in range(1, len(vs) - 1):
            A, Bv, Cv = vs[0], vs[k], vs[k + 1]; ua, ub, uc = us[0], us[k], us[k + 1]
            n = max(3, int(((Bv - A).cross(Cv - A)).length ** .5 / 0.00006 ** 1 / 40))
            n = min(n, 40)
            for i in range(n + 1):
                for j in range(n + 1 - i):
                    a, b = i / n, j / n
                    q = A * (1 - a - b) + Bv * a + Cv * b
                    u = ua * (1 - a - b) + ub * a + uc * b
                    al = ct[int((1 - u[1]) * ch) % ch, int(u[0] * cw) % cw]
                    if al < 0.15:
                        continue
                    loc, nn, fi, d = t.find_nearest(q)
                    if loc is None:
                        continue
                    pf = me.polygons[fi]
                    vv = [me.vertices[v].co for v in pf.vertices]; uu = [Vector((*uvl[l].uv, 0)) for l in pf.loop_indices]
                    r = barycentric_transform(loc, vv[0], vv[1], vv[2], uu[0], uu[1], uu[2])
                    x, y = int(r.x * S), int((1 - r.y) * S)
                    if 0 <= x < S and 0 <= y < S:
                        m[y, x] = max(m[y, x], al)
    m = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)), (0, 0), 1.6)
    m = np.clip(m * 1.15, 0, 0.88)[..., None]
    return skin * (1 - m) + np.array([.10, .07, .055], np.float32) * m


def ojo(n=64):
    """One eye seen from the front, for the two."""
    a = SK.eye_texture(256, (0.16, 0.09, 0.05))
    import cv2
    return cv2.resize(a[..., :3].astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------------------------------ one mould
def molde(nombre):
    import cv2
    e = MOLDES[nombre]; t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    D = C.ensure_mpfb(); C.quiet_mpfb(); P3.D = D
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService
    macro = TargetService.get_default_macro_info_dict(); macro.update(e['macro'])
    bm = HumanService.create_human(mask_helpers=True, detailed_helpers=True, extra_vertex_groups=True, feet_on_ground=True, scale=0.1, macro_detail_dict=macro)
    rig = HumanService.add_builtin_rig(bm, 'mixamo', import_weights=True)
    HumanService.set_character_skin(os.path.join(D, e['skin']), bm, skin_type='MAKESKIN', material_instances=False)
    skin = P3.load_rgba(P3.find_image(bm.material_slots[0].material, 'Diffuse Texture'), 2048)[..., :3]

    def pon(rel, tipo):
        o = HumanService.add_mhclo_asset(os.path.join(D, rel), bm, asset_type=tipo, subdiv_levels=0, material_type='MAKESKIN')
        img = P3.find_image(o.material_slots[0].material, 'Diffuse Texture') if o.material_slots else None
        return o, (P3.load_rgba(img) if img else np.ones((8, 8, 4), np.float32) * .6)
    partes = {}
    partes['eyes'] = pon('eyes/low-poly/low-poly.mhclo', 'Eyes')
    cejas = pon('eyebrows/eyebrow009/eyebrow009.mhclo', 'Eyebrows')
    for k in ('hairA', 'hairB'):
        partes[k] = pon(e[k][0], e[k][1])
    for k in ('top', 'bottom'):
        partes[k] = pon(e[k][0], 'Clothes')
    partes['shoes'] = pon(TENIS, 'Clothes')

    TargetService.bake_targets(bm)
    for o, _ in list(partes.values()) + [cejas]:
        if o.data.shape_keys:
            activate(o); bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
    cuerpo = set(P3.group_indices(bm, 'body').tolist())
    for m in [m for m in bm.modifiers if m.type == 'MASK']:
        bm.modifiers.remove(m)
    P3.delete_verts(bm, np.array([i not in cuerpo for i in range(len(bm.data.vertices))], bool))
    # the scalp: painted in the colour of the hair, and pushed in so it never pokes through a cap or a shell
    cuero = np.zeros(len(bm.data.vertices)); cuero[P3.group_indices(bm, 'scalp')] = 1.0
    ar = np.empty(len(bm.data.edges) * 2, np.int64); bm.data.edges.foreach_get('vertices', ar); ar = ar.reshape(-1, 2)
    hondo = cuero.copy()
    for _ in range(5):
        for a, b in ((0, 1), (1, 0)):
            np.minimum.at(hondo, ar[:, a], hondo[ar[:, b]] * .5 + .5 * hondo[ar[:, a]])
    set_coords(bm, coords(bm) - P3.vnormals(bm) * (hondo * 0.0065)[:, None])
    at = bm.data.attributes.new('cuero', 'FLOAT', 'POINT'); at.data.foreach_set('value', cuero.astype(np.float32))
    for o, _ in partes.values():
        for m in [m for m in o.modifiers if m.type != 'ARMATURE']:
            o.modifiers.remove(m)
    skin = pinta_cejas(skin, bm, cejas[0], cejas[1])
    bpy.data.objects.remove(cejas[0], do_unlink=True)
    if e['hairB'][0].endswith('hat.mhclo'):
        P3.fit_hat(partes['hairB'][0], bm, False)

    # what is under the clothes goes away, and the waistband hides under the shirt
    for k in ('top', 'bottom', 'shoes'):
        P3.weld(partes[k][0]); partes[k][0].name = k
    if e['top'][1].get('lengthen'):
        P3.lengthen_top(partes['top'][0], bm, [partes['bottom'][0]], rig)
    co = coords(partes['bottom'][0]); mid = co[np.abs(co[:, 0]) < 0.02]
    tubo = (1, float(mid[:, 2].min()) + 0.005, float(co[:, 2].max()) - 0.02) if len(mid) else None
    z_h = float(rig.data.bones['mixamorig:LeftArm'].head_local.z)
    P3.hide_under(bm, [(partes['top'][0], 0.02, 0.03, 0.007, 0.003), (partes['bottom'][0], 0.02, 0.02, 0.007, 0.003), (partes['shoes'][0], 0.007, 0.007, 0.004, 0.004)],
                  collar=(z_h - 0.06, 0.05), tube=tubo)
    if e['bottom'][1].get('corta'):
        hp = rig.data.bones['mixamorig:Hips'].head_local
        P3.cut_under(partes['bottom'][0], partes['top'][0], (hp.x, hp.y))
    P3.hide_under(partes['bottom'][0], [(partes['top'][0], 0.02, 0.02, 0.022, 0.022)], inset=0.03, delete=False)

    escala = e['alto'] / (coords(bm)[:, 2].max() - min(coords(o)[:, 2].min() for o in [bm] + [p[0] for p in partes.values()]))
    mallas = [bm] + [p[0] for p in partes.values()]
    afloja_manos(rig, mallas)

    cuello = float(rig.data.bones['mixamorig:Neck'].head_local.z) + 0.01
    alto = {}
    for o in [bm] + [p[0] for p in partes.values()]:
        alto[o.name] = (BVHTree.FromPolygons([v.co[:] for v in o.data.vertices], [p.vertices[:] for p in o.data.polygons]), P3.vnormals(o), coords(o), [tuple(p.vertices) for p in o.data.polygons])

    ojos_z = coords(partes['eyes'][0])[:, 2].mean(); ojos_y = coords(partes['eyes'][0])[:, 1].min()

    def importa(c):       # the face matters most
        d = math.hypot(c[0], c[2] - (ojos_z - 0.03))
        return 2.3 if (c[1] < ojos_y + 0.05 and d < 0.10) else (1.25 if c[2] > cuello else 0.9)
    # decimation: the face keeps its shape, the back of the head and the arms give the triangles
    g = bm.vertex_groups.new(name='cuida')
    for i, c in enumerate(coords(bm)):
        g.add([i], 0.05 if importa(c) > 2 else (0.7 if c[2] > cuello else 1.0), 'REPLACE')
    m = bm.modifiers.new('d', 'DECIMATE'); m.ratio = TRIS['piel'] / tri_count(bm); m.use_collapse_triangulate = True; m.vertex_group = 'cuida'; m.vertex_group_factor = 1.6
    P3.apply_modifier(bm, m.name)
    bm.vertex_groups.remove(bm.vertex_groups['cuida'])
    for kk in ('top', 'bottom', 'shoes', 'eyes'):
        reduce(partes[kk][0], TRIS[kk])
    for kk in ('hairA', 'hairB'):
        reduce(partes[kk][0], e[kk][2])
    hp = rig.data.bones['mixamorig:Hips'].head_local
    despega(partes['bottom'][0], partes['top'][0], (hp.x, hp.y))
    # normals of the detailed body on the light one
    def normales(o, src):
        t, vn, vc, pol = alto[src]
        out = P3.vnormals(o)
        for i, c in enumerate(coords(o)):
            loc, n, fi, d = t.find_nearest(Vector(c))
            if fi is None:
                continue
            vs = pol[fi]
            w = np.array([1.0 / (np.linalg.norm(vc[v] - np.array(loc)) + 1e-5) for v in vs])
            nn = (vn[list(vs)] * w[:, None]).sum(axis=0)
            l = np.linalg.norm(nn)
            if l > 1e-6 and np.dot(nn / l, out[i]) > -0.2:
                out[i] = nn / l
        return out
    N = {o.name: normales(o, o.name) for o in [bm] + [p[0] for p in partes.values()]}

    # ---- texture
    atlas = np.zeros((H, W, 4), np.float32); atlas[..., 3] = 1

    def pega(k, img, alpha=None):
        x, y, w, h = RECT[k]
        atlas[y:y + h, x:x + w, :3] = cv2.resize(img[..., :3].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        if alpha is not None:
            atlas[y:y + h, x:x + w, 3] = cv2.resize(alpha.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    v0, v1 = empaca_uv(bm, importa)
    med = np.median(skin[skin.sum(axis=2) > .3], axis=0)
    # neutral skin: the tone of each person comes from the game, here only blush, lips, brows and pores
    piel = np.clip(skin / np.maximum(med, 1e-3), 0, 1.6)
    # dividing by the tone turns lips and shadows blue: half of the hue goes back to grey, and a little to red
    lu = (piel @ np.array([.45, .4, .15], np.float32))[..., None]
    piel = np.clip((piel * .45 + lu * .55) * 0.62 + np.clip(1 - lu, 0, .5) * np.array([.05, -.01, -.02], np.float32), 0, 1)
    x, y, w, h = RECT['skin']
    atlas[y:y + h, x:x + w, :3] = np.clip(remuestrea(bm, v0, v1, piel.astype(np.float32), w, h), 0, 1)
    for kk in ('top', 'bottom', 'shoes'):
        t = partes[kk][1]
        opt = e.get(kk, (None, {}))[1] if kk != 'shoes' else {}
        rgb = t[..., :3]
        if opt.get('liso'):
            n_img = P3.find_image(partes[kk][0].material_slots[0].material, 'Bumpmap Texture') or P3.find_image(partes[kk][0].material_slots[0].material, 'Normalmap Texture')
            rgb = np.ones((256, 256, 3), np.float32) * .62
            if n_img:
                b = P3.load_rgba(n_img, 512)[..., :3]
                l = b[..., 1] if 'nr' in os.path.basename(str(n_img)).lower() else b.mean(axis=2)
                l = cv2.GaussianBlur(l, (0, 0), 1.2); l = (l - np.median(l))
                rgb = np.repeat(np.clip(.62 + l * .3, .4, .8)[..., None], 3, axis=2)
            pega(kk, rgb)
        else:
            pega(kk, neutro(rgb, 0.62, 0.8 if kk != 'shoes' else 1.0))
    for kk in ('hairA', 'hairB'):
        t = partes[kk][1]
        gorra = e[kk][0].endswith('hat.mhclo')
        a = t[..., 3] if not gorra else np.ones(t.shape[:2], np.float32)
        l = t[..., :3] @ np.array([.3, .59, .11], np.float32)
        s = a > .4
        mm = float(np.median(l[s])) if s.any() else .4
        v = np.clip(.62 * (1 + (l / max(mm, 1e-3) - 1) * .75), .12, 1) if not gorra else np.full(l.shape, .62, np.float32)
        pega(kk, np.repeat(v[..., None], 3, axis=2), None if gorra else np.clip(a * 1.15, 0, 1))
    pega('eyes', ojo())
    atlas[RECT['vaso'][1]:RECT['vaso'][1] + 64, RECT['vaso'][0]:RECT['vaso'][0] + 64, :3] = .62

    # ---- cup in the right hand
    bh = rig.data.bones['mixamorig:RightHand']; mm = rig.data.bones['mixamorig:RightHandMiddle1']
    w0 = np.array(bh.head_local); m1 = np.array(mm.head_local)
    ix = np.array(rig.data.bones['mixamorig:RightHandIndex1'].head_local); pk = np.array(rig.data.bones['mixamorig:RightHandPinky1'].head_local)
    f = (m1 - w0) / np.linalg.norm(m1 - w0)
    up = (ix - pk) - f * np.dot(ix - pk, f); up /= np.linalg.norm(up)           # toward the thumb side: the axis of the cup
    pal = np.cross(f, up); pal /= np.linalg.norm(pal)
    if pal[2] > 0:
        pal = -pal
    cen = m1 + f * 0.012 / escala + pal * 0.040 / escala
    K = 9; vv = []; ff = []
    for j, (hh, rr) in enumerate(((-.055, .026), (.055, .036))):
        for i in range(K):
            a = 2 * math.pi * i / K
            vv.append(cen + (up * hh + (f * math.cos(a) + pal * math.sin(a)) * rr) / escala)
    vv.append(cen + up * -.055 / escala); vv.append(cen + up * .040 / escala)
    for i in range(K):
        j = (i + 1) % K
        ff += [(i, j, K + j), (i, K + j, K + i), (2 * K, j, i), (2 * K + 1, K + i, K + j)]
    me = bpy.data.meshes.new('vaso'); me.from_pydata([tuple(v) for v in vv], [], ff); me.uv_layers.new(name='UVMap'); me.update()
    vaso = bpy.data.objects.new('vaso', me); bpy.context.scene.collection.objects.link(vaso)
    vaso.vertex_groups.new(name='mixamorig:RightHand').add(list(range(len(vv))), 1.0, 'REPLACE')
    N['vaso'] = P3.vnormals(vaso)

    # ---- everything into flat arrays, one vertex per (vertex, uv)
    out = dict(pos=[], nor=[], uv=[], j=[], w=[], z=[], p=[], idx=[])
    base = 0
    juntos = []

    def mete(o, zona, Nn, capa, rect):
        nonlocal base
        J, Wt = pesos(o, HUESOS)
        U = uvs(o, capa); cc = coords(o)
        pint = np.zeros(len(cc), np.float32)
        if 'cuero' in o.data.attributes:
            o.data.attributes['cuero'].data.foreach_get('value', pint)
        x, y, w, h = rect
        U = np.clip(U, 0.004, 0.996) if zona != ZONA['vaso'] else np.full_like(U, .5)
        U = np.column_stack([(x + U[:, 0] * w) / W, (y + (1 - U[:, 1]) * h) / H])
        o.data.calc_loop_triangles()
        mapa = {}
        for t in o.data.loop_triangles:
            for li, vi in zip(t.loops, t.vertices):
                k = (vi, round(float(U[li, 0]), 4), round(float(U[li, 1]), 4))
                if k not in mapa:
                    mapa[k] = base; base += 1
                    out['pos'].append(cc[vi]); out['nor'].append(Nn[vi]); out['uv'].append(U[li]); out['j'].append(J[vi]); out['w'].append(Wt[vi]); out['z'].append(zona); out['p'].append(pint[vi])
                out['idx'].append(mapa[k])
    mete(bm, 0, N[bm.name], 'nuevo', RECT['skin'])
    for kk in ('hairA', 'hairB', 'top', 'bottom', 'shoes', 'eyes'):
        o = partes[kk][0]
        mete(o, ZONA[kk], N[o.name], o.data.uv_layers.active.name, RECT[kk])
    mete(vaso, ZONA['vaso'], N['vaso'], 'UVMap', RECT['vaso'])
    P = np.array(out['pos'], np.float64); Nn = np.array(out['nor'], np.float64); I = np.array(out['idx'], np.int64).reshape(-1, 3); Z = np.array(out['z'])

    # metres, feet on the floor, centred between the ankles; then to the space of the game: +Y up, +Z front, +X its left
    hu = {n: np.array(rig.data.bones['mixamorig:' + n].head_local) for n in HUESOS}
    c0 = (hu['LeftFoot'] + hu['RightFoot']) / 2
    zmin = P[Z == ZONA['shoes']][:, 2].min()

    def juego(a):
        a = (np.asarray(a) - np.array([c0[0], 0.0, zmin])) * escala
        return np.stack([a[..., 0], a[..., 2], -a[..., 1]], axis=-1)
    P = juego(P); Nn = np.stack([Nn[:, 0], Nn[:, 2], -Nn[:, 1]], axis=1)
    hu = {n: juego(v) for n, v in hu.items()}
    dz = float((hu['LeftFoot'][2] + hu['RightFoot'][2]) / 2)

    # ---- ambient occlusion: how much of the sky each vertex sees past its own body
    solidos = np.isin(Z, [0, 3, 4, 5]) ; tri_ok = solidos[I[:, 0]]
    t = BVHTree.FromPolygons([tuple(p) for p in P], [tuple(int(v) for v in q) for q in I[tri_ok]])
    pelo = {1: I[Z[I[:, 0]] == 1], 2: I[Z[I[:, 0]] == 2]}
    rng = np.random.default_rng(3)
    R = 56
    zz = 1 - (np.arange(R) + .5) / R; ph = np.arange(R) * 2.399963
    dirs = np.stack([np.cos(ph) * np.sqrt(1 - zz * zz), np.sin(ph) * np.sqrt(1 - zz * zz), zz], axis=1)
    ao = np.ones(len(P))
    for i in range(len(P)):
        n = Nn[i] / max(np.linalg.norm(Nn[i]), 1e-6)
        a = np.cross(n, [0, 1, 0] if abs(n[1]) < .9 else [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(n, a)
        o = Vector(P[i] + n * 0.004)
        s = tot = 0.0
        for d in dirs:
            dd = a * d[0] + b * d[1] + n * d[2]
            tot += d[2]
            hit = t.ray_cast(o, Vector(dd), 0.45)
            if hit[0] is None:
                s += d[2]
            else:
                s += d[2] * min(1.0, hit[3] / 0.45) ** 1.5
        ao[i] = s / tot
    ao[Z == ZONA['vaso']] = np.maximum(ao[Z == ZONA['vaso']], .8)
    ao[Z == ZONA['eyes']] = .85
    cab = (Z == 0) & (P[:, 1] > hu['Neck'][1] + .03)
    ao[cab] = np.maximum(ao[cab], .5)
    # stripe coordinate of the shirt: height from the waist
    top = Z == ZONA['top']
    y0, y1 = P[top][:, 1].min(), P[top][:, 1].max()
    raya = np.clip((P[:, 1] - y0) / (y1 - y0), 0, 1)

    os.makedirs(WORK, exist_ok=True)
    np.savez(os.path.join(WORK, nombre + '.npz'), pos=P.astype(np.float32), nor=Nn.astype(np.float32), uv=np.array(out['uv'], np.float32), j=np.array(out['j'], np.uint8),
             w=np.array(out['w'], np.float32), z=Z.astype(np.uint8), ao=ao.astype(np.float32), raya=raya.astype(np.float32), pelo=np.array(out['p'], np.float32), idx=I.astype(np.uint32))
    P3.save_png(atlas, os.path.join(WORK, nombre + '.png'), alpha=True)
    manos = {}
    for s in ('Left', 'Right'):
        q = lambda n: juego(np.array(rig.data.bones['mixamorig:%sHand%s' % (s, n)].head_local))
        f_ = q('Middle1') - q(''); f_ /= np.linalg.norm(f_)
        u_ = q('Index1') - q('Pinky1'); u_ -= f_ * np.dot(u_, f_); u_ /= np.linalg.norm(u_)
        manos[s] = [[round(float(x), 5) for x in f_], [round(float(x), 5) for x in u_]]
    C.save_json(os.path.join(WORK, nombre + '.json'), dict(manos=manos, huesos={k: [round(float(q), 5) for q in v] for k, v in hu.items()}, alto=e['alto'], pie_z=round(dz, 4)))
    cuenta = {k: int((Z[I[:, 0]] == v).sum()) for k, v in ZONA.items()}
    log(nombre, 'verts', len(P), 'tris', len(I), cuenta, 'ao', round(float(ao.min()), 2), round(float(ao.mean()), 2), '%.0fs' % (time.time() - t0))


# ------------------------------------------------------------------------------------------ pack
# what goes in the hand of the cup, from the bottom up: height from the middle of the grip, radius, zone of the band that starts there
BOTELLA = ((-.066, .0245, 13), (-.044, .0265, 14), (-.004, .0265, 13), (.014, .0265, 13), (.034, .0185, 13), (.046, .0132, 13), (.062, .0124, 14), (.084, .0135, 13))
LATA = ((-.058, .0255, 16), (-.050, .0325, 15), (.052, .0325, 16), (.061, .0270, 16))


def agarre(q, inf):
    """The middle of what the right hand holds, standing in the rest pose."""
    vz = q['pos'][q['z'] == 7].astype(float); up = np.array(inf['manos']['Right'][1]); m = vz.mean(axis=0)
    r = np.linalg.norm((vz - m) - np.outer((vz - m) @ up, up), axis=1)
    return np.unique(np.round(vz[r > .012], 5), axis=0).mean(axis=0)


def en_la_mano(q, inf, perfil, K=8):
    """A turned object in the right hand, around the axis of the cup."""
    f, up = [np.array(v) for v in inf['manos']['Right']]; cen = agarre(q, inf); pal = np.cross(f, up)
    P, N, Z, I = [], [], [], []
    dirs = [f * math.cos(2 * math.pi * i / K) + pal * math.sin(2 * math.pi * i / K) for i in range(K)]

    def corro(h, rad, n, z):
        P.extend(cen + up * h + d * rad for d in dirs); N.extend(n(d) for d in dirs); Z.extend([z] * K); return len(P) - K

    def tapa(h, rad, s, z):
        a = corro(h, rad, lambda d: up * s, z); P.append(cen + up * h); N.append(up * s); Z.append(z)
        for i in range(K):
            j = (i + 1) % K; I.append((a + i, a + j, a + K) if s > 0 else (a + j, a + i, a + K))
    tapa(perfil[0][0], perfil[0][1], -1, perfil[0][2])
    pend = [(b[0] - a[0], a[1] - b[1]) for a, b in zip(perfil, perfil[1:])]                  # slope of each band: (along the axis, narrowing)
    for k, ((h0, r0, z), (h1, r1, _)) in enumerate(zip(perfil, perfil[1:])):
        def nor(e):
            v = np.array([pend[i] for i in (e - 1, e) if 0 <= i < len(pend)], float); v = (v / np.linalg.norm(v, axis=1, keepdims=True)).sum(axis=0); v /= np.linalg.norm(v); return lambda d: d * v[0] + up * v[1]
        a = corro(h0, r0, nor(k), z); b = corro(h1, r1, nor(k + 1), z)
        for i in range(K):
            j = (i + 1) % K; I += [(a + i, a + j, b + j), (a + i, b + j, b + i)]
    tapa(perfil[-1][0], perfil[-1][1], 1, perfil[-1][2])
    P, N, I = np.array(P), np.array(N), np.array(I)
    if np.dot(np.cross(P[I[-1, 1]] - P[I[-1, 0]], P[I[-1, 2]] - P[I[-1, 0]]), up) < 0:
        I = I[:, ::-1]
    n = len(P); x, y, w, h = RECT['vaso']; base = len(q['pos'])
    mas = dict(pos=P, nor=N, uv=np.tile([(x + w / 2) / W, (y + h / 2) / H], (n, 1)), j=np.tile([HUESOS.index('RightHand'), 0, 0, 0], (n, 1)), w=np.tile([1., 0, 0, 0], (n, 1)), z=np.array(Z), ao=np.full(n, .86), raya=np.zeros(n), pelo=np.zeros(n))
    q = {k: np.concatenate([q[k], mas[k].astype(q[k].dtype)]) if k in mas else q[k] for k in q}
    q['idx'] = np.concatenate([q['idx'], (I + base).astype(q['idx'].dtype)])
    return q


def empaca():
    from PIL import Image
    import io
    b = bytearray(); vistas = []; acc = []; js = dict(asset=dict(version='2.0', generator='tools/chars/06_gentio.py'), extensionsUsed=['EXT_texture_webp', 'KHR_mesh_quantization'], extensionsRequired=['KHR_mesh_quantization'],
                                                      scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987)])

    def vista(raw, target=None):
        while len(b) % 4:
            b.append(0)
        v = dict(buffer=0, byteOffset=len(b), byteLength=len(raw))
        if target:
            v['target'] = target
        b.extend(raw); vistas.append(v)
        return len(vistas) - 1

    def dato(arr, tipo, target=34962, norm=False):
        ct = {np.dtype(np.float32): 5126, np.dtype(np.uint8): 5121, np.dtype(np.int8): 5120, np.dtype(np.uint16): 5123, np.dtype(np.uint32): 5125}[arr.dtype]
        a = dict(bufferView=vista(np.ascontiguousarray(arr).tobytes(), target), componentType=ct, count=int(arr.shape[0]), type=tipo)
        if norm:
            a['normalized'] = True
        if tipo == 'VEC3' and ct == 5126:
            a['min'] = [float(v) for v in arr.min(axis=0)]; a['max'] = [float(v) for v in arr.max(axis=0)]
        acc.append(a)
        return len(acc) - 1
    # one atlas for the four: they share a single material
    lista = [n for n in MOLDES if os.path.exists(os.path.join(WORK, n + '.npz'))]
    todo = Image.new('RGBA', (W * 2, H * 2))
    for k, n in enumerate(lista):
        todo.paste(Image.open(os.path.join(WORK, n + '.png')), ((k % 2) * W, (k // 2) * H))
    bio = io.BytesIO(); todo.save(bio, 'WEBP', quality=84, method=6, exact=True)
    js['images'].append(dict(bufferView=vista(bio.getvalue()), mimeType='image/webp', name='gentio'))
    js['textures'].append(dict(sampler=0, extensions=dict(EXT_texture_webp=dict(source=0))))
    js['materials'].append(dict(name='gentio', alphaMode='MASK', alphaCutoff=.5, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=.85)))
    for k, n in enumerate(lista):
        q = dict(np.load(os.path.join(WORK, n + '.npz'))); inf = C.load_json(os.path.join(WORK, n + '.json'))
        q = en_la_mano(en_la_mano(q, inf, BOTELLA), inf, LATA)
        nv = len(q['pos'])
        UV = (np.clip(q['uv'], 0, 1) + np.array([k % 2, k // 2])) / 2
        w = np.round(q['w'] * 255).astype(np.int32); w[:, 0] += 255 - w.sum(axis=1)
        nor = np.zeros((nv, 4), np.int8); nor[:, :3] = np.clip(np.round(q['nor'] / np.maximum(np.linalg.norm(q['nor'], axis=1, keepdims=True), 1e-6) * 127), -127, 127)
        z = np.stack([q['z'], np.round(q['ao'] * 255).astype(np.uint8), np.round(q['raya'] * 255).astype(np.uint8), np.round(np.clip(q['pelo'], 0, 1) * 255).astype(np.uint8)], axis=1).astype(np.uint8)
        va = vista(nor.tobytes(), 34962); vistas[va]['byteStride'] = 4
        acc.append(dict(bufferView=va, componentType=5120, normalized=True, count=nv, type='VEC3')); an = len(acc) - 1
        at = dict(POSITION=dato(q['pos'], 'VEC3'), NORMAL=an, TEXCOORD_0=dato(np.round(UV * 65535).astype(np.uint16), 'VEC2', norm=True),
                  JOINTS_0=dato(q['j'], 'VEC4'), WEIGHTS_0=dato(w.astype(np.uint8), 'VEC4', norm=True), _ZONA=dato(z, 'VEC4'))
        idx = q['idx'].reshape(-1); idx = idx.astype(np.uint16) if nv < 65536 else idx
        js['meshes'].append(dict(name=n, primitives=[dict(attributes=at, indices=dato(idx, 'SCALAR', 34963), material=0)]))
        js['nodes'].append(dict(name=n, mesh=len(js['meshes']) - 1, extras=dict(huesos=[inf['huesos'][k] for k in HUESOS], manos=[inf['manos'][s] for s in ('Left', 'Right')], vaso=[round(float(v), 5) for v in agarre(q, inf)], alto=inf['alto'])))
        js['scenes'][0]['nodes'].append(len(js['nodes']) - 1)
    # the motion, made by tools/gente/gentio.py: one row per instant, quaternions x 32767 and metres in hip heights x 16384
    m = np.load(os.path.join(WORK, 'mov.npz')); F = m['f'].astype(np.float64); clips = json.loads(str(m['i']))
    esc = np.concatenate([np.full(88, 32767.0), np.full(F.shape[1] - 88, 16384.0)])
    I = np.clip(np.round(F * esc), -32767, 32767).astype('<i2')
    acc.append(dict(bufferView=vista(I.tobytes()), componentType=5122, count=int(I.size), type='SCALAR'))
    js['extras'] = dict(mov=len(acc) - 1, ancho=int(F.shape[1]), clips=clips)
    js['asset']['copyright'] = 'Bodies: MakeHuman / MPFB (CC0 and CC BY, see CREDITS.md). Motion: mocap.cs.cmu.edu, created with funding from NSF EIA-0196217.'
    js['accessors'] = acc; js['bufferViews'] = vistas; js['buffers'] = [dict(byteLength=len(b) + (-len(b)) % 4)]
    b.extend(b'\0' * ((-len(b)) % 4))
    j = json.dumps(js, separators=(',', ':')).encode(); j += b' ' * ((-len(j)) % 4)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, 'gentio.glb')
    with open(p + '.tmp', 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(j) + 8 + len(b))); f.write(struct.pack('<I4s', len(j), b'JSON')); f.write(j); f.write(struct.pack('<I4s', len(b), b'BIN\0')); f.write(b)
    os.replace(p + '.tmp', p)
    log('gentio.glb', round(os.path.getsize(p) / 1e6, 2), 'MB', 'tris', [acc[m['primitives'][0]['indices']]['count'] // 3 for m in js['meshes']])


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    for n in args or ([] if '--empaca' in sys.argv else list(MOLDES)):
        molde(n)
    if '--solo' not in sys.argv:
        empaca()
