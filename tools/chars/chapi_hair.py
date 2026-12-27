"""Procedural short hair: a shell grown from the scalp itself, with strand colour, alpha, normal and
roughness synthesised along a comb field.

The hairline is the same function of the head that the skin painter uses (chapi_skin.hair_mask), so the
edge of the shell and the painted roots line up.  The shell starts on the skin at the hairline (no rim, no
lip) and grows to its length a centimetre or two behind it; at the forehead it grows up and back, never
forward.  Its UVs are an azimuthal map of the skull, so every texel knows where it is on the head: strands
radiate from a whorl on the crown with a slight swirl, and the border is cut into strand-shaped teeth in
the alpha channel.  Hair cards (small strips with a few strands each) are available but off by default:
under alpha to coverage their thin strands are half covered pixels almost everywhere, which reads as noise.

Local texture layout (the 'hair' rectangle of the detail atlas, 1 wide x 2 high):
    v 0.5 .. 1.0   the skull disk
    v 0.25 .. 0.5  eight card strips, roots at v 0.25
"""
import numpy as np
import bpy
import chapi_skin as SK

NCARD = 8
# where the shell becomes visible behind the hairline: (start, width) in metres.  At the sideburns and the nape
# the painted fade on the skin does the transition and the shell begins on dark skin; at the forehead it begins
# almost at the line, cut into long teeth.
EDGE_SIDE = (0.011, 0.007)
EDGE_FRONT = (0.002, 0.0045)


# --------------------------------------------------------------------------------------
# noise
# --------------------------------------------------------------------------------------
def _hash(i, j, seed):
    x = (i.astype(np.int64) * 374761393 + j.astype(np.int64) * 668265263 + np.asarray(seed).astype(np.int64) * 1442695041) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((x ^ (x >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


def vnoise(u, v, seed=0, period=None):
    """2D value noise, optionally periodic in u (period: integer or integer array)."""
    i0 = np.floor(u); j0 = np.floor(v)
    fu = (u - i0).astype(np.float32); fv = (v - j0).astype(np.float32)
    fu = fu * fu * (3 - 2 * fu); fv = fv * fv * (3 - 2 * fv)
    i0 = i0.astype(np.int64); j0 = j0.astype(np.int64)
    i1 = i0 + 1
    if period is not None:
        i0 = np.mod(i0, period); i1 = np.mod(i1, period)
    a = _hash(i0, j0, seed); b = _hash(i1, j0, seed); c = _hash(i0, j0 + 1, seed); d = _hash(i1, j0 + 1, seed)
    return (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv


def strands(q, rho, R, width, seed, along=0.03):
    """Strands that radiate from the whorl: q = angle around it, rho = angle away from it (radians).  The
    number of strands around the circle doubles with the distance so that they stay about `width` metres wide."""
    n = 2 * np.pi * R * np.maximum(np.sin(np.clip(rho, 0.03, np.pi - 0.03)), 0.03) / width
    lv = np.log2(np.maximum(n, 8.0) / 8.0)
    l0 = np.floor(lv)
    f = (lv - l0).astype(np.float32)
    k0 = (8 * 2 ** l0).astype(np.int64)
    t = (q / (2 * np.pi)) % 1.0
    vv = rho * R / along
    a = vnoise(t * k0, vv, seed + l0 * 13, period=k0)
    b = vnoise(t * k0 * 2, vv, seed + (l0 + 1) * 13, period=k0 * 2)
    s = a * (1 - f) + b * f
    return np.clip(0.5 + (s - 0.5) / np.sqrt((1 - f) ** 2 + f ** 2), 0, 1)


# --------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------
def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _frame(info, opts):
    eye = info['eye']
    c = np.array([0.0, eye[1] + 0.085, eye[2] + 0.02])
    axis = _unit(np.array([0.0, 0.30, 1.0]))                         # crown
    w = _unit(np.array([opts.get('whorl_x', 0.18), 0.62, 0.76]))     # whorl: back of the crown, a little to one side
    b1 = _unit(np.cross(w, np.array([1.0, 0.0, 0.0])))
    b2 = np.cross(w, b1)
    return c, axis, w, b1, b2


def _whorl_coords(P, fr, swirl):
    c, axis, w, b1, b2 = fr
    d = _unit(P - c)
    rho = np.arccos(np.clip(d @ w, -1, 1))
    al = np.arctan2(d @ b2, d @ b1)
    return al + swirl * rho, rho, d


def _scalp(head, info, paint, opts, only=None, thmax=None):
    """The part of the head the hair grows on, as triangles, with its azimuthal disk map.  only: mask of the
    vertices that count (the body without helper geometry); thmax: the scale of a map made before."""
    me = head.data
    nv = len(me.vertices)
    co = np.empty(nv * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    vn = np.array([v.normal[:] for v in me.vertices])
    scalp = np.zeros(nv)
    g = head.vertex_groups.get('scalp')
    if g is not None:
        for v in me.vertices:
            for ge in v.groups:
                if ge.group == g.index:
                    scalp[v.index] = ge.weight
    eye = info['eye']
    m, _, frontal = SK.hair_mask(np.abs(co[:, 0]), co[:, 1], co[:, 2], scalp, info, paint)
    m = m * (co[:, 2] > eye[2] - 0.22)
    keep = [p for p in me.polygons if max(m[v] for v in p.vertices) > 0.02 and (only is None or all(only[v] for v in p.vertices))]
    vids = sorted(set(v for p in keep for v in p.vertices))
    remap = {v: i for i, v in enumerate(vids)}
    V0 = co[vids]; N0 = _unit(vn[vids]); mm = m[vids]; fro = frontal[vids]; sc = scalp[vids]
    faces = []
    for p in keep:
        f = [remap[v] for v in p.vertices]
        while len(f) > 3:                       # cut the ear with the shortest diagonal (mirror faces split alike)
            k = min(range(len(f)), key=lambda i: float(np.linalg.norm(V0[f[i - 1]] - V0[f[(i + 1) % len(f)]])))
            faces.append([f[i] for i in (k - 1, k, (k + 1) % len(f))])
            f.pop(k)
        faces.append(f)
    # azimuthal UVs of the skull
    fr = _frame(info, opts)
    th, ph = _disk_angles(V0, fr)
    if thmax is None:
        thmax = float(th.max()) * 1.03
    r = np.minimum(th / thmax, 1.0)
    uvd = np.stack([0.5 + 0.5 * r * np.sin(ph), 0.5 - 0.5 * r * np.cos(ph)], axis=1)     # face at the bottom of the disk
    R = float(np.median(np.linalg.norm(V0 - fr[0], axis=1)))
    return dict(vids=vids, V0=V0, N0=N0, mm=mm, fro=fro, sc=sc, faces=faces, fr=fr, thmax=thmax, uvd=uvd, R=R)


def _disk_angles(P, fr):
    c, axis = fr[0], fr[1]
    d = _unit(P - c)
    th = np.arccos(np.clip(d @ axis, -1, 1))
    e_f = np.cross(axis, np.array([1.0, 0.0, 0.0]))                 # back
    return th, np.arctan2(d[..., 0], -(d @ e_f))                    # angle from the crown, angle around it (0 at the face)


def _raster(sp, S):
    faces = sp['faces']
    lv = np.array([v for f in faces for v in f], np.int64)
    pl = [(3 * i, 3) for i in range(len(faces))]
    uvl = np.array([sp['uvd'][v] for f in faces for v in f], np.float32)
    return SK.raster(uvl, lv, pl, np.concatenate([sp['V0'], sp['sc'][:, None], sp['fro'][:, None]], axis=1), S)


def _border(A, cov, info, paint, opts, R, thmax, S):
    """Per texel of the disk: distance to the hairline inside and outside the hair (metres), how frontal the
    texel is, and where the shell becomes visible behind the line (start, width of the teeth)."""
    import cv2
    eye = info['eye']
    Pm = A[..., :3].astype(np.float64)
    m, _, _ = SK.hair_mask(np.abs(Pm[..., 0]), Pm[..., 1], Pm[..., 2], A[..., 3], info, paint)
    m = np.where(cov, m * (Pm[..., 2] > eye[2] - 0.22), 0).astype(np.float32)
    # how frontal a texel is: a wide ramp, so the border has no step where the forehead ends and the temple begins
    fro = np.clip(cv2.GaussianBlur(SK.bleed(np.where(cov, A[..., 4], 0).astype(np.float32), cov, 40), (0, 0), 14.0), 0, 1)
    mb = cv2.GaussianBlur(m, (0, 0), 6.0)       # the vertex mask is polygonal: round its corners
    px = R * thmax / (S / 2)                                         # metres per texel along a radius
    hair = (mb >= 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(hair, cv2.DIST_L2, 5) * px
    dout = cv2.distanceTransform(1 - hair, cv2.DIST_L2, 5) * px
    d0 = EDGE_SIDE[0] * (1 - fro) + EDGE_FRONT[0] * fro
    # the taller the front, the shorter the teeth on the scalp: they are seen on the steep front wall
    wd = EDGE_SIDE[1] * (1 - fro) + EDGE_FRONT[1] * min(1.0, 0.022 / max(opts.get('front', 0.023), 1e-3)) * fro
    return dict(Pm=Pm, fro=fro, dist=dist, dout=dout, d0=d0, wd=wd, px=px)


def field(head, info, paint, opts, only=None):
    """The border of the shell as a function of the position on the head, for the skin painter: sample() gives
    the distance to where the shell begins.  Same code path as build(), which takes the scale of this map, so
    the two always agree."""
    S = opts.get('size', 512)
    sp = _scalp(head, info, paint, opts, only=only)
    A, cov = _raster(sp, S)
    bd = _border(A, cov, info, paint, opts, sp['R'], sp['thmax'], S)
    # signed distance to the outermost point the shell reaches (its longest teeth), positive inside
    edge = bd['d0'] - 0.3 * bd['wd']
    sd = np.where(bd['dist'] > 0, bd['dist'], -bd['dout']) - edge
    return dict(fr=sp['fr'], thmax=sp['thmax'], sd=sd.astype(np.float32), S=S)


def sample(fld, P):
    """Signed distance (metres, positive under the shell) of points on the head to the border of the shell."""
    import cv2
    th, ph = _disk_angles(P.reshape(-1, 3).astype(np.float64), fld['fr'])
    r = np.minimum(th / fld['thmax'], 1.2)
    S = fld['S']
    mx = ((0.5 + 0.5 * r * np.sin(ph)) * S - 0.5).astype(np.float32).reshape(P.shape[:-1])
    my = ((1.0 - (0.5 - 0.5 * r * np.cos(ph))) * S - 0.5).astype(np.float32).reshape(P.shape[:-1])
    return cv2.remap(fld['sd'], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-0.05)


def build(head, info, paint, opts, log=print, pre='mixamorig:', fld=None):
    """head: the head skin (object, still with the 'scalp' vertex group).  fld: the field() the skin was painted
    with.  Returns (object, textures) where textures = dict(rgba (2S,S,4), normal (2S,S,3), rough (2S,S)) for
    the hair rectangle of the atlas."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    rng = np.random.default_rng(opts.get('seed', 5))
    me = head.data
    eye = info['eye']
    sp = _scalp(head, info, paint, opts, thmax=fld['thmax'] if fld else None)
    vids, V0, N0, mm, fro, sc, faces = sp['vids'], sp['V0'], sp['N0'], sp['mm'], sp['fro'], sp['sc'], sp['faces']
    n = len(V0)

    # ---- distance to the hairline along the scalp
    edges = set()
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            edges.add((min(a, b), max(a, b)))
    inside = mm >= 0.5
    rows, cols, wts = [], [], []
    seed = {}
    for a, b in edges:
        L = float(np.linalg.norm(V0[a] - V0[b]))
        if inside[a] and inside[b]:
            rows.append(a); cols.append(b); wts.append(L)
        elif inside[a] != inside[b]:
            i, o = (a, b) if inside[a] else (b, a)
            t = (mm[i] - 0.5) / max(mm[i] - mm[o], 1e-6)
            seed[i] = min(seed.get(i, 1e9), L * t)
    for i, d in seed.items():
        rows.append(n); cols.append(i); wts.append(max(d, 1e-5))
    G = coo_matrix((wts, (rows, cols)), shape=(n + 1, n + 1))
    dedge = dijkstra(G, directed=False, indices=n)[:n]
    dedge[~inside] = 0.0
    dedge[~np.isfinite(dedge)] = 0.2

    # ---- length and growth direction
    ze = V0[:, 2] - eye[2]
    front = (eye[1] + 0.085) - V0[:, 1]
    top = SK.sstep(ze, opts.get('top_z0', 0.045), opts.get('top_z1', 0.085))
    fringe = SK.sstep(front, 0.015, 0.075) * SK.sstep(ze, 0.045, 0.075)
    Ls, Lt, Lf = opts.get('side', 0.005), opts.get('top', 0.015), opts.get('front', 0.023)
    L = Ls + (Lt - Ls) * top + (Lf - Lt) * fringe * top
    lump = vnoise(V0[:, 0] / 0.021 + 31.0, V0[:, 1] / 0.021 + V0[:, 2] / 0.027, seed=3)
    L = L * (1 + opts.get('lumps', 0.22) * (lump - 0.5) * 2 * top)
    sweep = opts.get('sweep', 0.0)
    if sweep:           # more volume on the side the hair is combed to
        L = L * (1 + 0.18 * np.sign(sweep) * np.clip(V0[:, 0] / 0.05, -1, 1) * top)
    ea = np.array(sorted(edges), np.int64)
    for _ in range(3):                  # no facets: the length varies smoothly over the scalp
        acc = np.zeros(n); cnt = np.zeros(n)
        np.add.at(acc, ea[:, 0], L[ea[:, 1]]); np.add.at(acc, ea[:, 1], L[ea[:, 0]])
        np.add.at(cnt, ea[:, 0], 1); np.add.at(cnt, ea[:, 1], 1)
        L = 0.5 * L + 0.5 * acc / np.maximum(cnt, 1)
    taper = opts.get('taper_side', 0.022) * (1 - fro) + opts.get('taper_front', 0.013) * fro
    start = 0.6 * (EDGE_SIDE[0] * (1 - fro) + EDGE_FRONT[0] * fro)          # the border itself is painted on the skin
    grow = SK.sstep(dedge - start, 0.0, taper)
    L = L * grow + 0.0005 * inside
    k = 0.92 * SK.sstep(front, 0.025, 0.065) * SK.sstep(ze, 0.03, 0.06)
    D = _unit(N0 * (1 - k[:, None]) + k[:, None] * _unit(np.array([0.0, 0.30, 1.0])))
    P = V0 + D * L[:, None]

    fr, uvd, R, thmax = sp['fr'], sp['uvd'], sp['R'], sp['thmax']

    # ---- smooth normals of the shell
    FN = np.zeros((n, 3))
    for f in faces:
        p = P[f]
        nn = np.zeros(3)
        for i in range(1, len(f) - 1):
            nn += np.cross(p[i] - p[0], p[i + 1] - p[0])
        for vi in f:
            FN[vi] += nn
    SN = _unit(FN)
    SN = _unit(SN * 0.6 + N0 * 0.4)           # the lumps and the front wall shade softer than they are

    verts = [tuple(p) for p in P]
    nrm = [tuple(x) for x in SN]
    polys = [list(f) for f in faces]
    loop_uv = [(uvd[v, 0], 0.5 + 0.5 * uvd[v, 1]) for f in faces for v in f]
    src = list(range(n))                        # vertex whose weights each new vertex copies

    # ---- cards
    swirl = opts.get('swirl', 0.5)
    _, rho_v, dv = _whorl_coords(V0, fr, swirl)
    w = fr[2]
    away = _unit(dv * (dv @ w)[:, None] - w)
    e_al = _unit(np.cross(w, dv))
    comb = _unit(away - (swirl * np.sin(rho_v))[:, None] * e_al)
    fc = np.array([np.mean(dedge[f]) for f in faces]); ff = np.array([np.mean(fro[f]) for f in faces])
    ft = np.array([np.mean(top[f]) for f in faces])
    area = np.array([np.linalg.norm(np.cross(P[f[1]] - P[f[0]], P[f[-1]] - P[f[0]])) for f in faces])

    def scatter(mask, count):
        idx = np.nonzero(mask)[0]
        if not len(idx) or count <= 0:
            return []
        pick = rng.choice(idx, size=count, p=area[idx] / area[idx].sum())
        out = []
        for fi in pick:
            f = faces[fi]
            wgt = rng.dirichlet(np.ones(len(f)))
            out.append((fi, wgt))
        return out

    def card(root, n0, dvec, length, width, bend, srcv):
        side = np.cross(dvec, n0)
        if np.linalg.norm(side) < 0.2:
            side = np.cross(dvec, np.array([1.0, 0.0, 0.0]))
        side = _unit(side)
        tw = rng.uniform(-0.5, 0.5)
        side = _unit(side * np.cos(tw) + np.cross(dvec, side) * np.sin(tw))
        kv = int(rng.integers(1, NCARD - 1))          # the outer slots stay empty: nothing light next to a strand at any mip
        base = len(verts)
        nn = tuple(_unit(n0 * 0.9 + dvec * 0.1))
        for s in (0.0, 0.5, 1.0):
            cen = root - dvec * 0.003 + dvec * length * s + bend * (s * s)
            hw = width * 0.5 * (1 - 0.3 * s)
            for sg in (-1, 1):
                verts.append(tuple(cen + side * hw * sg)); nrm.append(nn); src.append(srcv)
        for q in (0, 2):
            polys.append([base + q, base + q + 1, base + q + 3, base + q + 2])
            for vi in (q, q + 1, q + 3, q + 2):
                s = (vi // 2) * 0.5
                u = (kv + (0.06 if vi % 2 == 0 else 0.94)) / NCARD
                loop_uv.append((u, 0.25 + 0.25 * s * 0.98 + 0.002))

    up = np.array([0.0, 0.0, 1.0]); back = np.array([0.0, 1.0, 0.0]); xh = np.array([1.0, 0.0, 0.0])
    l0, l1 = opts.get('card_len', (0.016, 0.034))
    nfront = 0
    fx = np.array([abs(np.mean(V0[f][:, 0])) for f in faces])
    for fi, wgt in scatter((ff > 0.5) & (fc > 0.008) & (fc < 0.032) & (fx < 0.05), opts.get('cards_front', 0)):
        f = faces[fi]
        root = (P[f] * wgt[:, None]).sum(0); n0 = _unit((N0[f] * wgt[:, None]).sum(0))
        dvec = _unit(up + back * rng.uniform(0.05, 0.45) + xh * (sweep + rng.uniform(-0.35, 0.35)))
        length = rng.uniform(l0, l1) * (0.55 + 0.45 * SK.sstep(fc[fi], 0.004, 0.02))
        card(root, n0, dvec, length, rng.uniform(0.008, 0.014), back * length * 0.22, f[int(np.argmax(wgt))])
        nfront += 1
    ntop = 0
    for fi, wgt in scatter((ft > 0.5) & (fc > 0.02) & (ff < 0.5), opts.get('cards_top', 0)):
        f = faces[fi]
        root = (P[f] * wgt[:, None]).sum(0); n0 = _unit((N0[f] * wgt[:, None]).sum(0))
        cb = _unit((comb[f] * wgt[:, None]).sum(0))
        dvec = _unit(n0 * rng.uniform(0.35, 0.8) + cb + rng.normal(0, 0.2, 3) + xh * sweep * 0.5)
        length = rng.uniform(0.010, 0.022) * opts.get('card_top_scale', 1.0)
        card(root, n0, dvec, length, rng.uniform(0.007, 0.012), -n0 * length * 0.15, f[int(np.argmax(wgt))])
        ntop += 1

    # ---- mesh
    mesh = bpy.data.meshes.new('hair')
    mesh.from_pydata(verts, [], polys)
    mesh.update()
    uvl = mesh.uv_layers.new(name='UVMap')
    uvl.data.foreach_set('uv', np.array(loop_uv, np.float32).ravel())
    for p in mesh.polygons:
        p.use_smooth = True
    mesh.normals_split_custom_set_from_vertices(nrm)
    obj = bpy.data.objects.new('hair', mesh)
    for col in head.users_collection:
        col.objects.link(obj)
    obj.matrix_world = head.matrix_world.copy()
    groups = {}
    for i, sv in enumerate(src):
        v = me.vertices[vids[sv]]
        ws = [(head.vertex_groups[ge.group].name, ge.weight) for ge in v.groups]
        ws = [(nm, wt) for nm, wt in ws if nm.startswith(pre) and wt > 1e-4]
        if i >= n or not ws:                    # cards follow the head only
            ws = [(pre + 'Head', 1.0)]
        for nm, wt in ws:
            groups.setdefault(nm, []).append((i, wt))
    for nm, lst in groups.items():
        vg = obj.vertex_groups.new(name=nm)
        for i, wt in lst:
            vg.add([i], wt, 'REPLACE')
    log('  hair: shell %d faces, %d front and %d top cards, %d tris' % (len(faces), nfront, ntop, sum(len(p) - 2 for p in polys)))

    # ---- textures
    S = opts.get('size', 512)
    A, cov = _raster(sp, S)
    tex = _textures(A, cov, info, paint, opts, fr, R, thmax, S, rng, cards=nfront + ntop > 0)
    return obj, tex


def _one_piece(alpha, cut=0.35, small=150):
    """The hair is one piece: specks of alpha away from it go, pinholes in it close."""
    import cv2
    b = (alpha > cut).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n > 2:
        main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        keep = cv2.dilate((lab == main).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        alpha = np.where(keep, alpha, 0.0)
    elif n == 2:
        keep = cv2.dilate(b, np.ones((5, 5), np.uint8)) > 0
        alpha = np.where(keep, alpha, 0.0)
    h = (alpha <= cut).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(h, connectivity=4)
    for i in range(1, n):
        x, y, w, hh, area = stats[i]
        if area < small and x > 0 and y > 0 and x + w < alpha.shape[1] and y + hh < alpha.shape[0]:
            alpha = np.where(lab == i, 1.0, alpha)
    return alpha.astype(np.float32)


def _textures(A, cov, info, paint, opts, fr, R, thmax, S, rng, cards=False):
    import cv2
    bd = _border(A, cov, info, paint, opts, R, thmax, S)
    Pm, fro, dist, d0, wd = bd['Pm'], bd['fro'], bd['dist'], bd['d0'], bd['wd']
    swirl = opts.get('swirl', 0.5)
    q, rho, _ = _whorl_coords(Pm.reshape(-1, 3), fr, swirl)
    q = q.reshape(S, S); rho = rho.reshape(S, S)
    # locks: the comb direction wanders a little from place to place
    lk = opts.get('locks', 0.0)
    if lk:
        q = q + lk * (vnoise(Pm[..., 0] / 0.05 + 7.0, Pm[..., 1] / 0.05 + Pm[..., 2] / 0.06, seed=41) - 0.5) / np.maximum(np.sin(rho), 0.25)
    al = opts.get('along', 1.0)
    fine = strands(q, rho, R, opts.get('strand', 0.0014), 11, along=0.15 * al)
    mid = strands(q, rho, R, 0.003, 23, along=0.25 * al)
    coarse = strands(q, rho, R, 0.008, 37, along=0.40 * al)
    curl = opts.get('curl', 0.0)
    if curl > 0:        # tight curls: grain without a direction
        g1 = vnoise((Pm[..., 0] + 0.7 * Pm[..., 2]) / 0.0015, (Pm[..., 1] - 0.5 * Pm[..., 2]) / 0.0015, seed=81)
        g2 = vnoise((Pm[..., 0] - 0.6 * Pm[..., 2]) / 0.0034 + 9.0, (Pm[..., 1] + 0.8 * Pm[..., 2]) / 0.0034, seed=83)
        fine = fine * (1 - curl) + g1 * curl
        mid = mid * (1 - curl) + g2 * curl
    teeth = 0.75 * strands(q, rho, R, 0.0016, 53, along=0.007) + 0.25 * strands(q, rho, R, 0.0040, 59, along=0.016)
    fine = SK.sstep(fine, 0.2, 0.8)
    alpha = SK.sstep((dist - d0) / wd + (teeth - 0.5) * (1.2 + 0.1 * fro), 0.30, 0.62) * SK.sstep(dist, 0.0004, 0.002)
    alpha = _one_piece(np.where(cov, alpha, 0))
    col = np.array(paint.get('hair_color', (0.07, 0.06, 0.05)), np.float32) * opts.get('lift', 1.35)
    smix = 0.66 * fine + 0.22 * mid + 0.12 * coarse
    shade = 0.58 + 0.84 * smix
    shade = shade * (0.80 + 0.20 * SK.sstep(dist - d0, 0.0, 0.008))      # roots at the border a little darker
    shade = shade * (1 - 0.22 * fro * (1 - SK.sstep(dist, 0.006, 0.022)))  # the steep front wall: hair seen end-on is darker
    rgb = col[None, None, :] * shade[..., None]
    grey = opts.get('grey', 0.0)
    if grey > 0:
        gh = strands(q, rho, R, 0.0012, 71, along=0.02)
        gm = (SK.sstep(gh, 1 - grey * 2.2, 1 - grey * 1.1) * 0.5)[..., None]
        rgb = rgb * (1 - gm) + np.array([0.30, 0.29, 0.28], np.float32) * gm
    height = cv2.GaussianBlur((0.35 * mid + 0.15 * coarse + 0.50 * fine).astype(np.float32), (0, 0), 0.7)
    rough = 0.90 + 0.08 * (1 - smix)

    # ---- card strips: strands running root (bottom) to tip (top), fewer and thinner toward the tip
    H2 = S // 2
    cw = S // NCARD
    yy, xx = np.mgrid[0:H2, 0:S].astype(np.float32)
    s_t = 1 - yy / (H2 - 1)                                           # 0 root .. 1 tip
    kx = (xx // cw).astype(np.int64); lx = (xx % cw) / (cw - 1)
    st = vnoise(xx / 2.0, yy / 170.0 + kx * 17.0, seed=101)
    st2 = vnoise(xx / 4.5, yy / 110.0 + kx * 9.0, seed=103)
    sv = SK.sstep(0.65 * st + 0.35 * st2, 0.25, 0.75)
    window = 1 - np.abs(2 * lx - 1) ** 2.5
    reach = (0.35 + 0.65 * vnoise(xx / 3.0, kx * 5.0, seed=107)) * (0.45 + 0.55 * window)       # how far each strand goes
    ca = SK.sstep(reach - s_t, -0.02, 0.10) * SK.sstep(sv, 0.34 + 0.40 * s_t, 0.56 + 0.40 * s_t) * SK.sstep(window, 0.0, 0.15)
    crgb = col[None, None, :] * (0.52 + 0.62 * sv)[..., None] * (0.92 + 0.12 * s_t)[..., None]
    empty = (kx == 0) | (kx == NCARD - 1) if cards else np.ones_like(kx, bool)
    ca = np.where(empty, 0.0, ca)
    crgb = np.where(empty[..., None], col[None, None, :] * 0.8, crgb)
    ch = cv2.GaussianBlur(sv.astype(np.float32), (0, 0), 0.8)

    rgba = np.zeros((2 * S, S, 4), np.float32)
    rgba[..., :3] = col * 0.8
    vis = alpha > 0.02
    spread = rgb.copy()
    for k in range(3):
        spread[..., k] = SK.bleed(rgb[..., k], vis, 24)
    far = cv2.dilate(vis.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=24) > 0
    rgba[:S, :, :3] = np.where(far[..., None], spread, col * 0.8)
    rgba[:S, :, 3] = alpha
    rgba[S:S + H2, :, :3] = crgb
    rgba[S:S + H2, :, 3] = ca
    hmap = np.zeros((2 * S, S), np.float32)
    hmap[:S] = height; hmap[S:S + H2] = 0.5           # cards shade with the scalp: no strand normals on them
    gy, gx = np.gradient(hmap)
    kn = opts.get('normal', 3.0)
    nx = -kn * gx; ny = kn * gy                                       # image rows run down, v runs up
    nz = np.ones_like(nx)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal = np.stack([nx / ln, ny / ln, nz / ln], axis=2) * 0.5 + 0.5
    rmap = np.full((2 * S, S), 0.95, np.float32)
    rmap[:S] = rough
    return dict(rgba=rgba, normal=normal.astype(np.float32), rough=rmap)
