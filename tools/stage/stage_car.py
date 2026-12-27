"""Generic late-80s three-box sedan (no badges, no real model), built procedurally into the stage mesh builder.

Car-local frame: x = right, y = forward, z = up, origin on the ground under the centre of the car.
Paint panels are lightmapped (smooth grid patches with their own charts); glass, interior, wheels and trim are not.
"""
import math
import numpy as np
import layout as LY

CTR = np.array([0.0, 0.0, 0.6])


def _tris(m, n, wrap=False):
    T = []
    for i in range(m - 1):
        for j in range(n - (0 if wrap else 1)):
            a = i * n + j; b = i * n + (j + 1) % n; c = (i + 1) * n + (j + 1) % n; d = (i + 1) * n + j
            T += [[a, b, c], [a, c, d]]
    return np.asarray(T)


def grid(mb, P, col, hint=None, wrap=False, st=None, chart="new", borrow=None):
    """Smooth patch from a (m, n, 3) grid of car-local points. hint: outward direction, 'radial' or None (away from the car centre).
    borrow: (chart id, (s, t)) -> the patch takes its lighting from one lightmap point of another chart."""
    P = np.asarray(P, float)
    m, n = P.shape[:2]
    T = _tris(m, n, wrap)
    V = P.reshape(-1, 3)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    T = T[np.linalg.norm(fn, axis=1) > 1e-10]
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    cen = (V[T[:, 0]] + V[T[:, 1]] + V[T[:, 2]]) / 3
    if hint is None:
        h = cen - CTR
    elif isinstance(hint, str):
        h = cen * np.array([1.0, 1.0, 0.0])
    elif isinstance(hint, tuple) and len(hint) == 2 and hint[0] == "from":
        h = cen - np.asarray(hint[1], float)
    else:
        h = np.broadcast_to(np.asarray(hint, float), cen.shape)
    if np.sum(np.einsum("ij,ij->i", fn, h)) < 0:
        T = T[:, [0, 2, 1]]
    col = np.asarray(col, float)
    C = np.broadcast_to(col, (m, n, 3)).reshape(-1, 3) if col.ndim == 1 else col.reshape(-1, 3)
    C = np.concatenate([C, np.ones((len(C), 1))], 1)
    if borrow is not None:
        ch, pt = borrow
        mb.raw(V, T, None, np.tile(np.asarray(pt, float), (len(V), 1)), ch, C, borrow=True)
        return ch
    if st is None:
        ds = np.linalg.norm(np.diff(P, axis=1), axis=2).mean(0)
        dt = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1)
        s = np.concatenate([[0], np.cumsum(ds)]); t = np.concatenate([[0], np.cumsum(dt)])
        st = np.stack(np.meshgrid(s, t), -1)
    return mb.raw(V, T, None, np.asarray(st, float).reshape(-1, 2), chart, C)


def box(mb, lo, hi, col, faces="xXyYzZ"):
    old = mb.col.copy()
    mb.set(col=col)
    mb.box(lo, hi, faces=faces)
    mb.col = old


def build_car(mb, meta):
    C = LY.CAR
    L, WD, H = C["length"], C["width"], C["height"]
    HL = L / 2
    M = np.eye(4); M[0, 0] = -1.0; M[1, 1] = -1.0; M[:3, 3] = (C["x"], C["d"], 0.0)      # nose toward -d (game +Z)
    old_xf, old_nolm = mb.xf, mb.nolm
    mb.xf = M
    rng = np.random.default_rng(1987)
    # ------------------------------------------------------------------ palette (linear)
    body = np.array(LY.hexc("86a9c0")); chalk = np.array(LY.hexc("c9d6dc")); dust = np.array(LY.hexc("8c7a64"))
    top_c = body * 0.72 + chalk * 0.28
    dark = np.array([0.012, 0.012, 0.014]); plastic = np.array([0.045, 0.045, 0.05]); rubber = np.array([0.028, 0.028, 0.03])
    seat = np.array(LY.hexc("7a5a40")); tub = np.array([0.03, 0.027, 0.025])
    lens = np.array([0.74, 0.74, 0.70]); amber = np.array(LY.hexc("e8861a")); red = np.array(LY.hexc("a01210")); plate = np.array(LY.hexc("b9b7ac"))

    def paint(z, base=body):
        k = np.clip((0.52 - np.asarray(z, float)) / 0.30, 0, 1)[..., None]
        return base * (1 - 0.22 * k) * (1 - 0.30 * k) + dust * 0.30 * k

    # ------------------------------------------------------------------ dimensions
    Wb = WD / 2 - 0.014                      # half width of the sheet metal at its widest height
    yF, yR = HL - 0.035 - 0.066, -(HL - 0.020 - 0.066)
    Rf, Rr = 0.17, 0.13
    Wf, Wr = Wb - 0.035, Wb - 0.020
    AX_F = HL - 0.75; AX_R = AX_F - 2.36
    RW, RA, ZC = 0.2875, 0.335, 0.2875
    Z_ROCK = 0.215
    Y_COWL, Y_DECK = 0.76, -1.38
    barrel = lambda z: -0.034 * ((np.asarray(z, float) - 0.58) / 0.40) ** 2
    ztop = lambda y: float(np.interp(y, [-2.0, -1.90, Y_DECK, -1.0, 0.5, Y_COWL, 1.2, 1.87, 2.0], [0.862, 0.865, 0.895, 0.878, 0.872, 0.868, 0.842, 0.778, 0.772]))

    def Wy(y):
        ya, yb = yR + Rr, yF - Rf
        if y > 0.95:
            return Wb - (Wb - Wf) * ((y - 0.95) / (yb - 0.95)) ** 1.5
        if y < -1.0:
            return Wb - (Wb - Wr) * ((-1.0 - y) / (-1.0 - ya)) ** 1.5
        return Wb

    # ------------------------------------------------------------------ plan outline (right half: rear centre -> front centre)
    seams = [0.74, -0.135, -0.775]
    ys = {round(v, 4) for v in np.arange(-1.6, 1.61, 0.2)} | {Y_COWL, Y_DECK, round(yR + Rr, 4), round(yF - Rf, 4)}
    arch_ys = set()
    for ax in (AX_F, AX_R):
        for a in np.linspace(0, 180, 9):
            arch_ys.add(round(ax + RA * math.cos(math.radians(a)), 4))
        arch_ys |= {round(ax + RA + 0.004, 4), round(ax - RA - 0.004, 4)}
    seam_ys = set()
    for s in seams:
        seam_ys |= {round(s - 0.013, 4), round(s - 0.004, 4), round(s + 0.004, 4), round(s + 0.013, 4)}
    keep = sorted(arch_ys | seam_ys | {Y_COWL, Y_DECK, round(yR + Rr, 4), round(yF - Rf, 4), round(AX_F + RA + 0.03, 4), round(AX_R - RA - 0.03, 4)})
    for y in sorted(ys):
        if min(abs(y - k) for k in keep) > 0.05:
            keep.append(y)
    side_y = [y for y in sorted(keep) if yR + Rr - 1e-6 <= y <= yF - Rf + 1e-6]
    half = []                                 # (x, y, kind)  kind: 'r' rear face, 'rc' rear corner, 's' side, 'fc' front corner, 'f' front face
    xr = Wr - Rr
    for f in (0.0, 0.3, 0.62, 1.0):
        half.append((xr * f, yR - 0.02 * (1 - f * f), "r"))
    for a in (-67.5, -45.0, -22.5):
        half.append((xr + Rr * math.cos(math.radians(a)), yR + Rr + Rr * math.sin(math.radians(a)), "rc"))
    for y in side_y:
        half.append((Wy(y), y, "s"))
    xf_ = Wf - Rf
    for a in (22.5, 45.0, 67.5):
        half.append((xf_ + Rf * math.cos(math.radians(a)), yF - Rf + Rf * math.sin(math.radians(a)), "fc"))
    for f in (1.0, 0.62, 0.3, 0.0):
        half.append((xf_ * f, yF + 0.035 * (1 - f * f), "f"))
    nh = len(half)
    loop = half + [(-x, y, k) for (x, y, k) in half[-2:0:-1]] + [(-half[0][0], half[0][1], half[0][2])]
    OP = np.array([(x, y) for x, y, _ in loop]); kinds = [k for _, _, k in loop]
    NO = len(OP)
    tg = np.zeros_like(OP)
    for i in range(NO):
        a = OP[max(i - 1, 0)] if i > 0 else OP[NO - 2]
        b = OP[i + 1] if i < NO - 1 else OP[1]
        tg[i] = (b - a) / np.linalg.norm(b - a)
    ON = np.stack([tg[:, 1], -tg[:, 0]], 1)                       # outward for a counter clockwise loop (x right, y forward)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(OP, axis=0), axis=1))])

    def zbot(i):
        x, y = OP[i]; k = kinds[i]
        if k == "s":
            for ax in (AX_F, AX_R):
                dy = abs(y - ax)
                if dy <= RA + 1e-6:
                    return ZC + math.sqrt(max(RA * RA - dy * dy, 0.0))
            return Z_ROCK
        return 0.255 if k in ("f", "fc") else 0.27

    # ------------------------------------------------------------------ lower body shell (one closed band)
    FR = [0.0, 0.2, 0.5, 0.78, 0.93, 1.0]
    PB = np.zeros((len(FR), NO, 3)); CB = np.zeros((len(FR), NO, 3)); STB = np.zeros((len(FR), NO, 2))
    for i in range(NO):
        zb, zt = zbot(i), ztop(OP[i][1])
        is_seam = kinds[i] == "s" and any(abs(OP[i][1] - s) < 0.006 for s in seams)
        for k, f in enumerate(FR):
            z = zb + f * (zt - zb)
            o = barrel(z) - (0.012 if k == len(FR) - 1 else 0.0)
            p = OP[i] + ON[i] * o
            PB[k, i] = (p[0], p[1], z)
            c = paint(z) * (0.96 + 0.08 * rng.uniform())
            if is_seam and z < zt - 0.002:
                c = dark
            CB[k, i] = c
            STB[k, i] = (arc[i], f * 0.66)
    mb.set(node="carro", mat="carro_pintura", lm=0, dens=1.0, nolm=False)
    ch_band = grid(mb, PB, CB, hint="radial", st=STB)
    b_at = lambda i, z: (ch_band, (arc[i], float(np.clip((z - zbot(i)) / (ztop(OP[i][1]) - zbot(i)), 0, 1)) * 0.66))
    idx_of = lambda cond: [i for i in range(NO) if cond(i)]

    # ------------------------------------------------------------------ hood / trunk lid (caps across the shell)
    def cap(sel, crown, colr):
        rows = []
        for i in sel:                                               # right-half outline indices, ordered
            e = PB[-1, i]
            fs = np.array([-1.0, -0.7, -0.35, 0.0, 0.35, 0.7, 1.0])
            row = np.stack([e[0] * fs, np.full(7, e[1]), e[2] + crown * (1 - fs * fs) * min(1.0, abs(e[0]) / 0.5)], 1)
            rows.append(row)
        Pc = np.array(rows)
        Cc = colr * (0.93 + 0.14 * rng.uniform(size=Pc.shape[:2]))[..., None]
        return grid(mb, Pc, Cc, hint=(0, 0, 1))
    right = list(range(nh))
    ch_hood = cap([i for i in right if OP[i][1] >= Y_COWL - 1e-6 and kinds[i] != "r" and kinds[i] != "rc"], 0.022, top_c)
    ch_trunk = cap([i for i in right if OP[i][1] <= Y_DECK + 1e-6 and kinds[i] not in ("f", "fc")], 0.015, top_c)

    # ------------------------------------------------------------------ greenhouse
    ZR = 1.335
    crown = lambda f: 0.045 * (1 - abs(f) ** 2.5)
    cols = [((0.725, Y_COWL, ztop(Y_COWL)), (0.585, 0.17, ZR)), ((0.740, 0.68, ztop(0.68)), (0.592, 0.105, ZR)),
            ((0.765, -0.10, ztop(-0.10)), (0.605, -0.10, ZR)), ((0.765, -0.17, ztop(-0.17)), (0.605, -0.17, ZR)),
            ((0.762, -1.00, ztop(-1.0)), (0.603, -0.82, ZR)), ((0.735, Y_DECK, ztop(Y_DECK)), (0.590, -0.95, ZR))]
    cols = [(np.array(a), np.array(b)) for a, b in cols]
    cp = lambda c, t, sx: (cols[c][0] * (1 - t) + cols[c][1] * t) * np.array([sx, 1, 1])
    T0, T1 = 0.065, 0.925
    glass = []
    for sx in (1, -1):
        hint = (sx, 0, 0.3)
        quad = lambda ca, cb, ta, tb: np.array([[cp(ca, ta, sx), cp(cb, ta, sx)], [cp(ca, tb, sx), cp(cb, tb, sx)]])
        grid(mb, quad(0, 1, 0, 1), body, hint)                      # A pillar
        grid(mb, quad(4, 5, 0, 1), body, hint)                      # C pillar
        grid(mb, np.array([[cp(c, T1, sx) for c in (1, 2, 3, 4)], [cp(c, 1.0, sx) for c in (1, 2, 3, 4)]]), body, hint)     # roof rail
        mb.set(mat="carro_detalle", nolm=True)
        grid(mb, quad(2, 3, 0, T1), dark, hint)                     # B pillar (black)
        grid(mb, np.array([[cp(c, 0.0, sx) for c in (1, 2, 3, 4)], [cp(c, T0, sx) for c in (1, 2, 3, 4)]]), dark, hint)     # belt weatherstrip
        # ledge between the shell and the glass line
        sel = [i for i in range(NO) if kinds[i] == "s" and Y_DECK - 1e-6 <= OP[i][1] <= Y_COWL + 1e-6 and OP[i][0] * sx > 0]
        sel.sort(key=lambda i: OP[i][1])
        gb = lambda y: float(np.interp(y, [Y_DECK, -1.0, -0.10, 0.68, Y_COWL], [0.735, 0.762, 0.765, 0.740, 0.725]))
        led = np.array([[PB[-1, i] for i in sel], [(sx * gb(OP[i][1]), OP[i][1], ztop(OP[i][1]) + 0.001) for i in sel]])
        grid(mb, led, dark, (0, 0, 1))
        mb.set(mat="carro_pintura", nolm=False)
        glass.append((quad(1, 2, T0, T1), hint)); glass.append((quad(3, 4, T0, T1), hint))
    fs = np.array([-1.0, -0.85, -0.5, 0.0, 0.5, 0.85, 1.0])
    # windshield and rear window (slightly curved in plan)
    def screen(c, bulge):
        f = fs
        rows = []
        for t in (0.0, 0.5, 1.0):
            a = cols[c][0] * (1 - t) + cols[c][1] * t
            rows.append(np.stack([a[0] * f, a[1] + bulge * (1 - f * f) * (1 - 0.3 * t), a[2] + (crown(f) * t if t == 1.0 else 0.012 * (1 - f * f) * (1 - t))], 1))
        return np.array(rows)
    glass.append((screen(0, 0.045), (0, 0.7, 0.7))); glass.append((screen(5, -0.03), (0, -0.7, 0.7)))
    # roof
    hw = lambda y: float(np.interp(y, [-0.95, -0.82, -0.17, -0.10, 0.105, 0.17], [0.590, 0.603, 0.605, 0.605, 0.592, 0.585]))
    rows = [np.stack([0.585 * fs, 0.17 + 0.045 * 0.7 * (1 - fs * fs), ZR + crown(fs)], 1)]
    for y in (0.105, -0.10, -0.17, -0.5, -0.82):
        rows.append(np.stack([hw(y) * fs, np.full(7, y), ZR + crown(fs)], 1))
    rows.append(np.stack([0.590 * fs, -0.95 - 0.03 * 0.7 * (1 - fs * fs), ZR + crown(fs)], 1))
    Pr = np.array(rows)
    ch_roof = grid(mb, Pr, top_c * (0.93 + 0.14 * rng.uniform(size=Pr.shape[:2]))[..., None], (0, 0, 1))

    # ------------------------------------------------------------------ lamps, grille, plates (borrowed lightmap points on the shell)
    def strip(sel, prof, colr, use_barrel=True, borrow_z=None, mat=None, caps=False):
        """Patch following outline indices sel with a profile of (z, offset beyond the shell)."""
        Ps = np.zeros((len(prof), len(sel), 3))
        for k, (z, o) in enumerate(prof):
            for j, i in enumerate(sel):
                p = OP[i] + ON[i] * ((barrel(z) if use_barrel else 0.0) + o)
                Ps[k, j] = (p[0], p[1], z)
        hint = np.array([ON[sel[len(sel) // 2]][0], ON[sel[len(sel) // 2]][1], 0.0])
        if borrow_z is not None:
            grid(mb, Ps, colr, hint, borrow=b_at(sel[len(sel) // 2], borrow_z))
        else:
            grid(mb, Ps, colr, hint)
        if caps:
            for j in (0, len(sel) - 1):
                pts = Ps[:, j]
                fan = np.array([[pts.mean(0)] * len(prof), list(pts)])
                tng = np.array([tg[sel[j]][0], tg[sel[j]][1], 0.0]) * (-1 if j == 0 else 1)
                grid(mb, fan, colr, tng)
    front = sorted(idx_of(lambda i: kinds[i] in ("f", "fc") or (kinds[i] == "s" and OP[i][1] >= yF - Rf - 1e-6)), key=lambda i: -OP[i][0])
    rear = sorted(idx_of(lambda i: kinds[i] in ("r", "rc") or (kinds[i] == "s" and OP[i][1] <= yR + Rr + 1e-6)), key=lambda i: OP[i][0])
    lamp = lambda z0, z1, o=0.007: [(z0, 0.0), (z0, o), (z1, o), (z1, 0.0)]
    xs_ = lambda sel, a, b: [i for i in sel if a - 1e-6 <= OP[i][0] <= b + 1e-6]
    fx = [xf_ * f for f in (0.0, 0.3, 0.62, 1.0)]
    for sx in (1, -1):
        rng_x = (lambda a, b: (a, b)) if sx > 0 else (lambda a, b: (-b, -a))
        # front: headlight on the flat face + first part of the corner, amber signal around the corner
        hl = [i for i in front if kinds[i] in ("f", "fc") and rng_x(fx[2], 9)[0] <= OP[i][0] <= rng_x(fx[2], 9)[1] and OP[i][1] >= yF - Rf + Rf * math.sin(math.radians(67.5)) - 1e-6]
        strip(hl, lamp(0.585, 0.735), lens, borrow_z=0.66)
        sg = [i for i in front if kinds[i] in ("fc", "s") and OP[i][0] * sx > 0 and OP[i][1] <= yF - Rf + Rf * math.sin(math.radians(67.5)) + 1e-6]
        strip(sg, lamp(0.585, 0.735), amber, borrow_z=0.66)
        # rear: red lamp on the face, amber corner, white reverse lamp next to the plate
        rl = [i for i in rear if kinds[i] in ("r", "rc") and OP[i][0] * sx >= xr * 0.62 - 1e-6 and OP[i][1] <= yR + Rr - Rr * math.sin(math.radians(67.5)) + 1e-6]
        strip(rl, lamp(0.60, 0.765), red, borrow_z=0.68)
        rc = [i for i in rear if kinds[i] in ("rc", "s") and OP[i][0] * sx > 0 and OP[i][1] >= yR + Rr - Rr * math.sin(math.radians(67.5)) - 1e-6]
        strip(rc, lamp(0.60, 0.765), amber * 0.9, borrow_z=0.68)
        rv = [i for i in rear if kinds[i] == "r" and xr * 0.3 - 1e-6 <= OP[i][0] * sx <= xr * 0.62 + 1e-6]
        strip(rv, lamp(0.60, 0.765), lens * 0.9, borrow_z=0.68)
    gr = [i for i in front if kinds[i] == "f" and abs(OP[i][0]) <= fx[2] + 1e-6]
    strip(gr, lamp(0.585, 0.735, 0.004), dark, borrow_z=0.66)
    pl = [i for i in rear if kinds[i] == "r" and abs(OP[i][0]) <= xr * 0.3 + 1e-6]
    strip(pl, lamp(0.615, 0.745, 0.005), plate, borrow_z=0.68)

    # ------------------------------------------------------------------ non lightmapped parts
    mb.set(mat="cromo", nolm=True)
    for z in (0.615, 0.66, 0.705):
        strip(gr, [(z - 0.007, 0.004), (z - 0.007, 0.014), (z + 0.007, 0.014), (z + 0.007, 0.004)], np.array([0.55, 0.55, 0.56]))
    mb.set(mat="carro_detalle", nolm=True)
    # bumpers (wrap around the corners up to the wheel arches)
    bprof = [(0.335, -0.01), (0.337, 0.040), (0.352, 0.060), (0.43, 0.066), (0.502, 0.060), (0.517, 0.040), (0.519, -0.01)]
    fb = sorted(idx_of(lambda i: OP[i][1] >= AX_F + RA + 0.02), key=lambda i: (-math.atan2(OP[i][0], OP[i][1] - 1.0)))
    rb = sorted(idx_of(lambda i: OP[i][1] <= AX_R - RA - 0.02 and i < NO - 1), key=lambda i: math.atan2(OP[i][0], -(OP[i][1] + 1.0)))
    strip(fb, bprof, plastic * 1.15, use_barrel=False, caps=True)
    strip(rb, bprof, plastic * 1.15, use_barrel=False, caps=True)
    # plates on the bumpers' centre... front plate only (the rear one sits between the lamps)
    fpl = [i for i in front if kinds[i] == "f" and abs(OP[i][0]) <= fx[1] + 1e-6]
    strip(fpl, [(0.365, 0.070), (0.495, 0.070)], plate, use_barrel=False)
    # side rub strips
    for sx in (1, -1):
        for (ya, yb) in ((AX_R + RA + 0.05, AX_F - RA - 0.05), (AX_F + RA + 0.04, yF - Rf), (yR + Rr, AX_R - RA - 0.04)):
            sel = sorted([i for i in range(NO) if kinds[i] == "s" and ya <= OP[i][1] <= yb and OP[i][0] * sx > 0], key=lambda i: OP[i][1])
            if len(sel) >= 2:
                strip(sel, [(0.487, 0.0), (0.490, 0.013), (0.528, 0.013), (0.531, 0.0)], rubber)
        # door handles
        xs = sx * (Wb + float(barrel(0.80)))
        for (ya, yb) in ((-0.105, 0.005), (-0.745, -0.635)):
            mb.set(mat="cromo")
            mb.bar((xs + sx * 0.006, ya, 0.80), (xs + sx * 0.006, yb, 0.80), 0.016, 0.024, col=(0.6, 0.6, 0.62, 1))
            mb.set(mat="carro_detalle")
    # driver side mirror (base model: one mirror), wipers, antenna
    xm = -(0.74 + 0.01)
    mb.bar((xm, 0.60, 0.94), (xm - 0.14, 0.60, 0.955), 0.06, 0.085, col=tuple(plastic) + (1,), up=np.array([0, 0, 1.0]))
    for (xa, xb) in ((0.05, 0.50), (-0.40, 0.05)):
        a = np.array([xa, Y_COWL + 0.02, ztop(Y_COWL) + 0.022]); b = np.array([xb, Y_COWL - 0.07, ztop(Y_COWL) + 0.085])
        mb.bar(a, b, 0.012, 0.010, col=tuple(dark) + (1,))
    mb.tube([(0.63, 1.02, 0.85), (0.632, 0.93, 1.52)], 0.004, n=4, col=tuple(np.array([0.3, 0.3, 0.31])) + (1,))
    # cowl grille strip between hood and windshield
    grid(mb, np.array([[(-0.72, Y_COWL - 0.005, ztop(Y_COWL) + 0.003), (0.72, Y_COWL - 0.005, ztop(Y_COWL) + 0.003)],
                       [(-0.70, Y_COWL + 0.05, ztop(Y_COWL) + 0.004), (0.70, Y_COWL + 0.05, ztop(Y_COWL) + 0.004)]]), dark, (0, 0, 1))
    # ---- interior
    zf = 0.40
    box(mb, (-0.70, -1.34, zf - 0.02), (0.70, 0.74, zf), tub, "Z")
    for sx in (1, -1):
        grid(mb, np.array([[(sx * 0.705, -1.34, zf), (sx * 0.705, 0.74, zf)], [(sx * 0.705, -1.34, 0.868), (sx * 0.705, 0.74, 0.868)]]), tub * 1.3, (-sx, 0, 0))
        # front seat: cushion, back, headrest
        x0, x1 = (0.11, 0.61) if sx > 0 else (-0.61, -0.11)
        box(mb, (x0, -0.16, zf), (x1, 0.36, 0.53), seat)
        box(mb, (x0, -0.26, 0.45), (x1, -0.12, 1.03), seat)
        box(mb, (x0 + 0.13, -0.245, 1.06), (x1 - 0.13, -0.15, 1.225), seat * 0.9)
    grid(mb, np.array([[(-0.705, 0.74, zf), (0.705, 0.74, zf)], [(-0.705, 0.74, 0.87), (0.705, 0.74, 0.87)]]), tub, (0, -1, 0))
    grid(mb, np.array([[(-0.705, -1.34, zf), (0.705, -1.34, zf)], [(-0.705, -1.34, 0.87), (0.705, -1.34, 0.87)]]), tub, (0, 1, 0))
    box(mb, (-0.70, 0.47, 0.70), (0.70, 0.76, 0.905), tub * 0.9, "yzZ")                     # dashboard
    box(mb, (-0.62, -1.02, zf), (0.62, -0.52, 0.53), seat)                                   # rear bench
    box(mb, (-0.62, -1.14, 0.45), (0.62, -0.99, 1.01), seat)
    grid(mb, np.array([[(-0.66, -1.14, 0.97), (0.66, -1.14, 0.97)], [(-0.70, Y_DECK, ztop(Y_DECK) - 0.01), (0.70, Y_DECK, ztop(Y_DECK) - 0.01)]]), tub * 1.5, (0, 0, 1))
    # steering wheel (driver = left = -x): flat ring, both sides
    wc = np.array([-0.36, 0.40, 0.945]); wn = np.array([0, -0.86, 0.5]); wn = wn / np.linalg.norm(wn)
    wu = np.array([1.0, 0, 0]); wv = np.cross(wn, wu)
    ang = np.linspace(0, 2 * np.pi, 13)
    ring = np.array([[wc + (np.cos(a) * wu + np.sin(a) * wv) * 0.155 for a in ang], [wc + (np.cos(a) * wu + np.sin(a) * wv) * 0.185 for a in ang]])
    grid(mb, ring, dark * 2, wn); grid(mb, ring, dark * 2, -wn)
    mb.bar(wc, wc + np.array([0, 0.22, -0.10]), 0.05, 0.05, col=tuple(dark * 2) + (1,))
    # ---- underbody, wheel wells
    grid(mb, np.array([[(-Wb + 0.03, yR + 0.08, Z_ROCK), (Wb - 0.03, yR + 0.08, Z_ROCK)], [(-Wb + 0.03, yF - 0.08, Z_ROCK), (Wb - 0.03, yF - 0.08, Z_ROCK)]]), dark, (0, 0, -1))
    for sx in (1, -1):
        for ax in (AX_F, AX_R):
            xo = sx * (Wb + float(barrel(ZC + 0.2)) - 0.004); xi = sx * (Wb - 0.34)
            pts = [(ax + RA, Z_ROCK)] + [(ax + RA * math.cos(a), ZC + RA * math.sin(a)) for a in np.linspace(0, np.pi, 9)] + [(ax - RA, Z_ROCK)]
            well = np.array([[(xo, y, z) for y, z in pts], [(xi, y, z) for y, z in pts]])
            grid(mb, well, dark, np.array([0, 0, -1.0]))
            fan = np.array([[(xi, ax, ZC)] * len(pts), [(xi, y, z) for y, z in pts]])
            grid(mb, fan, dark, (sx, 0, 0))
            # ---- wheel (axis along x): tyre, then steel rim / hubcap
            xw = sx * (Wb - 0.030)                                   # outer sidewall plane
            tp = [(0.012, 0.175), (0.0, 0.215), (0.004, 0.262), (0.022, 0.2845), (0.05, RW), (0.115, RW), (0.143, 0.2845), (0.161, 0.262), (0.165, 0.215), (0.165, 0.0)]
            n = 14
            an = np.linspace(0, 2 * np.pi, n, endpoint=False)
            lathe = lambda prof: np.array([[(xw - sx * a, ax + r * np.cos(t), ZC + r * np.sin(t)) for t in an] for a, r in prof])
            tc = np.array([[rubber * (1.0 + 0.9 * (r > 0.27)) for _ in an] for a, r in tp])        # dusty tread
            grid(mb, lathe(tp), tc, ("from", (xw - sx * 0.0825, ax, ZC)), wrap=True)
            bare = (sx < 0 and ax == AX_R)                           # one hubcap is missing: bare dark steel wheel
            rp = [(0.012, 0.175), (0.020, 0.166), (0.034, 0.150), (0.040, 0.070), (0.026, 0.040), (0.022, 0.0)]
            if bare:
                rcol = np.array([[np.array([0.05, 0.045, 0.04]) * (1.6 if k in (1, 4) else 1.0) for _ in an] for k in range(len(rp))])
                mb.set(mat="carro_detalle")
            else:
                rcol = np.array([[np.array([0.62, 0.62, 0.63]) * (1.0 if k in (0, 1, 4, 5) else 0.55) for _ in an] for k in range(len(rp))])
                mb.set(mat="cromo")
            grid(mb, lathe(rp), rcol, np.array([sx, 0, 0.0]), wrap=True)
            mb.set(mat="carro_detalle")
    # ---- glass
    mb.set(mat="carro_vidrio", nolm=True)
    for Pg, hint in glass:
        grid(mb, Pg, np.array([1.0, 1.0, 1.0]), hint)
    mb.xf = old_xf; mb.nolm = old_nolm
    # ------------------------------------------------------------------ collider + landmark (unchanged contract)
    x, d = C["x"], C["d"]
    hw_, hl_ = WD / 2, HL
    meta.box((x - hw_, d - hl_, 0), (x + hw_, d + hl_, H), "car", "carro")
    meta.mark("carro", (x, d, 0.0), size=[WD, H, L], facing=0.0)
