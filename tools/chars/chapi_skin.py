"""Texture painting helpers for the characters: skin tone and variation, painted hair fade / stubble,
inner mouth, roughness map and the procedural eye texture.  Everything is driven by a position map
(3D position of the surface per texel, rasterised through the mesh UVs), so regions are smooth
functions of the anatomy rather than hand-painted UV masks."""
import numpy as np


def raster(uv, loop_vert, polys, attrs, size):
    """Gouraud-rasterise per-vertex attributes (nv,k) into UV space. uv: per-loop (n,2); polys: list of
    (loop_start, loop_total). Returns (size,size,k) float32 and a coverage mask. Image row 0 = v 1."""
    out = np.zeros((size, size, attrs.shape[1]), np.float32)
    cov = np.zeros((size, size), bool)
    px = np.empty_like(uv)
    px[:, 0] = uv[:, 0] * size
    px[:, 1] = (1.0 - uv[:, 1]) * size
    attrs = attrs.astype(np.float32)
    for ls, n in polys:
        for k in range(1, n - 1):
            ia, ib, ic = ls, ls + k, ls + k + 1
            a, b, c = px[ia], px[ib], px[ic]
            x0 = max(int(min(a[0], b[0], c[0])) - 1, 0); x1 = min(int(max(a[0], b[0], c[0])) + 1, size - 1)
            y0 = max(int(min(a[1], b[1], c[1])) - 1, 0); y1 = min(int(max(a[1], b[1], c[1])) + 1, size - 1)
            if x1 < x0 or y1 < y0:
                continue
            den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(den) < 1e-9:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            w0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den
            w1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
            w2 = 1.0 - w0 - w1
            m = (w0 >= -0.05) & (w1 >= -0.05) & (w2 >= -0.05)
            if not m.any():
                continue
            val = w0[..., None] * attrs[loop_vert[ia]] + w1[..., None] * attrs[loop_vert[ib]] + w2[..., None] * attrs[loop_vert[ic]]
            out[y0:y1 + 1, x0:x1 + 1][m] = val[m]
            cov[y0:y1 + 1, x0:x1 + 1][m] = True
    return out, cov


def sstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def bleed(mask, cov, it=6):
    """Extend mask values a few texels beyond the covered area (hides UV seams under filtering)."""
    import cv2
    m = np.where(cov, mask, 0).astype(np.float32)
    c = cov.copy()
    k = np.ones((3, 3), np.uint8)
    for _ in range(it):
        d = cv2.dilate(m, k)
        cd = cv2.dilate(c.astype(np.uint8), k) > 0
        m = np.where(c, m, d)
        c = cd
    return m


def up(mask, size):
    import cv2
    return cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)


def srgb(c):
    return np.array(c, np.float32) / 255.0


# The neutral brow is relaxed.  paint['brow_relax'] = (lift of the inner end, lift of the outer end, thinning of
# the outer third), metres: a brow that slants down toward the nose reads as a frown, and that look belongs to
# the browDown morph.  The default only thins the tail; a measured brow gets its own values in the spec.
BROW_RELAX = (0.0, 0.0, 0.2)


def hair_mask(x, y, z, scalp, info, paint):
    """Where hair grows on the head, 0..1, before the border is broken up.  x: |x| of the point, scalp: weight
    of the scalp vertex group there.  Returns (mask, hairline height at this x, how frontal the point is).
    The skin painter and the hair shell (chapi_hair) share it, so their borders coincide."""
    eye = info['eye']
    front = (eye[1] + 0.085) - y
    hl = info['hairline_z'] - paint.get('hairline_drop', 0.015)
    tp = paint.get('temples')          # (height of the recession, |x| of its centre, half width), metres
    if tp:
        hl = hl + tp[0] * np.exp(-((x - tp[1]) / tp[2]) ** 2)
    band = sstep(z, hl - 0.014, hl + 0.010)
    # the forehead band follows the temples: only where the surface faces up/forward above the brow
    frontal = sstep(front, 0.0, 0.03) * sstep(0.074 - x, 0.0, 0.012)
    band = band * frontal * sstep(z, eye[2] + 0.030, eye[2] + 0.044)
    m = np.clip(np.maximum(sstep(scalp, 0.25, 0.75), band), 0, 1)
    if tp:      # the recession also bites into the scalp group above the temples
        m = m * (1 - sstep(front, 0.0, 0.03) * sstep(hl + 0.004 - z, 0.0, 0.012) * np.exp(-((x - tp[1]) / (tp[2] * 1.3)) ** 2))
    line = paint.get('hairline_line')      # measured hairline: (|x|, z) stations across the forehead
    if line:
        lx = np.array([q[0] for q in line], np.float32); lz = np.array([q[1] for q in line], np.float32)
        hl = np.interp(x, lx, lz)
        frontal = sstep(front, 0.0, 0.03) * (1 - sstep(x, lx[-1] - 0.004, lx[-1] + 0.012))     # at the sides the scalp group decides
        m = sstep(scalp, 0.25, 0.75) * (1 - frontal) + sstep(z, hl - 0.007, hl + 0.001) * frontal
    return m, hl, frontal


def paint_skin(rgb, P, cov, A, info, spec):
    """rgb: (S,S,3) source skin texture (sRGB 0..1).  P: position map (s,s,3) in Blender space (x left, -y front, z up),
    A: attribute map (s,s,3) = lips, scalp, ears vertex-group weights.  info: landmarks.  Returns (rgb, roughness)."""
    import cv2
    S = rgb.shape[0]
    paint = spec.get('paint', {})
    x = np.abs(P[..., 0]); xs = P[..., 0]; y = P[..., 1]; z = P[..., 2]
    eye = info['eye']; lip_top = info['lip_top']; lip_bot = info['lip_bot']; lip_w = info['lip_w']; lip_front = info['lip_front']
    hc_y = eye[1] + 0.085
    front = hc_y - y
    head = cov & (z > eye[2] - 0.22)
    lips = A[..., 0]; scalp = A[..., 1]; ears = A[..., 2]
    rng = np.random.default_rng(11)

    # ---- global tone: match the median skin colour to the target
    cu = up(cov.astype(np.float32), S) > 0.5
    med = np.median(rgb[cu & (up(lips, S) < 0.1)], axis=0)
    target = srgb(spec['skin_rgb'])
    out = rgb * (target / np.maximum(med, 1e-3))
    # soften the painted contrast of the source a little towards the target (less "plastic orange")
    out = out * 0.85 + target * 0.15

    def apply(mask, fn):
        nonlocal out
        m = np.clip(up(bleed(mask, cov), S), 0, 1)[..., None]
        out = out * (1 - m) + fn(out) * m

    # ---- redder cheeks, nose, ears; knuckles/knees/elbows darker
    cheek = np.exp(-(((x - 0.047) / 0.024) ** 2 + ((z - (eye[2] - 0.052)) / 0.022) ** 2)) * sstep(front, 0.03, 0.07) * head
    nose = np.exp(-((x / 0.017) ** 2 + ((z - info['nose_z']) / 0.016) ** 2)) * sstep(front, 0.09, 0.115) * head
    red = np.clip(cheek * 0.45 + nose * 0.45 + ears * 0.5, 0, 1)
    apply(red, lambda c: c * np.array([1.07, 0.86, 0.84], np.float32))
    dark = np.zeros_like(z)
    for cx, cy_, cz, r in info['dark_blobs']:
        dark += np.exp(-(((xs - cx) ** 2 + (y - cy_) ** 2 + (z - cz) ** 2) / r ** 2))
        dark += np.exp(-(((xs + cx) ** 2 + (y - cy_) ** 2 + (z - cz) ** 2) / r ** 2))
    apply(np.clip(dark, 0, 1) * cov, lambda c: c * np.array([0.84, 0.80, 0.78], np.float32))
    # under-eye / eye socket a touch darker for depth
    sock = np.exp(-(((x - eye[0]) / 0.022) ** 2 + ((z - (eye[2] - 0.004)) / 0.012) ** 2)) * sstep(front, 0.05, 0.08) * head
    apply(sock * 0.5, lambda c: c * np.array([0.86, 0.80, 0.80], np.float32))

    # ---- lips closer to the skin tone
    lipcol = srgb(spec['lip_rgb']) if spec.get('lip_rgb') is not None else target * np.array([1.0, 0.80, 0.79], np.float32)
    apply(sstep(lips, 0.2, 0.8) * 0.75, lambda c: c * 0.25 + lipcol * 0.75 * (c.mean(axis=2, keepdims=True) / max(float(target.mean()), 1e-3)) ** 0.5)

    # ---- inner mouth: dark red (flag computed on the mesh: vertices inside the mouth cavity)
    inner = (sstep(A[..., 3], 0.3, 0.7) if A.shape[2] > 3 else np.zeros_like(z)) * cov * (lips < 0.5)
    apply(inner, lambda c: np.broadcast_to(np.array([0.36, 0.10, 0.09], np.float32), c.shape))

    # ---- painted hair: scalp + lowered hairline with a broken edge; optional low fade
    hair_col = np.array(paint.get('hair_color', (0.07, 0.06, 0.05)), np.float32)
    hair_paint = None
    amount = paint.get('scalp', 0.0)
    if amount > 0:
        line = paint.get('hairline_line')
        m, hl, frontal = hair_mask(x, y, z, scalp, info, paint)
        m = m * head
        if paint.get('fade', 0) > 0:
            # low fade: thinner towards the ears and the nape
            low = sstep(z, eye[2] - 0.045, eye[2] + 0.045)
            m = m * (1 - paint['fade'] * (1 - low))
        # the vertex mask has a sawtooth border (mesh triangles): round it off before breaking it up with noise
        mb0 = bleed(m, cov, 14)
        mb = np.where(cov, cv2.GaussianBlur(mb0, (0, 0), 3.5), mb0)
        mu = up(bleed(mb, cov), S)
        streak = rng.random((S, S // 8)).astype(np.float32)
        streak = cv2.resize(streak, (S, S), interpolation=cv2.INTER_LINEAR)
        fine = cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (3, 3), 0.7)
        edge = sstep(mu + (streak - 0.5) * 0.35 + (fine - 0.5) * 0.25, 0.30, 0.62)
        soft = paint.get('soft_sides', 0.0)
        if soft > 0:        # sideburns and nape: the cut fades into the skin over a couple of centimetres
            ms = bleed(mb0, cov, 30)
            ms = np.where(cov, cv2.GaussianBlur(ms, (0, 0), 3.5 + 11.0 * soft), ms)
            mus = up(bleed(ms, cov), S)
            fr_u = np.clip(up(bleed(frontal * head, cov, 14), S), 0, 1)
            grainy = cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (3, 3), 0.9)
            edge_s = sstep(mus * 1.15 + (grainy - 0.5) * 0.5 + (streak - 0.5) * 0.15, 0.22, 0.95)
            edge = edge * fr_u + edge_s * (1 - fr_u)
        grain = 0.78 + 0.22 * sstep(fine, 0.35, 0.65)
        sh = paint.get('shell')
        if sh:
            # under a hair shell the scalp has the colour of the roots of the hair: 85 to 90 % wherever the shell
            # can reach (its longest teeth), fading to skin over the 7 mm outside it.  At the sideburns and the
            # nape the soft fade of the cut goes on from there.
            import chapi_hair
            hd = chapi_hair.sample(sh['field'], P)                  # metres, positive under the shell
            hdu = up(bleed(np.where(cov & head, hd, -0.05), cov, 14), S)
            reach = sstep(hdu + (streak - 0.5) * 0.003 + (fine - 0.5) * 0.0015, -0.0075, -0.0005)
            op = np.maximum(reach, edge * amount) * 0.90
            mm = (op * (0.94 + 0.06 * (grain - 0.78) / 0.22))[..., None]
            out = out * (1 - mm) + hair_col * sh.get('lift', 1.35) * sh.get('roots', 0.82) * mm
        else:
            mm = (edge * amount * grain)[..., None]
            if line:        # only the rim toward the forehead thins out
                solid = np.clip(up(bleed(sstep(z, hl - 0.004, hl + 0.002) * frontal + (1 - frontal), cov), S), 0, 1)
                mm = np.maximum(mm, (edge * amount * solid)[..., None])
            out = out * (1 - mm) + (hair_col * 0.85 + out * 0.15 * 0.5) * mm
        hair_paint = mm[..., 0]

    # ---- beard: shadow + single hairs (dark, and a share of grey ones), densest on chin and upper lip
    st = paint.get('stubble', 0.0)
    if st > 0:
        zone = paint.get('stubble_zones', {})      # relative density: lip, chin, jaw, cheek, neck
        upper = lip_top + 0.014 + sstep(x, lip_w, lip_w + 0.05) * (0.036 + 0.02 * zone.get('cheek', 0.5))
        sl = paint.get('stubble_line')             # measured upper edge of the beard: (|x|, z) stations
        if sl:
            upper = np.interp(x, np.array([q[0] for q in sl], np.float32), np.array([q[1] for q in sl], np.float32))
        low = lip_bot - 0.085 - 0.03 * zone.get('neck', 0.0)
        m = sstep(upper - z, 0.0, 0.026 if sl else 0.016) * sstep(z, low, low + 0.045) * sstep(front, 0.0, 0.03) * (1 - sstep(lips, 0.2, 0.6)) * head * (1 - inner)
        gf = None                                  # share of grey hairs per texel
        if zone:
            lipz = sstep(z, lip_top - 0.002, lip_top + 0.004) * sstep(lip_w + 0.012 - x, 0.0, 0.01)
            chinz = sstep(lip_bot - 0.004 - z, 0.0, 0.012) * sstep(0.034 - x, 0.0, 0.02)
            jawz = sstep(x, lip_w - 0.005, lip_w + 0.03)
            cheekz = jawz * sstep(z, lip_bot - 0.004, lip_top + 0.008)
            dens = 0.75 + 0.0 * z
            dens = dens * (1 - lipz) + zone.get('lip', 1.0) * lipz
            dens = dens * (1 - chinz) + zone.get('chin', 1.0) * chinz
            dens = dens * (1 - jawz) + zone.get('jaw', 0.8) * jawz
            if sl:
                dens = dens * (1 - cheekz) + zone.get('cheek', 0.5) * cheekz
            m = m * np.clip(dens, 0, 1.3)
            gz = paint.get('stubble_grey_zones')
            if gz:
                gf = float(np.mean(list(gz.values()))) + 0.0 * z
                for key, zm in (('lip', lipz), ('chin', chinz), ('jaw', jawz), ('cheek', cheekz)):
                    gf = gf * (1 - zm) + gz.get(key, 0.5) * zm
                gf = np.clip(up(bleed(gf, cov), S), 0, 1)
        mu = up(bleed(m, cov), S)
        fine = cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (3, 3), 0.6)
        mm = (mu * st * (0.75 + 0.25 * sstep(fine, 0.3, 0.7)))[..., None]
        shadow = out * 0.50 + hair_col * 0.22
        if gf is not None:      # grey stubble reads as a lighter, colourless veil
            shadow = shadow * (1 - gf[..., None]) + (out * 0.76 + np.array([0.56, 0.55, 0.53], np.float32) * 0.12) * gf[..., None]
        out = out * (1 - mm) + shadow * mm
        hairs = paint.get('stubble_hairs', 0.0)
        if hairs > 0:
            d1 = sstep(cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (3, 3), 0.55), 0.60, 0.72)
            mm = np.clip(mu, 0, 1) * hairs * d1
            if gf is not None:
                mm = np.clip(mm * 1.7 * (1 - 0.6 * gf), 0, 1)
            mm = mm[..., None]
            out = out * (1 - mm) + hair_col * (0.8 if gf is not None else 1.1) * mm
            grey = paint.get('stubble_grey', 0.0)
            if grey > 0:
                d2 = sstep(cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (3, 3), 0.55), 0.66 - 0.05 * grey, 0.76)
                mm = np.clip(mu, 0, 1) * min(1.0, hairs * 0.9) * d2 * (grey if gf is None else 2.4 * gf)
                mm = np.clip(mm, 0, 1)[..., None]
                out = out * (1 - mm) + (np.array([0.74, 0.72, 0.69], np.float32) if gf is None else np.array([0.84, 0.83, 0.81], np.float32)) * mm
    mo = paint.get('moustache', 0.0)
    if mo > 0:
        # a trimmed moustache: near black, a crisp upper edge, short hairs that hang to the lip, and a clean gap
        # under the nose.  Drawn from the 3D position of each texel, so the hairs are vertical on the face.
        from chapi_hair import vnoise
        zone = sstep(front, 0.07, 0.09) * head * (1 - sstep(lips, 0.3, 0.7)) * sstep(lip_w + 0.03 - x, 0.0, 0.01) * sstep(z, lip_top - 0.012, lip_top - 0.006)
        ys, xs_ = np.nonzero(up(bleed(zone, cov), S) > 0.02)
        if len(ys):
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs_.min(), xs_.max() + 1
            zu = up(bleed(z, cov), S)[y0:y1, x0:x1]; au = np.abs(up(bleed(xs, cov), S)[y0:y1, x0:x1])
            zo = np.clip(up(bleed(zone, cov), S)[y0:y1, x0:x1], 0, 1)
            wo = lip_w + 0.006                                         # half width: a little past the corners of the mouth
            t = np.clip(au / wo, 0, 1)
            top = lip_top + 0.0125 - 0.0095 * t ** 2                   # upper edge: highest beside the gap
            bot = lip_top + 0.0008 - 0.0055 * t ** 2.2                 # lower edge follows the lip and drops at the ends
            lean = au + 0.45 * (zu - lip_top)                          # hairs lean outward
            n1 = vnoise(lean / 0.00055, zu / 0.007, seed=211); n2 = vnoise(lean / 0.0011 + 5.0, zu / 0.011, seed=213)
            hang = bot + (n1 - 0.65) * 0.0040                          # every hair ends at its own height
            m = sstep(top + (n2 - 0.5) * 0.0005 - zu, 0.0, 0.0007) * sstep(zu - hang, 0.0, 0.0010)
            gap = 0.0008 + 0.0016 * np.clip((zu - bot) / np.maximum(top - bot, 1e-4), 0, 1)     # a V under the nose
            m = m * sstep(au, gap, gap + 0.0014) * sstep(wo - au, 0.0, 0.0035) * zo
            mm = (np.clip(m * mo, 0, 1) * (0.74 + 0.26 * sstep(n1, 0.15, 0.6)))[..., None]
            blk = hair_col * (0.62 + 0.30 * n2[..., None])
            out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - mm) + blk * mm

    # ---- painted eyebrows: a band along the brow line measured on the eyebrow asset
    br = paint.get('brows')
    if br and info.get('brow'):
        b = info['brow']
        t = (x - b['x0']) / (b['x1'] - b['x0'])
        tc = np.clip(t, 0, 1)
        zl = np.polyval(b['poly'], np.clip(x, b['x0'], b['x1']))
        z_in = np.polyval(b['poly'], b['x0']); z_out = np.polyval(b['poly'], b['x1'])
        chord = z_in + (z_out - z_in) * tc
        rl = paint.get('brow_relax', BROW_RELAX)
        zc = chord + (zl - chord) * (1 - br.get('straight', 0.0)) + br.get('lift', 0.0) + br.get('tilt', 0.0) * (tc - 0.5)
        zc = zc + rl[0] * (1 - tc) + rl[1] * tc
        h = br.get('thick', 0.006) * (1 - 0.62 * sstep(tc, 0.5, 1.0)) * (0.78 + 0.22 * sstep(tc, 0.0, 0.2)) * (1 - rl[2] * sstep(tc, 0.6, 1.0))
        m = sstep(h - np.abs(z - zc), -0.0012, 0.0012) * sstep(t, -0.05, 0.05) * sstep(1.05 - t, 0.0, 0.14) * sstep(front, 0.03, 0.06) * head
        gate = 0.0045
        ln = br.get('line')    # measured brow: stations (|x|, z of the centre line, half thickness) from the inner to the outer end
        if ln:
            px_ = np.array([q[0] for q in ln['pts']], np.float32)
            zc = np.interp(x, px_, np.array([q[1] for q in ln['pts']], np.float32))
            h = np.interp(x, px_, np.array([q[2] for q in ln['pts']], np.float32))
            h = h * (0.45 + 0.55 * sstep(ln['x1'] - x, 0.0, 0.014))                       # the tail thins out
            ends = sstep(x, ln['x0'], ln['x0'] + 0.009) * sstep(ln['x1'] - x, 0.0, 0.006)  # sparse hairs toward the nose
            m = sstep(h - np.abs(z - zc), -0.0012, 0.0012) * ends * sstep(front, 0.03, 0.06) * head
            gate = 0.008
        if 'ypoly' in b:       # only the brow ridge itself: the skin folded under it (upper lid) lies deeper
            m = m * sstep(gate - (y - np.polyval(b['ypoly'], np.clip(x, b['x0'], b['x1']))), 0.0, 0.002)
        mb = bleed(m, cov, 6)
        mu = up(mb, S)
        strands = cv2.resize(rng.random((S // 3, S)).astype(np.float32), (S, S), interpolation=cv2.INTER_LINEAR)
        fine = cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (3, 3), 0.6)
        if ln:
            # single hairs: short strokes leaning outward, mirrored on the other side of the face
            n0 = rng.random((S, S)).astype(np.float32)
            k = np.zeros((9, 9), np.float32)
            for i in range(9):
                k[int(round(4 - (i - 4) * 0.55)), i] = 1.0
            k /= k.sum()
            sa = cv2.filter2D(n0, -1, k); sb = cv2.filter2D(n0, -1, k[:, ::-1].copy())
            side = up(bleed((xs > 0).astype(np.float32), cov), S)
            strokes = np.clip(((sa * side + sb * (1 - side)) - 0.5) * 3.2 + 0.5, 0, 1)
            mu = cv2.GaussianBlur(mu, (0, 0), 2.2)
            edge = sstep(mu * 1.3 + (strokes - 0.5) * 1.0 + (fine - 0.5) * 0.2, 0.48, 0.74)
            mm = (edge * br.get('density', 0.9) * (0.80 + 0.20 * strokes))[..., None]
            out = out * (1 - mm) + (hair_col * br.get('shade', 0.9) * (0.7 + 0.6 * strokes[..., None]) + out * 0.10) * mm
        else:
            edge = sstep(mu + (strands - 0.5) * 0.45 + (fine - 0.5) * 0.3, 0.34, 0.66)
            mm = (edge * br.get('density', 0.9) * (0.82 + 0.18 * fine))[..., None]
            out = out * (1 - mm) + (hair_col * br.get('shade', 0.9) + out * 0.08) * mm

    # ---- a mole (position measured on the reference: metres, signed x)
    for mx, mz, mr in paint.get('moles', []):
        m = np.exp(-(((xs - mx) ** 2 + (z - mz) ** 2) / mr ** 2) * 1.6) * sstep(front, 0.02, 0.05) * head
        mm = np.clip(up(bleed(m, cov), S) * 1.5, 0, 0.85)[..., None]
        out = out * (1 - mm) + np.array([0.20, 0.12, 0.09], np.float32) * mm

    # ---- roughness: 0.62 base, shinier forehead / nose / cheekbones / lips
    tz = np.exp(-((x / 0.05) ** 2 + ((z - (eye[2] + 0.04)) / 0.03) ** 2)) * sstep(front, 0.06, 0.1) * head
    shiny = np.clip(tz + nose + cheek * 0.5 + sstep(lips, 0.3, 0.8), 0, 1)
    rough = 0.63 - 0.18 * shiny
    if hair_paint is not None:          # painted hair is matte, never the gloss of the skin under it
        hp = np.clip(cv2.resize(hair_paint.astype(np.float32), (rough.shape[1], rough.shape[0]), interpolation=cv2.INTER_AREA), 0, 1)
        rough = rough * (1 - hp) + 0.95 * hp
    rough = np.where(cov, rough, 0.62)
    return np.clip(out, 0, 1), bleed(rough, cov)


def eye_texture(size, iris=(0.20, 0.115, 0.06)):
    """Both eyeballs in the MakeHuman low-poly eye UV layout: off-white sclera, dark iris with limbal ring,
    pupil and a baked wet highlight."""
    v, u = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (u + 0.5) / size; v = 1.0 - (v + 0.5) / size
    img = np.zeros((size, size, 3), np.float32)
    img[:] = (0.80, 0.76, 0.73)
    rng = np.random.default_rng(5)
    for cu, cv_ in ((0.705, 0.705), (0.29, 0.29)):
        du = u - cu; dv = v - cv_
        r = np.sqrt(du * du + dv * dv)
        ang = np.arctan2(dv, du)
        m = r < 0.31
        scl = np.array([0.945, 0.935, 0.915], np.float32) * (1 - 0.16 * sstep(r, 0.13, 0.27))[..., None]
        scl[..., 1] *= (1 - 0.035 * sstep(r, 0.17, 0.28)); scl[..., 2] *= (1 - 0.05 * sstep(r, 0.17, 0.28))
        R_I, R_P = 0.113, 0.043
        fib = 0.5 + 0.5 * np.sin(ang * 37 + 3 * np.sin(ang * 5)) * np.sin(ang * 11 + 1.3)
        t = np.clip(r / R_I, 0, 1)
        ic = np.array(iris, np.float32)
        col = ic * (0.75 + 0.75 * np.exp(-((t - 0.55) / 0.22) ** 2))[..., None] * (0.82 + 0.3 * fib)[..., None]
        col = col * (1 - 0.72 * sstep(t, 0.80, 1.0))[..., None]                 # limbal ring
        col = col * (1 - sstep(R_P * 1.12 - r, 0.0, R_P * 0.14))[..., None]     # pupil
        a = sstep(R_I * 1.03 - r, 0.0, R_I * 0.07)[..., None]
        eyec = scl * (1 - a) + col * a
        # wet highlight (upper left of the pupil) + a faint lower reflection
        h1 = np.exp(-(((du + 0.036) ** 2 + (dv - 0.045) ** 2) / 0.013 ** 2))
        h2 = np.exp(-(((du - 0.030) ** 2 + (dv + 0.040) ** 2) / 0.020 ** 2)) * 0.22
        eyec = eyec + (h1 + h2)[..., None] * (1.0 - eyec) * 0.95
        img[m] = eyec[m]
    return np.dstack([np.clip(img, 0, 1), np.ones((size, size), np.float32)])
