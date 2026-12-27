"""Step: hero props (gavera, chapa, palo, botella, ...) -> public/assets/props/*.glb + props.json.

Everything is procedural: geometry with explicit normals and texture charts (lib/proptools.py), textures painted
in atlas space with numpy / Pillow, ambient occlusion baked with Cycles.
Usage:  python3 props_build.py [gavera chapa palo botella ...]   (no arguments = all)
"""
import os, sys, math, json, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from common import *
from texkit import fnoise, normal_from_height, save_webp, to8
from proptools import Prop, raster, dilate, bake_ao, write_glb, tangents

PW = os.path.join(WORK, "props"); os.makedirs(PW, exist_ok=True)
FONT = dict(black="/usr/share/fonts/opentype/inter/Inter-Black.otf", blackit="/usr/share/fonts/opentype/inter/Inter-BlackItalic.otf",
            bold="/usr/share/fonts/opentype/inter/Inter-Bold.otf", xbit="/usr/share/fonts/opentype/inter/Inter-ExtraBoldItalic.otf",
            serifbi="/usr/share/fonts/truetype/crosextra/Caladea-BoldItalic.ttf", serifb="/usr/share/fonts/truetype/crosextra/Caladea-Bold.ttf",
            dispblack="/usr/share/fonts/opentype/inter/InterDisplay-Black.otf", dispbi="/usr/share/fonts/opentype/inter/InterDisplay-BlackItalic.otf",
            libbi="/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf")
LIN = lambda r, g, b: srgb_eotf(np.array([r, g, b], np.float32) / 255.0)


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def text_alpha(text, font, px, tracking=0, pad=4):
    """Antialiased alpha image of a text line with cap-height roughly px."""
    f = ImageFont.truetype(FONT[font], int(px * 1.38))
    widths = [f.getlength(ch) for ch in text]
    W = int(sum(widths) + tracking * (len(text) - 1) + 2 * pad + px)
    asc, desc = f.getmetrics()
    im = Image.new("L", (W, asc + desc + 2 * pad), 0)
    d = ImageDraw.Draw(im)
    x = pad + px * 0.3
    for ch, w in zip(text, widths):
        d.text((x, pad), ch, font=f, fill=255)
        x += w + tracking
    a = np.asarray(im, np.float32) / 255.0
    ys, xs = np.where(a > 0.02)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def macaw_alpha(S=512):
    """Stylised perched macaw silhouette (invented emblem), facing left."""
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    P = lambda pts: [(x * S, (1 - y) * S) for x, y in pts]
    d.ellipse([0.30 * S, 0.10 * S, 0.54 * S, 0.34 * S], fill=255)                                 # head
    d.polygon(P([(0.33, 0.86), (0.22, 0.83), (0.165, 0.74), (0.17, 0.64), (0.215, 0.60), (0.235, 0.67), (0.27, 0.70), (0.33, 0.70)]), fill=255)   # hooked beak
    d.polygon(P([(0.34, 0.72), (0.52, 0.80), (0.66, 0.62), (0.70, 0.40), (0.62, 0.30), (0.48, 0.32), (0.38, 0.46), (0.33, 0.60)]), fill=255)      # body
    d.polygon(P([(0.50, 0.36), (0.66, 0.36), (0.80, 0.16), (0.90, 0.00), (0.80, 0.02), (0.66, 0.14)]), fill=255)                                  # long tail
    d.polygon(P([(0.56, 0.34), (0.62, 0.30), (0.70, 0.04), (0.64, 0.06)]), fill=255)
    d.ellipse([0.385 * S, 0.165 * S, 0.435 * S, 0.215 * S], fill=0)                               # eye
    d.line(P([(0.46, 0.66), (0.60, 0.50), (0.64, 0.38)]), fill=0, width=max(2, S // 90))           # wing line
    a = np.asarray(im, np.float32) / 255.0
    return cv2.GaussianBlur(a, (0, 0), S / 400.0)


def scratches(S, n, seed, lmin=10, lmax=120, width=1):
    rng = np.random.default_rng(seed)
    im = np.zeros((S, S), np.float32)
    for _ in range(n):
        x, y = rng.uniform(0, S, 2); a = rng.uniform(0, np.pi); L = rng.uniform(lmin, lmax)
        c = rng.uniform(-0.25, 0.25)
        pts = []
        for t in np.linspace(0, 1, 8):
            aa = a + c * t
            pts.append([x + math.cos(aa) * L * t, y + math.sin(aa) * L * t])
        cv2.polylines(im, [np.array(pts, np.int32)], False, float(rng.uniform(0.3, 1.0)), width, cv2.LINE_AA)
    return im


def sample(img, u, v):
    """Bilinear sample of img (H, W) at normalised coords (u right, v down); zero outside."""
    H, W = img.shape[:2]
    x = u * (W - 1); y = v * (H - 1)
    ok = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    out = cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.where(ok, out, 0) if out.ndim == 2 else np.where(ok[..., None], out, 0)


def save_tex(name, base, nrm, orm, mask, q=92):
    base = dilate(base, mask, 10); orm = dilate(orm, mask, 10)
    paths = dict(base_tex=os.path.join(PW, f"{name}_base.webp"), nrm_tex=os.path.join(PW, f"{name}_nrm.webp"), orm_tex=os.path.join(PW, f"{name}_orm.webp"))
    save_webp(paths["base_tex"], srgb_oetf(np.clip(base, 0, 1)), q)
    if nrm is not None:
        save_webp(paths["nrm_tex"], nrm, 92)
    else:
        del paths["nrm_tex"]
    save_webp(paths["orm_tex"], np.clip(orm, 0, 1), 88)
    return paths


# ====================================================================================================
# GAVERA  (beer crate, 0.48 x 0.32 x 0.26, origin = centre of the bottom face, open top +Y in glTF)
# ====================================================================================================
def rrect_pieces(LX, LY_, R, nseg=6):
    """Rounded rectangle path (counter clockwise seen from above), cut into 4 pieces at the corner arc middles:
    0 = front (-Y), 1 = right (+X), 2 = back (+Y), 3 = left (-X).  Each piece: (points, outward normals, arc length)."""
    cs = [(-(LX - R), -(LY_ - R), 180.0), ((LX - R), -(LY_ - R), 270.0), ((LX - R), (LY_ - R), 0.0), (-(LX - R), (LY_ - R), 90.0)]   # corner centre, start angle
    pieces = []
    for k in range(4):
        cA = cs[k]; cB = cs[(k + 1) % 4]
        pts = []; nr = []
        for a in np.linspace(cA[2] + 45, cA[2] + 90, nseg // 2 + 1):
            n = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]); pts.append(np.array(cA[:2]) + n * R); nr.append(n)
        for a in np.linspace(cB[2], cB[2] + 45, nseg // 2 + 1):
            n = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]); pts.append(np.array(cB[:2]) + n * R); nr.append(n)
        pts = np.array(pts); nr = np.array(nr)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        pieces.append((pts, nr, s))
    return pieces


def band(p, pts, nr, s, z0, z1, d, t, c=0.0, name="", faces="oitb", caps=False, dens=(1.0, 0.6, 0.6)):
    """Wall member following a plan polyline: outer face at offset d (<= 0 = inset), thickness t, chamfer c on the outer edges."""
    po = pts + nr * d; pi = pts + nr * (d - t); pc = pts + nr * (d - c)
    m = len(pts)
    N3 = lambda n2: np.concatenate([n2, np.zeros((len(n2), 1))], 1)
    P3 = lambda p2, z: np.concatenate([p2, np.full((len(p2), 1), z)], 1)
    strip = lambda: [t3 for i in range(m - 1) for t3 in ([i, i + 1, m + i + 1], [i, m + i + 1, m + i])]
    rstrip = lambda: [t3 for i in range(m - 1) for t3 in ([i, m + i + 1, i + 1], [i, m + i, m + i + 1])]
    out = {}
    if "o" in faces:
        ch = p.new_chart(dens[0], name + "_o"); out["o"] = ch
        za, zb = z0 + c, z1 - c
        p.add(np.concatenate([P3(po, za), P3(po, zb)]), np.concatenate([N3(nr), N3(nr)]), strip(), ch, np.concatenate([np.stack([s, np.full(m, za)], 1), np.stack([s, np.full(m, zb)], 1)]))
        if c > 0:
            up = np.tile([0, 0, 1.0], (m, 1))
            p.add(np.concatenate([P3(po, zb), P3(pc, z1)]), np.concatenate([N3(nr), up]), strip(), ch, np.tile(np.stack([s, np.full(m, zb)], 1), (2, 1)), reg=False)
            p.add(np.concatenate([P3(pc, z0), P3(po, za)]), np.concatenate([-up, N3(nr)]), strip(), ch, np.tile(np.stack([s, np.full(m, za)], 1), (2, 1)), reg=False)
    if "i" in faces:
        ch = p.new_chart(dens[1], name + "_i"); out["i"] = ch
        p.add(np.concatenate([P3(pi, z0), P3(pi, z1)]), np.concatenate([N3(-nr), N3(-nr)]), rstrip(), ch, np.concatenate([np.stack([s, np.full(m, z0)], 1), np.stack([s, np.full(m, z1)], 1)]))
    for f, z, sg in (("t", z1, 1.0), ("b", z0, -1.0)):
        if f in faces:
            ch = p.new_chart(dens[2], name + "_" + f); out[f] = ch
            nn = np.tile([0, 0, sg], (2 * m, 1))
            tr = strip() if sg > 0 else rstrip()
            p.add(np.concatenate([P3(pc, z), P3(pi, z)]), nn, tr, ch, np.concatenate([np.stack([s, np.zeros(m)], 1), np.stack([s, np.full(m, t - c)], 1)]))
    if caps:
        for k, sg in ((0, -1.0), (m - 1, 1.0)):
            tg = (pts[1] - pts[0]) if k == 0 else (pts[-1] - pts[-2])
            tg = tg / np.linalg.norm(tg) * sg
            q = [np.append(po[k], z0), np.append(pi[k], z0), np.append(pi[k], z1), np.append(po[k], z1)]
            g = np.cross(q[1] - q[0], q[3] - q[0])
            tr = [[0, 1, 2], [0, 2, 3]] if g[:2] @ tg > 0 else [[0, 2, 1], [0, 3, 2]]
            ch = p.new_chart(dens[1], name + "_cap")
            p.add(q, np.tile(np.append(tg, 0), (4, 1)), tr, ch, [[0, z0], [t, z0], [t, z1], [0, z1]])
    return out


def build_gavera(size=1024):
    p = Prop("gavera")
    LX, LY_, H, R = 0.24, 0.16, 0.26, 0.024
    zp, zr = 0.106, 0.222            # top of the lower panel / belt, bottom of the rim
    pieces = rrect_pieces(LX, LY_, R, 8)
    side = ["F", "R", "B", "L"]
    for k, (pts, nr, s) in enumerate(pieces):
        band(p, pts, nr, s, zr, H, 0.0, 0.014, 0.0035, f"rim{side[k]}", "oitb", dens=(1.0, 0.7, 0.8))
        band(p, pts, nr, s, zp - 0.007, zp + 0.008, -0.0005, 0.012, 0.0022, f"belt{side[k]}", "otb", dens=(1.0, 0.5, 0.6))
        band(p, pts, nr, s, 0.0, 0.019, -0.0005, 0.012, 0.0022, f"base{side[k]}", "otb", dens=(1.0, 0.5, 0.5))
        band(p, pts, nr, s, 0.017, zp - 0.005, -0.0042, 0.006, 0.0, f"panel{side[k]}", "oi", dens=(1.7 if k % 2 == 0 else 1.3, 0.5, 0.5))
    # corner columns of the window zone (corner arc plus a short straight on each side)
    for k in range(4):
        pa, na, sa = pieces[(k - 1) % 4]; pb, nb, sb = pieces[k]
        h = len(pa) // 2
        ta = (pa[h - 1] - pa[h]); ta = ta / np.linalg.norm(ta); tb = (pb[h] - pb[h - 1]); tb = tb / np.linalg.norm(tb)
        pts = np.concatenate([[pa[h] + ta * 0.016], pa[h:], pb[1:h], [pb[h - 1] + tb * 0.016]])
        nr = np.concatenate([[na[h]], na[h:], nb[1:h], [nb[h - 1]]])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        band(p, pts, nr, s, zp + 0.006, zr + 0.002, -0.002, 0.011, 0.0, f"col{k}", "oi", caps=True, dens=(1.0, 0.6, 0.6))
    # window zone of the long sides: vertical ribs
    for xr in (-0.130, -0.044, 0.044, 0.130):
        for sy, nm in ((-1, "ribF"), (1, "ribB")):
            y0, y1 = (-LY_ + 0.002, -LY_ + 0.011) if sy < 0 else (LY_ - 0.011, LY_ - 0.002)
            p.cbox((xr - 0.006, y0, zp + 0.006), (xr + 0.006, y1, zr + 0.002), 0.0022, faces="xXyY", name=nm)
    # short sides: solid upper wall with a hand hole and a thick grip
    hy, hz0, hz1 = 0.056, 0.164, 0.200
    ys = LY_ - R - 0.014
    for sx, nm in ((-1, "endL"), (1, "endR")):
        x0, x1 = (-LX + 0.003, -LX + 0.009) if sx < 0 else (LX - 0.009, LX - 0.003)
        fo = "x" if sx < 0 else "X"; fi = "X" if sx < 0 else "x"
        dd = {fo: 1.0, fi: 0.6, "y": 0.6, "Y": 0.6, "z": 0.6, "Z": 0.6}
        p.cbox((x0, -ys, zp + 0.006), (x1, -hy, zr + 0.002), 0.001, faces="xXY", name=nm, dens_face=dd)
        p.cbox((x0, hy, zp + 0.006), (x1, ys, zr + 0.002), 0.001, faces="xXy", name=nm, dens_face=dd)
        p.cbox((x0, -hy, zp + 0.006), (x1, hy, hz0), 0.001, faces="xXZ", name=nm, dens_face=dd)
        xa, xb = (-LX + 0.0005, -LX + 0.0135) if sx < 0 else (LX - 0.0135, LX - 0.0005)
        p.cbox((xa, -hy - 0.004, hz1), (xb, hy + 0.004, zr + 0.004), 0.0035, faces="xXz", name=nm + "grip", dens_face=dd)
    # floor
    p.cbox((-LX + 0.008, -LY_ + 0.008, 0.001), (LX - 0.008, LY_ - 0.008, 0.011), 0.0, faces="zZ", name="floor", dens_face=dict(z=0.4, Z=0.5))
    # bottle dividers (6 x 4 cells = 24 bottles)
    zd = 0.150
    nx, ny = 6, 4
    cx = (2 * LX - 0.020) / nx; cy = (2 * LY_ - 0.020) / ny
    for k in range(1, nx):
        x = -LX + 0.010 + cx * k
        p.cbox((x - 0.002, -LY_ + 0.011, 0.010), (x + 0.002, LY_ - 0.011, zd), 0.0008, faces="xXZ", name="div", dens=0.36)
    for k in range(1, ny):
        y = -LY_ + 0.010 + cy * k
        p.cbox((-LX + 0.011, y - 0.002, 0.010), (LX - 0.011, y + 0.002, zd), 0.0008, faces="yYZ", name="div", dens=0.36)
    info = p.pack(size, pad=3)
    P, N, T = p.final()
    UV = p.UV
    CH = np.concatenate(p.CH); ST = np.concatenate(p.ST)
    print("gavera:", len(T), "tris", len(P), "verts", info)
    names = [c.name for c in p.charts]
    maps, mask, tid = raster(UV, T, dict(pos=P, st=ST, ch=CH[:, None].astype(float), nrm=N), size)
    ao = np.clip(bake_ao(P, T, UV, size, samples=64, distance=0.3), 0, 1)
    chid = np.where(mask, np.round(maps["ch"][:, :, 0]).astype(int), -1)
    pos = maps["pos"]; st = maps["st"]
    S = size
    # ---------------------------------------------------------------- painting (linear colour)
    yellow = LIN(242, 178, 6)
    n1 = fnoise(S, 2.0, 1, lo=2, hi=40); n2 = fnoise(S, 1.0, 2, lo=30); n3 = fnoise(S, 2.4, 3, lo=1, hi=6)
    C = np.ones((S, S, 3), np.float32) * yellow
    C *= (0.92 + 0.16 * n1)[:, :, None] * (0.97 + 0.06 * n2)[:, :, None]
    zf = np.clip(pos[:, :, 2] / 0.26, 0, 1)
    fade = sstep(0.8, 1.0, zf) * 0.06 + 0.06 * sstep(0.5, 0.9, n3)                 # sun bleached rim
    C = C * (1 - fade[:, :, None]) + (LIN(248, 214, 110) * fade[:, :, None])
    sc_f = scratches(S, 1100, 5, 6, 70); sc_c = cv2.GaussianBlur(scratches(S, 50, 6, 30, 200, 3), (0, 0), 1.2)
    scuff = np.clip(sc_f * 0.55 + sc_c * 0.5, 0, 1) * sstep(0.35, 0.7, fnoise(S, 1.8, 7, lo=2, hi=20) + 0.25)
    from scipy import ndimage
    edge_d = ndimage.distance_transform_edt(mask)
    edge = sstep(2.6, 0.8, edge_d) * sstep(0.45, 0.7, fnoise(S, 1.5, 8, lo=4, hi=60))
    wear = np.clip(scuff + edge * 0.5, 0, 1)
    # brand ink (dark blue hot stamp): word + emblem on the long panels, emblem alone on the short ones
    ink = np.zeros((S, S), np.float32)
    word = text_alpha("GUACAMAYA", "blackit", 150, tracking=4)
    sub = text_alpha("ENVASE RETORNABLE  ·  24 UNIDADES", "bold", 60, tracking=6)
    emb = macaw_alpha(512)
    z0p, z1p = 0.019, zp - 0.007
    for k, nm in enumerate(["panelF_o", "panelR_o", "panelB_o", "panelL_o"]):
        ci = names.index(nm); c = p.charts[ci]
        m = chid == ci
        Ls = (2 * (LX - R)) if k % 2 == 0 else (2 * (LY_ - R))
        u = (st[:, :, 0] - ((c.smin + c.smax) / 2 - Ls / 2)) / Ls
        t = (st[:, :, 1] - z0p) / (z1p - z0p)
        hp = z1p - z0p
        if k % 2 == 0:
            ww = 0.74; wh = ww * Ls * word.shape[0] / word.shape[1] / hp
            a = sample(word, (u - (0.5 - ww / 2 + 0.055)) / ww, (0.62 + wh / 2 - t) / wh)
            sw = 0.56; sh = sw * Ls * sub.shape[0] / sub.shape[1] / hp
            a = np.maximum(a, sample(sub, (u - (0.5 - sw / 2 + 0.055)) / sw, (0.22 + sh / 2 - t) / sh))
            eh = 0.70; ew = eh * hp / Ls
            a = np.maximum(a, sample(emb, (u - 0.045) / ew, (0.14 + eh - t) / eh))
        else:
            eh = 0.74; ew = eh * hp / Ls
            a = sample(emb, (u - (0.5 - ew / 2)) / ew, (0.12 + eh - t) / eh)
        ink = np.where(m, a, ink)
    chip = sstep(0.62, 0.72, fnoise(S, 1.3, 9, lo=10, hi=200)) * 0.9
    ink = ink * (1 - np.clip(wear * 1.2 + chip * 0.5, 0, 0.9))
    C = C * (1 - ink[:, :, None] * 0.96) + LIN(16, 30, 104) * ink[:, :, None] * 0.96
    C = C * (1 - wear[:, :, None] * 0.16) + LIN(250, 222, 130) * wear[:, :, None] * 0.16       # stress whitening
    cav = sstep(0.55, 0.10, ao) * (0.5 + 0.6 * n1)
    low = sstep(0.045, 0.0, pos[:, :, 2]) * 0.45 * (0.4 + n1)
    grime = np.clip(cav * 0.45 + low + 0.08 * sstep(0.6, 0.85, n3), 0, 0.7)
    C = C * (1 - grime[:, :, None]) + LIN(84, 62, 38) * grime[:, :, None] * (0.6 + 0.5 * n2)[:, :, None]
    Hh = -sc_f * 0.5 - sc_c * 0.9 + (fnoise(S, 1.2, 11, lo=60) - 0.5) * 0.30 - sstep(0.74, 0.82, fnoise(S, 1.6, 12, lo=6, hi=40)) * 1.0 - ink * 0.25
    nrm = normal_from_height(Hh, 1.0, wrap=False)
    rough = np.clip(0.36 + 0.30 * wear + 0.5 * grime + 0.06 * (n2 - 0.5) - 0.04 * ink, 0.2, 1)
    orm = np.stack([np.clip(ao * 1.1, 0, 1), rough, np.zeros_like(rough)], -1)
    tex = save_tex("gavera", C, nrm, orm, mask)
    mat = dict(base=(1, 1, 1, 1), rough=1.0, metal=0.0, **tex)
    return [dict(name="gavera", P=P, N=N, T=T, UV=UV, mat=mat, mat_name="gavera")], dict(
        notes="Yellow HDPE returnable beer crate, invented brand GUACAMAYA on both long sides (+Z and -Z), hand holes on the short sides (+X / -X). "
              "Origin at the centre of the bottom face, open top toward +Y. 6 x 4 divider grid (24 bottles, cells about 77 x 75 mm); botella.glb (53 mm) stands loosely in a cell.",
        inner=dict(size=[0.46, 0.14, 0.30], cells=[6, 4], cell_size=[round(cx, 4), round(cy, 4)], floor_y=0.011, divider_top_y=zd))


# ====================================================================================================
# CHAPA  (crown cap: 32 mm across the crimps, 6 mm high, 21 crimps; axis +Y, origin at the centre of mass)
# ====================================================================================================
CH_RT, CH_RS, CH_PHI, CH_H, CH_N = 13.0, 2.4, math.radians(78.0), 6.0, 21          # mm
CH_QS = CH_RS * CH_PHI / (CH_RS * CH_PHI + (CH_H - CH_RS * (1 - math.cos(CH_PHI))))
CELL_W, CELL_H = 341, 512
ISL_OUT = (170.5, 170.0, 140.0, 165.0)       # centre x, centre y, radius of the flat top, radius of the rim (px in the cell)
ISL_IN = (90.0, 428.0, 62.0, 78.0)
CHAPA_NAMES = ["Guacamaya", "Turpial", "Tómate Otra", "El Ávila", "Malta Catuche", "Chamo Cola"]


def chapa_surf(q, th, flutes=True):
    """Outside surface of the cap (mm): q in [0, 1] from the edge of the flat top to the rim. Returns r, z (z = 0 at the top)."""
    q = np.asarray(q, float); th = np.asarray(th, float)
    phi = np.clip(q / CH_QS, 0, 1) * CH_PHI
    w = np.clip((q - CH_QS) / (1 - CH_QS), 0, 1)
    r0 = CH_RT + CH_RS * np.sin(phi)
    z0 = -CH_RS * (1 - np.cos(phi))
    zs = z0 - w * (CH_H - CH_RS * (1 - math.cos(CH_PHI)))
    rb = r0 - 0.25 * w + 0.15 * w * w
    if flutes:
        f = 1 - 2 * np.abs(np.sin(CH_N * th / 2)) ** 1.4
        rb = rb + 0.75 * w ** 1.25 * f
    return rb, zs


def chapa_normal(q, th, flutes=True):
    e = 1e-4
    def pos(q, th):
        r, z = chapa_surf(q, th, flutes)
        return np.stack([r * np.cos(th), r * np.sin(th), z], -1)
    dq = pos(np.clip(q + e, 0, 1), th) - pos(np.clip(q - e, 0, 1), th)
    dt = pos(q, th + e) - pos(q, th - e)
    n = np.cross(dt, dq)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    # outward: positive radial or upward component
    rad = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], -1)
    sgn = np.sign(np.einsum("...i,...i->...", n, rad + np.array([0, 0, 0.35])))
    return n * np.where(sgn == 0, 1, sgn)[..., None]


def chapa_uv(rho, th, isl):
    px = isl[0] + rho * np.cos(th); py = isl[1] - rho * np.sin(th)
    return np.stack([px / 1024.0, 1 - py / 1024.0], -1)


def fix_winding(P, N, T):
    T = np.asarray(T)
    g = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    nn = N[T[:, 0]] + N[T[:, 1]] + N[T[:, 2]]
    bad = np.einsum("ij,ij->i", g, nn) < 0
    T = T.copy(); T[bad] = T[bad][:, [0, 2, 1]]
    return T


def chapa_mesh(n, q_out, q_in, rim_close, flutes, flat_in=False):
    """Returns P (mm), N, UV, T.  Outside rings at q_out, inside rings at q_in (from the rim inwards), centre fans."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = []; N = []; UV = []; T = []
    def ring_tris(a0, b0, T):
        for j in range(n):
            k = (j + 1) % n
            T += [[a0 + j, a0 + k, b0 + k], [a0 + j, b0 + k, b0 + j]]
    # ---- outside
    P.append([[0, 0, 0]]); N.append([[0, 0, 1]]); UV.append(chapa_uv(np.zeros(1), np.zeros(1), ISL_OUT))
    base = 1
    for i, q in enumerate(q_out):
        r, z = chapa_surf(np.full(n, q), th, flutes)
        P.append(np.stack([r * np.cos(th), r * np.sin(th), z], 1))
        N.append(chapa_normal(np.full(n, q), th, flutes))
        UV.append(chapa_uv(np.full(n, ISL_OUT[2] + (ISL_OUT[3] - ISL_OUT[2]) * q), th, ISL_OUT))
        if i == 0:
            T += [[0, base + j, base + (j + 1) % n] for j in range(n)]
        else:
            ring_tris(base + (i - 1) * n, base + i * n, T)
    out_rim = base + (len(q_out) - 1) * n
    # ---- inside (sheet thickness 0.25 mm)
    tck = 0.25
    b2 = base + len(q_out) * n
    for i, q in enumerate(q_in):
        r, z = chapa_surf(np.full(n, q), th, flutes)
        nn = chapa_normal(np.full(n, q), th, flutes)
        Pi = np.stack([r * np.cos(th), r * np.sin(th), z], 1) - nn * tck
        P.append(Pi); N.append(np.tile([0, 0, -1.0], (n, 1)) if (flat_in and i == len(q_in) - 1) else -nn)
        f = i / (len(q_in) - 1)
        UV.append(chapa_uv(np.full(n, ISL_IN[3] + (ISL_IN[2] - ISL_IN[3]) * f), th, ISL_IN))
        if i > 0:
            ring_tris(b2 + (i - 1) * n, b2 + i * n, T)
    cidx = b2 + len(q_in) * n
    P.append([[0, 0, -tck]]); N.append([[0, 0, -1]]); UV.append(chapa_uv(np.zeros(1), np.zeros(1), ISL_IN))
    last = b2 + (len(q_in) - 1) * n
    T += [[cidx, last + j, last + (j + 1) % n] for j in range(n)]
    if rim_close:
        # thin edge of the sheet: duplicate both rim rings with a downward normal
        r0 = len(np.concatenate(P))
        Po = P[len(q_out)]; Pi = P[1 + len(q_out)]
        P.append(Po); P.append(Pi)
        dn = np.tile([0, 0, -1.0], (n, 1)); N.append(dn); N.append(dn)
        uvr = chapa_uv(np.full(n, ISL_OUT[3]), th, ISL_OUT); UV.append(uvr); UV.append(uvr)
        ring_tris(r0, r0 + n, T)
    P = np.concatenate(P).astype(float); N = np.concatenate(N).astype(float); UV = np.concatenate(UV)
    return P, N, UV, fix_winding(P, N, T)


def ring_text(canvas, text, font, cap_px, radius, centre_deg, color, spacing=1.0, flip=False):
    """Draw text along a circle (centre of the canvas). centre_deg: angle of the text centre (90 = top). flip: text reads along the bottom."""
    S = canvas.size[0]; c = S / 2
    f = ImageFont.truetype(FONT[font], int(cap_px * 1.38))
    widths = [f.getlength(ch) * spacing for ch in text]
    total = sum(widths)
    ang0 = math.radians(centre_deg) + (total / 2) / radius * (1 if not flip else -1)
    acc = 0.0
    for ch, w in zip(text, widths):
        a = ang0 - (acc + w / 2) / radius * (1 if not flip else -1)
        acc += w
        if ch == " ":
            continue
        g = Image.new("RGBA", (int(cap_px * 2.4), int(cap_px * 2.4)), (0, 0, 0, 0))
        d = ImageDraw.Draw(g)
        d.text((g.size[0] / 2, g.size[1] / 2), ch, font=f, fill=color, anchor="mm")
        rot = math.degrees(a) - 90 if not flip else math.degrees(a) + 90
        g = g.rotate(rot, resample=Image.BICUBIC)
        x = c + radius * math.cos(a) - g.size[0] / 2; y = c - radius * math.sin(a) - g.size[1] / 2
        canvas.alpha_composite(g, (int(round(x)), int(round(y))))


def bird_alpha(S=512):
    """Small perched songbird silhouette (invented emblem for the Turpial cap)."""
    im = Image.new("L", (S, S), 0); d = ImageDraw.Draw(im)
    P = lambda pts: [(x * S, (1 - y) * S) for x, y in pts]
    d.ellipse([0.30 * S, 0.30 * S, 0.72 * S, 0.62 * S], fill=255)
    d.ellipse([0.22 * S, 0.20 * S, 0.44 * S, 0.42 * S], fill=255)
    d.polygon(P([(0.25, 0.72), (0.10, 0.70), (0.25, 0.64)]), fill=255)
    d.polygon(P([(0.62, 0.52), (0.95, 0.30), (0.90, 0.24), (0.60, 0.40)]), fill=255)
    d.polygon(P([(0.44, 0.40), (0.47, 0.22), (0.50, 0.22), (0.50, 0.40)]), fill=255)
    d.polygon(P([(0.54, 0.40), (0.57, 0.22), (0.60, 0.22), (0.60, 0.40)]), fill=255)
    d.rectangle([0.20 * S, 0.775 * S, 0.85 * S, 0.80 * S], fill=255)
    return np.asarray(im, np.float32) / 255.0


def paste_alpha(canvas, alpha, box, color):
    """Composite a float alpha image, resized into box (x, y, w, h), in a flat colour."""
    x, y, w, h = [int(round(v)) for v in box]
    a = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
    layer = Image.new("RGBA", (w, h), tuple(color) + (0,))
    layer.putalpha(Image.fromarray(to8(a)))
    canvas.alpha_composite(layer, (x, y))


def chapa_design(k, S=1320):
    """Printed lithography of cap k on a square canvas (flat top = inner 140/165 of the radius)."""
    c = S / 2; RT = S / 2 * 140 / 165
    im = Image.new("RGBA", (S, S), (0, 0, 0, 255)); d = ImageDraw.Draw(im)
    circ = lambda r, **kw: d.ellipse([c - r, c - r, c + r, c + r], **kw)
    if k == 0:      # Guacamaya: blue / yellow macaw
        d.rectangle([0, 0, S, S], fill=(22, 52, 140, 255))
        circ(RT * 0.93, outline=(250, 200, 24, 255), width=int(S * 0.012))
        circ(RT * 0.52, fill=(250, 200, 24, 255))
        paste_alpha(im, macaw_alpha(512), (c - RT * 0.40, c - RT * 0.46, RT * 0.84, RT * 0.84), (22, 52, 140))
        ring_text(im, "GUACAMAYA", "black", RT * 0.20, RT * 0.70, 90, (255, 255, 255, 255), 1.04)
        ring_text(im, "· CERVEZA ·", "bold", RT * 0.12, RT * 0.72, 270, (250, 200, 24, 255), 1.1, flip=True)
    elif k == 1:    # Turpial: orange / black
        d.rectangle([0, 0, S, S], fill=(240, 122, 16, 255))
        circ(RT * 0.94, outline=(16, 14, 12, 255), width=int(S * 0.016))
        circ(RT * 0.50, fill=(16, 14, 12, 255))
        paste_alpha(im, bird_alpha(512), (c - RT * 0.40, c - RT * 0.42, RT * 0.80, RT * 0.80), (250, 190, 40))
        ring_text(im, "TURPIAL", "black", RT * 0.22, RT * 0.69, 90, (16, 14, 12, 255), 1.1)
        ring_text(im, "· DESDE 1952 ·", "bold", RT * 0.11, RT * 0.73, 270, (16, 14, 12, 255), 1.1, flip=True)
    elif k == 2:    # Tómate Otra: red / white script
        d.rectangle([0, 0, S, S], fill=(196, 22, 30, 255))
        circ(RT * 0.94, outline=(255, 255, 255, 255), width=int(S * 0.010))
        t = Image.new("RGBA", (S, S), (0, 0, 0, 0)); td = ImageDraw.Draw(t)
        f1 = ImageFont.truetype(FONT["serifbi"], int(RT * 0.44)); f2 = ImageFont.truetype(FONT["serifbi"], int(RT * 0.56))
        td.text((c - RT * 0.06, c - RT * 0.26), "Tómate", font=f1, fill=(255, 255, 255, 255), anchor="mm")
        td.text((c + RT * 0.08, c + RT * 0.22), "Otra", font=f2, fill=(255, 255, 255, 255), anchor="mm")
        td.arc([c - RT * 0.75, c + RT * 0.05, c + RT * 0.75, c + RT * 0.72], 20, 150, fill=(255, 255, 255, 255), width=int(S * 0.012))
        im.alpha_composite(t.rotate(9, resample=Image.BICUBIC))
        ring_text(im, "★  ★  ★", "bold", RT * 0.10, RT * 0.76, 90, (255, 220, 120, 255), 1.0)
    elif k == 3:    # El Ávila: green mountain on cream
        d.rectangle([0, 0, S, S], fill=(240, 234, 214, 255))
        circ(RT * 0.94, outline=(24, 100, 58, 255), width=int(S * 0.014))
        m = Image.new("RGBA", (S, S), (0, 0, 0, 0)); md = ImageDraw.Draw(m)
        md.ellipse([c + RT * 0.05, c - RT * 0.42, c + RT * 0.45, c - RT * 0.02], fill=(244, 180, 40, 255))
        ridge = [(-0.80, 0.30), (-0.62, 0.02), (-0.48, 0.10), (-0.30, -0.22), (-0.16, -0.10), (0.02, -0.34), (0.20, -0.12), (0.34, -0.20), (0.56, 0.06), (0.68, 0.0), (0.82, 0.30)]
        md.polygon([(c + x * RT, c + y * RT) for x, y in ridge], fill=(24, 100, 58, 255))
        md.polygon([(c + x * RT, c + y * RT) for x, y in [(-0.30, -0.22), (-0.22, 0.04), (-0.36, 0.30), (-0.52, 0.30), (-0.40, 0.02)]], fill=(52, 140, 84, 255))
        md.polygon([(c + x * RT, c + y * RT) for x, y in [(0.02, -0.34), (0.12, 0.0), (0.0, 0.30), (-0.14, 0.30), (-0.06, 0.02)]], fill=(52, 140, 84, 255))
        md.rectangle([c - RT * 0.82, c + RT * 0.30, c + RT * 0.82, c + RT * 0.34], fill=(24, 100, 58, 255))
        im.alpha_composite(m)
        ring_text(im, "EL ÁVILA", "black", RT * 0.21, RT * 0.69, 90, (24, 100, 58, 255), 1.1)
        ring_text(im, "· CARACAS ·", "bold", RT * 0.12, RT * 0.72, 270, (24, 100, 58, 255), 1.15, flip=True)
    elif k == 4:    # Malta Catuche: brown / gold
        d.rectangle([0, 0, S, S], fill=(66, 36, 20, 255))
        gold = (214, 172, 72, 255)
        circ(RT * 0.94, outline=gold, width=int(S * 0.012)); circ(RT * 0.88, outline=gold, width=int(S * 0.004))
        f = ImageFont.truetype(FONT["serifbi"], int(RT * 0.42))
        t = Image.new("RGBA", (S, S), (0, 0, 0, 0)); td = ImageDraw.Draw(t)
        td.text((c, c + RT * 0.02), "Catuche", font=f, fill=gold, anchor="mm")
        im.alpha_composite(t.rotate(6, resample=Image.BICUBIC))
        ring_text(im, "MALTA", "black", RT * 0.22, RT * 0.64, 90, gold, 1.25)
        # barley ears
        for sg in (-1, 1):
            for i in range(7):
                a = math.radians(270 + sg * (16 + i * 9)); rr = RT * 0.66
                x, y = c + rr * math.cos(a), c - rr * math.sin(a)
                e = Image.new("RGBA", (int(RT * 0.2), int(RT * 0.2)), (0, 0, 0, 0)); ed = ImageDraw.Draw(e)
                ed.ellipse([e.size[0] * 0.3, e.size[1] * 0.05, e.size[0] * 0.7, e.size[1] * 0.95], fill=gold)
                e = e.rotate(math.degrees(a) + sg * 55, resample=Image.BICUBIC)
                im.alpha_composite(e, (int(x - e.size[0] / 2), int(y - e.size[1] / 2)))
    else:           # Chamo Cola: red with a yellow word on a ray burst
        d.rectangle([0, 0, S, S], fill=(206, 24, 32, 255))
        yel = (255, 212, 56, 255)
        rays = Image.new("RGBA", (S, S), (0, 0, 0, 0)); rd = ImageDraw.Draw(rays)
        for i in range(18):
            a0 = math.radians(i * 20 - 3.6); a1 = math.radians(i * 20 + 3.6)
            rd.polygon([(c, c), (c + RT * 0.9 * math.cos(a0), c - RT * 0.9 * math.sin(a0)), (c + RT * 0.9 * math.cos(a1), c - RT * 0.9 * math.sin(a1))], fill=(228, 52, 44, 255))
        im.alpha_composite(rays)
        d = ImageDraw.Draw(im)
        circ(RT * 0.95, outline=yel, width=int(S * 0.010))
        f2 = ImageFont.truetype(FONT["blackit"], int(RT * 0.60))
        t = Image.new("RGBA", (S, S), (0, 0, 0, 0)); td = ImageDraw.Draw(t)
        td.text((c + RT * 0.035, c + RT * 0.115), "COLA", font=f2, fill=(110, 8, 16, 255), anchor="mm")
        td.text((c, c + RT * 0.08), "COLA", font=f2, fill=yel, anchor="mm")
        im.alpha_composite(t.rotate(7, resample=Image.BICUBIC))
        ring_text(im, "CHAMO", "black", RT * 0.25, RT * 0.60, 90, (255, 255, 255, 255), 1.12)
        ring_text(im, "· REFRESCO ·", "bold", RT * 0.11, RT * 0.74, 270, yel, 1.1, flip=True)
    return np.asarray(im.convert("RGB").resize((330, 330), Image.LANCZOS), np.float32) / 255.0


def build_chapa():
    S = 1024
    P_hi, N_hi, UV_hi, T_hi = chapa_mesh(126, [0.0, 0.148, 0.296, CH_QS, 0.63, 0.815, 1.0], [1.0, 0.72, CH_QS, 0.2], True, True)
    P_lo, N_lo, UV_lo, T_lo = chapa_mesh(20, [0.0, CH_QS, 1.0], [1.0, 0.2], False, False, flat_in=True)
    # the low poly rim sits between crest and trough so that the silhouette keeps the right size
    rim = slice(1 + 2 * 20, 1 + 3 * 20)
    P_lo[rim, :2] *= 15.6 / np.linalg.norm(P_lo[rim, :2], axis=1, keepdims=True)
    # origin at the centre of mass of the sheet (area weighted centroid of the outside surface)
    tri = P_hi[T_hi[:1638]]
    ar = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    zc = float((tri.mean(1)[:, 2] * ar).sum() / ar.sum())
    for Pm in (P_hi, P_lo):
        Pm[:, 2] -= zc
        Pm *= 1e-3
    print("chapa: hi", len(T_hi), "tris, lo", len(T_lo), "tris, com offset", round(zc, 3), "mm")
    # ------------------------------------------------------------ atlas painting
    base = np.zeros((S, S, 3), np.float32); metal = np.ones((S, S), np.float32); rough = np.full((S, S), 0.33, np.float32)
    height = np.zeros((S, S), np.float32)
    yy, xx = np.mgrid[0:CELL_H, 0:CELL_W].astype(np.float32)
    dx, dy = xx - ISL_OUT[0], yy - ISL_OUT[1]
    rho = np.hypot(dx, dy); th = np.arctan2(-dy, dx)
    dxi, dyi = xx - ISL_IN[0], yy - ISL_IN[1]
    rhoi = np.hypot(dxi, dyi); thi = np.arctan2(-dyi, dxi)
    tin = LIN(206, 204, 198); gold = LIN(204, 164, 92)
    for k in range(6):
        rng = np.random.default_rng(100 + k)
        col, row = k % 3, k // 3
        cell = np.zeros((CELL_H, CELL_W, 3), np.float32); cm = np.ones((CELL_H, CELL_W), np.float32); cr = np.full((CELL_H, CELL_W), 0.30, np.float32)
        chh = np.zeros((CELL_H, CELL_W), np.float32)
        des = srgb_eotf(chapa_design(k))
        x0, y0 = int(round(ISL_OUT[0] - 165)), int(round(ISL_OUT[1] - 165))
        paint = np.zeros((CELL_H, CELL_W, 3), np.float32)
        paint[y0:y0 + 330, x0:x0 + 330] = des
        # the litho continues down the skirt in the background colour
        bg = des[6, 165]
        paint = np.where((rho > 150)[:, :, None], bg[None, None, :], paint)
        # wear masks
        n_a = fnoise(512, 1.6, 200 + k, lo=3, hi=60)[:CELL_H, :CELL_W]; n_b = fnoise(512, 1.0, 300 + k, lo=20)[:CELL_H, :CELL_W]
        sc = scratches(512, 70 + 25 * (k % 3), 400 + k, 10, 110)[:CELL_H, :CELL_W]
        sc2 = cv2.GaussianBlur(scratches(512, 6, 500 + k, 40, 160, 2), (0, 0), 0.8)[:CELL_H, :CELL_W]
        flute = 1 - 2 * np.abs(np.sin(CH_N * th / 2)) ** 1.4
        rimw = sstep(153, 164, rho) * sstep(0.30, 0.95, flute) * sstep(0.38, 0.62, n_a + 0.15)        # crests of the crimps rub bare
        shoulder = sstep(136, 142, rho) * sstep(152, 146, rho) * sstep(0.5, 0.75, n_a + 0.1) * 0.8
        bare = np.clip(np.maximum(sc * 0.9, sc2) + rimw * 0.6 + shoulder * 0.8, 0, 1)
        rust = np.zeros_like(bare)
        if k in (1, 4):
            rb = sstep(0.50, 0.66, fnoise(512, 1.5, 600 + k, lo=4, hi=50)[:CELL_H, :CELL_W])
            rust = np.clip(rb * (0.04 + sstep(134, 160, rho)) * 1.3 + sstep(0.80, 0.86, n_a) * 0.7, 0, 1)
        outside = rho <= 167.5
        c_out = paint * (0.90 + 0.2 * n_b)[:, :, None]
        c_out = c_out * (1 - bare[:, :, None]) + tin * bare[:, :, None]
        rc = LIN(120, 58, 22) * (0.6 + 0.8 * n_b)[:, :, None]
        c_out = c_out * (1 - rust[:, :, None]) + rc * rust[:, :, None]
        m_out = np.clip(bare, 0, 1) * (1 - rust)
        r_out = 0.30 + 0.10 * bare + 0.55 * rust + 0.08 * (n_b - 0.5)
        # dents and scratches in the height field (top only)
        dent = np.zeros_like(rho)
        for _ in range(int(rng.integers(2, 6))):
            a = rng.uniform(0, 6.28); rr = rng.uniform(0, 115); sg = rng.uniform(5, 16)
            dent += -rng.uniform(0.4, 1.2) * np.exp(-((dx - rr * math.cos(a)) ** 2 + (dy - rr * math.sin(a)) ** 2) / (2 * sg * sg))
        h_out = dent * 2.2 - sc * 0.35 - sc2 * 0.6 + rust * (n_b - 0.5) * 1.5
        # ---- inside: gold lacquered tin, grey PVC liner, bare crimps
        inside = rhoi <= 80.5
        brushed = fnoise(512, 1.2, 700 + k, lo=20)[:CELL_H, :CELL_W]
        c_in = gold * (0.85 + 0.3 * brushed)[:, :, None]
        fl_in = 1 - 2 * np.abs(np.sin(CH_N * thi / 2)) ** 1.4
        skirt_in = sstep(62, 66, rhoi)
        c_in = c_in * (1 - skirt_in * (0.25 - 0.25 * fl_in))[:, :, None]
        liner = sstep(50, 48, rhoi)
        lin_c = LIN(196, 198, 192) * (0.92 + 0.16 * n_b)[:, :, None]
        ring = np.exp(-((rhoi - 43) / 2.2) ** 2)
        c_in = c_in * (1 - liner[:, :, None]) + lin_c * liner[:, :, None] * (1 - 0.12 * ring[:, :, None])
        if k in (1, 4):
            ri = sstep(0.55, 0.7, fnoise(512, 1.5, 800 + k, lo=4, hi=40)[:CELL_H, :CELL_W]) * sstep(55, 70, rhoi)
            c_in = c_in * (1 - ri[:, :, None]) + rc * ri[:, :, None]
        else:
            ri = np.zeros_like(rhoi)
        m_in = (1 - liner) * (1 - ri)
        r_in = 0.34 + 0.22 * liner + 0.5 * ri
        h_in = ring * liner * 1.5
        cell = np.where(outside[:, :, None], c_out, np.where(inside[:, :, None], c_in, c_in * 0 + tin))
        cm = np.where(outside, m_out, np.where(inside, m_in, 1.0))
        cr = np.where(outside, r_out, np.where(inside, r_in, 0.3))
        chh = np.where(outside, h_out, np.where(inside, h_in, 0.0))
        # the island borders: extend outside colours a little so that mip maps do not bleed black
        ys, xs = row * CELL_H, col * CELL_W
        base[ys:ys + CELL_H, xs:xs + CELL_W] = cell; metal[ys:ys + CELL_H, xs:xs + CELL_W] = cm
        rough[ys:ys + CELL_H, xs:xs + CELL_W] = cr; height[ys:ys + CELL_H, xs:xs + CELL_W] = chh
    # fill the areas outside the islands with the nearest island colour
    yy2, xx2 = np.mgrid[0:S, 0:S].astype(np.float32)
    lx, ly = xx2 % CELL_W, yy2 % CELL_H
    valid = ((np.hypot(lx - ISL_OUT[0], ly - ISL_OUT[1]) <= 166.5) | (np.hypot(lx - ISL_IN[0], ly - ISL_IN[1]) <= 79.5)) & (xx2 < 3 * CELL_W)
    base = dilate(base, valid, None); metal = dilate(metal, valid, None); rough = dilate(rough, valid, None)
    detail = normal_from_height(height, 1.6, wrap=False)
    # ------------------------------------------------------------ low poly normal map (analytic hi -> lo)
    TAN = tangents(P_lo, N_lo, UV_lo, T_lo)
    Bv = np.cross(N_lo, TAN[:, :3]) * TAN[:, 3:4]
    maps, mask, _ = raster(UV_lo, T_lo, dict(n=N_lo, t=TAN[:, :3], b=Bv), S)
    nm = np.zeros((S, S, 3), np.float32); nm[:, :, 2] = 1
    c0 = (slice(0, CELL_H), slice(0, CELL_W))
    nl = 20
    def frame_solve(nh, m):
        Nn = maps["n"][c0]; Tt = maps["t"][c0]; Bb = maps["b"][c0]
        nrm_ = lambda v: v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-9)
        Nn, Tt, Bb = nrm_(Nn), nrm_(Tt), nrm_(Bb)
        M = np.stack([Tt, Bb, Nn], -1)                      # columns T, B, N
        M = np.where(m[:, :, None, None], M, np.eye(3)[None, None])
        sol = np.linalg.solve(M, nh[..., None])[..., 0]
        return nrm_(sol)
    # outside: polygon corrected radius -> q
    seg = 2 * np.pi / nl
    dl = (th % seg) - seg / 2
    rho_eff = rho * np.cos(dl) / math.cos(seg / 2)
    q = np.clip((rho_eff - ISL_OUT[2]) / (ISL_OUT[3] - ISL_OUT[2]), 0, 1)
    nh = chapa_normal(q, th, True)
    nh = np.where((rho_eff < ISL_OUT[2])[:, :, None], np.array([0, 0, 1.0]), nh)
    m_o = mask[c0] & (rho <= 170)
    ts = frame_solve(nh, m_o)
    cellnm = np.where(m_o[:, :, None], ts, np.array([0, 0, 1.0]))
    # inside skirt: inverted flutes
    dli = (thi % seg) - seg / 2
    rie = rhoi * np.cos(dli) / math.cos(seg / 2)
    fq = np.clip((ISL_IN[3] - rie) / (ISL_IN[3] - ISL_IN[2]), 0, 1)        # 0 at the rim, 1 at the inner ring
    qi = 1.0 - fq * (1.0 - 0.2)
    nhi = -chapa_normal(qi, thi, True)
    nhi = np.where((rie < ISL_IN[2])[:, :, None], np.array([0, 0, -1.0]), nhi)
    m_i = mask[c0] & (rhoi <= 84) & (rho > 170)
    tsi = frame_solve(nhi, m_i)
    cellnm = np.where(m_i[:, :, None], tsi, cellnm)
    cellnm[:, :, 2] = np.maximum(cellnm[:, :, 2], 0.05)
    for k in range(6):
        ys, xs = (k // 3) * CELL_H, (k % 3) * CELL_W
        nm[ys:ys + CELL_H, xs:xs + CELL_W] = cellnm
    nm = nm / np.linalg.norm(nm, axis=2, keepdims=True)
    from texkit import blend_normals
    lo_n = blend_normals(nm * 0.5 + 0.5, detail, 1.0)
    orm = np.stack([np.ones_like(rough), np.clip(rough, 0.05, 1), np.clip(metal, 0, 1)], -1)
    pb = os.path.join(PW, "chapa_base.webp"); po = os.path.join(PW, "chapa_orm.webp"); pl = os.path.join(PW, "chapa_lo_nrm.webp"); ph_ = os.path.join(PW, "chapa_hi_nrm.webp")
    save_webp(pb, srgb_oetf(np.clip(base, 0, 1)), 93); save_webp(po, cv2.resize(orm, (512, 512), interpolation=cv2.INTER_AREA), 90)
    save_webp(pl, lo_n, 94); save_webp(ph_, cv2.resize(detail, (512, 512), interpolation=cv2.INTER_AREA), 90)
    mat_hi = dict(base=(1, 1, 1, 1), rough=1.0, metal=1.0, base_tex=pb, orm_tex=po, nrm_tex=ph_, use_ao=False)
    mat_lo = dict(base=(1, 1, 1, 1), rough=1.0, metal=1.0, base_tex=pb, orm_tex=po, nrm_tex=pl, use_ao=False)
    offs = [[round((k % 3) * CELL_W / 1024.0, 6), round((k // 3) * CELL_H / 1024.0, 6)] for k in range(6)]
    extra = dict(notes="Crown cap, 32 mm across the crimps, 6 mm high, 21 crimps, axis +Y (printed top toward +Y), origin at the centre of mass. "
                       "chapa_hi has modelled crimps (detail normal map only); chapa_lo is a 20-gon whose normal map carries the crimps (TANGENT attribute exported). "
                       "Both use the same base colour / ORM atlas: 6 caps in a 3 x 2 grid. The mesh UVs address design 0; add uv_offsets[k] to TEXCOORD_0 "
                       "(glTF convention, i.e. texture.offset with flipY=false) to select design k. The underside (gold lacquer + grey liner) is part of each cell.",
                 designs=CHAPA_NAMES, uv_offsets=offs, rusty=[1, 4], diameter=0.032, height=0.006)
    meshes = [dict(name="chapa_hi", P=P_hi, N=N_hi, T=T_hi, UV=UV_hi, mat=mat_hi, mat_name="chapa_hi"),
              dict(name="chapa_lo", P=P_lo, N=N_lo, T=T_lo, UV=UV_lo, mat=mat_lo, mat_name="chapa_lo", TAN=TAN)]
    # ready-made brand variants: the same high mesh with its UVs already moved to design k (UV arrays here have v up, hence the minus)
    for k in range(1, 6):
        meshes.append(dict(name="chapa_%d" % k, P=P_hi, N=N_hi, T=T_hi, UV=UV_hi + np.array([offs[k][0], -offs[k][1]]), mat=mat_hi, mat_name="chapa_hi"))
    extra["variants"] = ["chapa_hi"] + ["chapa_%d" % k for k in range(1, 6)]
    extra["notes"] += (" Brand variants without touching UVs: nodes chapa_hi, chapa_1 .. chapa_5 are the high mesh with designs 0 .. 5 (same order as `designs`); "
                       "show one of them. They share one material and one set of textures.")
    return meshes, extra


# ====================================================================================================
# lathe helpers (manual UV layouts in pixels, image row 0 = top)
# ====================================================================================================
def prof_normals(prof):
    prof = np.asarray(prof, float)
    d = np.diff(prof, axis=0)
    sn = np.stack([d[:, 1], -d[:, 0]], 1)
    sn = sn / np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
    n = np.zeros_like(prof)
    n[:-1] += sn; n[1:] += sn
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def lathe_strip(prof, nrm, idx, n, uv_px, size):
    """One UV island of a surface of revolution about Z. uv_px(i, ang) -> (x, y) pixel arrays."""
    ang = np.linspace(0, 2 * np.pi, n + 1)
    P = []; N = []; UV = []
    for i in idx:
        r, z = prof[i]
        P.append(np.stack([r * np.cos(ang), r * np.sin(ang), np.full(n + 1, z)], 1))
        N.append(np.stack([nrm[i][0] * np.cos(ang), nrm[i][0] * np.sin(ang), np.full(n + 1, nrm[i][1])], 1))
        x, y = uv_px(i, ang)
        UV.append(np.stack([np.broadcast_to(x, ang.shape) / size, 1 - np.broadcast_to(y, ang.shape) / size], 1))
    P = np.concatenate(P); N = np.concatenate(N); UV = np.concatenate(UV)
    T = []
    for k in range(len(idx) - 1):
        for j in range(n):
            p0 = k * (n + 1) + j; p1 = p0 + 1; p2 = p0 + n + 2; p3 = p0 + n + 1
            T += [[p0, p1, p2], [p0, p2, p3]]
    T = np.asarray(T)
    ar = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
    T = T[ar > 1e-12]
    return P, N, UV, fix_winding(P, N, T)


def merge_parts(parts):
    P = []; N = []; UV = []; T = []; o = 0
    for (p_, n_, uv_, t_) in parts:
        P.append(p_); N.append(n_); UV.append(uv_); T.append(np.asarray(t_) + o); o += len(p_)
    return np.concatenate(P), np.concatenate(N), np.concatenate(UV), np.concatenate(T)


# ====================================================================================================
# PALO  (cut broom handle, 1.15 m x 24 mm; origin at the taped knob end, axis +Y in glTF)
# ====================================================================================================
def build_palo():
    S = 1024; L = 1.15; R = 0.012
    n = 20
    prof = [(0.0112, 0.0), (0.0124, 0.0008), (0.0142, 0.0030), (0.0147, 0.0080), (0.0147, 0.0170), (0.0140, 0.0225), (0.0128, 0.0270),
            (0.0127, 0.2175), (0.01205, 0.2200), (R, 0.2875), (R, 0.5750), (R, 0.8625), (R, 1.1380)]
    for a in (22.5, 45.0, 67.5, 90.0):
        prof.append((R * math.cos(math.radians(a)), 1.138 + R * math.sin(math.radians(a))))
    prof = np.array(prof); nrm = prof_normals(prof)
    nrm[-1] = (0, 1)
    SW, SH, MX, MY, ROWH = 1016.0, 232.0, 4.0, 4.0, 240
    LZ = L / 4
    parts = []
    cuts = [0, 9, 10, 11, len(prof) - 1]
    for k in range(4):
        idx = list(range(cuts[k], cuts[k + 1] + 1))
        uvf = lambda i, ang, k=k: (MX + (prof[i][1] - k * LZ) / LZ * SW, k * ROWH + MY + ang / (2 * np.pi) * SH)
        parts.append(lathe_strip(prof, nrm, idx, n, uvf, S))
    # saw cut end (fan)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    Pc = np.concatenate([[[0, 0, 0]], np.stack([prof[0][0] * np.cos(ang), prof[0][0] * np.sin(ang), np.zeros(n)], 1)])
    CAPC, CAPR = (34.0, 992.0), 26.0
    UVc = np.concatenate([[[CAPC[0], CAPC[1]]], np.stack([CAPC[0] + CAPR * np.cos(ang), CAPC[1] - CAPR * np.sin(ang)], 1)])
    UVc = np.stack([UVc[:, 0] / S, 1 - UVc[:, 1] / S], 1)
    Nc = np.tile([0, 0, -1.0], (n + 1, 1))
    Tc = fix_winding(Pc, Nc, [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)])
    parts.append((Pc, Nc, UVc, Tc))
    P, N, UV, T = merge_parts(parts)
    print("palo:", len(T), "tris", len(P), "verts")
    # ------------------------------------------------------------ painting in the unwrapped space (theta, z)
    UH, UW = int(SH), int(SW) * 4
    zz = (np.arange(UW) + 0.5) / UW * L
    Z = np.broadcast_to(zz[None, :], (UH, UW)); TH = np.broadcast_to(((np.arange(UH) + 0.5) / UH * 2 * np.pi)[:, None], (UH, UW))
    def stretched(seed, fx, beta=1.6, lo=1, hi=None):
        a = fnoise(0, beta, seed, lo=lo, hi=hi, shape=(UH, UW // fx))
        return cv2.resize(a, (UW, UH), interpolation=cv2.INTER_CUBIC)
    g1 = stretched(1, 16, 1.4); g2 = stretched(2, 8, 1.0, lo=4); g3 = stretched(3, 2, 1.2, lo=8); nlow = stretched(4, 4, 2.2)
    fine = fnoise(0, 1.0, 5, lo=30, shape=(UH, UW))
    # wood
    bands = 0.5 + 0.5 * np.sin(TH * 3 + 14.0 * (nlow - 0.5) + Z * 9.0)
    wood = LIN(206, 166, 112) * (0.74 + 0.36 * g1)[:, :, None] * (0.90 + 0.16 * bands)[:, :, None]
    lines = sstep(0.60, 0.78, g2) * 0.55
    wood = wood * (1 - lines[:, :, None]) + LIN(126, 86, 48) * lines[:, :, None]
    hand = sstep(0.20, 0.30, Z) * sstep(0.56, 0.40, Z)                      # sweat polished grip zone
    wood = wood * (1 - 0.30 * hand * (0.5 + nlow))[:, :, None]
    # paint coverage
    wz = np.interp(zz, [0.0, 0.22, 0.25, 0.44, 0.52, 0.70, 0.78, 1.06, 1.11, 1.15], [0.2, 0.50, 0.63, 0.60, 0.30, 0.26, 0.50, 0.54, 0.72, 0.85])[None, :]
    cov = 0.55 * g3 + 0.45 * stretched(6, 4, 1.8, lo=2)
    cov = (cov - cov.mean()) / cov.std() * 0.17 + 0.5
    paint = sstep(wz - 0.035, wz + 0.035, cov)
    rng = np.random.default_rng(7)
    sc = np.zeros((UH, UW), np.float32)
    for _ in range(260):                                                    # long scratches along the stick
        x0 = rng.uniform(0.2, 1.14) / L * UW; y0 = rng.uniform(0, UH); ln = rng.uniform(40, 420); dy = rng.uniform(-10, 10)
        for oy in (-UH, 0, UH):
            cv2.line(sc, (int(x0), int(y0 + oy)), (int(x0 + ln), int(y0 + dy + oy)), float(rng.uniform(0.4, 1.0)), 1, cv2.LINE_AA)
    dents = np.zeros((UH, UW), np.float32)
    for _ in range(190):                                                    # cap hits: short crescents across the grain
        zc = rng.uniform(0.70, 1.12) if rng.uniform() < 0.85 else rng.uniform(0.25, 0.7)
        x0 = zc / L * UW; y0 = rng.uniform(0, UH); rr = rng.uniform(9, 24); a0 = rng.uniform(60, 120) + (180 if rng.uniform() < 0.5 else 0)
        for oy in (-UH, 0, UH):
            cv2.ellipse(dents, (int(x0), int(y0 + oy)), (int(rr * 0.55), int(rr)), 0, a0 - 50, a0 + 50, float(rng.uniform(0.5, 1.0)), 2, cv2.LINE_AA)
    dents = cv2.GaussianBlur(dents, (0, 0), 0.8)
    paint = np.clip(paint - sc * 0.9 - dents * 1.2, 0, 1).astype(np.float32)
    pcol = LIN(22, 104, 58) * (0.80 + 0.35 * nlow)[:, :, None] * (0.94 + 0.12 * fine)[:, :, None]
    faded = sstep(0.45, 0.75, g1) * 0.25
    pcol = pcol * (1 - faded[:, :, None]) + LIN(70, 140, 96) * faded[:, :, None]
    gx = cv2.Sobel(paint, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(paint, cv2.CV_32F, 0, 1, ksize=3)
    pedge = np.clip(np.hypot(gx, gy) * 0.6, 0, 1)
    C = wood * (1 - paint[:, :, None]) + pcol * paint[:, :, None]
    C = C * (1 - 0.35 * pedge * (1 - paint))[:, :, None]
    C = C * (1 - 0.5 * dents * (1 - paint))[:, :, None]
    grime = np.clip(sstep(0.5, 0.8, nlow) * 0.35 + sstep(1.10, 1.15, Z) * 0.3, 0, 0.6) * (0.5 + fine)
    C = C * (1 - grime[:, :, None]) + LIN(70, 56, 40) * grime[:, :, None] * 0.8
    rough = 0.74 - 0.30 * paint - 0.16 * hand * (1 - paint) + 0.25 * grime + 0.08 * (fine - 0.5)
    Hh = paint * 0.9 - lines * (1 - paint) * 0.5 - dents * 1.6 - sc * 0.4 + (fine - 0.5) * 0.08
    # tape (bottom 22 cm) and the built-up knob
    tape = (Z < 0.2198).astype(np.float32)
    pitch = np.where(Z < 0.027, 0.0042, 0.0118)
    ph_ = (Z - pitch * TH / (2 * np.pi)) / pitch
    fr = ph_ - np.floor(ph_)
    wr = stretched(8, 1, 1.4, lo=6)
    edge_t = np.exp(-(np.minimum(fr, 1 - fr) / 0.045) ** 2)
    tcol = LIN(20, 20, 22) * (0.8 + 0.6 * wr)[:, :, None]
    dust = np.clip(edge_t * 0.5 + sstep(0.62, 0.8, g3) * 0.35, 0, 0.7)
    tcol = tcol * (1 - dust[:, :, None]) + LIN(120, 108, 92) * dust[:, :, None] * 0.55
    C = C * (1 - tape[:, :, None]) + tcol * tape[:, :, None]
    rough = rough * (1 - tape) + (0.36 + 0.30 * dust + 0.10 * (wr - 0.5)) * tape
    Hh = Hh * (1 - tape) + (fr * 1.4 + (wr - 0.5) * 0.5) * tape
    nrm_u = None
    # ------------------------------------------------------------ atlas assembly
    base = np.zeros((S, S, 3), np.float32); ro = np.full((S, S), 0.7, np.float32); hh = np.zeros((S, S), np.float32)
    def put(dst, src, k):
        seg = src[:, k * int(SW):(k + 1) * int(SW)]
        l = src[:, max(k * int(SW) - 4, 0):k * int(SW)] if k > 0 else np.repeat(seg[:, :1], 4, 1)
        r = src[:, (k + 1) * int(SW):(k + 1) * int(SW) + 4] if k < 3 else np.repeat(seg[:, -1:], 4, 1)
        row = np.concatenate([l, seg, r], 1)
        row = np.concatenate([row[-4:], row, row[:4]], 0)
        dst[k * ROWH:(k + 1) * ROWH, :] = row
    for k in range(4):
        put(base, C, k); put(ro, rough, k); put(hh, Hh, k)
    # saw cut end: growth rings and saw marks
    yy, xx = np.mgrid[960:1024, 0:1024].astype(np.float32)
    dx, dy = xx - CAPC[0], yy - CAPC[1]
    rc = np.hypot(dx - 5, dy + 3)
    rings = 0.5 + 0.5 * np.sin(rc * 1.35 + 2.0 * fnoise(64, 2.0, 9, shape=(64, 1024)))
    saw = 0.5 + 0.5 * np.sin((dx * 0.42 + dy * 0.91) * 1.9)
    endc = LIN(176, 138, 92) * (0.72 + 0.22 * rings + 0.10 * saw)[:, :, None]
    endc = endc * (0.75 + 0.25 * fnoise(64, 1.5, 10, shape=(64, 1024)))[:, :, None]
    base[960:1024] = endc; ro[960:1024] = 0.86; hh[960:1024] = saw * 0.6 + rings * 0.3
    nrm = normal_from_height(hh, 1.3, wrap=False)
    orm = np.stack([np.ones_like(ro), np.clip(ro, 0.15, 1), np.zeros_like(ro)], -1)
    pb = os.path.join(PW, "palo_base.webp"); pn = os.path.join(PW, "palo_nrm.webp"); po = os.path.join(PW, "palo_orm.webp")
    save_webp(pb, srgb_oetf(np.clip(base, 0, 1)), 86); save_webp(pn, nrm, 80); save_webp(po, cv2.resize(orm, (512, 512), interpolation=cv2.INTER_AREA), 85)
    mat = dict(base=(1, 1, 1, 1), rough=1.0, metal=0.0, base_tex=pb, nrm_tex=pn, orm_tex=po, use_ao=False)
    return [dict(name="palo", P=P, N=N, T=T, UV=UV, mat=mat, mat_name="palo")], dict(
        notes="Cut broom handle, 1.15 m long, 24 mm thick, axis +Y. Origin at the saw-cut knob end (black electrical tape built up into a knob, tape spiral on the first 22 cm = grip); "
              "the rounded factory tip is at y = 1.15. Worn green enamel, bare wood on the grip (0.22-0.5 m) and on the hitting zone (0.72-1.12 m).",
        length=L, radius=R, grip=[0.0, 0.22], sweet_spot=[0.72, 1.12])


# ====================================================================================================
# BOTELLA  (returnable 222 ml stubby, amber glass, paper label "Guacamaya"; origin at the centre of the base)
# ====================================================================================================
def bottle_label(w, h):
    k = 3
    W, H = w * k, h * k
    im = Image.new("RGBA", (W, H), (244, 234, 200, 255)); d = ImageDraw.Draw(im)
    blue = (20, 44, 128, 255); yel = (248, 196, 28, 255); red = (196, 30, 34, 255)
    d.rectangle([0, 0, W, int(H * 0.17)], fill=blue); d.rectangle([0, int(H * 0.86), W, H], fill=blue)
    d.rectangle([0, int(H * 0.17), W, int(H * 0.195)], fill=yel); d.rectangle([0, int(H * 0.835), W, int(H * 0.86)], fill=yel)
    f = ImageFont.truetype(FONT["bold"], int(H * 0.085))
    d.text((W / 2, H * 0.088), "C E R V E Z A   ·   T I P O   P I L S E N", font=f, fill=(255, 255, 255, 255), anchor="mm")
    d.text((W / 2, H * 0.928), "222 ml   ·   ENVASE RETORNABLE   ·   4,5° G.L.", font=ImageFont.truetype(FONT["bold"], int(H * 0.07)), fill=(255, 255, 255, 255), anchor="mm")
    cx, cy, rr = W * 0.5, H * 0.335, H * 0.20
    d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=yel, outline=blue, width=int(H * 0.016))
    paste_alpha(im, macaw_alpha(512), (cx - rr * 0.78, cy - rr * 0.86, rr * 1.64, rr * 1.64), (20, 44, 128))
    d = ImageDraw.Draw(im)
    fw = ImageFont.truetype(FONT["blackit"], int(H * 0.215))
    d.text((W * 0.5, H * 0.635), "Guacamaya", font=fw, fill=blue, anchor="mm")
    d.rectangle([W * 0.36, H * 0.735, W * 0.64, H * 0.746], fill=red)
    d.text((W * 0.5, H * 0.79), "LA  DEL  CALLEJÓN", font=ImageFont.truetype(FONT["bold"], int(H * 0.058)), fill=red, anchor="mm")
    fs = ImageFont.truetype(FONT["bold"], int(H * 0.052))
    for i, t in enumerate(["HECHO EN", "VENEZUELA", "", "CONSÉRVESE", "BIEN FRÍA"]):
        d.text((W * 0.16, H * (0.36 + 0.075 * i)), t, font=fs, fill=blue, anchor="mm")
    for i, t in enumerate(["CONTENIDO", "NETO", "222 ml", "", "LOTE 04-B"]):
        d.text((W * 0.84, H * (0.36 + 0.075 * i)), t, font=fs, fill=blue, anchor="mm")
    for xs in (0.27, 0.73):
        d.rectangle([W * xs - H * 0.006, H * 0.27, W * xs + H * 0.006, H * 0.78], fill=yel)
    return np.asarray(im.convert("RGB").resize((w, h), Image.LANCZOS), np.float32) / 255.0


def build_botella():
    S = 1024; n = 24
    RB = 0.0265
    prof = [(0.0, 0.0036), (0.0120, 0.0030), (0.0190, 0.0009), (0.0226, 0.0), (0.0252, 0.0022), (RB, 0.0075), (RB, 0.0820),
            (0.0262, 0.0880), (0.0246, 0.0975), (0.0213, 0.1075), (0.0174, 0.1165), (0.0146, 0.1245), (0.0130, 0.1325), (0.0126, 0.1395),
            (0.0133, 0.1410), (0.0136, 0.1440), (0.0128, 0.1456), (0.0131, 0.1470), (0.0132, 0.1490), (0.0124, 0.1500),
            (0.0098, 0.1500), (0.0094, 0.1465), (0.0094, 0.1180), (0.0, 0.1180)]
    prof = np.array(prof); nrm = prof_normals(prof)
    nrm[0] = (0, -1); nrm[-1] = (0, 1)
    i_body0, i_body1 = 5, 20
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(prof[i_body0:i_body1 + 1], axis=0), axis=1))])
    BY0, BY1 = 816.0, 4.0
    DC, DR = (100.0, 924.0), 90.0
    parts = []
    parts.append(lathe_strip(prof, nrm, list(range(0, i_body0 + 1)), n, lambda i, ang: (DC[0] + prof[i][0] / RB * DR * np.cos(ang), DC[1] - prof[i][0] / RB * DR * np.sin(ang)), S))
    parts.append(lathe_strip(prof, nrm, list(range(i_body0, i_body1 + 1)), n, lambda i, ang: (ang / (2 * np.pi) * S, BY0 + (BY1 - BY0) * arc[i - i_body0] / arc[-1]), S))
    parts.append(lathe_strip(prof, nrm, list(range(i_body1, len(prof))), n, lambda i, ang: (300 + ang / (2 * np.pi) * 80, 880.0 + 12 * (i - i_body1)), S))
    P, N, UV, T = merge_parts(parts)
    print("botella:", len(T), "tris", len(P), "verts")
    # ------------------------------------------------------------ painting
    base = np.zeros((S, S, 3), np.float32); rough = np.full((S, S), 0.10, np.float32)
    amber = LIN(58, 27, 8)
    nA = fnoise(S, 1.6, 21, lo=2, hi=40); nB = fnoise(S, 1.0, 22, lo=24)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    # arc length -> height of the outer profile for every row of the body rectangle
    sv = np.clip((yy - BY0) / (BY1 - BY0), 0, 1) * arc[-1]
    zrow = np.interp(sv, arc, prof[i_body0:i_body1 + 1, 1])
    rrow = np.interp(sv, arc, prof[i_body0:i_body1 + 1, 0])
    C = np.ones((S, S, 3), np.float32) * amber * (0.85 + 0.3 * nA)[:, :, None]
    thin = sstep(0.020, 0.012, rrow)                                        # the neck is thinner: lighter amber
    C = C * (1 + 0.6 * thin)[:, :, None]
    # scuff rings of a returnable bottle (shoulder and heel contact bands) + fine scratches
    scr = scratches(S, 500, 23, 8, 60)
    band = np.exp(-((zrow - 0.0828) / 0.0016) ** 2) + np.exp(-((zrow - 0.0090) / 0.0016) ** 2)
    scuff = np.clip(band * sstep(0.30, 0.75, nA + 0.25 * nB) * 0.55 + scr * 0.22 * sstep(0.004, 0.02, zrow) * sstep(0.12, 0.09, zrow), 0, 0.6)
    C = C * (1 - scuff[:, :, None]) + LIN(170, 150, 120) * scuff[:, :, None]
    rough = 0.06 + 0.06 * nB + 0.5 * scuff
    dust = sstep(0.60, 0.95, nA) * 0.10
    C = C * (1 - dust[:, :, None]) + LIN(150, 130, 100) * dust[:, :, None]
    rough = rough + 0.25 * dust
    # label
    ppm = (BY0 - BY1) / arc[-1]
    z0l, z1l = 0.0270, 0.0705
    lw, lh = int(0.70 * S), int((z1l - z0l) * ppm)
    lab = srgb_eotf(bottle_label(lw, lh))
    u = (((xx / S - 0.75 + 0.5) % 1.0) - 0.5) / 0.70 + 0.5                  # label centred on u = 0.75 (Blender -Y = glTF +Z)
    v = (z1l - zrow) / (z1l - z0l)
    lcol = sample(lab, u, v)
    la = ((u > 0) & (u < 1) & (v > 0) & (v < 1)).astype(np.float32)
    peel = sstep(0.80, 0.86, fnoise(S, 1.4, 24, lo=3, hi=60) + 0.34 * sstep(0.06, 0.0, np.minimum(np.minimum(u, 1 - u) * 6, np.minimum(v, 1 - v))))
    la = la * (1 - peel)
    stain = 1 - 0.18 * sstep(0.45, 0.8, nA) - 0.08 * scr
    C = C * (1 - la[:, :, None]) + lcol * stain[:, :, None] * la[:, :, None]
    rough = rough * (1 - la) + (0.62 + 0.1 * nB) * la
    body = yy < 832
    base = np.where(body[:, :, None], C, 0)
    ro = np.where(body, rough, 0.2)
    # base disc
    dx, dy = xx - DC[0], yy - DC[1]
    rd = np.hypot(dx, dy) / DR * RB
    disc = (yy >= 832) & (np.hypot(dx, dy) < DR + 6)
    ringw = np.exp(-((rd - 0.0226) / 0.0016) ** 2)
    dcol = amber * (0.8 + 0.3 * nA)[:, :, None]
    dcol = dcol * (1 - 0.7 * ringw[:, :, None]) + LIN(168, 150, 124) * 0.7 * ringw[:, :, None]
    base = np.where(disc[:, :, None], dcol, base); ro = np.where(disc, 0.12 + 0.6 * ringw, ro)
    # inside of the neck and the liquid surface
    ins = (yy >= 870) & (xx >= 290) & (xx < 392)
    base = np.where(ins[:, :, None], (amber * 0.35)[None, None, :], base); ro = np.where(ins, 0.2, ro)
    valid = body | disc | ins
    base = dilate(base, valid, None); ro = dilate(ro, valid, None)
    orm = np.stack([np.ones_like(ro), np.clip(ro, 0.04, 1), np.zeros_like(ro)], -1)
    pb = os.path.join(PW, "botella_base.webp"); po = os.path.join(PW, "botella_orm.webp")
    save_webp(pb, srgb_oetf(np.clip(base, 0, 1)), 92); save_webp(po, cv2.resize(orm, (512, 512), interpolation=cv2.INTER_AREA), 88)
    mat = dict(base=(1, 1, 1, 1), rough=1.0, metal=0.0, base_tex=pb, orm_tex=po, use_ao=False)
    return [dict(name="botella", P=P, N=N, T=T, UV=UV, mat=mat, mat_name="botella")], dict(
        notes="Returnable 222 ml stubby beer bottle, open, amber glass authored as an opaque dark amber dielectric (roughness about 0.1; no transmission, "
              "raise envMapIntensity or swap in a transmissive material if wanted), paper label of the invented brand Guacamaya centred on +Z (label_dir). "
              "Origin at the centre of the base, axis +Y. Fits the cells of gavera.glb.",
        diameter=2 * RB, height=0.150, label_dir=[0.0, 0.0, 1.0])


# ====================================================================================================
BUILDERS = dict(gavera=build_gavera, chapa=build_chapa, palo=build_palo, botella=build_botella)


def main():
    which = sys.argv[1:] or list(BUILDERS)
    pj_path = os.path.join(OUT_PROPS, "props.json")
    PJ = load_json(pj_path) if os.path.exists(pj_path) else dict(units="meters", up="+Y", props={})
    for name in which:
        meshes, extra = BUILDERS[name]()
        fn = f"{name}.glb"
        size, stats = write_glb(os.path.join(OUT_PROPS, fn), meshes)
        allb = np.array([s["bbox"] for s in stats.values()])
        e = dict(file=fn, bytes=size, nodes=list(stats.keys()), tris={k: v["tris"] for k, v in stats.items()},
                 bbox=dict(min=[float(x) for x in allb[:, 0].min(0)], max=[float(x) for x in allb[:, 1].max(0)]))
        e.update(extra)
        PJ["props"][name] = e
        print(f"{fn}: {size} bytes", stats)
    tmp = pj_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(PJ, f, indent=1)
    os.replace(tmp, pj_path)


if __name__ == "__main__":
    main()
