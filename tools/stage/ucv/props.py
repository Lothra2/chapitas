"""Street furniture and small things of the UCV stage."""
import cfg
from cfg import *
import math
import numpy as np
import arboles
import matlib
import kit as K
from kit import M

KIOSCO = dict(x=3.3, d=-12.0, r=1.75, h=2.75, a_mid=math.radians(100.0), half=math.radians(34.0))


def bench_wall(mb, x_wall, d0, d1, side, lm):
    """Concrete bench that cantilevers from a wall: seat 0.385 above the sidewalk. side = +1 if the wall is at +x."""
    top = CURB_H + 0.385
    xa, xb = (x_wall - 0.42, x_wall) if side > 0 else (x_wall, x_wall + 0.42)
    M(mb, "concreto", lm=lm, dens=1.4, col=(1.0, 0.99, 0.96))
    K.slab(mb, (xa, d0, top - 0.09), (xb, d1, top))
    for dd in (d0 + 0.22, d1 - 0.22 - 0.12):
        xs = (xb - 0.30, xb) if side > 0 else (xa, xa + 0.30)
        K.slab(mb, (xs[0], dd, CURB_H), (xs[1], dd + 0.12, top - 0.09), faces="xXyY")


def bench_free(mb, x, d, length, along_d, h0, lm):
    """Free standing concrete bench: a slab on two blades."""
    top = h0 + 0.44
    hx, hd = (0.23, length / 2) if along_d else (length / 2, 0.23)
    M(mb, "concreto", lm=lm, dens=0.9, col=(1.0, 0.99, 0.96))
    K.slab(mb, (x - hx, d - hd, top - 0.09), (x + hx, d + hd, top))
    for s in (-1, 1):
        if along_d:
            K.slab(mb, (x - 0.17, d + s * (hd - 0.3) - 0.05, h0), (x + 0.17, d + s * (hd - 0.3) + 0.05, top - 0.09), faces="xXyY")
        else:
            K.slab(mb, (x + s * (hx - 0.3) - 0.05, d - 0.17, h0), (x + s * (hx - 0.3) + 0.05, d + 0.17, top - 0.09), faces="xXyY")


def school_chair(mb, x, d, yaw, lm):
    """Blue school chair with a writing arm; seat 0.385 above the sidewalk."""
    F = K.trans(x, d, CURB_H) @ K.rot_z(yaw)
    with K.xf(mb, F):
        M(mb, "metal_pintado", lm=lm, dens=1.5, col=(0.05, 0.16, 0.42))
        K.slab(mb, (-0.20, -0.20, 0.36), (0.20, 0.20, 0.385))                 # seat (the person faces +x of this frame)
        K.slab(mb, (-0.235, -0.19, 0.50), (-0.21, 0.19, 0.80))                # back
        mb.set(col=(0.30, 0.31, 0.32))
        for sx, sd in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            top = 0.80 if sx < 0 else 0.36
            K.beam(mb, (sx * 0.20, sd * 0.19, 0.0), (sx * 0.19, sd * 0.185, top), 0.022, 0.022)
        K.beam(mb, (0.19, -0.185, 0.36), (0.19, -0.185, 0.62), 0.022, 0.022)
        mb.set(col=(0.42, 0.26, 0.12))
        K.slab(mb, (-0.08, -0.31, 0.62), (0.26, -0.10, 0.64))                 # writing arm


def crate(mb, x, d, g, yaw, col, size=(0.42, 0.31, 0.27)):
    """An empty plastic crate (seen from a few metres: a coloured box, open and dark on top, with two hand holes)."""
    w, l, h = size
    with K.xf(mb, K.trans(x, d, g) @ K.rot_z(yaw)):
        mb.box((-w / 2, -l / 2, 0.0), (w / 2, l / 2, h), faces="xXyY", one_chart=True, col=col)
        mb.box((-w / 2, -l / 2, 0.0), (w / 2, l / 2, h), faces="Z", col=(0.02, 0.02, 0.02))
        for sy in (-1, 1):
            K.fquad(mb, (-0.07, sy * (l / 2 + 0.002), h - 0.085), (0.07, sy * (l / 2 + 0.002), h - 0.085), (0.07, sy * (l / 2 + 0.002), h - 0.045),
                    (-0.07, sy * (l / 2 + 0.002), h - 0.045), (0, sy, 0), col=(0.02, 0.02, 0.02))


def casco(mb, p, yaw, col, node="mobiliario", lm=0):
    """A hard hat, the uniform of the career: shell with its ridge, brim longer in front."""
    with K.xf(mb, K.trans(*p) @ K.rot_z(yaw)):
        M(mb, "metal_pintado", node=node, lm=lm, nolm=False, dens=1.6, col=col)
        an = np.linspace(0, 2 * math.pi, 21)
        Q = np.zeros((6, 21, 3))
        for i, (k, h) in enumerate(((1.30, 0.004), (1.0, 0.016), (0.97, 0.055), (0.80, 0.105), (0.45, 0.138), (0.0, 0.147))):
            rx = 0.135 * k * (1.0 + (0.16 if i == 0 else 0.0) * np.maximum(0, np.cos(an))); ry = 0.108 * k
            Q[i, :, 0] = rx * np.cos(an); Q[i, :, 1] = ry * np.sin(an); Q[i, :, 2] = h + (0.010 * np.exp(-(np.sin(an) / 0.18) ** 2) if 2 <= i <= 4 else 0)
        K.patch(mb, Q)


def morral(mb, p, yaw, col, lm, cae=0.0):
    """A student's backpack standing on its base: rounded body, front pocket, straps."""
    with K.xf(mb, K.trans(*p) @ K.rot_z(yaw) @ K.rot_y(cae)):
        M(mb, "tela", node="mobiliario", lm=lm, nolm=False, dens=1.4, col=col)
        hs = np.array([0.0, 0.03, 0.12, 0.25, 0.36, 0.42, 0.44]); k = np.array([0.80, 0.98, 1.0, 0.97, 0.84, 0.55, 0.0])
        an = np.linspace(0, 2 * math.pi, 15)
        se = lambda c, e: np.sign(c) * np.abs(c) ** e
        Q = np.zeros((7, 15, 3))
        for i in range(7):
            Q[i, :, 0] = 0.095 * k[i] * se(np.cos(an), 0.6); Q[i, :, 1] = 0.155 * k[i] * se(np.sin(an), 0.6); Q[i, :, 2] = hs[i]
        K.patch(mb, Q)
        mb.set(col=tuple(np.array(col) * 0.72))
        for i in range(7):
            Q[i, :, 0] = 0.085 + 0.045 * k[i] * se(np.cos(an), 0.6); Q[i, :, 1] = 0.115 * k[i] * se(np.sin(an), 0.6); Q[i, :, 2] = 0.03 + hs[i] * 0.52
        K.patch(mb, Q)
        mb.set(col=(0.05, 0.05, 0.055))
        for sd in (-1, 1):
            mb.tube([(-0.09, sd * 0.07, 0.40), (-0.135, sd * 0.08, 0.30), (-0.13, sd * 0.10, 0.12), (-0.09, sd * 0.12, 0.05)], 0.011, n=4)
        mb.tube([(0.0, -0.03, 0.43), (0.0, -0.025, 0.475), (0.0, 0.025, 0.475), (0.0, 0.03, 0.43)], 0.008, n=4)


BANQUITO = 1.13                                                             # from the middle of the table to its stools: the knees of who sits stay out


def mesa(mb, meta, x, d, g, lm=1):
    """The concrete table of every plaza of the campus with its four stools, and the domino game that never ends."""
    M(mb, "concreto", node="mobiliario", lm=lm, nolm=False, dens=0.8, col=(1.0, 0.99, 0.96))
    K.lathe(mb, (x, d, g), [(0.24, 0.0), (0.16, 0.06), (0.11, 0.35), (0.16, 0.66), (0.20, 0.68)], n=12)
    K.lathe(mb, (x, d, g), [(0.0, 0.68), (0.50, 0.68), (0.52, 0.695), (0.52, 0.745), (0.50, 0.76), (0.0, 0.76)], n=20)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        sx, sd = x + BANQUITO * math.cos(a), d + BANQUITO * math.sin(a)
        K.lathe(mb, (sx, sd, g), [(0.17, 0.0), (0.13, 0.05), (0.13, 0.30), (0.19, 0.36), (0.19, 0.42), (0.0, 0.42)], n=12)
        meta.box((sx - 0.17, sd - 0.17, 0.0), (sx + 0.17, sd + 0.17, g + 0.42), "prop", "banquito")
    meta.box((x - 0.46, d - 0.46, 0.0), (x + 0.46, d + 0.46, g + 0.76), "prop", "mesa")
    rs = np.random.RandomState(6)
    M(mb, "metal_pintado", dens=1.0, col=(0.86, 0.84, 0.76))
    px, pd, a = x - 0.20, d - 0.06, 0.0
    for k in range(9):
        with K.xf(mb, K.trans(px, pd, g + 0.76) @ K.rot_z(a)):
            K.slab(mb, (0.0, -0.012, 0.0), (0.048, 0.012, 0.009), faces="xXyYZ")
        px += 0.050 * math.cos(a); pd += 0.050 * math.sin(a)
        if k in (4, 6):
            a += math.pi / 2


def kiosk(mb, meta):
    """Cafetin El Barril: a kiosk in the shape of an oil drum under a thin concrete parasol.  The serving window looks
    north-north-west, at the street: it is what the pitcher sees behind the batter."""
    k = KIOSCO
    N = "kiosco"
    c = (k["x"], k["d"], PLAZA_H)
    r, h = k["r"], k["h"]
    a_mid, half = k["a_mid"], k["half"]
    mb.set(node=N, lm=1)
    M(mb, "metal_pintado", dens=0.6, col=(0.80, 0.26, 0.03))
    hoops = [0.0, 0.06, 0.10, 0.90, 0.94, 0.98, 1.78, 1.82, 1.86, h - 0.10, h - 0.06, h]
    rr = [r, r + 0.03, r, r, r + 0.035, r, r, r + 0.035, r, r, r + 0.03, r]

    def info(chart, prof, a0):
        prof = np.asarray(prof, float)
        seg = np.concatenate([[0], np.cumsum(np.hypot(np.diff(prof[:, 0]), np.diff(prof[:, 1])))])
        return dict(chart=chart, a0=a0, rmax=float(prof[:, 0].max()), ph=prof[:, 1].tolist(), pt=seg.tolist())

    prof = list(zip(rr, hoops))
    NAR, ARO = (0.80, 0.26, 0.03), (0.42, 0.13, 0.03)
    cols = [ARO if abs(q - r) > 1e-6 else NAR for q in rr]
    cols[0] = (0.36, 0.14, 0.05); cols[-1] = ARO
    ch = K.lathe(mb, c, prof, n=28, a0=a_mid + half, a1=a_mid - half + 2 * math.pi, cols=cols)
    A = dict(c=c, r=r, h=h, a_mid=a_mid, half=half, drum=info(ch, prof, a_mid + half))
    # around the opening: sill wall below, lintel band above
    prof = [(r, 0.0), (r + 0.03, 0.06), (r, 0.10), (r, 0.90), (r + 0.035, 0.94), (r, 0.98), (r, 1.05)]
    ch = K.lathe(mb, c, prof, n=8, a0=a_mid - half, a1=a_mid + half)
    A["sill"] = info(ch, prof, a_mid - half)
    prof = [(r, 2.10), (r, h - 0.10), (r + 0.03, h - 0.06), (r, h)]
    ch = K.lathe(mb, c, prof, n=8, a0=a_mid - half, a1=a_mid + half)
    A["lintel"] = info(ch, prof, a_mid - half)
    # the hatch: dark back, jambs and soffit, so nobody sees through the drum
    M(mb, "interior", col=(1, 1, 1))
    ri = r - 0.5
    K.lathe(mb, c, [(ri, 1.05), (ri, 2.10)], n=8, a0=a_mid - half, a1=a_mid + half)
    K.lathe(mb, c, [(ri, 2.10), (r, 2.10)], n=8, a0=a_mid - half, a1=a_mid + half)
    for a, sgn in ((a_mid - half, 1), (a_mid + half, -1)):
        e = np.array([math.cos(a), math.sin(a), 0.0]); t = np.array([-math.sin(a), math.cos(a), 0.0]) * sgn
        o = np.array(c, float)
        K.fquad(mb, o + e * ri + [0, 0, 1.05], o + e * r + [0, 0, 1.05], o + e * r + [0, 0, 2.10], o + e * ri + [0, 0, 2.10], t)
    # shelves at the back with what is for sale (a few coloured blocks, enough from the street)
    M(mb, "metal_pintado", dens=0.3, col=(1, 1, 1))
    rs = np.random.RandomState(5)
    for hz in (1.42, 1.74):
        for kk in range(7):
            a = a_mid - half * 0.78 + kk * half * 1.56 / 6 + rs.uniform(-0.02, 0.02)
            if rs.rand() < 0.2:
                continue
            col = [(0.75, 0.50, 0.05), (0.55, 0.06, 0.04), (0.85, 0.83, 0.76), (0.10, 0.28, 0.12), (0.30, 0.16, 0.07)][rs.randint(5)]
            e = np.array([math.cos(a), math.sin(a), 0.0]); t = np.array([-math.sin(a), math.cos(a), 0.0])
            w_, h_ = rs.uniform(0.07, 0.11), rs.uniform(0.14, 0.24)
            o = np.array(c, float) + e * (ri + 0.012) + [0, 0, hz]
            K.fquad(mb, o - t * w_, o + t * w_, o + t * w_ + [0, 0, h_], o - t * w_ + [0, 0, h_], e, col=col)
    M(mb, "concreto", dens=0.6, col=(0.98, 0.97, 0.94))
    K.lathe(mb, c, [(ri, 1.02), (r + 0.22, 1.02), (r + 0.22, 1.08), (ri, 1.08)], n=8, a0=a_mid - half - 0.05, a1=a_mid + half + 0.05)   # counter
    # parasol: thin disc on top, rising toward the rim
    K.lathe(mb, c, [(0.0, h), (r + 1.25, h + 0.38), (r + 1.25, h + 0.44), (0.0, h + 0.10)], n=28)
    # empty crates stacked beside it
    M(mb, "metal_pintado", dens=0.8, col=(1, 1, 1))
    for (x, d, n, yaw, cols) in ((k["x"] - 2.20, k["d"] + 0.45, 3, 0.2, ((0.70, 0.46, 0.04), (0.70, 0.46, 0.04), (0.50, 0.05, 0.04))),
                                 (k["x"] - 2.32, k["d"] - 0.10, 2, -0.15, ((0.05, 0.14, 0.42), (0.70, 0.46, 0.04)))):
        for i in range(n):
            crate(mb, x + 0.012 * i, d, PLAZA_H + 0.272 * i, yaw + 0.07 * (i % 2), cols[i])
        meta.box((x - 0.3, d - 0.3, 0.0), (x + 0.3, d + 0.3, PLAZA_H + 0.272 * n), "prop", "gaveras")
    meta.box((k["x"] - r, k["d"] - r, 0.0), (k["x"] + r, k["d"] + r, PLAZA_H + h), "wall", "kiosco")
    meta.roof((k["x"] - r - 1.2, k["d"] - r - 1.2, PLAZA_H + h), (k["x"] + r + 1.2, k["d"] + r + 1.2, PLAZA_H + h + 0.45), "kiosco", "shell")
    meta.mark("kiosco", (k["x"], k["d"], PLAZA_H), r=r, text="CAFETÍN EL BARRIL")
    meta.anchors["kiosco"] = A


def build(mb, meta, holes, detail=1):
    N = "mobiliario"
    mb.set(node=N)
    spots = meta.spots
    # seats under the spots where people sit
    x, d, _ = spots[1]
    bench_wall(mb, -FACADE, d - 0.95, d + 0.85, -1, lm_for(d))                    # it ends where the cooler of that sidewalk stands, the radio at that end
    x, d, _ = spots[6]
    bench_wall(mb, FACADE, d - 0.70, d + 0.52, 1, lm_for(d))                      # between the column and the cooler
    x, d, _ = spots[8]
    f = meta.landmarks["spot_8"]["facing"]
    dirx, dird = math.sin(f), -math.cos(f)
    school_chair(mb, x - 0.232 * dirx, d - 0.232 * dird, math.atan2(dird, dirx), lm_for(d))
    # plaza benches
    for bx, bd, L, along in ((-2.6, -9.3, 2.2, False), (-0.7, -13.2, 2.2, True), (-6.4, -15.2, 2.2, True), (11.6, -12.0, 2.2, True)):
        mb.set(node=N)
        bench_free(mb, bx, bd, L, along, PLAZA_H, 1)
    # ---- what students leave around: hard hats, backpacks, a game of dominoes
    mb.set(node=N)
    mesa(mb, meta, -6.4, -9.9, PLAZA_H)
    casco(mb, (-3.74, -0.98, CURB_H + 0.385), 0.4, (0.84, 0.56, 0.03), lm=lm_for(0.0))
    morral(mb, (-4.02, 2.62, 0.62), 0.12, (0.035, 0.075, 0.21), lm_for(2.6), cae=-0.10)
    morral(mb, (3.72, 4.62, CURB_H), math.pi - 0.2, (0.30, 0.045, 0.035), lm_for(4.6), cae=-0.16)
    morral(mb, (-10.5 + 1.12, -10.05, PLAZA_H + arboles.BORDE), 0.4, (0.10, 0.14, 0.07), 1)
    morral(mb, (-5.45, -8.75, PLAZA_H), 1.9, (0.05, 0.055, 0.065), 1)
    kiosk(mb, meta)
