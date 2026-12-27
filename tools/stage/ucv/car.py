"""The parked car of the UCV stage (tag `car`): a generic boxy two door hatchback of the eighties, sun-faded red.

No badges and no real model.  Car frame: x = right, y = forward, z = up, origin on the ground under the middle.
Paint panels are lightmapped smooth patches; glass, trim, lights and wheels are not (they are lit like moving things).
"""
import cfg
import os
from cfg import *
import math
import numpy as np
import kit as K
from kit import M

RED = np.array([0.46, 0.055, 0.035])
DUST = np.array([0.30, 0.25, 0.19])
BLACK = (0.022, 0.022, 0.024)
PLASTIC = (0.05, 0.05, 0.055)
BELT_F, BELT_R = 0.93, 0.96
Y_COWL, Y_WS, Y_RR, Y_HB, Y_F, Y_B = 0.88, 0.22, -1.30, -1.74, 1.88, -1.88
ROOF_W, ROOF_Z = 0.60, 1.405
AX_F, AX_R, Z_AX, R_ARCH, R_TYRE = 1.22, -1.14, 0.285, 0.345, 0.285


def z_top(y):
    """Upper outline of the body seen from the side."""
    return float(np.interp(y, [-1.93, Y_B, Y_HB, Y_RR, -0.6, Y_WS, Y_COWL, 1.5, Y_F, 1.93], [0.80, 0.86, 0.965, 1.41, 1.44, 1.40, 0.945, 0.88, 0.815, 0.80]))


def belt(y):
    return float(np.interp(y, [Y_HB, Y_COWL], [BELT_R, BELT_F]))


def side_top(y):
    """Top edge of the painted flank: the shoulder of the bonnet in front, the belt line along the cabin, the tail behind."""
    if y >= Y_COWL:
        return z_top(y) - 0.022
    if y <= Y_HB:
        return z_top(y) - 0.018
    return belt(y)


def plan(y):
    """Narrowing of the body toward the nose and the tail (1 along the cabin)."""
    k = 1.0
    if y > 1.35:
        k -= 0.085 * ((y - 1.35) / (Y_F - 1.35)) ** 2
    if y < -1.25:
        k -= 0.07 * ((-1.25 - y) / (-1.25 - Y_B)) ** 2
    return k


def wx(y, z):
    """Half width of the body at station y and height z (flank below the belt, glasshouse above)."""
    lo = float(np.interp(z, [0.19, 0.36, 0.55, 0.76, 0.95], [0.762, 0.79, 0.80, 0.796, 0.776])) * plan(y)
    b = belt(min(max(y, Y_HB), Y_COWL))
    if z <= b:
        return lo
    t = min(1.0, (z - b) / (ROOF_Z - b))
    return 0.776 * plan(y) * (1 - t) + ROOF_W * t


def z_bot(y):
    zb = 0.20
    for ya in (AX_F, AX_R):
        if abs(y - ya) <= R_ARCH + 1e-6:
            zb = max(zb, Z_AX + math.sqrt(max(0.0, R_ARCH ** 2 - (y - ya) ** 2)))
    return zb


def paint(z, k=1.0):
    """Faded red: dustier near the road, a little chalky on the surfaces that face the sky."""
    z = np.asarray(z, float)
    t = np.clip((0.55 - z) / 0.35, 0, 1)[..., None]
    return (RED * k) * (1 - 0.45 * t) + DUST * 0.22 * t


def build(mb, meta):
    C = CAR
    L, W, H = C["length"], C["width"], C["height"]
    F = K.trans(C["x"], C["d"], 0.0) @ K.rot_z(math.pi)                    # the nose looks toward the plate (-d)
    ctr = np.array([0.0, 0.0, 0.7])
    with K.xf(mb, F):
        hw = lambda v: np.asarray(v, float)                                # winding hints are given in the car frame
        # ================================================================ paint
        M(mb, "carro_pintura", node="carro", lm=lm_for(C["d"]), nolm=False, dens=1.6, col=(1, 1, 1))
        ys = sorted(set([Y_B, -1.74, -1.6, Y_RR, -0.95, -0.7, -0.42, -0.1, 0.22, 0.55, 0.88, 1.6, 1.75, Y_F]
                        + [round(a + R_ARCH * math.cos(t), 4) for a in (AX_F, AX_R) for t in np.linspace(0, math.pi, 9)]
                        + [round(a + sg * (R_ARCH + 0.004), 4) for a in (AX_F, AX_R) for sg in (-1, 1)]))
        ts = [0.0, 0.2, 0.45, 0.72, 0.93, 1.0]                             # the narrow last row rounds the shoulder
        for sx in (1, -1):
            P = np.zeros((len(ts), len(ys), 3))
            for j, y in enumerate(ys):
                z0, z1 = z_bot(y), side_top(y)
                for i, t in enumerate(ts):
                    z = z0 + (z1 - z0) * t
                    P[i, j] = (sx * wx(y, z), y, z)
            K.patch(mb, P, hint=hw((sx, 0, 0)), col=paint(P[..., 2]))
        # bonnet
        yb = [Y_COWL, 1.2, 1.5, 1.72, Y_F]
        xf_ = np.array([-1, -0.9, -0.55, 0, 0.55, 0.9, 1.0])               # narrow outer columns: rounded edges once the normals are welded
        NF = len(xf_)
        P = np.zeros((len(yb), NF, 3))
        for i, y in enumerate(yb):
            for j, f in enumerate(xf_):
                P[i, j] = (f * wx(y, side_top(y)), y, z_top(y) - 0.022 * f * f)
        K.patch(mb, P, hint=(0, 0, 1), col=paint(P[..., 2], 1.12))
        # nose and tail panels (they bow a little in plan)
        for ye, sgn in ((Y_F, 1), (Y_B, -1)):
            zt = side_top(ye)
            zr = [0.20 + (zt - 0.20) * t for t in ts]                      # the rows of the flank: the corners share their points
            P = np.zeros((len(zr), NF, 3))
            for i, z in enumerate(zr):
                for j, f in enumerate(xf_):
                    P[i, j] = (f * wx(ye, z), ye + sgn * 0.05 * (1 - f * f), z)
            K.patch(mb, P, hint=hw((0, sgn, 0)), col=paint(P[..., 2]))
            # the cap between the panel and the bonnet / hatch edge
            P = np.zeros((2, NF, 3))
            for j, f in enumerate(xf_):
                P[0, j] = (f * wx(ye, zt), ye + sgn * 0.05 * (1 - f * f), zt)
                P[1, j] = (f * wx(ye, zt), ye, z_top(ye) - 0.022 * f * f if sgn > 0 else z_top(ye) - 0.018)
            K.patch(mb, P, hint=(0, 0, 1), col=paint(P[..., 2], 1.1))
        # roof
        yr = [Y_WS, -0.1, -0.42, -0.6, -1.0, Y_RR]
        P = np.zeros((len(yr), NF, 3))
        for i, y in enumerate(yr):
            for j, f in enumerate(xf_):
                P[i, j] = (f * wx(y, z_top(y) - 0.035), y, z_top(y) - 0.035 * f * f)
        K.patch(mb, P, hint=(0, 0, 1), col=paint(P[..., 2], 1.15))
        # tail panel under the rear window (hatch)
        P = np.zeros((2, NF, 3))
        for j, f in enumerate(xf_):
            P[0, j] = (f * wx(Y_B, side_top(Y_B)), Y_B, z_top(Y_B) - 0.018)
            P[1, j] = (f * wx(Y_HB, BELT_R), Y_HB, BELT_R)
        K.patch(mb, P, hint=(0, -0.5, 1), col=paint(P[..., 2], 1.08))
        # glasshouse flanks (pillars and roof rails; the windows sit on them)
        yg = [Y_COWL, 0.55, Y_WS, -0.1, -0.42, -0.6, -1.0, Y_RR, -1.52, Y_HB]
        for sx in (1, -1):
            P = np.zeros((2, len(yg), 3))
            for j, y in enumerate(yg):
                b = belt(y)
                zt = min(ROOF_Z, max(b, z_top(y) - 0.035))
                P[0, j] = (sx * wx(y, b), y, b)
                P[1, j] = (sx * wx(y, zt), y, zt)
            K.patch(mb, P, hint=hw((sx, 0, 0.3)), col=paint(P[..., 2], 1.0))
        # ================================================================ glass (dark, mirror like; no lightmap)
        M(mb, "vidrio", node="carro", nolm=True, col=(1, 1, 1))
        e = 0.004

        def gl(pts, hint):
            K.face(mb, pts, hint, chart=None)

        for sx in (1, -1):
            def S(y, z):
                return (sx * (wx(y, z) + e), y, z)
            gl([S(0.76, belt(0.76) + 0.025), S(-0.40, belt(-0.4) + 0.025), S(-0.40, 1.365), S(0.27, 1.335)], hw((sx, 0, 0)))          # door
            gl([S(-0.50, belt(-0.5) + 0.025), S(-1.50, belt(-1.5) + 0.03), S(-1.20, 1.335), S(-0.50, 1.365)], hw((sx, 0, 0)))        # quarter light
        # windscreen and rear window (between the pillars)
        for (ya, za, yb_, zb_, hint) in ((Y_COWL, BELT_F + 0.012, Y_WS, z_top(Y_WS) - 0.035, (0, 1, 1)), (Y_HB, BELT_R + 0.008, Y_RR, z_top(Y_RR) - 0.035, (0, -1, 1))):
            xa, xb = wx(ya, za) - 0.055, ROOF_W - 0.05
            xg = np.array([-1, -0.62, 0, 0.62, 1.0])
            P = np.zeros((2, 5, 3))
            for j, f in enumerate(xg):
                bow = 0.03 * (1 - f * f) * (1 if hint[1] > 0 else -1)
                P[0, j] = (f * xa, ya + bow, za + 0.012 * (1 - f * f))
                P[1, j] = (f * xb, yb_ + bow * 0.5, zb_ + 0.035 * (1 - f * f))
            K.patch(mb, P, hint=hw(hint), chart=None)
        # ================================================================ trim, lights, wheels (vertex colours)
        M(mb, "carro_detalle", node="carro", nolm=True, col=(1, 1, 1))

        def strip(P, hint, col):
            K.patch(mb, np.asarray(P, float), hint=hint, col=col, chart=None)

        # screen pillars (paint) between the screens and the flanks
        for (ya, za, yb_, zb_, hint) in ((Y_COWL, BELT_F + 0.012, Y_WS, z_top(Y_WS) - 0.035, (0, 1, 1)), (Y_HB, BELT_R + 0.008, Y_RR, z_top(Y_RR) - 0.035, (0, -1, 1))):
            for sx in (1, -1):
                xa, xb = wx(ya, za) - 0.055, ROOF_W - 0.05
                P = [[(sx * xa, ya, za), (sx * wx(ya, za), ya, za)], [(sx * xb, yb_, zb_), (sx * wx(yb_, ROOF_Z), yb_, zb_)]]
                strip(P, hw((sx * 0.5, hint[1], 1)), paint(np.array([[1.0, 1.0], [1.3, 1.3]])))
        # bumpers: a black band that wraps the corners
        for ye, sgn in ((Y_F, 1), (Y_B, -1)):
            pts = []
            for f in np.linspace(-1, 1, 9):
                pts.append((f * (wx(ye, 0.4) + 0.012), ye + sgn * (0.05 * (1 - f * f) + 0.055)))
            pts = [(-(wx(ye, 0.4) + 0.012), ye - sgn * 0.26)] + pts + [((wx(ye, 0.4) + 0.012), ye - sgn * 0.26)]
            for (z0, z1, kind) in ((0.30, 0.50, "face"), (0.50, 0.50, "top")):
                P = np.zeros((2, len(pts), 3))
                for j, (x, y) in enumerate(pts):
                    if kind == "face":
                        P[0, j] = (x, y, z0); P[1, j] = (x, y, z1)
                    else:
                        cx = x * 0.955; cy = y - sgn * 0.05 if 0 < j < len(pts) - 1 else y
                        P[0, j] = (x, y, z1); P[1, j] = (cx, cy, z1 + 0.012)
                strip(P, hw((0, sgn, 0.2)) if kind == "face" else (0, 0, 1), PLASTIC)
        # black rubbing strip along the flanks and the sills
        for sx in (1, -1):
            for (ya, yb_) in ((AX_R + R_ARCH + 0.03, AX_F - R_ARCH - 0.03),):
                P = [[(sx * (wx(y, 0.50) + 0.008), y, 0.50) for y in (ya, yb_)], [(sx * (wx(y, 0.56) + 0.008), y, 0.56) for y in (ya, yb_)]]
                strip(P, hw((sx, 0, 0)), PLASTIC)
            # door shut lines and handle
            for y in (0.80, -0.44):
                P = [[(sx * (wx(y, z) + 0.003), y - 0.006, z) for z in (0.24, 0.6, belt(y))], [(sx * (wx(y, z) + 0.003), y + 0.006, z) for z in (0.24, 0.6, belt(y))]]
                strip(np.transpose(np.array(P), (1, 0, 2)), hw((sx, 0, 0)), (0.05, 0.012, 0.01))
            P = [[(sx * (wx(-0.3, 0.80) + 0.012), y, 0.80) for y in (-0.36, -0.22)], [(sx * (wx(-0.3, 0.83) + 0.012), y, 0.835) for y in (-0.36, -0.22)]]
            strip(P, hw((sx, 0, 0)), BLACK)
            # door mirror
            K.obox(mb, (sx * 0.80 - (0.0 if sx > 0 else 0.10), 0.62, 0.95), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.10, 0.05, 0.085), col=BLACK)
            # wheel arch liners: the dark hollow behind each wheel
            for ya in (AX_F, AX_R):
                an = np.linspace(0, math.pi, 9)
                P = np.zeros((2, len(an), 3))
                for j, a in enumerate(an):
                    y = ya + (R_ARCH + 0.004) * math.cos(a); z = Z_AX + (R_ARCH + 0.004) * math.sin(a)
                    P[0, j] = (sx * (wx(y, max(z, 0.2)) - 0.004), y, z); P[1, j] = (sx * 0.46, y, z)
                strip(P, (0, 0, -1), (0.012, 0.012, 0.012))
                P = [[(sx * 0.46, ya - R_ARCH, 0.16), (sx * 0.46, ya + R_ARCH, 0.16)], [(sx * 0.46, ya - R_ARCH, Z_AX + R_ARCH), (sx * 0.46, ya + R_ARCH, Z_AX + R_ARCH)]]
                strip(P, hw((sx, 0, 0)), (0.008, 0.008, 0.008))
        # floor pan (keeps the light from leaking under the car)
        K.face(mb, [(-0.74, Y_B + 0.05, 0.20), (0.74, Y_B + 0.05, 0.20), (0.74, Y_F - 0.05, 0.20), (-0.74, Y_F - 0.05, 0.20)], (0, 0, -1), chart=None, col=(0.01, 0.01, 0.01))
        # lights
        def lamp(x0, x1, z0, z1, ye, sgn, col, out=0.006):
            ff = lambda x, z: (x, ye + sgn * (0.05 * (1 - (x / wx(ye, z)) ** 2) + out), z)
            K.face(mb, [ff(x0, z0), ff(x1, z0), ff(x1, z1), ff(x0, z1)], hw((0, sgn, 0)), chart=None, col=col)

        for sx in (1, -1):
            lamp(sx * 0.415, sx * 0.758, 0.572, 0.738, Y_F, 1, (0.012, 0.012, 0.013), out=0.003)   # black surrounds
            lamp(sx * 0.385, sx * 0.725, 0.585, 0.775, Y_B, -1, (0.012, 0.012, 0.013), out=0.003)
            lamp(sx * 0.455, sx * 0.665, 0.607, 0.703, Y_F, 1, (0.93, 0.93, 0.88), out=0.0075)     # reflector behind the lens
            lamp(sx * 0.43, sx * 0.69, 0.585, 0.725, Y_F, 1, (0.56, 0.57, 0.55))             # head lamp
            lamp(sx * 0.70, sx * 0.745, 0.585, 0.725, Y_F, 1, (0.85, 0.36, 0.03))            # indicator
            lamp(sx * 0.40, sx * 0.71, 0.60, 0.76, Y_B, -1, (0.42, 0.018, 0.012))            # tail lamp
            lamp(sx * 0.40, sx * 0.50, 0.60, 0.76, Y_B, -1, (0.75, 0.30, 0.03), out=0.008)   # its amber inner end
        lamp(-0.40, 0.40, 0.59, 0.72, Y_F, 1, (0.015, 0.015, 0.017))                         # grille
        for z in (0.615, 0.655, 0.695):
            lamp(-0.39, 0.39, z - 0.006, z + 0.006, Y_F, 1, (0.10, 0.10, 0.11), out=0.01)
        lamp(-0.26, 0.26, 0.335, 0.455, Y_F, 1, (0.01, 0.01, 0.01), out=0.062)               # recess for the plate in the bumper
        lamp(-0.26, 0.26, 0.52, 0.64, Y_B, -1, (0.01, 0.01, 0.01), out=0.008)
        # wipers at rest on the windscreen
        gy, gz = Y_WS - Y_COWL, (z_top(Y_WS) - 0.035) - (BELT_F + 0.012)
        gl_ = math.hypot(gy, gz); up = np.array([0.0, gy / gl_, gz / gl_]); nrm = np.array([0.0, gz / gl_, -gy / gl_])
        base = np.array([0.0, Y_COWL, BELT_F + 0.012])
        for xa, xb in ((-0.52, -0.06), (0.02, 0.48)):
            a = base + np.array([xa, 0.03, 0.0]) + up * 0.035 + nrm * 0.014
            b = base + np.array([xb, 0.02, 0.0]) + up * 0.085 + nrm * 0.014
            strip([[a, b], [a + up * 0.022, b + up * 0.022]], hw(nrm), BLACK)
        # wheels: tyre and a plain steel wheel with a small cap
        for sx in (1, -1):
            for ya in (AX_F, AX_R):
                o = (sx * 0.665, ya, Z_AX)
                ax = np.stack([np.array([0, 1.0, 0]), np.array([0, 0, 1.0]) * sx, np.array([sx, 0, 0.0])], 1)
                prof = [(0.185, -0.09), (0.262, -0.09), (R_TYRE, -0.06), (R_TYRE, 0.06), (0.262, 0.09), (0.185, 0.09)]
                K.lathe(mb, o, prof, n=14, axis=ax, chart=None, col=(0.03, 0.03, 0.032))
                rim = [(0.0, 0.062), (0.05, 0.068), (0.06, 0.05), (0.15, 0.045), (0.185, 0.075)][::-1]
                cols = [(0.34, 0.34, 0.35), (0.25, 0.25, 0.26), (0.10, 0.10, 0.11), (0.30, 0.30, 0.31), (0.36, 0.36, 0.37)]
                K.lathe(mb, o, rim, n=14, axis=ax, chart=None, cols=cols)
        # number plates (sign atlas): front in the bumper recess, rear between the lamps
        rj = os.path.join(WORK, "rotulos.json")
        if os.path.exists(rj):
            u0, v0, u1, v1 = load_json(rj)["rects"]["placa"]["uv"]
            M(mb, "rotulos", node="carro", nolm=True, col=(1, 1, 1))
            for ye, sgn, zc, out in ((Y_F, 1, 0.395, 0.066), (Y_B, -1, 0.58, 0.012)):
                yy = ye + sgn * (0.05 + out)
                xl = 0.15 * sgn
                Pp = np.array([(xl, yy, zc - 0.075), (-xl, yy, zc - 0.075), (-xl, yy, zc + 0.075), (xl, yy, zc + 0.075)], float)
                mb.raw(Pp, [[0, 1, 2], [0, 2, 3]], [[u0, v0], [u1, v0], [u1, v1], [u0, v1]], None, None, np.array([0.9, 0.9, 0.9, 1.0]))
    mb.set(nolm=False)
    K.smooth_normals(mb.groups[("carro", "carro_pintura", lm_for(C["d"]))], 80.0)
    meta.box((C["x"] - W / 2, C["d"] - L / 2, 0.0), (C["x"] + W / 2, C["d"] + L / 2, H), "car", "carro")
    meta.mark("carro", (C["x"], C["d"], 0.0), size=[W, H, L], facing=0.0)
    meta.anchors["carro"] = dict(F=F, y_f=Y_F, y_b=Y_B)
