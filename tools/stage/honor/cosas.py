"""Things people left around the Cancha de Honor: team benches, the boombox, a forgotten ball, bibs, water, bins, bicycles, the scoreboard,
the boards of the fence, cables and the Christmas lights of the guard room.

Everything stands outside the way of the ball: the benches fill the strip 3.45 < |x| < 4.35 beside the plate, the rest is at the walls.
"""
import cfg
from cfg import *
import math
import numpy as np
K = prestado("kit")
from kit import rgb, M

LET = None                       # rects of the sign atlas
MAD = (0.92, 0.86, 0.78)


def letras():
    global LET
    if LET is None:
        p = os.path.join(WORK, "letreros.json")
        LET = load_json(p)["rects"] if os.path.exists(p) else {}
    return LET


def pega(mb, corners, uv, chart, st, col=(1, 1, 1), mat="letreros", node="letreros", lm=None):
    """A decal that borrows the lightmap of the surface under it.  corners: bottom left, bottom right, top right, top left as read."""
    u0, v0, u1, v1 = uv
    M(mb, mat, node=node, lm=mb.charts[chart].lm if lm is None else lm, nolm=False)
    c = np.append(np.asarray(col, float)[:3], 1.0)
    mb.raw(np.array(corners, float), [[0, 1, 2], [0, 2, 3]], [[u0, v0], [u1, v0], [u1, v1], [u0, v1]], np.array(st, float), chart, c, borrow=True)


def placa(mb, c, ex, ey, w, h, grosor, letrero, node="cosas", lm=0, dens=1.0, col=(0.10, 0.10, 0.11), mat="cosas", tono=(1, 1, 1), marco=0.0):
    """A sheet with a painted front: c = centre of the front face, ex = reading direction, ey = up."""
    c = np.asarray(c, float); ex = np.asarray(ex, float); ey = np.asarray(ey, float)
    n = np.cross(ex, ey)
    o = c - ex * w / 2 - ey * h / 2
    M(mb, mat, node=node, lm=lm, nolm=False, dens=dens, col=col)
    ch = mb.new_chart()
    q = [o, o + ex * w, o + ex * w + ey * h, o + ey * h]
    st = [[0, 0], [w, 0], [w, h], [0, h]]
    K.fquad(mb, *q, n, chart=ch, st=st)
    k0 = len(mb.g().T)
    K.obox(mb, o - n * grosor, ex, n, ey, (w, grosor * 0.98, h), faces="xXyzZ")
    derecho(mb, k0)
    r = letras().get(letrero)
    if r:
        p = 0.004
        m = marco
        q2 = [o + ex * m + ey * m + n * p, o + ex * (w - m) + ey * m + n * p, o + ex * (w - m) + ey * (h - m) + n * p, o + ex * m + ey * (h - m) + n * p]
        pega(mb, q2, r["uv"], ch, [[m, m], [w - m, m], [w - m, h - m], [m, h - m]], col=tono)
    return ch


# ----------------------------------------------------------------------------------------------------------------------
def banca(mb, meta, x, d0, d1, sx):
    """Team bench: two planks on iron legs, seat at 0.385."""
    top = 0.385
    M(mb, "madera", node="cosas", lm=0, nolm=False, dens=1.5, col=MAD)
    for a, b in ((-0.18, -0.012), (0.012, 0.18)):
        K.slab(mb, (x + a, d0, top - 0.035), (x + b, d1, top))
    M(mb, "metal_pintado", dens=1.0, col=(0.05, 0.16, 0.36))
    for dd in (d0 + 0.18, d1 - 0.18):
        for s in (-1, 1):
            K.beam(mb, (x + s * 0.17, dd, 0.0), (x + s * 0.12, dd, top - 0.035), 0.035, 0.035, faces="xXzZ")
        K.beam(mb, (x - 0.15, dd, top - 0.055), (x + 0.15, dd, top - 0.055), 0.035, 0.035)
    K.beam(mb, (x, d0 + 0.18, top - 0.06), (x, d1 - 0.18, top - 0.06), 0.03, 0.03)
    meta.box((x - 0.19, d0, 0.0), (x + 0.19, d1, top), "prop", "banca")


def derecho(mb, n0=0):
    """The frame (reading direction, normal, up) is left handed: turn around the faces of the current group added after the first n0 pieces."""
    g = mb.g(); g.T[n0:] = [t[:, ::-1] for t in g.T[n0:]]


def botella(mb, x, d, h, alto=0.21, col=(0.55, 0.72, 0.82), tapa=(0.05, 0.20, 0.55)):
    r = alto * 0.155
    M(mb, "brillo", node="cosas", lm=0, nolm=False, dens=1.0)
    K.lathe(mb, (x, d, h), [(0.0, 0.002), (r, 0.004), (r, alto * 0.62), (r * 0.45, alto * 0.86), (r * 0.42, alto * 0.90), (r * 0.48, alto * 0.91), (r * 0.48, alto), (0, alto)], n=8,
            cols=[col, col, col, col, col, tapa, tapa, tapa])


def botellon(mb, x, d, h):
    """The twenty litre water jug every Venezuelan team drags along."""
    M(mb, "brillo", node="cosas", lm=0, nolm=False, dens=1.0)
    a, b = (0.16, 0.42, 0.62), (0.30, 0.56, 0.72)
    K.lathe(mb, (x, d, h), [(0.0, 0.0), (0.125, 0.0), (0.135, 0.02), (0.135, 0.11), (0.127, 0.12), (0.127, 0.14), (0.135, 0.15), (0.135, 0.33), (0.10, 0.40), (0.032, 0.44), (0.030, 0.485), (0.0, 0.487)], n=12,
            cols=[a, a, a, b, a, a, b, b, a, a, (0.85, 0.85, 0.85), (0.85, 0.85, 0.85)])


def morral(mb, x, d, h, yaw, col, col2):
    """A backpack that sits against something."""
    F = K.trans(x, d, h) @ K.rot_z(yaw)
    with K.xf(mb, F):
        M(mb, "cosas", node="cosas", lm=0, nolm=False, dens=1.2, col=col)
        secc = [(0.00, 0.14, 0.10), (0.05, 0.155, 0.115), (0.24, 0.15, 0.11), (0.36, 0.12, 0.085), (0.415, 0.06, 0.04)]
        n = 10
        P = np.zeros((len(secc), n + 1, 3))
        for i, (z, a, b) in enumerate(secc):
            for j in range(n + 1):
                t = 2 * math.pi * j / n
                c, s = math.cos(t), math.sin(t)
                P[i, j] = (a * np.sign(c) * abs(c) ** 0.6, b * np.sign(s) * abs(s) ** 0.6 + 0.10 * z, z)
        K.patch(mb, P, col=col)
        K.disc(mb, (0, 0.04, 0.415), 0.0, 0.05, n=8, col=col)
        # pocket
        P = np.zeros((4, 6, 3))
        for i, (z, b) in enumerate(((0.03, 0.10), (0.06, 0.155), (0.20, 0.15), (0.23, 0.105))):
            for j in range(6):
                t = -0.10 + 0.20 * j / 5
                P[i, j] = (t * (1.0 if 0 < j < 5 else 1.05), -(b if 0 < j < 5 else 0.095), z)
        K.patch(mb, P, col=col2, hint=(0, -1, 0))
        mb.set(col=(0.02, 0.02, 0.022))
        mb.tube([(-0.05, 0.06, 0.40), (-0.03, 0.075, 0.46), (0.03, 0.075, 0.46), (0.05, 0.06, 0.40)], 0.011, n=4, chart=mb.new_chart(), col=(0.02, 0.02, 0.022))


def balon(mb, x, d, r=0.10, h=0.0, giro=0.5):
    """Futsal ball: white with dark patches, worn."""
    M(mb, "cosas", node="cosas", lm=0, nolm=False, dens=1.4)
    n, m = 14, 9
    # directions of the twelve pentagons of a classic ball
    g = (1 + 5 ** 0.5) / 2
    D = np.array([(0, s, t * g) for s in (-1, 1) for t in (-1, 1)] + [(s, t * g, 0) for s in (-1, 1) for t in (-1, 1)] + [(t * g, 0, s) for s in (-1, 1) for t in (-1, 1)], float)
    D /= np.linalg.norm(D, axis=1)[:, None]
    R = K.rot_z(giro)[:3, :3] @ K.rot_x(0.6)[:3, :3]
    P = np.zeros((m + 1, n + 1, 3)); C = np.zeros((m + 1, n + 1, 3)); st = np.zeros((m + 1, n + 1, 2))
    for i in range(m + 1):
        e = -math.pi / 2 + math.pi * i / m
        for j in range(n + 1):
            a = 2 * math.pi * j / n
            v = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
            P[i, j] = np.array([x, d, h + r]) + r * v
            C[i, j] = (0.045, 0.045, 0.05) if (D @ R @ v).max() > 0.93 else (0.62, 0.60, 0.54)
            st[i, j] = (r * a, r * (e + 1.6))
    K.patch(mb, P, st=st, uv=st, col=C)


def pipote(mb, meta, x, d, col, col2, lm=0):
    """An oil drum turned into a rubbish bin."""
    M(mb, "metal_pintado", node="cosas", lm=lm, nolm=False, dens=1.0)
    osc = tuple(c * 0.5 for c in col)
    pr = [(0.27, 0.0), (0.285, 0.015), (0.285, 0.27), (0.298, 0.285), (0.285, 0.30), (0.285, 0.57), (0.298, 0.585), (0.285, 0.60), (0.285, 0.865), (0.297, 0.88), (0.275, 0.88), (0.272, 0.70)]
    K.lathe(mb, (x, d, 0.0), pr, n=14, cols=[osc, osc, col, col2, col, col, col2, col, col, col2, col2, (0.02, 0.02, 0.02)])
    M(mb, "cosas", dens=0.8, col=(0.03, 0.03, 0.03))
    K.disc(mb, (x, d, 0.76), 0.0, 0.274, n=12, nr=1, col=(0.035, 0.034, 0.03))
    rs = np.random.RandomState(int(abs(x * 31 + d * 7)))
    for k in range(5):                                                                   # what sticks out
        a, q = rs.uniform(0, 6.28), rs.uniform(0.02, 0.16)
        c = (x + q * math.cos(a), d + q * math.sin(a), 0.76)
        K.beam(mb, c, (c[0] + rs.uniform(-0.05, 0.05), c[1] + rs.uniform(-0.05, 0.05), 0.80 + rs.uniform(0.02, 0.13)), 0.07, 0.07,
               col=((0.55, 0.53, 0.46), (0.42, 0.06, 0.05), (0.06, 0.18, 0.45), (0.50, 0.42, 0.20))[rs.randint(4)])
    meta.box((x - 0.27, d - 0.27, 0.0), (x + 0.27, d + 0.27, 0.88), "prop", "pipote")


def bici(mb, x, d, yaw, inclina, col, lm=0):
    """A bicycle leaning on something: two wheels, frame, fork, handlebar, saddle."""
    DET = prestado("detail")
    F = K.trans(x, d, 0.0) @ K.rot_z(yaw) @ K.rot_x(inclina)
    with K.xf(mb, F):
        M(mb, "cosas", node="cosas", lm=lm, nolm=False, dens=0.8)
        ch = mb.new_chart()

        def tubo(a, b, r, c, n=5):
            L = float(np.linalg.norm(np.subtract(b, a)))
            mb.cyl(a, b, r, r, n=n, caps=(False, False), col=c)
        R = 0.325
        for cx in (-0.51, 0.51):
            # rim and tyre share one ring; a dark disc of spokes would read as solid, eight thin spokes are enough
            n, m = 20, 5
            P = np.zeros((m + 1, n + 1, 3)); st = np.zeros((m + 1, n + 1, 2))
            for i in range(m + 1):
                b = 2 * math.pi * i / m
                for j in range(n + 1):
                    a = 2 * math.pi * j / n
                    rr = R + 0.017 * math.cos(b)
                    P[i, j] = (cx + rr * math.cos(a), 0.017 * math.sin(b), R + 0.017 + rr * math.sin(a)); st[i, j] = (R * a, 0.02 * b)
            K.patch(mb, P, st=st, uv=st, col=(0.022, 0.022, 0.024))
            for k in range(8):
                a = math.pi * k / 8
                tubo((cx - R * math.cos(a), 0, R + 0.017 - R * math.sin(a)), (cx + R * math.cos(a), 0, R + 0.017 + R * math.sin(a)), 0.0022, (0.45, 0.45, 0.45), 3)
        h0 = R + 0.017
        ped, sil, tub, tub2 = (-0.06, 0, 0.29), (-0.20, 0, 0.80), (0.33, 0, 0.84), (0.36, 0, 0.72)
        for a, b, r in ((ped, (-0.17, 0, 0.72), 0.015), (ped, tub2, 0.016), ((-0.165, 0, 0.70), tub, 0.015), (ped, (-0.51, 0, h0), 0.010), ((-0.165, 0, 0.70), (-0.51, 0, h0), 0.009), (tub2, (0.51, 0, h0), 0.012)):
            tubo(a, b, r, col)
        g = (0.42, 0.42, 0.42)
        tubo((-0.17, 0, 0.72), sil, 0.012, g); tubo(tub, (0.315, 0, 0.93), 0.012, g)
        tubo((0.36, -0.28, 0.95), (0.36, 0.28, 0.95), 0.011, g)
        for s in (-1, 1):
            tubo((0.36, s * 0.28, 0.95), (0.36, s * 0.18, 0.95), 0.016, (0.02, 0.02, 0.02))
            tubo((-0.06, s * 0.05, 0.29), (-0.06 + s * 0.12, s * 0.07, 0.29 - s * 0.11), 0.009, g)
        K.slab(mb, (-0.33, -0.07, 0.80), (-0.08, 0.07, 0.845), col=(0.02, 0.02, 0.022))


def cable(mb, a, b, comba, r=0.011, n=12, col=(0.02, 0.02, 0.022), node="cosas", lm=1):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, n)[:, None]
    P = a + (b - a) * t; P[:, 2] -= comba * 4 * t[:, 0] * (1 - t[:, 0])
    M(mb, "cosas", node=node, lm=lm, nolm=False, dens=0.2, col=col)
    mb.tube(P, r, n=4, chart=mb.new_chart(), col=col)
    return P


# ----------------------------------------------------------------------------------------------------------------------
SEG = [((0.10, 1.0), (0.90, 1.0)), ((1.0, 0.93), (1.0, 0.55)), ((1.0, 0.45), (1.0, 0.07)), ((0.10, 0.0), (0.90, 0.0)), ((0.0, 0.45), (0.0, 0.07)), ((0.0, 0.93), (0.0, 0.55)), ((0.10, 0.5), (0.90, 0.5))]


def marcador(mb, meta):
    """Scoreboard on two poles in front of the fence, at the left.  Its digits are seven lamps each: the game writes the score of the match in them
    (material luz_led, uv = number of the digit and of the segment)."""
    e = 0.84                                                                   # everything below is measured on a board of 3.3 x 2.0
    w, h = 3.3 * e, 2.0 * e
    c = np.array([-11.95, 33.52, 3.20])
    n = np.array([0.0 - c[0], 0.0 - c[1], 0.0]); n /= np.linalg.norm(n)
    n = n * 0.6 + np.array([0, -1.0, 0]) * 0.4; n /= np.linalg.norm(n)
    ex, ey = np.array([-n[1], n[0], 0.0]), np.array([0, 0, 1.0])
    ch = placa(mb, c, ex, ey, w, h, 0.16, "marcador", dens=0.9, col=(0.012, 0.03, 0.022))
    M(mb, "metal_pintado", node="cosas", lm=0, nolm=False, dens=0.5, col=(0.42, 0.44, 0.44))
    for s in (-1.15 * e, 1.15 * e):
        p = c + ex * s - n * 0.24
        mb.cyl((p[0], p[1], 0.0), (p[0], p[1], c[2] + h / 2 + 0.1), 0.06, 0.06, n=8, caps=(False, True))
    # a little roof keeps the rain off the lamps
    k0 = len(mb.g().T)
    K.obox(mb, c - ex * (w / 2 + 0.08) + ey * (h / 2 + 0.02) - n * 0.22, ex, n, ey, (w + 0.16, 0.42, 0.03), col=(0.30, 0.31, 0.32))
    derecho(mb, k0)
    mb.set(node="marcador_led", mat="luz_led", nolm=True, col=(1, 1, 1))

    def digito(k, x0, y0, dw, dh, g):
        for s, (a, b) in enumerate(SEG):
            a, b = np.array(a) * [dw, dh], np.array(b) * [dw, dh]
            u = (b - a) / np.linalg.norm(b - a); v = np.array([-u[1], u[0]])
            # each lamp is a flat hexagon: a quad with two short tips
            q = [a + u * 0.0 + v * 0, a + u * g * 0.55 + v * g / 2, b - u * g * 0.55 + v * g / 2, b, b - u * g * 0.55 - v * g / 2, a + u * g * 0.55 - v * g / 2]
            P = []
            for (px, py) in q:
                px = px + 0.07 * py                                            # slanted like the real ones
                P.append(c + (ex * (x0 + px) - ey * (y0 + dh - py)) * e - ex * w / 2 + ey * h / 2 + n * 0.045)      # well in front of the painted sheet: from the high cameras they fought for the same depth
            uv = [[(k + 0.5) / 8.0, (s + 0.5) / 8.0]] * 6
            P = np.array(P)
            T = [[0, 5, 4], [0, 4, 3], [0, 3, 2], [0, 2, 1]]
            f = np.cross(P[5] - P[0], P[4] - P[0])
            if f @ n < 0:
                T = [t[::-1] for t in T]
            mb.raw(P, T, uv, uv, None, np.array((1, 1, 1, 1.0)))
    for k, x0 in ((0, 0.27), (1, 0.70), (2, 2.21), (3, 2.64)):
        digito(k, x0, 0.80, 0.33, 0.70, 0.085)
    digito(4, 1.50, 1.06, 0.26, 0.45, 0.062)
    mb.set(nolm=False)
    meta.mark("marcador", (float(c[0]), float(c[1]), float(c[2])), size=[w, h])
    meta.box((c[0] - w / 2, c[1] - 0.22, c[2] - h / 2), (c[0] + w / 2, c[1] + 0.40, c[2] + h / 2), "prop", "marcador")


def radio(mb, meta):
    """The boombox of the caimanera, on a wooden crate at the end of the right bench; it looks at the plate."""
    x, d = 4.42, 7.05
    n = np.array([-0.80, -0.60, 0.0]); n /= np.linalg.norm(n)
    ex, ey = np.array([-n[1], n[0], 0.0]), np.array([0, 0, 1.0])
    # crate
    M(mb, "madera", node="cosas", lm=0, nolm=False, dens=1.4, col=(0.80, 0.70, 0.55))
    o = np.array([x, d, 0.0]) - ex * 0.31 - n * 0.20
    k0 = len(mb.g().T)
    for z in (0.0, 0.115, 0.23):
        K.obox(mb, o + ey * z, ex, n, ey, (0.62, 0.40, 0.095), faces="xXyY")
    K.obox(mb, o + ey * 0.325, ex, n, ey, (0.62, 0.40, 0.018))
    derecho(mb, k0)
    M(mb, "interior", col=(1, 1, 1))
    k0 = len(mb.g().T)
    K.obox(mb, o + ex * 0.015 + n * 0.015, ex, n, ey, (0.59, 0.37, 0.32), faces="xXyY")
    derecho(mb, k0)
    c = np.array([x, d, 0.343 + 0.14]) + n * 0.085
    placa(mb, c, ex, ey, 0.66, 0.28, 0.17, "radio", dens=2.2, col=(0.20, 0.21, 0.22))
    M(mb, "cosas", col=(0.10, 0.10, 0.11), dens=1.5)
    a = c - n * 0.085 + ey * 0.13
    mb.tube([a - ex * 0.29, a - ex * 0.27 + ey * 0.085, a + ex * 0.27 + ey * 0.085, a + ex * 0.29], 0.012, n=5, chart=mb.new_chart(), col=(0.16, 0.16, 0.17))
    mb.tube([a + ex * 0.24 - n * 0.05, a + ex * 0.36 - n * 0.08 + ey * 0.52], 0.0035, n=3, chart=mb.new_chart(), col=(0.6, 0.6, 0.6))
    meta.mark("radio", (x, d, 0.48))
    meta.box((x - 0.34, d - 0.30, 0.0), (x + 0.34, d + 0.30, 0.63), "prop", "radio")


def vallas(mb, meta):
    """Sponsor boards wired to the fence at both sides of the goal."""
    d = VALLA["d"] - 0.13
    for x, nm, dz in ((-12.22, "v_gian", 0.0), (-10.25, "v_barril", 0.02), (-8.28, "v_goleo", -0.01), (8.28, "v_pana", 0.01), (10.25, "v_any", 0.0), (12.22, "v_lolo", -0.02)):
        placa(mb, (x, d, 1.01 + dz), (1, 0, 0), (0, 0, 1), 1.9, 0.9, 0.025, nm, dens=1.3, col=(0.25, 0.25, 0.25))


def lucecitas(mb, meta, P, nodo="cosas", paso=0.42, caida=0.10, fase=0):
    """Christmas lights along a polyline: small coloured bulbs, a few of them dead."""
    P = [np.asarray(p, float) for p in P]
    COL = {"luz_r_navidad_r": (1, 0.10, 0.05), "luz_r_navidad_v": (0.1, 1, 0.2), "luz_r_navidad_a": (1, 0.62, 0.1)}
    k = fase
    ms = list(COL)
    for a, b in zip(P[:-1], P[1:]):
        L = float(np.linalg.norm(b - a)); n = max(2, int(L / 1.7))
        for i in range(n):
            p, q = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
            m = max(2, int(np.linalg.norm(q - p) / paso))
            t = np.linspace(0, 1, m + 1)[:, None]
            C = p + (q - p) * t; C[:, 2] -= caida * 4 * t[:, 0] * (1 - t[:, 0])
            M(mb, "cosas", node="cosas", lm=1, nolm=False, dens=0.2, col=(0.01, 0.05, 0.02))
            mb.tube(C, 0.006, n=3, chart=mb.new_chart(), col=(0.01, 0.05, 0.02))
            for c in C[:-1]:
                k += 1
                if k % 11 == 5:
                    continue
                M(mb, ms[k % 3], node="cosas", nolm=True, col=(1, 1, 1))
                e = 0.022
                mb.raw(c + np.array([(0, 0, -0.008), (e, 0, -0.03), (0, e, -0.03), (-e, 0, -0.03), (0, -e, -0.03), (0, 0, -0.075)]),
                       [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4]], None, None, None, np.array((1, 1, 1, 1.0)))
                mb.set(nolm=False)


def manguera(mb, meta):
    """Tap on the wall of the west stand and the hose somebody left open: it feeds the puddle."""
    M(mb, "metal_pintado", node="cosas", lm=0, nolm=False, dens=1.0, col=(0.55, 0.42, 0.16))
    mb.cyl((-13.47, 9.4, 0.46), (-13.36, 9.4, 0.46), 0.018, 0.018, n=6)
    mb.cyl((-13.38, 9.4, 0.47), (-13.38, 9.4, 0.40), 0.014, 0.014, n=6)
    K.beam(mb, (-13.42, 9.36, 0.50), (-13.42, 9.44, 0.50), 0.014, 0.014)
    pts = [(-13.38, 9.4, 0.40), (-13.33, 9.42, 0.16), (-13.18, 9.55, 0.016)]
    a = 0.4
    p = np.array([-13.18, 9.55])
    rs = np.random.RandomState(6)
    for i in range(26):
        a += 0.42 * math.sin(i * 0.62) + rs.normal(0, 0.08)
        p = p + 0.30 * np.array([math.cos(a) * 0.42, abs(math.sin(a)) * 0.35 + 0.42])
        p[0] = min(-12.35, max(-13.3, p[0]))
        pts.append((p[0], p[1], 0.016))
    M(mb, "cosas", dens=0.6, col=(0.03, 0.15, 0.06))
    mb.tube(pts, 0.014, n=5, chart=mb.new_chart(), col=(0.03, 0.15, 0.06))
    return pts[-1]


def petos(mb, meta):
    """Bibs drying on the railing of the west stand and on the fence."""
    a = meta.anchors["muro_oeste"]
    for i, (d, nm, g) in enumerate(((18.2, "peto_7", 0.05), (18.75, "peto_10", -0.06), (19.4, "peto_16", 0.03), (24.4, "peto_10", 0.08), (24.95, "peto_7", -0.04))):
        r = letras().get(nm)
        if not r:
            return
        x = GO["x"] - 0.10 + 0.045
        z1 = GO["h0"] + 0.97; w, h = r["size"][0] * 1.06, r["size"][1] * 1.06
        # seen from the court (east) the text runs toward the north
        q = [(x + 0.02, d - w / 2 + g * 0.3, z1 - h), (x + 0.03, d + w / 2 + g * 0.3, z1 - h + g * 0.4), (x, d + w / 2, z1), (x, d - w / 2, z1)]
        pega(mb, q, r["uv"], a["chart"], [(p[1] - a["d0"], 0.62) for p in q], col=(0.95, 0.95, 0.95))


def build(mb, meta):
    M(mb, "cosas", node="cosas", lm=0, nolm=False)
    # ---- benches of the two teams: the seats of the people the game sits there
    for (x, d, sit) in __import__("build").SPOTS:
        if sit:
            sx = 1 if x > 0 else -1
            banca(mb, meta, x + sx * 0.212, d - 0.86, d + 0.86, sx)
    radio(mb, meta)
    for (x, d, h, alto, c) in ((-4.42, 1.30, 0.0, 0.24, (0.60, 0.74, 0.82)), (-4.50, 1.46, 0.0, 0.20, (0.75, 0.42, 0.10)), (4.46, 1.98, 0.0, 0.22, (0.60, 0.74, 0.82)), (4.10, 0.05, 0.385, 0.20, (0.10, 0.40, 0.16)), (-4.15, 7.35, 0.385, 0.21, (0.62, 0.74, 0.80)), (4.52, 4.10, 0.0, 0.24, (0.62, 0.74, 0.80))):
        botella(mb, x, d, h, alto, c)
    botellon(mb, -4.46, 4.95, 0.0)
    morral(mb, -4.42, 5.55, 0.0, math.radians(80), (0.045, 0.06, 0.16), (0.03, 0.04, 0.11))
    morral(mb, 4.44, 3.62, 0.0, math.radians(-95), (0.17, 0.028, 0.03), (0.11, 0.02, 0.022))
    morral(mb, -4.44, -1.45, 0.0, math.radians(70), (0.05, 0.10, 0.055), (0.035, 0.07, 0.04))
    balon(mb, 0.86, 30.72, giro=0.4)
    balon(mb, 4.36, 9.35, giro=1.7)
    pipote(mb, meta, 12.92, 33.15, (0.035, 0.12, 0.30), (0.30, 0.22, 0.05))
    pipote(mb, meta, -13.02, -7.55, (0.36, 0.25, 0.04), (0.28, 0.18, 0.05))
    bici(mb, -11.9, 33.36, math.radians(3), math.radians(-13), (0.30, 0.025, 0.02))
    bici(mb, 18.9, 34.9, math.radians(-4), math.radians(-12), (0.03, 0.10, 0.30), lm=1)
    vallas(mb, meta)
    marcador(mb, meta)
    petos(mb, meta)
    fin = manguera(mb, meta)
    meta.anchors["charco"] = fin
    # ---- cables: from the roof to the corner pole, from the other pole to the guard room
    cable(mb, (TECHO["xf"] - 0.4, 33.9, 8.7), (-16.3, 36.6, 7.7), 0.55)
    cable(mb, (16.3, 36.6, 7.4), (15.2, 35.6, 3.06), 0.12)
    cable(mb, (16.3, 36.6, 7.55), (24.0, 27.0, PLAZA_H + 5.2), 0.6)
    cable(mb, (-13.38, 33.6, 3.0), (-13.38, 33.6, 0.0), 0.0, n=2)
    # ---- December: a string of small lights on the eave of the guard room and along the parapet of the roofed stand
    lucecitas(mb, meta, [(14.10, 34.78, 2.94), (17.5, 34.78, 2.94), (20.7, 34.78, 2.94)], caida=0.13)
    x = PARAPETO["x"] + 0.03
    lucecitas(mb, meta, [(x, 33.2, PARAPETO["h"] + 0.16), (x, 13.0, PARAPETO["h"] + 0.16)], paso=0.56, caida=0.16, fase=4)
