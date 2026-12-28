"""Paint, signs and stains of the Cancha de Honor (decals that borrow the lightmap under them): the name on the wall, graffiti, notices,
rain tears, cracks, puddles, tape, fallen leaves, the banner of the south stand."""
import cfg
from cfg import *
import math
import numpy as np
K = prestado("kit")
from kit import M
import cosas
from cosas import pega, letras


def build(mb, meta):
    import build as BD
    R = letras()
    rs = np.random.RandomState(1951)

    # ------------------------------------------------------------ walls.  pared(name, along, height, ...) puts the centre of a sign there
    def pared(anc, name, a, h, k=1.0, proud=0.008, col=(1, 1, 1), size=None, giro=0.0):
        r = R.get(name)
        if r is None:
            return
        A = meta.anchors[anc]
        w, hh = size or (r["size"][0] * k, r["size"][1] * k)
        c, s = math.cos(math.radians(giro)), math.sin(math.radians(giro))
        q = [(a + c * x - s * y, h + s * x + c * y) for x, y in ((-w / 2, -hh / 2), (w / 2, -hh / 2), (w / 2, hh / 2), (-w / 2, hh / 2))]
        if anc == "muro_oeste":                       # looks east; read from the court it runs toward the north (+d)
            P = [(A["x"] + proud, p[0], p[1]) for p in q]; st = [(p[0] - A["d0"], p[1]) for p in q]
        elif anc == "canto":
            P = [(A["x"] + proud, p[0], p[1]) for p in q]; st = [(p[0] - A["d0"], p[1] - A["h0"]) for p in q]
        elif anc == "muro_norte":                     # looks south, runs toward +x
            P = [(p[0], A["d"] - proud, p[1]) for p in q]; st = [(p[0] - A["x0"], p[1]) for p in q]
        elif anc == "cuarto":
            P = [(p[0], A["d"] - proud, p[1]) for p in q]; st = [(p[0] - A["x0"], p[1] - A["h0"]) for p in q]
        pega(mb, P, r["uv"], A["chart"], st, col=col)

    hz = GO["h0"]
    # stains first (they are drawn in this order)
    for d, nm, k in ((31.6, "humedad", 1.0), (26.2, "humedad", 1.1), (20.6, "humedad", 0.9), (13.9, "humedad", 1.1), (8.8, "humedad", 1.2), (2.2, "humedad", 1.0), (-3.6, "humedad", 1.0)):
        pared("muro_oeste", nm, d, 0.29 * k, k=k, proud=0.004)
    for d, nm, h in ((29.4, "chorro_b", 0.80), (24.1, "chorro_b", 0.72), (15.2, "chorro_b", 0.80), (9.4, "oxido", 0.55), (6.1, "chorro_b", 0.76), (-1.0, "chorro_b", 0.80)):
        r = R.get(nm)
        if r:
            pared("muro_oeste", nm, d, hz - 0.01 - h / 2, size=(r["size"][0] * 1.2, h), proud=0.005)
    pared("muro_oeste", "nombre", 9.85, 0.46, k=1.0)
    pared("muro_oeste", "graf_gol", 27.4, 0.42, k=0.95, giro=2.0)
    pared("muro_oeste", "graf_goldo", 21.9, 0.40, k=0.92, giro=-1.0)
    pared("muro_oeste", "comedor", 17.2, 0.50, giro=2.0); pared("muro_oeste", "plancha", 16.85, 0.52, giro=-3.0); pared("muro_oeste", "plancha", 3.1, 0.50, giro=2.5)
    pared("muro_oeste", "torneo", 3.7, 0.46, k=0.95, giro=-1.5)
    # fascia of the roof: black drips under the joints
    for i in range(8):
        r = R.get("goteo")
        if r:
            A = meta.anchors["canto"]
            pared("canto", "goteo", 31.2 - 5.0 * i, A["h0"] + 0.30, size=(4.7, 0.50), proud=0.004, col=(0.8, 0.8, 0.8))
    # low wall of the fence
    for x, nm, k in ((-11.4, "humedad", 0.72), (-4.6, "humedad", 0.76), (3.9, "humedad", 0.70), (9.2, "humedad", 0.75)):
        pared("muro_norte", nm, x, 0.22, k=k, proud=0.004)
    pared("muro_norte", "pelotazos", -0.6, 0.27, k=0.80, proud=0.005); pared("muro_norte", "pelotazos", 2.6, 0.26, k=0.75, proud=0.005); pared("muro_norte", "pelotazos", -5.2, 0.26, k=0.70, proud=0.005)
    pared("muro_norte", "graf_caiman", -5.35, 0.25, k=0.62, giro=0.6)
    pared("muro_norte", "sector_A", 5.4, 0.25, k=0.62)
    # guard room
    x0 = 14.6
    for x, nm, h, hh in ((15.0, "chorro_b", 2.25, 1.1), (18.0, "chorro_a", 1.9, 1.7), (20.1, "chorro_b", 2.2, 1.2)):
        r = R.get(nm)
        if r:
            pared("cuarto", nm, x, h, size=(r["size"][0] * 1.1, hh), proud=0.004)
    pared("cuarto", "humedad", 16.2, 0.24, k=0.9, proud=0.004); pared("cuarto", "humedad", 19.7, 0.24, k=0.7, proud=0.004)
    pared("cuarto", "luces", x0 + 2.92, 1.52, proud=0.09); pared("cuarto", "tacos", x0 + 5.3, 1.75, k=0.95, proud=0.02)
    pared("cuarto", "plancha", x0 + 0.42, 1.62, giro=2.0); pared("cuarto", "torneo", x0 + 2.55, 2.32, k=0.0001)
    # the box behind the painted switch board
    M(mb, "metal_pintado", node="cosas", lm=1, nolm=False, dens=0.8, col=(0.17, 0.19, 0.19))
    K.slab(mb, (x0 + 2.61, 35.4 - 0.086, 1.11), (x0 + 3.23, 35.4, 1.93), faces="xXyzZ")
    BD.tubo(mb, (x0 + 2.92, 35.35, 1.93), (x0 + 2.92, 35.35, 2.9), 0.02, dens=0.4)

    # ------------------------------------------------------------ floor
    A = meta.anchors["cancha"][0]
    J = load_json(os.path.join(WORK, "manchas.json"))["rects"] if os.path.exists(os.path.join(WORK, "manchas.json")) else {}

    def piso(rects, mat, name, x, d, rot=0.0, k=1.0, z=0.004, col=(1, 1, 1), flip=False):
        r = rects.get(name)
        if r is None:
            return
        w, l = r["size"][0] * k, r["size"][1] * k
        c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        P = [(x + c * a - s * b, d + s * a + c * b) for a, b in ((-w / 2, -l / 2), (w / 2, -l / 2), (w / 2, l / 2), (-w / 2, l / 2))]
        for p in P:
            assert VALLA["x0"] < p[0] < VALLA["x1"] and A["d0"] < p[1] < A["d1"], (name, x, d)
        u = list(r["uv"])
        if flip:
            u = [u[2], u[1], u[0], u[3]]
        pega(mb, [(p[0], p[1], z) for p in P], u, A["chart"], P, col=col, mat=mat)
    piso(R, "letreros", "chapita", 0.0, CENTRO, rot=0.0, z=0.0045, col=(0.86, 0.86, 0.84))
    for nm, x, d, rot, k in (("parche", -7.6, 4.2, 6, 1.1), ("parche", 6.9, 17.8, -4, 1.0), ("parche", 11.9, 9.5, 2, 0.9), ("parche", -4.6, 25.4, 9, 0.9)):
        piso(J, "manchas", nm, x, d, rot, k, z=0.0035)
    for nm, x, d, rot, k, f in (("grieta_a", -6.0, 11.2, 74, 1.0, False), ("grieta_a", 5.2, 23.8, 12, 0.95, True), ("grieta_b", 8.4, 5.6, -68, 1.0, False), ("grieta_b", -9.9, 24.6, 86, 0.9, True), ("grieta_b", 2.6, 6.9, 24, 0.8, False), ("grieta_a", -2.0, 19.6, -9, 0.9, True), ("grieta_b", 11.4, 20.0, 82, 1.0, False), ("grieta_b", -3.6, -5.0, 8, 0.9, False)):
        piso(J, "manchas", nm, x, d, rot, k, flip=f)
    cx, cd, _ = meta.anchors.get("charco", (-12.4, 16.0, 0))
    for nm, x, d, rot, k in (("charco_a", -11.75, cd + 0.4, 70, 1.15), ("charco_b", -10.0, cd - 2.6, 10, 0.8), ("charco_a", 11.6, 27.4, 82, 1.0), ("charco_b", 6.4, 29.0, 30, 0.9), ("charco_a", -7.4, 21.6, 14, 0.95), ("charco_b", 8.8, 12.6, 45, 0.75)):
        piso(J, "manchas", nm, x, d, rot, k, z=0.005)
    for x, d, rot in ((-6.6, 1.2, 35), (5.7, 13.6, -20)):
        piso(J, "manchas", "cinta", x, d, rot, 1.0, z=0.005)

    # ------------------------------------------------------------ fallen leaves in the corners and along the walls
    p = os.path.join(WORK, "follaje.json")
    if os.path.exists(p):
        VEG = prestado("veg")
        F = load_json(p)["cells"]["hojarasca"]
        C, SZ, TI = [], [], []
        for (x, d, n, sx, sd) in ((-12.4, 32.6, 5, 0.8, 0.8), (12.3, 32.4, 6, 0.9, 0.9), (12.7, 22.0, 4, 0.35, 5.0), (-12.8, 28.0, 3, 0.3, 2.5), (12.6, 2.0, 4, 0.4, 5.0), (-12.6, -7.4, 3, 0.6, 0.5), (12.2, -7.3, 4, 0.8, 0.5), (0.0, 33.4, 4, 5.0, 0.2), (2.0, 31.4, 2, 1.8, 0.4), (7.0, 26.0, 2, 3.0, 4.0)):
            for i in range(n):
                q = np.array([np.clip(x + rs.normal(0, sx), -12.7, 12.7), np.clip(d + rs.normal(0, sd), -7.8, 33.2), 0.010 + 0.002 * i])
                C.append(q); SZ.append(F["size"][0] * rs.uniform(0.7, 1.15)); TI.append(np.array([0.62, 0.60, 0.56]) * rs.uniform(0.75, 1.1))
        n = len(C)
        a = rs.uniform(0, 6.28, n)
        up = np.stack([np.cos(a), np.sin(a), np.zeros(n)], -1)
        mb.set(node="hojas_piso", mat="follaje", nolm=True, col=(1, 1, 1))
        VEG.add_cards(mb, np.array(C), np.tile([0, 0, 1.0], (n, 1)), np.tile([0, 0, 1.0], (n, 1)), np.array(SZ), np.array(F["uv"]), np.array(TI), up=up, aspect=F["size"][1] / F["size"][0])
        mb.set(nolm=False)

    # ------------------------------------------------------------ the banner on the railing of the south stand (cloth: the game moves it)
    r = R.get("pancarta")
    if r:
        u0, v0, u1, v1 = r["uv"]
        w, h = r["size"]
        xa, xb, d, top = 3.3, 3.3 + w, -15.04, PLAZA_H + 1.03            # the wind pushes it against the railing, never through it
        nx, nz = 25, 5
        P = np.zeros((nz, nx, 3)); UV = np.zeros((nz, nx, 2))
        for i in range(nz):
            for j in range(nx):
                fu, fv = j / (nx - 1), i / (nz - 1)
                P[i, j] = (xb + (xa - xb) * fu, d + 0.03 * math.sin(fu * 23.0) * fv + 0.02 * fv, top - 0.05 * abs(math.sin(math.pi * fu * 4)) - h * fv)
                UV[i, j] = (u0 + (u1 - u0) * fu, v1 + (v0 - v1) * fv)
        mb.set(node="ropa_amarrada", mat="pancarta", nolm=True, col=(1, 1, 1))
        K.patch(mb, P, uv=UV, st=UV, hint=(0, 1, 0), chart=None)
        mb.set(nolm=False)
