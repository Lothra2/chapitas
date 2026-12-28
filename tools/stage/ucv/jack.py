"""The two pump jacks ("balancines") on the island.

Each jack is authored in its own frame: u along the walking beam toward the horse head, v across, w up from the top of
its concrete pad.  The fixed parts (pad, skid, samson post, gear reducer, motor, wellhead) go to the lightmapped node
`balancin`; the four moving parts are separate nodes without lightmap whose origin is their pivot:

    <name>_viga      walking beam + horse head     rotates about the saddle bearing
    <name>_manivela  cranks + counterweights       rotates about the crank shaft
    <name>_biela     pitman arms + equalizer       hangs from the tail bearing, driven by the wrist pins
    <name>_barra     carrier bar + polished rod    slides up and down under the horse head

Everything is modelled in the rest pose: beam level, cranks horizontal pointing away from the samson post.
"""
import cfg
from cfg import *
import math
import numpy as np
import kit as K
from kit import M

LINK = dict(pivot=(0.0, 3.0), tail=(-1.75, 2.94), crank=(-1.75, 1.15), r=0.40, head_r=2.60, carrier=1.52)
LINK["L"] = math.hypot(LINK["r"], LINK["tail"][1] - LINK["crank"][1])       # pitman length: beam level with the cranks horizontal
LINK["pin"] = (LINK["crank"][0] - LINK["r"], LINK["crank"][1])              # wrist pin at rest (crank angle = pi)

# paint (linear)
AMA = (0.80, 0.47, 0.025)
AZU = (0.014, 0.085, 0.36)
OSC = (0.055, 0.055, 0.06)
GRI = (0.40, 0.41, 0.42)
ROJ = (0.55, 0.035, 0.02)
ACE = (0.62, 0.63, 0.64)

JACKS = dict(
    balancinA=dict(x=1.30, d=40.3, psi=math.pi, sc=1.0, main=AMA, second=AZU, fase=0.0),
    balancinB=dict(x=-3.55, d=45.9, psi=math.radians(240.0), sc=0.8, main=AZU, second=AMA, fase=2.2),
)


def solve(theta, L=LINK):
    """Beam angle (rad, positive = head up) and pitman angle for a crank angle theta (from +u toward +w)."""
    B = np.array(L["pivot"]); T0 = np.array(L["tail"]) - B; C = np.array(L["crank"])
    pin = C + L["r"] * np.array([math.cos(theta), math.sin(theta)])
    lo, hi = -0.6, 0.6                                                       # tail angle: positive phi lifts the head = lowers the tail
    f = lambda phi: np.linalg.norm(B + np.array([T0[0] * math.cos(phi) - T0[1] * math.sin(phi), T0[0] * math.sin(phi) + T0[1] * math.cos(phi)]) - pin) - L["L"]
    flo, fhi = f(lo), f(hi)
    for _ in range(60):
        mid = (lo + hi) / 2
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi, fhi = mid, fm
    phi = (lo + hi) / 2
    tail = B + np.array([T0[0] * math.cos(phi) - T0[1] * math.sin(phi), T0[0] * math.sin(phi) + T0[1] * math.cos(phi)])
    gam = math.atan2(tail[1] - pin[1], tail[0] - pin[0])
    return phi, gam, pin, tail


def frame(j, z0):
    return K.trans(j["x"], j["d"], z0) @ K.rot_z(j["psi"]) @ K.scale(j["sc"])


def _static(mb, j):
    main, second = j["main"], j["second"]
    # ---- pad
    M(mb, "concreto", col=(0.93, 0.92, 0.88))
    K.slab(mb, (-3.95, -0.95, -0.55), (0.95, 0.95, 0.0), faces="xXyYZ")
    # ---- skid
    M(mb, "balancin", col=second)
    for sv in (-1, 1):
        K.slab(mb, (-3.85, sv * 0.50 - 0.08, 0.0), (0.85, sv * 0.50 + 0.08, 0.20), faces="xXyYZ")
    for u in (-3.6, -2.75, -1.1, 0.6):
        K.slab(mb, (u - 0.07, -0.42, 0.03), (u + 0.07, 0.42, 0.17), faces="xXZ")
    # ---- samson post
    mb.set(col=main)
    apex = 2.86
    legs = []
    for sv in (-1, 1):
        for (ub, ut) in ((0.62, 0.10), (-0.95, -0.10)):
            a = np.array([ub, sv * 0.55, 0.20]); b = np.array([ut, sv * 0.17, apex])
            K.beam(mb, a, b, 0.11, 0.11, up=(0, sv, 0.2))
            legs.append((a, b))
    t = (1.45 - 0.2) / (apex - 0.2)
    q = [a + (b - a) * t for a, b in legs]                                    # (front -v, rear -v, front +v, rear +v)
    for a, b in ((q[0], q[1]), (q[2], q[3]), (q[0], q[2]), (q[1], q[3])):
        K.beam(mb, a, b, 0.06, 0.06)
    for sv, (i0, i1) in ((-1, (1, 0)), (1, (3, 2))):                          # diagonals on both sides
        K.beam(mb, legs[i0][0] + (0, 0, 0.05), q[i1], 0.05, 0.05)
    K.slab(mb, (-0.26, -0.30, apex - 0.02), (0.26, 0.30, apex + 0.05))
    for sv in (-1, 1):
        K.slab(mb, (-0.10, sv * 0.22 - 0.04, apex + 0.05), (0.10, sv * 0.22 + 0.04, 3.02), faces="xXyYZ")
    mb.set(col=OSC)
    mb.cyl((0, -0.27, 3.0), (0, 0.27, 3.0), 0.085, n=10)
    # ladder on the rear legs
    mb.set(col=main)
    for k in range(6):
        tt = 0.12 + 0.14 * k
        a = legs[1][0] + (legs[1][1] - legs[1][0]) * tt; b = legs[3][0] + (legs[3][1] - legs[3][0]) * tt
        K.beam(mb, a + (-0.06, 0, 0), b + (-0.06, 0, 0), 0.03, 0.03)
    # ---- gear reducer on its pedestal
    mb.set(col=second)
    K.slab(mb, (-2.35, -0.42, 0.20), (-1.15, 0.42, 0.74), faces="xXyYZ")
    K.slab(mb, (-2.25, -0.36, 0.74), (-1.25, 0.36, 1.47), faces="xXyYZ")
    K.slab(mb, (-2.08, -0.28, 1.47), (-1.42, 0.28, 1.60), faces="xXyYZ")
    mb.set(col=OSC)
    C = LINK["crank"]
    mb.cyl((C[0], -0.70, C[1]), (C[0], 0.70, C[1]), 0.065, n=10)
    # ---- belt guard and motor
    mb.set(col=main)
    guard = [(-3.66, 0.40), (-1.82, 0.80), (-1.82, 1.64), (-3.66, 0.96)]
    K.extrude(mb, guard, (0, -0.56, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), 0.11)
    mb.set(col=second)
    K.slab(mb, (-3.72, -0.44, 0.20), (-3.08, 0.26, 0.40), faces="xXyYZ")
    mb.set(col=GRI)
    mb.cyl((-3.40, -0.46, 0.66), (-3.40, 0.24, 0.66), 0.24, n=12)
    K.slab(mb, (-3.52, -0.10, 0.88), (-3.28, 0.10, 1.00))
    # brake lever
    mb.set(col=ROJ)
    K.beam(mb, (-1.22, 0.50, 0.72), (-0.92, 0.50, 1.46), 0.035, 0.035)
    K.slab(mb, (-0.95, 0.47, 1.44), (-0.87, 0.53, 1.56))
    # ---- wellhead under the horse head
    ur = LINK["head_r"]
    mb.set(col=GRI)
    mb.cyl((ur, 0, -0.45), (ur, 0, 0.42), 0.11, n=10, caps=(False, True))
    mb.cyl((ur, 0, 0.42), (ur, 0, 0.47), 0.17, n=10)
    mb.cyl((ur, 0, 0.47), (ur, 0, 0.72), 0.085, n=8, caps=(False, True))
    mb.cyl((ur, 0, 0.72), (ur, 0, 0.86), 0.075, n=8, caps=(False, True))
    mb.cyl((ur, 0, 0.86), (ur, 0, 1.02), 0.05, n=8)
    mb.cyl((ur, 0.0, 0.62), (ur, 0.50, 0.62), 0.05, n=8, caps=(False, False))
    mb.cyl((ur, 0.50, 0.62), (ur, 0.80, 0.30), 0.05, n=8, caps=(False, False))
    mb.cyl((ur, 0.80, 0.30), (ur, 0.80, -0.45), 0.05, n=8, caps=(False, False))
    mb.cyl((ur, 0.22, 0.62), (ur, 0.36, 0.62), 0.075, n=8)
    mb.set(col=OSC)
    mb.cyl((ur, 0.29, 0.62), (ur, 0.29, 0.86), 0.012, n=5, caps=(False, False))
    mb.set(col=ROJ)
    mb.cyl((ur, 0.29, 0.85), (ur, 0.29, 0.875), 0.12, n=12)


def _beam(mb, j):
    main = j["main"]
    M(mb, "balancin", col=main)
    # I beam
    K.slab(mb, (-1.95, -0.10, 3.08), (1.98, 0.10, 3.115))
    K.slab(mb, (-1.95, -0.018, 3.115), (1.98, 0.018, 3.385), faces="yYxX")
    K.slab(mb, (-1.95, -0.10, 3.385), (1.98, 0.10, 3.42))
    for u in (-1.2, -0.6, 0.6, 1.2):                                           # stiffeners
        K.slab(mb, (u - 0.012, -0.095, 3.115), (u + 0.012, 0.095, 3.385), faces="xXyY")
    K.slab(mb, (-0.22, -0.13, 3.02), (0.22, 0.13, 3.08), faces="xXyYz")        # saddle
    K.slab(mb, (-1.88, -0.13, 2.98), (-1.62, 0.13, 3.08), faces="xXyYz")       # tail bearing
    # horse head: two side plates, the arc face, top, back and bottom
    R = LINK["head_r"]; B = LINK["pivot"]
    a0, a1 = math.radians(-18.5), math.radians(19.0)
    arc = [(R * math.cos(a), B[1] + R * math.sin(a)) for a in np.linspace(a0, a1, 9)]
    back = [(2.06, 3.80), (1.84, 3.50), (1.84, 3.05)]
    poly = np.array(arc + back)
    c = poly.mean(0)
    hw = 0.13
    for sv in (-1, 1):
        P = np.array([[c[0], sv * hw, c[1]]] + [[p[0], sv * hw, p[1]] for p in poly])
        n = len(poly)
        T = [[0, 1 + i, 1 + (i + 1) % n] if sv < 0 else [0, 1 + (i + 1) % n, 1 + i] for i in range(n)]
        ST = np.column_stack([P[:, 0] - poly[:, 0].min(), P[:, 2] - poly[:, 1].min()]) + [0.9 * (sv > 0), 0]
        mb.raw(P, T, ST * mb.uvs, ST, "new")
    Pa = np.array([[[p[0], -hw, p[1]] for p in arc], [[p[0], hw, p[1]] for p in arc]])
    mb.set(col=tuple(np.array(main) * 0.8))
    K.patch(mb, Pa, hint=(1, 0, 0))
    mb.set(col=main)
    seq = [arc[-1]] + back + [arc[0]]
    for a, b in zip(seq[:-1], seq[1:]):
        mid = (np.array(a) + np.array(b)) / 2 - c
        K.fquad(mb, (a[0], -hw, a[1]), (b[0], -hw, b[1]), (b[0], hw, b[1]), (a[0], hw, a[1]), (mid[0], 0, mid[1]))
    # the bridle on the face of the arc (two dark cables)
    mb.set(col=OSC)
    for sv in (-1, 1):
        pts = [(R * math.cos(a) + 0.012, sv * 0.08, B[1] + R * math.sin(a)) for a in np.linspace(a0 + 0.02, a1 - 0.02, 7)]
        mb.tube(pts, 0.012, n=4)


def _tabla(mb, R):
    """What the students wired to the beam: a board that says what it is worth to hit it.  It looks at the plate and rocks with the beam."""
    if not R or "jonron" not in R:
        return
    w, h = R["jonron"]["size"]; u0, v0, u1, v1 = R["jonron"]["uv"]
    lo, hi = 3.25 - h / 2, 3.25 + h / 2
    M(mb, "balancin", col=(0.60, 0.58, 0.52))
    K.slab(mb, (-w / 2, 0.104, lo), (w / 2, 0.128, hi))
    mb.set(col=OSC)
    for u in (-0.86, 0.86):                                                    # the wire
        K.slab(mb, (u - 0.008, -0.106, lo - 0.004), (u + 0.008, 0.132, hi + 0.004), faces="xXyYzZ")
    M(mb, "rotulos", col=(1, 1, 1))
    P = [(w / 2, 0.134, lo), (-w / 2, 0.134, lo), (-w / 2, 0.134, hi), (w / 2, 0.134, hi)]          # +u is the left side seen from the plate
    K.fquad(mb, *P, (0, 1, 0), uv=[(u0, v0), (u1, v0), (u1, v1), (u0, v1)])


def _crank(mb, j):
    C = LINK["crank"]
    for sv in (-1, 1):
        M(mb, "balancin", col=j["main"])
        arm = [(0.18, -0.14), (0.18, 0.14), (-0.56, 0.11), (-0.56, -0.11)]
        K.extrude(mb, arm, (C[0], sv * 0.60, C[1]), (1, 0, 0), (0, 0, 1), (0, 1, 0), 0.07)
        mb.set(col=OSC)
        cw = [(-0.42, -0.34), (-0.42, 0.34), (-0.86, 0.34), (-1.02, 0.18), (-1.02, -0.18), (-0.86, -0.34)]
        K.extrude(mb, cw[::-1], (C[0], sv * 0.60, C[1]), (1, 0, 0), (0, 0, 1), (0, 1, 0), 0.17)
        mb.set(col=ACE)
        p = LINK["pin"]
        mb.cyl((p[0], sv * 0.62, p[1]), (p[0], sv * 0.80, p[1]), 0.04, n=8)


def _pitman(mb, j):
    p = LINK["pin"]; T = LINK["tail"]
    M(mb, "balancin", col=OSC)
    for sv in (-1, 1):
        K.beam(mb, (p[0], sv * 0.74, p[1]), (T[0], sv * 0.74, T[1]), 0.05, 0.07, up=(1, 0, 0))
        K.slab(mb, (p[0] - 0.07, sv * 0.74 - 0.035, p[1] - 0.07), (p[0] + 0.07, sv * 0.74 + 0.035, p[1] + 0.07))
    mb.set(col=j["main"])
    K.slab(mb, (T[0] - 0.05, -0.80, T[1] - 0.05), (T[0] + 0.05, 0.80, T[1] + 0.05))


def _rod(mb, j):
    ur = LINK["head_r"]; wc = LINK["carrier"]
    M(mb, "balancin", col=OSC)
    K.slab(mb, (ur - 0.06, -0.15, wc - 0.03), (ur + 0.06, 0.15, wc + 0.03))
    K.slab(mb, (ur - 0.035, -0.035, wc + 0.03), (ur + 0.035, 0.035, wc + 0.11))
    for sv in (-1, 1):
        mb.tube([(ur + 0.012, sv * 0.08, wc), (ur + 0.012, sv * 0.08, LINK["pivot"][1])], 0.012, n=4)
    mb.set(col=ACE)
    mb.tube([(ur, 0, 0.10), (ur, 0, wc + 0.22)], 0.018, n=6)


def build(mb, meta):
    import build as BD
    p = os.path.join(WORK, "rotulos.json")
    R = load_json(p)["rects"] if os.path.exists(p) else None
    for name, j in JACKS.items():
        z0 = BD.island_h(j["x"], j["d"]) + 0.30                      # the pad stands proud of the grass
        F = frame(j, z0)
        sc = j["sc"]
        with K.xf(mb, F):
            mb.set(node="balancin", lm=1, dens=0.6, nolm=False)
            _static(mb, j)
            mb.set(nolm=True)
            for part, fn in (("viga", _beam), ("manivela", _crank), ("biela", _pitman), ("barra", _rod)):
                mb.set(node=f"{name}_{part}")
                fn(mb, j)
                if name == "balancinA" and part == "viga":
                    _tabla(mb, R)
            mb.set(nolm=False)
        # ---- pivots and linkage data (game coordinates)
        W = lambda u, v, w: (F @ np.array([u, v, w, 1.0]))[:3]
        G = lambda p: [round(float(x), 4) for x in b2g(p)]
        piv = dict(viga=W(LINK["pivot"][0], 0, LINK["pivot"][1]), manivela=W(LINK["crank"][0], 0, LINK["crank"][1]),
                   biela=W(LINK["pin"][0], 0, LINK["pin"][1]), barra=W(LINK["head_r"], 0, LINK["carrier"]))
        for part, p in piv.items():
            meta.parent_pivots[f"{name}_{part}"] = p
        u_w = F[:3, 0] / sc; v_w = F[:3, 1] / sc
        head = W(2.22, 0, 3.02)
        meta.animados[name] = dict(
            tipo="balancin", escala=sc, fase=j["fase"], golpes_por_minuto=8,
            nodos={k: f"{name}_{k}" for k in piv}, lightmap=False,
            u=G(u_w), eje=G(-v_w), arriba=[0, 1, 0],
            pivote_viga=G(piv["viga"]), centro_manivela=G(piv["manivela"]), radio_manivela=round(LINK["r"] * sc, 4),
            cola=G(W(LINK["tail"][0], 0, LINK["tail"][1])), largo_biela=round(LINK["L"] * sc, 4),
            pasador_reposo=G(piv["biela"]), angulo_manivela_reposo=round(math.pi, 5),
            radio_cabeza=round(LINK["head_r"] * sc, 4), barra=dict(x=G(piv["barra"])[0], z=G(piv["barra"])[2], y_reposo=G(piv["barra"])[1]),
            cabeza_reposo=G(head), boca_pozo=G(W(LINK["head_r"], 0, 1.02)),      # top of the stuffing box: where a well would blow
        )
        A = meta.animados[name]
        uu, yy = np.array(A["u"]), np.array(A["arriba"])
        pv, cc, tl = np.array(A["pivote_viga"]), np.array(A["centro_manivela"]), np.array(A["cola"])
        av = tl - pv; la = float(np.linalg.norm(av)); a0 = math.atan2(av @ yy, av @ uu)
        dv = np.array(A["pasador_reposo"]) - pv
        wrap = lambda t: (t + math.pi) % (2 * math.pi) - math.pi
        sg = 1.0 if wrap(a0 - math.atan2(dv @ yy, dv @ uu)) >= 0 else -1.0
        phis = []
        for th in np.linspace(0, 2 * math.pi, 361):
            dv = cc + A["radio_manivela"] * (math.cos(th) * uu + math.sin(th) * yy) - pv
            ld = float(np.linalg.norm(dv))
            bb = math.acos(max(-1.0, min(1.0, (la * la + ld * ld - A["largo_biela"] ** 2) / (2 * la * ld))))
            phis.append(wrap(math.atan2(dv @ yy, dv @ uu) + sg * bb - a0))
        A["signo_rama"] = sg
        A["phi_rango"] = [round(min(phis), 4), round(max(phis), 4)]
        A["recorrido_cabeza"] = round((max(phis) - min(phis)) * A["radio_cabeza"], 3)
        # ---- colliders (boxes turned with the jack)
        def obox(lo, hi, nm):
            lo = np.array(lo, float); hi = np.array(hi, float)
            c = W(*((lo + hi) / 2)); s = (hi - lo) * sc
            meta.box(c - s / 2, c + s / 2, "prop", f"{name}_{nm}", rotz=round(j["psi"], 4))

        obox((-3.95, -0.95, -0.4), (0.95, 0.95, 0.22), "base")
        obox((-3.75, -0.62, 0.2), (-1.05, 0.82, 1.75), "motor")
        obox((-0.75, -0.45, 0.2), (0.5, 0.45, 3.05), "torre")
        obox((-1.95, -0.14, 3.02), (2.0, 0.14, 3.45), "viga")
        obox((1.84, -0.15, 2.15), (2.62, 0.15, 3.86), "cabeza")
        obox((LINK["head_r"] - 0.2, -0.2, -0.4), (LINK["head_r"] + 0.2, 0.9, 1.05), "pozo")
        if name == "balancinA":
            meta.mark("balancin", head, r=0.9, premio="jonron", jack=name,
                      note="centre of the horse head of the yellow pump jack at rest; a cap that hits it in the air is a home run")
    meta.animados["_como"] = (
        "All points are world positions at rest; the mechanism lives in the plane (u, arriba); eje = u x arriba, so a right handed turn about eje takes u toward arriba. "
        "Crank: th = angulo_manivela_reposo + fase + w t, w = 2 pi golpes_por_minuto / 60; pin = centro_manivela + radio_manivela (cos th u + sin th arriba). "
        "Beam: with a = cola - pivote_viga and d = pin - pivote_viga, A0 = atan2(a.arriba, a.u), D = atan2(d.arriba, d.u), "
        "B = acos((|a|^2 + |d|^2 - largo_biela^2) / (2 |a| |d|)); the tail sits at angle A = D + signo_rama * B and the beam angle is phi = A - A0 (0 at rest, positive lifts the horse head). "
        "Then: viga.quaternion = axisAngle(eje, phi); manivela.quaternion = axisAngle(eje, th - angulo_manivela_reposo); "
        "biela.position = pin and biela.quaternion = axisAngle(eje, g - g0), where tail = pivote_viga + |a| (cos A u + sin A arriba), "
        "g = atan2((tail - pin).arriba, (tail - pin).u) and g0 is the same with cola and pasador_reposo; "
        "barra.position.y = barra.y_reposo + radio_cabeza * phi (the rod hangs from the arc of the horse head, x and z do not change). "
        "phi stays inside phi_rango; the horse head centre is cabeza_reposo turned by phi about pivote_viga; "
        "boca_pozo is the top of the stuffing box of the well, where the polished rod goes into the ground. "
        "The node origins are the pivots and all four nodes have identity rotation at rest: move the parent nodes named in nodos, not the meshes.")
