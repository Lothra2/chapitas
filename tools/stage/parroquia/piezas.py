"""Loose parts of the cars and of the sound systems: wheels, mirrors, seats, loudspeakers, amplifiers, neon.  Everything is added with
the current transform of the mesh builder."""
import math
import numpy as np
import kit as K
from kit import rgb
from lamina import Malla, rejilla, sd_poli, redondo, ss

TAU = 2 * math.pi
GOMA = (.020, .020, .021)


def _eje_x(sg=1.0):
    """Basis whose third column (the axis of a lathe) is +x (sg = 1) or -x."""
    return np.array([[0, 0, sg], [sg, 0, 0], [0, 1.0, 0]], float) if sg > 0 else np.array([[0, 0, -1.0], [-1.0, 0, 0], [0, 1.0, 0]], float)


_ASPAS = {}


def _cara_rin(estilo, n):
    """Face of a wheel of radius 1 cut with its openings: vertices (in-plane x, y, depth), triangles and the strip of the cut."""
    k = (estilo, n)
    if k in _ASPAS:
        return _ASPAS[k]

    def ev(S):
        a, r = S[:, 0], S[:, 1]
        z = dict(aspas=-.10 + .16 * r ** 2 - .10 * np.exp(-(r / .16) ** 2), multi=-.20 + .26 * r ** 2, fierro=-.18 + .10 * np.cos((r - .55) * 5.0), plato=-.02 - .10 * r ** 2 + .05 * np.exp(-(r / .3) ** 2))[estilo]
        return np.stack([np.cos(a) * r, np.sin(a) * r, z], 1)
    na = dict(aspas=20, multi=30, fierro=24, plato=16)[estilo] if n > 1 else dict(aspas=10, multi=20, fierro=16, plato=12)[estilo]
    rs = [.0, .20, .52, .90, 1.0] if n > 1 else [0, .22, .90, 1.0]
    if estilo == "plato":
        rs = [0, .3, .7, 1.0]
    if estilo == "fierro":
        rs, na = [0, .2, .68, 1.0], 16
    S, T = rejilla(np.linspace(0, TAU, na + 1), np.array(rs)); M = Malla(ev, S, T[:, [0, 2, 1]], (S[:, 0] < 1e-9) | (S[:, 0] > TAU - 1e-9)); M.limpia()

    def f(P, S):
        a, r = S[:, 0], S[:, 1]
        if estilo == "aspas":                                   # five wide spokes that open towards the rim
            p = TAU / 5; b = np.abs((a / p + .5) % 1 - .5) * p; return np.maximum(np.maximum(.20 - r, r - .90), (.105 + .05 * r) - r * np.sin(np.minimum(b, 1.5)))
        if estilo == "multi":
            p = TAU / 10; b = np.abs((a / p + .5) % 1 - .5) * p; return np.maximum(np.maximum(.27 - r, r - .91), .055 - r * np.sin(b))
        if estilo == "fierro":                                  # steel wheel with eight holes
            p = TAU / 8; b = ((a / p + .5) % 1 - .5) * p; return np.hypot(r * np.cos(b) - .68, r * np.sin(b)) - .125
        return np.full(len(r), 1.0)
    if estilo != "plato":
        M.corta("hueco", f)
    P = M.P(); h = M.tag("hueco"); E = M.borde(h) if h.any() else np.zeros((0, 2), int); T = M.T[~h]
    N = -M.normales(); Q = None
    if len(E):
        a, b = E[:, 0], E[:, 1]; d = np.array([0, 0, -.16]); Q = np.stack([P[b], P[a], P[a] + d, P[b] + d], 1).reshape(-1, 3)
    _ASPAS[k] = (P, N, T, Q); return _ASPAS[k]


def rueda(mb, x, y, r, ancho, sg, estilo="aspas", n=2, col=(.62, .63, .65), giro=0.0, metal=True, vira=0.0):
    """Wheel centred at (x, y, r) whose outside looks to sg * x.  n = level of detail 0..2."""
    seg = (10, 15, 22)[n]; w = ancho / 2; R = r * (.70 if estilo in ("aspas", "multi") else .62)
    prof = [(R * .985, .76 * w), (R * 1.08, .96 * w), (r * .93, .97 * w), (r, .62 * w), (r, -.62 * w), (r * .93, -.95 * w)]
    if n == 0:
        prof = [(R * .985, .76 * w), (r * .88, 1.0 * w), (r, .62 * w), (r, -.7 * w), (R, -.9 * w)]
    M = K.trans(x, y, r) @ K.rot_z(vira)
    with K.xf(mb, M):
        ax = _eje_x(sg)
        with K.state(mb, mat="carro_negro", dens=mb.dens * .5):
            K.lathe(mb, (0, 0, 0), prof[::-1], n=seg, col=GOMA, axis=ax)
        with K.state(mb, mat="carro_negro", dens=mb.dens * .5):
            K.lathe(mb, (0, 0, 0), [(.02, -.25 * w), (R * .99, -.25 * w)], n=max(8, seg // 2), col=(.012, .012, .013), axis=ax)       # behind the spokes
        with K.state(mb, mat="carro_rin" if metal else "carro_detalle", dens=mb.dens * .5):
            K.lathe(mb, (0, 0, 0), [(R * .90, -.05 * w), (R * .94, .62 * w), (R, .80 * w)] if n else [(R * .92, .2 * w), (R, .80 * w)], n=seg, col=col, axis=ax)
            if n:
                K.lathe(mb, (0, 0, 0), [(R * .62, -.06 * w), (.03, -.05 * w)], n=12, col=(.20, .20, .21), axis=ax)                                                        # brake disc
            P, N, T, Q = _cara_rin(estilo, n); ca, sa = math.cos(giro), math.sin(giro)
            def lleva(p):
                q = np.stack([p[:, 0] * ca - p[:, 1] * sa, p[:, 0] * sa + p[:, 1] * ca, p[:, 2] * w * 1.9 + .62 * w / (R * .93) * 1.0 * (R * .93)], 1); q[:, :2] *= R * .935
                return q @ ax.T
            Pw = lleva(P); ch = mb.new_chart(); mb.raw(Pw, T, None, P[:, :2] * R, ch, col)
            if Q is not None and n > 1:
                Qw = lleva(Q); i = np.arange(len(Q) // 4)[:, None] * 4
                mb.raw(Qw, np.concatenate([i + [0, 1, 2], i + [0, 2, 3]]), None, Q[:, :2] * R, ch, tuple(c * .55 for c in col), borrow=True)
            if n:
                K.lathe(mb, tuple(ax @ np.array([0, 0, (.62 - .30) * w])), [(R * .13, 0), (R * .11, .07 * w + .004), (0, .07 * w + .006)], n=7, col=tuple(c * .8 for c in col), axis=ax)


def espejo(mb, x, y, h, sg, col, n=2):
    """Door mirror: a rounded shell with its glass at the back."""
    seg = 8 if n > 1 else 6
    with K.xf(mb, K.trans(x + sg * .115, y, h) @ K.rot_z(-sg * .12) @ K.scale(.088, .055, .060)):
        with K.state(mb, mat="carro_detalle", dens=mb.dens * .4):
            an = np.linspace(-math.pi / 2, math.pi / 2, 5 if n > 1 else 3); K.lathe(mb, (0, 0, 0), [(math.cos(a) if abs(a) < 1.5 else .0, math.sin(a)) for a in an], n=seg, col=col, axis=np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]).T)
    with K.state(mb, mat="carro_detalle", dens=mb.dens * .4):
        K.beam(mb, (x - sg * .01, y + .01, h - .025), (x + sg * .06, y + .005, h - .015), .05, .03, col=(.03, .03, .03))
    with K.state(mb, mat="carro_cromo", dens=mb.dens * .3):
        K.obox(mb, (x + sg * .115 - .066, y - .056, h - .042), (1, 0, 0), (0, 1, 0), (0, 0, 1), (.132, .004, .084), faces="y")


def asiento(mb, x, y, h, col, w=.46):
    """Front seat seen through dark glass."""
    K.obox(mb, (x - w / 2, y, h), (1, 0, 0), (0, 1, .12), (0, -.12, 1), (w, .48, .15), col=col, faces="xXYZ")
    K.obox(mb, (x - w / 2, y - .02, h + .10), (1, 0, 0), (0, .97, .25), (0, -.25, .97), (w, .13, .56), col=col, faces="xXyYZ")
    K.obox(mb, (x - .12, y - .17, h + .67), (1, 0, 0), (0, .97, .2), (0, -.2, .97), (.24, .09, .17), col=col, faces="xXyYZ")


def habitaculo(mb, cu, col=(.045, .043, .042), n=2):
    """Dark inside: floor, seats, dashboard and steering wheel (what the tinted windows let through)."""
    m = cu.m; yA, yR = m["B"][0][1], m["B"][-1][1]; ws = m["B"][5][0] - .05; h0 = m["piso"] + .16; hb = float(cu.h_capo(0, (yA + yR) / 2)); yt = m["A"][0][1]
    with K.state(mb, mat="carro_forro", dens=mb.dens * .25):
        mb.box((-ws, yR + .1, h0 - .02), (ws, yA - .1, h0), faces="Z", col=(.02, .02, .02))
        mb.box((-ws, yA - .62, h0), (ws, yA - .30, hb - .02), faces="yZ", col=(.03, .03, .032))
        ya = yt - .60
        for sg in (-1, 1):
            asiento(mb, sg * .36, ya, h0 + .12, col)
        if yt - m["A"][-1][1] > 1.1:
            K.obox(mb, (-.60, ya - .86, h0 + .28), (1, 0, 0), (0, .95, .3), (0, -.3, .95), (1.2, .14, .52), col=col, faces="xXyYZ")
        if n > 1:
            c = np.array([-.36, yA - .74, hb + .02]); a = np.linspace(0, TAU, 13); e2 = np.array([0, .42, .91])
            mb.tube([c + .17 * (math.cos(t) * np.array([1, 0, 0]) + math.sin(t) * e2) for t in a], .012, n=4, col=(.02, .02, .02))


# ------------------------------------------------------------------ sound
def corneta(mb, c, r, ex, ey, n=20, cono=(.030, .030, .033), aro=(.42, .43, .45), domo=None, cono_h=1.0):
    """Loudspeaker on a panel: centre c, the panel spans (ex, ey) and looks along ex x ey."""
    ex = np.asarray(ex, float); ey = np.asarray(ey, float); A = np.stack([ex, ey, np.cross(ex, ey)], 1); d = r * .30 * cono_h
    pr = [(r * 1.10, .001), (r * 1.09, .012), (r * .99, .014), (r * .97, .008), (r * .90, .020), (r * .82, .008), (r * .34, -d), (r * .30, -d + .004), (r * .16, -d + .022), (0, -d + .028)]
    dm = cono if domo is None else domo
    cs = [aro, aro, aro, (.012, .012, .012), (.02, .02, .021), (.012, .012, .012), cono, dm, dm, dm]
    if r < .1:
        n = max(7, int(n * .55))
    if n <= 20 and r >= .1:
        q = [0, 1, 2, 4, 5, 6, 8, 9]; pr, cs = [pr[i] for i in q], [cs[i] for i in q]
    if n <= 14:
        q = [0, 2, 4, 6, 7] if len(pr) == 8 else [0, 2, 6, 8, 9]; pr, cs = [pr[i] for i in q], [cs[i] for i in q]
    with K.state(mb, mat="parlante", dens=mb.dens * .8):
        K.lathe(mb, c, pr, n=n, cols=[tuple(x) + (1.0,) for x in cs], axis=A)


def caja_som(mb, x0, x1, y0, prof, h0, h1, col, borde=None, inclina=0.0):
    """Speaker box whose front panel looks to -y."""
    with K.state(mb, mat="carro_forro", dens=mb.dens * .8):
        mb.box((x0, y0, h0), (x1, y0 + prof, h1), faces="xXyZ", one_chart=True, col=col)
    if borde:
        with K.state(mb, mat="carro_detalle", dens=mb.dens * .4):
            t = .014
            for a, b in (((x0, h0), (x1, h0 + t)), ((x0, h1 - t), (x1, h1)), ((x0, h0), (x0 + t, h1)), ((x1 - t, h0), (x1, h1))):
                mb.box((a[0], y0 - .006, a[1]), (b[0], y0, b[1]), faces="xXyzZ", one_chart=True, col=borde)


def planta(mb, x, y, h, w, a, col=(.55, .56, .58), prof=.05):
    """Amplifier: finned heat sink with its light, lying against a panel that looks to -y."""
    with K.state(mb, mat="carro_rin", dens=mb.dens * .8):
        mb.box((x - w / 2, y - prof, h - a / 2), (x + w / 2, y, h + a / 2), faces="xXyzZ", one_chart=True, col=col)
        k = max(3, int(a / .028))
        for i in range(k):
            z = h - a / 2 + (i + .5) * a / k
            if abs(z - h) > .022:
                mb.box((x - w * .47, y - prof - .010, z - .004), (x + w * .47, y - prof, z + .004), faces="yzZ", one_chart=True, col=tuple(c * .8 for c in col))
    with K.state(mb, mat="carro_detalle", dens=mb.dens * .5):
        mb.box((x - w * .36, y - prof - .003, h - .017), (x + w * .36, y - prof, h + .017), faces="y", col=(.02, .02, .02))


def medidor(mb, x, y, h, w, a):
    """LED level meter: ten columns drawn by the game from uv 0..1."""
    with K.state(mb, mat="carro_detalle", dens=mb.dens * .5):
        mb.box((x - w / 2 - .012, y - .012, h - a / 2 - .012), (x + w / 2 + .012, y, h + a / 2 + .012), faces="xXyzZ", one_chart=True, col=(.012, .012, .013))
    with K.state(mb, mat="luz_eq"):
        P = [(x - w / 2, y - .0135, h - a / 2), (x + w / 2, y - .0135, h - a / 2), (x + w / 2, y - .0135, h + a / 2), (x - w / 2, y - .0135, h + a / 2)]
        mb.raw(P, [[0, 1, 2], [0, 2, 3]], [[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 0], [w, 0], [w, a], [0, a]], "new", (1, 1, 1))


def neon(mb, pts, color, r=.011):
    with K.state(mb, mat="luz_r_" + color, nolm=True):
        mb.tube(pts, r, n=5, caps=True)


def cono_tuit(mb, x, y, h, r=.035, col=(.75, .76, .78)):
    """Bullet tweeter."""
    with K.state(mb, mat="carro_rin", dens=mb.dens * .5):
        K.lathe(mb, (x, y, h), [(r * 1.2, 0), (r * 1.15, .012), (r * .8, .010), (r * .3, .004), (r * .22, .03), (0, .042)], n=10, col=col, axis=np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]).T)
