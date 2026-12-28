"""Assembly of a car of La Parroquia: cuts the sheets of coche.py, opens the lid, adds glass, lamps, wheels, cabin, sound system
and puts everything in the mesh builder.  Car space: x right, y forward (0 = rear bumper), z up."""
import math
import numpy as np
import coche as CO
import lamina as LA
from lamina import ss, Malla, rejilla, sd_poli, redondo
import kit as K
from kit import rgb

TAU = 2 * math.pi
_PZ = {}


# ------------------------------------------------------------------ sampling
def _reparte(x, costo):
    """Positions along x (dense samples) with about one unit of cost between neighbours."""
    c = np.concatenate([[0], np.cumsum(costo)]); n = max(2, int(math.ceil(c[-1])))
    return np.interp(np.linspace(0, c[-1], n + 1), c, x)


def _giro(d):
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); return np.abs(np.diff(a))


def columnas(cu, det):
    """u of the stations of the sides, from nose to tail."""
    m = cu.m; u = np.linspace(0, cu.C.m, 1601); p = cu.C(u); d = np.diff(p, axis=0); ds = np.linalg.norm(d, axis=1)
    th = np.concatenate([[0], _giro(d)]); y = (p[1:, 1] + p[:-1, 1]) / 2; x = p[1:, 0]
    esp = np.full(len(ds), det["esp"])
    for yw in m["ruedas"]:
        esp = np.where((np.abs(y - yw) < m["ra"] + .09) & (x > .5), det["esp_r"], esp)
    return _reparte(u, ds / esp + th / math.radians(det["ang"]))


def filas(ev, uu, det):
    """t of the rows of a wall: enough for the profile at every station of uu."""
    t = np.linspace(0, 1, 801); c = np.zeros(800)
    for u in uu:
        p = ev(np.stack([np.full(801, u), t], 1)); d = np.diff(p, axis=0); ds = np.linalg.norm(d, axis=1)
        g = np.arccos(np.clip((d[1:] * d[:-1]).sum(1) / np.maximum(ds[1:] * ds[:-1], 1e-16), -1, 1))
        c = np.maximum(c, ds / det["esp_h"] + np.concatenate([[0], g]) / math.radians(det["ang_h"]))
    return _reparte(t, c)


DET = dict(
    cerca=dict(esp=.36, esp_r=.095, ang=17.0, esp_h=.20, ang_h=30.0, nv=(-1, -.74, 0, .74, 1), gesp=.30, gang=17.0, rueda=2, cono=20),
    medio=dict(esp=.55, esp_r=.13, ang=24.0, esp_h=.32, ang_h=80.0, nv=(-1, -.7, 0, .7, 1), gesp=.42, gang=24.0, rueda=1, cono=14),
    lejos=dict(esp=.9, esp_r=.21, ang=36.0, esp_h=.45, ang_h=130.0, nv=(-1, 0, 1), gesp=.7, gang=34.0, rueda=0, cono=10),
)


def _simetrico(u):
    u = np.asarray(u, float); return np.concatenate([-u[::-1], u[1:]])


class Hoja(Malla):
    """A sheet of a car: knows its outside, its normals and its lightmap and paint coordinates."""

    def __init__(self, cu, nombre, us, vs, fija):
        ev = dict(costado=cu.costado, tapa=cu.tapa, cabina=cu.cabina, techo=cu.techo)[nombre]
        S, T = rejilla(us, vs)
        self.signo = -1.0 if nombre in ("costado", "cabina") else 1.0
        if self.signo < 0:
            T = T[:, [0, 2, 1]]
        super().__init__(ev, S, T, None)
        self.cu, self.nombre = cu, nombre
        self.fija = fija(self.S)
        self.limpia()

    def N(self):
        cu = self.cu; S = self.S
        if self.nombre in ("tapa", "techo"):
            f = cu.h_capo if self.nombre == "tapa" else cu.h_techo; P = self.P(); e = 2e-3
            x, y = P[:, 0], P[:, 1]
            n = np.stack([-(f(x + e, y) - f(x - e, y)) / (2 * e), -(f(x, y + e) - f(x, y - e)) / (2 * e), np.ones(len(P))], 1)
            return n / np.linalg.norm(n, axis=1, keepdims=True)
        n = self.normales() * self.signo
        top = S[:, 1] > 1 - 1e-6                          # the seam with the bonnet or the roof takes the normal of that sheet
        if top.any():
            f = cu.h_capo if self.nombre == "costado" else cu.h_techo; P = self.P()[top]; e = 2e-3
            x, y = P[:, 0], P[:, 1]
            q = np.stack([-(f(x + e, y) - f(x - e, y)) / (2 * e), -(f(x, y + e) - f(x, y - e)) / (2 * e), np.ones(len(P))], 1)
            n[top] = q / np.linalg.norm(q, axis=1, keepdims=True)
        return n

    def ST(self):
        """Lightmap coordinates, metres."""
        cu = self.cu; S = self.S
        if self.nombre in ("tapa", "techo"):
            P = self.P(); return P[:, :2].copy()
        s, t = (cu.s_nariz(S), np.interp(S[:, 1], *cu._tw)) if self.nombre == "costado" else (cu.s_cab(S), np.interp(S[:, 1], *cu._tg))
        return np.stack([s * np.sign(S[:, 0]), t], 1)

    def UV(self):
        import carro_tex
        return carro_tex.uv(self.cu, self.nombre, self.S, self.P())


# ------------------------------------------------------------------ pieces of a body (car space, cached)
def _junta(P, N, T, extra):
    """Compress to the used vertices."""
    k = np.unique(T); q = np.full(len(P), -1); q[k] = np.arange(len(k))
    return P[k], N[k], q[T], [e[k] for e in extra]


def _falda(M, P, N, ST, sel, prof, hacia=None):
    """The thickness of a cut: a strip from its rim inwards.  Flat shaded, borrows the light of the rim."""
    E = M.borde(sel)
    if not len(E):
        return None
    a, b = E[:, 0], E[:, 1]; dn = -N * prof if hacia is None else np.asarray(hacia, float) * prof
    Q = np.stack([P[b], P[a], P[a] + dn[a], P[b] + dn[b]], 1).reshape(-1, 3)
    n = np.cross(P[a] - P[b], P[a] + dn[a] - P[b]); n = np.repeat(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12), 4, 0)
    st = np.stack([ST[b], ST[a], ST[a], ST[b]], 1).reshape(-1, 2)
    i = np.arange(len(E))[:, None] * 4
    return Q, n, np.concatenate([i + [0, 1, 2], i + [0, 2, 3]]), st


def cuerpo(nombre, det, abierta):
    """List of pieces dict(mat, hoja, P, N, T, UV, ST, tapa, borrow, col) of the body of a model."""
    key = (nombre, det, abierta)
    if key in _PZ:
        return _PZ[key]
    cu = CO.modelo(nombre); m = cu.m; D = DET[det]; out = []
    uc = columnas(cu, D)
    fl = filas(cu.costado, [cu.C.m * .5, 0.01, cu.C.m - .01], D)
    W = Hoja(cu, "costado", _simetrico(uc), fl, lambda S: (S[:, 1] < 1e-9) | (S[:, 1] > 1 - 1e-9))
    T = Hoja(cu, "tapa", uc, np.array(D["nv"], float), lambda S: np.abs(S[:, 1]) > 1 - 1e-9)
    ug = _reparte(np.linspace(0, cu.B.m, 1201), (lambda p, d: np.linalg.norm(d, axis=1) / D["gesp"] + np.concatenate([[0], _giro(d)]) / math.radians(D["gang"]))(None, np.diff((cu.B(np.linspace(0, cu.B.m, 1201)) + cu.A(np.linspace(0, cu.B.m, 1201))) / 2, axis=0)))
    gf = np.concatenate([[0, .14], np.linspace(.36, .62, 2), [.80, .90, 1.0]]) if det != "lejos" else np.array([0, .45, .80, 1.0])
    G = Hoja(cu, "cabina", _simetrico(ug), gf, lambda S: (S[:, 1] < 1e-9) | (S[:, 1] > 1 - 1e-9))
    H = Hoja(cu, "techo", ug, np.array(D["nv"], float), lambda S: np.abs(S[:, 1]) > 1 - 1e-9)

    # ---- what the cabin covers
    dentro = redondo(np.array(cu.B(np.linspace(0, cu.B.m, 60))), 0)
    poly = np.concatenate([dentro, (dentro * [-1, 1])[::-1]])
    p = T.P(); d = sd_poli(p[:, 0], p[:, 1], poly) < -0.035
    T.quita(d[T.T].all(1))

    # ---- cuts
    W.corta("arco", cu.f_arco)
    q = m["tapa"]
    if q:
        W.corta("tapa", cu.f_tapa("costado"))
        if q["tipo"] in ("maleta", "portalon"):
            T.corta("tapa", cu.f_tapa("tapa"))
        if q["tipo"] in ("portalon", "puerta"):
            G.corta("tapa", cu.f_tapa("cabina"))
    if m.get("cajon"):
        c = m["cajon"]
        T.corta("hueco", lambda P, S: np.maximum(np.abs(P[:, 0]) - c["x"], np.maximum(c["y0"] - P[:, 1], P[:, 1] - c["y1"])))
        T.quita(T.tag("hueco"))
    if det != "lejos":                                     # rounder corners for the windows and the lamps
        esq = [np.asarray(v) for v in m["vidrios"]["lat"]]
        esq = np.concatenate(esq)
        G.refina(lambda P, S: np.where((np.abs(S[:, 0]) > 2.3) & (np.abs(S[:, 0]) < cu.B.m - 1.9), np.hypot(P[:, 1:2] - esq[None, :, 0], P[:, 2:3] - esq[None, :, 1]).min(1), 9.0), lmin=.09 if det == "cerca" else .16, veces=2)
    for i in range(len(m["vidrios"]["lat"])):
        G.corta("lat%d" % i, cu.f_lat(i))
    G.corta("par", cu.f_par()); G.corta("lun", cu.f_lun())
    W.refina(lambda P, S: np.maximum(np.minimum(cu.f_faro(P, S), cu.f_stop(P, S)), 0), lmin=dict(cerca=.10, medio=.13, lejos=.17)[det], veces=2)      # a lamp smaller than a cell would be lost
    W.corta("faro", cu.f_faro); W.corta("stop", cu.f_stop)
    if m.get("cromado"):
        W.corta("cromo", cu.f_cromo)
    if det != "lejos":
        for i in range(len(m["parrilla"])):
            W.corta("parr%d" % i, cu.f_parrilla(i))

    vid = [k for k in G.et if k.startswith("lat") or k in ("par", "lun")]
    for h in (W, T, G, H):
        P, N, ST = h.P(), h.N(), h.ST()
        tp = h.tag("tapa") if abierta else np.zeros(len(h.T), bool)
        fuera = np.zeros(len(h.T), bool)
        nom = h.nombre
        if nom == "costado":
            arco = h.tag("arco"); fuera |= arco
            # lamps, grille, chrome: their own pieces
            for et, mat in [("faro", "carro_luces"), ("stop", "carro_luces"), ("cromo", "carro_cromo")] + [(k, "carro_negro") for k in h.et if k.startswith("parr")]:
                sel = h.tag(et) & ~arco & ~fuera
                if not sel.any():
                    continue
                fuera |= sel
                hondo = dict(faro=.004, stop=.002, cromo=0.0).get(et, .03)
                for lid in (False, True):
                    s2 = sel & (tp == lid)
                    if not s2.any():
                        continue
                    if et in ("faro", "stop"):
                        import carro_tex
                        UV = carro_tex.uv_luz(cu, et, h.S, P)
                    else:
                        UV = np.zeros((len(P), 2))
                    a, b, t, (uv, st) = _junta(P - N * hondo, N, h.T[s2], [UV, ST])
                    out.append(dict(mat=mat, hoja=nom, P=a, N=b, T=t, UV=uv, ST=st, tapa=lid, cual=et))
                if hondo > 0:
                    f = _falda(h, P, N, ST, sel, hondo + .004)
                    if f:
                        out.append(dict(mat="carro_negro", hoja=nom, P=f[0], N=f[1], T=f[2], UV=None, ST=f[3], tapa=False, borrow=True))
            f = _falda(h, P, N, ST, arco, .15, np.stack([-np.sign(P[:, 0]), np.zeros(len(P)), np.zeros(len(P))], 1))
            if f:                                          # the inside of the wheel arches
                out.append(dict(mat="carro_negro", hoja=nom, P=f[0], N=f[1], T=f[2], UV=None, ST=f[3], tapa=False, borrow=True))
        if nom == "cabina":
            v = np.zeros(len(h.T), bool)
            for k in vid:
                v |= h.tag(k)
            for lid in (False, True):
                s2 = v & (tp == lid)
                if s2.any():
                    a, b, t, (st,) = _junta(P - N * .007, N, h.T[s2], [ST])
                    out.append(dict(mat="carro_vidrio", hoja=None, P=a, N=b, T=t, UV=None, ST=st, tapa=lid))
            for k in vid:
                f = _falda(h, P, N, ST, h.tag(k), .014)
                if f:
                    out.append(dict(mat="carro_negro", hoja=nom, P=f[0], N=f[1], T=f[2], UV=None, ST=f[3], tapa=bool(abierta and k == "lun" and h.tag("tapa").any()), borrow=True))
            fuera |= v
        UV = h.UV()
        for lid in (False, True):
            s2 = ~fuera & (tp == lid)
            if s2.any():
                a, b, t, (uv, st) = _junta(P, N, h.T[s2], [UV, ST])
                out.append(dict(mat="carro_pintura", hoja=nom, P=a, N=b, T=t, UV=uv, ST=st, tapa=lid))
        if abierta and tp.any():
            f = _falda(h, P, N, ST, tp, .035)              # the gutter of the body
            if f:
                out.append(dict(mat="carro_pintura", hoja=nom, P=f[0], N=f[1], T=f[2], UV=carro_blanco(len(f[0])), ST=f[3], tapa=False, borrow=True))
            f = _falda(h, P, N, ST, ~tp, .028)
            if f:                                          # the edge of the lid
                out.append(dict(mat="carro_pintura", hoja=nom, P=f[0], N=f[1], T=f[2], UV=carro_blanco(len(f[0])), ST=f[3], tapa=True, borrow=True))
            s2 = tp & ~(fuera & ~h.tag("stop") & ~h.tag("cromo") if nom == "costado" else fuera)
            a, b, t, (st,) = _junta(P - N * .028, -N, h.T[s2][:, [0, 2, 1]], [ST])      # its inner panel
            out.append(dict(mat="carro_forro", hoja="forro_" + nom, P=a, N=b, T=t, UV=None, ST=st, tapa=True))
    _PZ[key] = out
    return out


def carro_blanco(n):
    import carro_tex
    return np.tile(carro_tex.BLANCO, (n, 1))


def bisagra(cu, lado=-1):
    """4x4 that opens the lid of a model.  lado: side of the hinge of a back door (-1 = left of the car)."""
    q = cu.m["tapa"]; a = math.radians(q["ang"])
    if q["tipo"] == "maleta":
        y, h = q["yb"] - .01, float(cu.h_capo(0, q["yb"])) - .02
        return K.trans(0, y, h) @ K.rot_x(-a) @ K.trans(0, -y, -h)
    if q["tipo"] == "portalon":
        y, h = q["bis"]
        return K.trans(0, y, h) @ K.rot_x(-a) @ K.trans(0, -y, -h)
    x, y = -lado * q["bis"][0], q["bis"][1]                 # a side hinged back door
    return K.trans(x, y, 0) @ K.rot_z(lado * a) @ K.trans(-x, -y, 0)


def pone_cuerpo(mb, nombre, det, abierta, pintura, dens=1.0, lado=-1, cola=False):
    """Adds the body with the current transform of mb.  pintura: linear rgb.  cola: the tail lamps are on."""
    cu = CO.modelo(nombre); ch = {}
    Mt = bisagra(cu, lado) if abierta else None
    base = mb.xf
    for pz in cuerpo(nombre, det, abierta):
        P, N = pz["P"], pz["N"]
        if pz["tapa"] and Mt is not None:
            P = P @ Mt[:3, :3].T + Mt[:3, 3]; N = N @ Mt[:3, :3].T
        if base is not None:
            N = N @ base[:3, :3].T
        mat = pz["mat"]; cual = pz.get("cual") or mat; col = pintura if mat == "carro_pintura" else COL.get("parr" if cual.startswith("parr") else cual, (1, 1, 1))
        if mat == "carro_vidrio":
            with K.state(mb, mat=mat, nolm=True):
                mb.raw(P, pz["T"], None, None, None, col)
                mb.g().extras.setdefault("N", []).append(N)
            continue
        if cola and pz.get("cual") == "stop":
            with K.state(mb, mat="luz_f_cola", nolm=True):
                mb.raw(P, pz["T"], pz["UV"], None, None, (1, 1, 1))
                mb.g().extras.setdefault("N", []).append(N)
            continue
        h = pz["hoja"]
        with K.state(mb, mat=mat):
            if h not in ch:
                if pz.get("borrow"):
                    ch[h] = mb.new_chart(dens=mb.dens * dens)
                else:
                    ch[h] = mb.new_chart(dens=mb.dens * dens)
            mb.raw(P, pz["T"], pz["UV"], pz["ST"], ch[h], col, borrow=bool(pz.get("borrow")))
            mb.g().extras.setdefault("N", []).append(N)
    return cu


COL = dict(carro_negro=(.022, .022, .024), parr=(.02, .02, .022), carro_forro=(.05, .05, .053), cromo=(1, 1, 1), faro=(1, 1, 1), stop=(1, 1, 1))
