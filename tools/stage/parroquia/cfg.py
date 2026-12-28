"""La Parroquia ("Calle Los Estadios", viernes en la noche): paths, cameras and the layout numbers shared by the build steps.

Importing this module selects the stage for the generic pipeline in tools/stage (lib/common.py reads CHAPITAS_STAGE),
so every script of this folder starts with `import cfg`.

Authoring space is the same as in the other places: (x, d, h) with d = distance down the street = -z of the game.

The street is the one behind the parish of the UCV, beside the viaduct: compass bearing 65 degrees for the batter. What is real:
the back of the parish on the left behind the plate, the gate, the two storey guard house, the white block wall with razor wire,
the empty wedge with trees, the parking building across the end and the baseball stadium with its light towers over its roof line;
on the right the viaduct with its long side sweeping to the right after 50 m. What is ours: the viaduct is 6 m further to the right,
so that the street is open to the sky and has room for two rows of cars.
"""
import os, sys, math

os.environ["CHAPITAS_STAGE"] = "parroquia"
HERE = os.path.dirname(os.path.abspath(__file__))
STAGE_TOOLS = os.path.dirname(HERE)
for _p in (os.path.join(STAGE_TOOLS, "lib"), STAGE_TOOLS, HERE):          # this folder first, then the generic pipeline, then lib
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)


def generic(name):
    """A module of tools/stage whose name is also used in this folder (fetch, sky, backdrop, textures ...)."""
    import importlib.util
    key = "stage_generic_" + name
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, os.path.join(STAGE_TOOLS, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


from common import *      # noqa: E402  (WORK, PREV, OUT_STAGE now point at the parroquia folders)

STAGE_ID = "parroquia"
TITLE = "La Parroquia, viernes en la noche"


# ------------------------------------------------------------------ cameras of the game (game coordinates)
def _cam(px, py, pz, lx, ly, lz, fov):
    return dict(pos=(px, py, pz), look=(lx, ly, lz), vfov=fov)


CAMS = dict(
    pitcher=_cam(0.7, 2.6, -16.6, 0.02, 0.16, 1.0, 28),
    apuntar=_cam(0.62, 1.8, -12.3, -0.16, 0.5, 1.25, 15.6),
    valle=_cam(-0.9, 6.9, -25.5, 0.25, 2.7, 12, 33),
    bateador=_cam(0.1, 1.55, 4.35, -0.12, 0.94, -10, 23.5),
    menu=_cam(1.9, 2.3, 6.2, -0.4, 1.3, -14, 34),
    general=_cam(2.6, 4.6, 7.5, 0, 0.8, -12, 36),
    repeA=_cam(2.3, 0.92, -1.95, -0.3, 0.96, -0.05, 29),
    repeB=_cam(1.95, 0.55, -16.8, -0.25, 1.75, 0, 20),
    laboto=_cam(1.35, 0.95, -4.4, -0.72, 1.1, 0.5, 20.5),
    fiesta=_cam(1.5, 0.82, 0.25, 0, 1.14, -4.7, 31),
)
# extra looks used only while authoring
CAMS_DEV = dict(
    top=_cam(0.0, 95.0, -20.0, 0.0, 0.0, -20.01, 50),
    alto=_cam(-13.0, 19.0, 16.0, 1.0, 0.0, -26.0, 50),
    altob=_cam(9.0, 16.0, -34.0, -1.0, 0.0, 6.0, 55),
    izq=_cam(1.6, 1.6, -3.2, -5.4, 0.9, -11.5, 40),
    der=_cam(-1.6, 1.6, -4.2, 5.4, 0.9, -12.6, 40),
    atras=_cam(-1.0, 1.7, -4.0, 1.0, 1.5, 14.0, 55),
    fondo=_cam(0.0, 1.7, -40.0, 1.0, 6.0, -110.0, 40),
    perro=_cam(-1.0, 1.6, 1.8, -5.2, 1.0, 7.4, 38),
)

# ------------------------------------------------------------------ play field (fixed by the simulation)
ROAD_HALF = 3.0
FAR_D = 64.0

# ------------------------------------------------------------------ the street
MURO = -8.8                 # line of the church, the gate, the guard house and the white wall
BROCAL = -7.05              # kerb of the narrow left sidewalk
CURB_H = 0.15
# near edge of the viaduct (x) against d; the real line plus 6 m, smoothed
VIA_D = (-75.0, -56.0, -44.0, -31.0, -17.0, -6.0, 4.0, 14.0, 26.0, 38.0, 51.0, 69.0, 87.0, 109.0, 143.0, 180.0)
VIA_X = (30.0, 20.6, 15.6, 11.4, 7.9, 6.3, 5.75, 5.6, 5.6, 6.3, 8.2, 11.7, 15.9, 23.5, 37.0, 53.0)
VIA_W = 15.5                # deck width
VIA_BAJO = 6.3              # underside of the edge girder
VIA_ALTO = 8.0              # deck level at the edge (top of the solid base of the parapet is 0.45 above)
VIA_BARANDA = 9.05          # top of the parapet
VIA_COL = (-46.0, -24.0, -3.0, 19.5, 42.0, 64.5, 87.0, 109.5)      # columns with hammerhead (d)
FAROL = dict(p=(-4.8, 8.3, -4.0), poste=(-7.45, 4.0))              # the key lamp of the game and the foot of its post (x, d)


def via_x(d):
    """x of the near edge of the viaduct at d (smooth)."""
    return float(_pchip(VIA_D, VIA_X, d))


def _pchip(xs, ys, x):
    import numpy as np
    xs = np.asarray(xs, float); ys = np.asarray(ys, float); x = np.clip(np.asarray(x, float), xs[0], xs[-1])
    h = np.diff(xs); s = np.diff(ys) / h
    m = np.zeros(len(xs)); m[0], m[-1] = s[0], s[-1]
    for i in range(1, len(xs) - 1):
        if s[i - 1] * s[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / s[i - 1] + w2 / s[i])
    k = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    t = (x - xs[k]) / h[k]
    return ((1 + 2 * t) * (1 - t) ** 2 * ys[k] + t * (1 - t) ** 2 * h[k] * m[k] + t * t * (3 - 2 * t) * ys[k + 1] + t * t * (t - 1) * h[k] * m[k + 1])


# ------------------------------------------------------------------ the two rows of cars
# x, d of the middle of the rear bumper; giro = angle between the car and the street; frente = +1 the nose points down the street
# (the rows the batter sees), -1 it points back (the cars behind the plate, whose open trunks look at the pitcher)
ANG = 38.5
COCHES = [
    dict(id="L0", modelo="chispa", lado=-1, x=-3.75, d=6.4, pintura="rojo", abierta=True, kit="doble", luz="rosa"),
    dict(id="L1", modelo="centella", lado=-1, x=-3.72, d=10.8, pintura="plata", abierta=False),
    dict(id="L2", modelo="chispa", lado=-1, x=-3.72, d=15.0, pintura="amarillo", abierta=True, kit="triple", luz="azul"),
    dict(id="L3", modelo="lanchon", lado=-1, x=-3.80, d=19.6, pintura="vinotinto", abierta=True, kit="cajon", luz="ambar"),
    dict(id="L4", modelo="cabra", lado=-1, x=-3.75, d=24.6, pintura="blanco", abierta=True, kit="cabra", luz="verde"),
    dict(id="L5", modelo="centella", lado=-1, x=-3.75, d=28.8, pintura="azul", abierta=False),
    dict(id="R0", modelo="centella", lado=1, x=3.80, d=7.6, pintura="azul", abierta=True, kit="cajon", luz="azul"),
    dict(id="R1", modelo="cabra", lado=1, x=3.78, d=12.0, pintura="verde", abierta=True, kit="cabra", luz="ambar"),
    dict(id="R2", modelo="burra", lado=1, x=3.80, d=16.3, pintura="negro", abierta=True, kit="pared", luz="morado"),
    dict(id="R3", modelo="chispa", lado=1, x=3.75, d=20.9, pintura="blanco", abierta=False),
    dict(id="R4", modelo="chispa", lado=1, x=3.75, d=25.1, pintura="naranja", abierta=True, kit="doble", luz="verde"),
    dict(id="R5", modelo="lanchon", lado=1, x=3.85, d=29.4, pintura="crema", abierta=False),
]

LM_SPLIT_D = (-5.6, 17.0)            # lightmap atlas 0 = what surrounds the play between these distances


def lm_for(d):
    return 0 if LM_SPLIT_D[0] <= d < LM_SPLIT_D[1] else 1
