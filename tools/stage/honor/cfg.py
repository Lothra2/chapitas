"""Cancha de Honor stage (futsal court of the UCV at nightfall): paths, cameras and the layout numbers shared by the build steps.

Importing this module selects the stage for the generic pipeline in tools/stage (lib/common.py reads CHAPITAS_STAGE),
so every script of this folder starts with `import cfg`.

Authoring space is the same as in the other stages: (x, d, h) with d = distance from the plate toward the outfield = -z of the game.
The court is measured from the campus plan and from an aerial picture of 2018: 20 x 36 m between the lines, stands on three sides,
the north side (where the batter looks) open to the Olympic stadium and the mountain.
"""
import os, sys

os.environ["CHAPITAS_STAGE"] = "honor"
HERE = os.path.dirname(os.path.abspath(__file__))
STAGE_TOOLS = os.path.dirname(HERE)
for _p in (os.path.join(STAGE_TOOLS, "lib"), STAGE_TOOLS, HERE):          # this folder first, then the generic pipeline, then lib
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)


def _load(key, path):
    import importlib.util
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def generic(name):
    """A module of tools/stage whose name is also used in this folder (fetch, sky, backdrop, textures ...)."""
    return _load("stage_generic_" + name, os.path.join(STAGE_TOOLS, name + ".py"))


def prestado(name):
    """A module written for the UCV stage that works for any stage (kit: geometry helpers, veg: leaf cards and limbs)."""
    return _load(name, os.path.join(STAGE_TOOLS, "ucv", name + ".py"))


from common import *      # noqa: E402  (WORK, PREV, OUT_STAGE now point at the honor folders)

STAGE_ID = "honor"
TITLE = "Cancha de Honor, UCV"


# ------------------------------------------------------------------ cameras of the game (game coordinates)
def _cam(px, py, pz, lx, ly, lz, fov):
    return dict(pos=(px, py, pz), look=(lx, ly, lz), vfov=fov)


CAMS = dict(
    pitcher=_cam(0.7, 2.6, -16.6, 0.02, 0.16, 1.0, 28),
    apuntar=_cam(0.62, 1.8, -12.3, 0, 0.42, 1.25, 15.6),
    valle=_cam(-0.9, 6.9, -25.5, 0.25, 2.7, 12, 33),
    bateador=_cam(0.1, 1.55, 4.35, -0.12, 0.94, -10, 23.5),
    menu=_cam(1.9, 2.3, 6.2, -0.4, 1.3, -14, 34),
    general=_cam(2.6, 4.6, 7.5, 0, 0.8, -12, 36),
    repeA=_cam(2.3, 0.92, -1.95, -0.3, 0.96, -0.05, 29),
)
# extra looks used only while authoring
CAMS_DEV = dict(
    top=_cam(0.0, 95.0, -14.0, 0.0, 0.0, -14.01, 50),
    alto=_cam(24.0, 22.0, 22.0, -3.0, 0.0, -18.0, 45),
    tribuna=_cam(6.0, 1.7, -8.0, -20.0, 4.6, -20.0, 44),
    tribuna2=_cam(9.0, 1.7, -2.0, -22.0, 4.4, -13.0, 50),
    norte=_cam(0.0, 1.7, -18.0, 0.0, 2.6, -40.0, 46),
    arco=_cam(3.2, 1.5, -25.4, -0.2, 0.9, -31.0, 40),
    arco_dentro=_cam(-1.1, 0.7, -32.3, 0.6, 1.0, -14.0, 60),
    este=_cam(-7.0, 1.7, -8.0, 16.0, 2.6, -14.0, 50),
    sur=_cam(-2.0, 1.7, -8.0, 0.5, 1.9, 12.0, 52),
    banco=_cam(-0.6, 1.4, -1.0, -4.0, 0.6, -5.0, 48),
    banco2=_cam(0.6, 1.4, -1.0, 4.0, 0.6, -5.4, 48),
    foto=_cam(6.4, 2.1, -3.2, -7.2, 3.1, -28.0, 38),
    piso=_cam(1.0, 1.3, -5.0, -0.4, 0.0, -11.0, 40),
    torre=_cam(0.0, 5.0, -6.0, 26.0, 14.0, 8.0, 50),
)

# ------------------------------------------------------------------ the court
MEDIA = 10.0                         # side lines at x = +-10
LINEA_S, LINEA_N, CENTRO = -6.0, 30.0, 12.0      # goal lines and centre circle (d)
BORDE = 2.0                          # painted strip outside the lines
ARCO = dict(w=3.0, h=2.0, t=0.08, prof=1.05)     # mouth of a goal, tube, depth of the net at the floor
AREA_R = 6.0

# ------------------------------------------------------------------ fence of the north side
VALLA = dict(d=33.95, x0=-13.5, x1=13.5, base=0.5, malla=3.0, red=5.0)

# ------------------------------------------------------------------ stands (x, d, h).  Rows: n steps of depth p rising s
GO = dict(x=-13.5, d0=-6.35, d1=33.95, h0=0.85, n1=8, p1=0.76, s1=0.36, pasillo=1.02, n2=7, p2=0.66, s2=0.40)      # west, under the roof
GE = dict(x=13.5, d0=-6.35, d1=33.65, h0=0.45, n=8, p=0.73, s=0.42)                                                # east, open
GS = dict(d=-8.4, x0=-17.5, x1=17.5, h0=0.45, n1=2, p1=0.75, s1=0.40, pasillo=1.0, n2=6, p2=0.68, s2=0.42)         # south, open
PLAZA_H = 3.42                       # the court is sunken: the plaza is level with the top row of the east and south stands
# the roof of the west stand: lower at the front than at the back (a picture of 2015 shows its top from the plaza)
TECHO = dict(xf=-22.0, xb=-30.6, hf=8.0, canto=0.60, hb=9.4, d_portico=[33.75 - 5.0 * k for k in range(9)])
PARAPETO = dict(x=-25.22, h=7.0)     # smooth pale wall behind the last row


def filas_oeste():
    """[(x of the front edge, x of the back edge, h)] from the court outward: lower tier, aisle, upper tier."""
    g = GO
    out = [(g["x"] - g["p1"] * k, g["x"] - g["p1"] * (k + 1), g["h0"] + g["s1"] * k) for k in range(g["n1"])]
    xa, ha = out[-1][1], out[-1][2]
    pasillo = (xa, xa - g["pasillo"], ha)
    xb = pasillo[1]
    alta = [(xb - g["p2"] * k, xb - g["p2"] * (k + 1), ha + g["s2"] * (k + 1)) for k in range(g["n2"])]
    return out, pasillo, alta


def filas_este():
    g = GE
    return [(g["x"] + g["p"] * k, g["x"] + g["p"] * (k + 1), g["h0"] + g["s"] * k) for k in range(g["n"])]


def filas_sur():
    g = GS
    out = [(g["d"] - g["p1"] * k, g["d"] - g["p1"] * (k + 1), g["h0"] + g["s1"] * k) for k in range(g["n1"])]
    da, ha = out[-1][1], out[-1][2]
    pasillo = (da, da - g["pasillo"], ha)
    db = pasillo[1]
    alta = [(db - g["p2"] * k, db - g["p2"] * (k + 1), ha + g["s2"] * (k + 1)) for k in range(g["n2"])]
    return out, pasillo, alta


# stair aisles: centre along the stand
ESC_O1 = [GO["d1"] - s for s in (7.56, 20.2, 32.8)]
ESC_O2 = [GO["d1"] - s for s in (5.6, 14.2, 26.2, 34.9)]
VOMITORIOS = [(GO["d1"] - 8.8, GO["d1"] - 6.6), (GO["d1"] - 33.9, GO["d1"] - 31.7)]
ESC_E = [GE["d1"] - s for s in (6.5, 20.1, 33.7)]
ESC_S = [12.2, 0.0, -12.2]

# ------------------------------------------------------------------ light
# The key light of the game is a directional one that stands for the floodlights behind the east stand.  A floodlight does not reach
# the trees and the plaza: its beam is a round column of this radius around the line through `centro` (same formula in the engine and
# in the bake).
ALCANCE = dict(centro=[1.0, 0.0, -13.0], r0=17.0, r1=29.0)
TORRES_CLAVE = [(21.6, -13.0, 21.0), (21.6, -1.0, 21.0), (21.6, 11.0, 21.0)]     # x, d, height of the three poles it stands for

# ------------------------------------------------------------------ play field of the simulation
TERRENO = dict(media=10.0, tope=9.6, perdida=10.4, brocal=None, carroDoble=False, puestos=[[-4.4, -18.2], [4.3, -18.4], [2.4, -29.2]])

LM_SPLIT_D = (-8.4, 34.2)            # lightmap atlas 0 = the court and what stands on it


def lm_for(d, x=0.0):
    return 0 if LM_SPLIT_D[0] <= d < LM_SPLIT_D[1] and abs(x) <= 13.5 else 1
