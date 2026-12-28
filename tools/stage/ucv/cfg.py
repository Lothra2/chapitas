"""UCV stage ("Escuela de Petroleo, UCV"): paths, cameras and the layout numbers shared by the build steps.

Importing this module selects the stage for the generic pipeline in tools/stage (lib/common.py reads CHAPITAS_STAGE),
so every script of this folder starts with `import cfg`.

Authoring space is the same as in Las Minas: (x, d, h) with d = distance down the street = -z of the game.
"""
import os, sys

os.environ["CHAPITAS_STAGE"] = "ucv"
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


from common import *      # noqa: E402  (WORK, PREV, OUT_STAGE now point at the ucv folders)

STAGE_ID = "ucv"
TITLE = "Escuela de Petróleo, UCV"

# ------------------------------------------------------------------ cameras of the game (game coordinates)
def _cam(px, py, pz, lx, ly, lz, fov):
    return dict(pos=(px, py, pz), look=(lx, ly, lz), vfov=fov)


CAMS = dict(
    pitcher=_cam(0.7, 2.6, -16.6, 0.02, 0.16, 1.0, 28),
    apuntar=_cam(0.36, 1.66, -11.9, 0, 0.42, 1.25, 14.4),
    valle=_cam(-0.9, 6.9, -25.5, 0.25, 2.7, 12, 33),
    bateador=_cam(0.1, 1.55, 4.35, -0.12, 0.94, -10, 23.5),
    menu=_cam(1.9, 2.3, 6.2, -0.4, 1.3, -14, 34),
    general=_cam(2.6, 4.6, 7.5, 0, 0.8, -12, 36),
    repeA=_cam(2.3, 0.92, -1.95, -0.3, 0.96, -0.05, 29),
)
# extra looks used only while authoring
CAMS_DEV = dict(
    top=_cam(0.0, 95.0, -20.0, 0.0, 0.0, -20.01, 50),
    alto=_cam(14.0, 22.0, 20.0, -1.0, 0.0, -24.0, 50),
    redoma=_cam(0.5, 1.7, -24.0, -0.5, 2.6, -44.0, 40),
    plaza=_cam(-0.5, 1.7, -4.0, 1.0, 1.6, 12.0, 50),
    izq=_cam(2.6, 1.6, -9.0, -6.0, 2.0, -13.0, 60),
    der=_cam(-2.6, 1.6, -7.0, 3.9, 2.6, -12.0, 62),
    mural=_cam(-2.4, 1.6, -11.0, 3.9, 1.9, -11.5, 58),
    balancin=_cam(-4.5, 1.7, -31.5, 0.6, 2.6, -41.0, 38),
    kiosco=_cam(-1.5, 1.6, 4.0, 4.0, 1.6, 11.0, 50),
    seto=_cam(-0.6, 1.5, -1.0, -5.0, 0.9, -5.0, 50),
    pipotes=_cam(0.2, 1.25, -12.4, -2.2, 0.75, -17.0, 38),
    radio=_cam(-1.6, 1.3, 2.6, -3.7, 0.6, 1.0, 40),
    letras=_cam(-1.0, 1.7, -36.0, -5.0, 4.6, -58.0, 30),
)

# ------------------------------------------------------------------ play field (fixed by the simulation)
ROAD_HALF = 3.0
WALK_W = 0.9
CURB_H = 0.15
FACADE = ROAD_HALF + WALK_W          # 3.9
FAR_D = 58.0                         # end wall (game z = -58)
D_S = -5.0                           # the street ends here behind the plate (game z = +5): the steps of the plaza start
D_N = 36.0                           # end of the two sides of the street (game z = -36): the court of the pump jacks opens

# ------------------------------------------------------------------ the place
ISLA = dict(x=0.0, d=44.5, r=7.5)    # round grass island with the pump jacks
PATIO = dict(x0=-15.0, x1=15.0)      # the paved court around it, from D_N to FAR_D
PLAZA_H = 0.64                       # level of the plaza behind the plate (4 steps of 0.16)
# the school: white frames (columns from the ground to one long cornice), the walls a hand behind them, railings of yellow and gray mosaic
ESC = dict(h0=3.6, floor=3.3, floors=2, proud=0.14, col_w=0.35, hondo=0.42, cornisa=0.36, x1=17.0, bay=3.6,
           alto_d0=3.0)        # the upper floors start two bays north of the south end: a roof terrace opens the plaza and the "general" camera
PAS = dict(x0=-8.8, x1=-4.1, col_x=-6.25, floor_x0=-8.6, plant_x0=-5.3, under=2.9, wave=3.6, amp=0.2)   # covered walkway
# covered corridor of round vaults across the end of the street: its shade is the calm background of the pitcher's hand
COR = dict(x0=-15.0, x1=15.0, d0=53.9, d1=57.5, bay=5.0, x_col=2.5, spring=2.85, rise=0.95, t=0.09, wing=0.16, floor=0.15)
FONDO = dict(x0=-14.0, x1=-1.9, d=57.9, d1=66.0, h=8.0)                    # the white building behind it that carries the name of the place
PIPOTE = dict(r=0.292, h=0.88)       # an oil drum of 200 litres

LM_SPLIT_D = (-5.6, 24.9)            # lightmap atlas 0 = what surrounds the play between these distances


def lm_for(d):
    return 0 if LM_SPLIT_D[0] <= d < LM_SPLIT_D[1] else 1
