"""Street layout for "Las Minas de Baruta" (pure data, no bpy).

Blender-space axes used everywhere in the pipeline:
    x : lateral (game X).  Left / uphill side is -x (in shade), right / downhill side is +x (sunlit).
    d : distance down the street from home plate (game -Z).  Pitcher at d = 10, valley + sun toward d < 0.
    h : height (game Y).
"""
import math, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
from common import srgb_eotf

ROAD_HALF = 3.0
WALK_W = 0.9
CURB_H = 0.15
FACADE = ROAD_HALF + WALK_W            # 3.9
D_MIN, D_MAX = -14.0, 58.0
FLAT0, FLAT1 = -6.0, 50.0               # roadway is exactly flat (h = 0) between these
MIRADOR_D = -12.4                       # low wall behind the batter
SLOPE_BACK = 0.17                       # street dropping away behind the batter
RAMP_SLOPE = 0.20                       # far-end ramp going up-left


def hexc(s, fade=0.0, k=1.0):
    """sRGB hex -> linear RGB (optionally faded toward white and scaled)."""
    s = s.lstrip("#")
    c = np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0
    c = c * (1 - fade) + fade
    return tuple(float(x) for x in srgb_eotf(c) * k)


PAL = dict(
    turq=hexc("3fa8a0", 0.10), turq_d=hexc("2b7f7c"), mango=hexc("f0b030", 0.08), mango_d=hexc("c8861e"),
    rosa=hexc("e58a98", 0.12), rosa_d=hexc("b85a6c"), lima=hexc("a6c85a", 0.10), lima_d=hexc("6f9a3c"),
    azul=hexc("3b6fb5", 0.08), azul_d=hexc("28508a"), crema=hexc("efe6cf"), blanco=hexc("f2efe8"),
    salmon=hexc("e9a07c", 0.1), gris=hexc("a8a49c"), cemento=hexc("9a968e"), verde=hexc("2f7a4c"),
    rojo=hexc("b9382c"), vino=hexc("7a2a2e"), naranja=hexc("e07a2a"), morado=hexc("7a5aa8", 0.1),
    negro=hexc("202022"), oxido=hexc("7a4a30"), blanco_reja=hexc("e8e6e0"), cielo=hexc("8fc0e8", 0.1),
)


def road_h(d):
    """Road centre-line height profile."""
    if d >= FLAT0:
        if d <= FLAT1:
            return 0.0
        # gentle rise through the far junction
        t = min((d - FLAT1) / 6.5, 1.0)
        return 0.35 * t * t * (3 - 2 * t)
    # behind the batter: rounded crest then constant slope
    s = FLAT0 - d
    r = 1.6     # length of the vertical curve
    if s < r:
        return -0.5 * SLOPE_BACK * s * s / r
    return -SLOPE_BACK * (s - r / 2)


# ------------------------------------------------------------------------------------------------
# Lots.  side: -1 left, +1 right.  d0 < d1.  floors: list of dicts.  Heights are above the sidewalk.
#   wall: 'bloque' | 'friso' | 'friso_turq' | 'friso_rosa' | 'friso_rustico' | 'ladrillo_friso'
#   col : tint (linear) for the wall, zoc: (height, tint) painted base band
#   op  : openings [(kind, u, w, h, sill, extra dict)]  u = left edge along the facade seen from the street
#   vol : cantilever of this floor over the sidewalk (m)
# ------------------------------------------------------------------------------------------------
def F(h, wall, col=(1, 1, 1), op=(), zoc=None, vol=0.0, frame=None, **kw):
    return dict(h=h, wall=wall, col=col, op=list(op), zoc=zoc, vol=vol, frame=(wall == "bloque") if frame is None else frame, **kw)


LOTS = [
    # ------------------------------------------------------------------ LEFT (uphill, shade side)
    dict(name="L0_bodega", side=-1, d0=-6.0, d1=1.2, depth=7.5, hero=True,
         floors=[F(3.15, "friso", PAL["mango"], zoc=(0.95, PAL["azul"]),
                   op=[("gar", 0.75, 2.6, 2.45, 0.0, dict(open=0.80, bodega=True, col=PAL["azul_d"])),
                       ("win", 4.15, 1.35, 1.05, 1.05, dict(reja="counter", col=PAL["blanco_reja"])),
                       ("door", 6.05, 0.85, 2.05, 0.0, dict(col=PAL["azul_d"]))])],
         roof=dict(type="slab", parapet=0.45, items=["tank", "crates"])),
    dict(name="L1_casa_turquesa", side=-1, d0=1.2, d1=7.4, depth=8.0,
         floors=[F(2.85, "friso_turq", (1, 1, 1), zoc=(0.9, PAL["turq_d"]),
                   op=[("door", 0.7, 0.9, 2.05, 0.0, dict(col=PAL["blanco_reja"], reja=True)),
                       ("win", 2.5, 1.3, 1.1, 1.0, dict(reja="belly", col=PAL["blanco_reja"])),
                       ("win", 4.5, 1.0, 1.1, 1.0, dict(reja="flat", col=PAL["blanco_reja"]))]),
                 F(2.7, "bloque", op=[("win", 0.9, 1.2, 1.1, 0.95, dict(reja="flat", col=PAL["negro"])),
                                      ("bdoor", 3.6, 1.5, 2.05, 0.0, dict(col=PAL["negro"]))], vol=0.55)],
         roof=dict(type="zinc", slope=0.10, over=0.35, items=["tires", "stones", "dish"])),
    dict(name="L2_casita_rosada", side=-1, d0=7.4, d1=12.6, depth=6.5, setback=1.25, porch=True,
         floors=[F(2.75, "friso_rosa", (1, 1, 1),
                   op=[("door", 0.6, 0.9, 2.05, 0.0, dict(col=PAL["vino"], reja=True)),
                       ("win", 2.4, 1.6, 1.1, 1.0, dict(reja="flat", col=PAL["blanco_reja"]))])],
         roof=dict(type="zinc", slope=0.14, over=0.9, items=["stones", "tires"])),
    dict(name="L3_edificio_bloque", side=-1, d0=12.6, d1=19.0, depth=8.5,
         floors=[F(2.9, "friso", PAL["lima"], zoc=(1.0, PAL["lima_d"]),
                   op=[("gar", 0.5, 2.5, 2.3, 0.0, dict(open=0.0, col=PAL["verde"], text="PROHIBIDO ESTACIONAR")),
                       ("door", 3.7, 0.9, 2.05, 0.0, dict(col=PAL["verde"], reja=True)),
                       ("win", 5.0, 0.9, 0.9, 1.2, dict(reja="flat", col=PAL["blanco_reja"]))]),
                 F(2.7, "bloque", op=[("win", 0.8, 1.2, 1.1, 0.95, dict(reja="belly", col=PAL["negro"])),
                                      ("win", 3.9, 1.5, 1.1, 0.95, dict(reja="flat", col=PAL["negro"]))], vol=0.5),
                 F(2.7, "bloque", op=[("open", 0.9, 1.2, 1.1, 0.95, {}), ("open", 3.9, 1.4, 1.1, 0.95, {})], vol=0.5)],
         roof=dict(type="slab", parapet=0.0, stubs=1.1, items=["tank", "laundry"])),
    dict(name="L4_casa_balcon", side=-1, d0=20.9, d1=27.5, depth=8.0,
         floors=[F(2.9, "friso_rustico", (1, 1, 1),
                   op=[("door", 0.6, 0.9, 2.05, 0.0, dict(col=PAL["rojo"], reja=True)),
                       ("win", 2.2, 1.3, 1.1, 1.0, dict(reja="belly", col=PAL["negro"])),
                       ("gar", 4.0, 2.2, 2.25, 0.0, dict(open=0.0, col=PAL["gris"]))]),
                 F(2.75, "friso_rosa", (1, 1, 1), op=[("bdoor", 1.0, 1.5, 2.05, 0.0, dict(col=PAL["blanco_reja"])),
                                                      ("win", 4.0, 1.4, 1.1, 0.95, dict(reja="flat", col=PAL["blanco_reja"]))], vol=0.5)],
         roof=dict(type="zinc", slope=0.09, over=0.4, items=["tires", "stones", "tank_s"])),
    dict(name="L5_casa_platabanda", side=-1, d0=27.5, d1=33.0, depth=7.0,
         floors=[F(2.9, "bloque", op=[("door", 0.7, 0.9, 2.05, 0.0, dict(col=PAL["azul"], reja=True)),
                                      ("win", 2.6, 1.4, 1.1, 1.0, dict(reja="flat", col=PAL["blanco_reja"]))])],
         roof=dict(type="slab", parapet=0.0, stubs=1.0, items=["blocks", "tank_s"])),
    dict(name="L6_casa_amarilla", side=-1, d0=33.0, d1=39.5, depth=8.0,
         floors=[F(2.85, "friso", PAL["crema"], zoc=(0.9, PAL["vino"]),
                   op=[("win", 0.7, 1.2, 1.1, 1.0, dict(reja="belly", col=PAL["negro"])),
                       ("door", 2.7, 0.9, 2.05, 0.0, dict(col=PAL["vino"], reja=True)),
                       ("win", 4.4, 1.4, 1.1, 1.0, dict(reja="flat", col=PAL["negro"]))]),
                 F(2.7, "bloque", op=[("win", 1.0, 1.3, 1.1, 0.95, dict(reja="flat", col=PAL["negro"])),
                                      ("win", 4.0, 1.3, 1.1, 0.95, dict(reja="flat", col=PAL["negro"]))], vol=0.45)],
         roof=dict(type="zinc", slope=0.1, over=0.35, items=["stones", "dish"])),
    dict(name="L7_casa_baja", side=-1, d0=39.5, d1=44.5, depth=7.0,
         floors=[F(2.8, "friso", PAL["cielo"], zoc=(0.9, PAL["azul"]),
                   op=[("door", 0.6, 0.9, 2.05, 0.0, dict(col=PAL["blanco_reja"], reja=True)),
                       ("win", 2.3, 1.5, 1.1, 1.0, dict(reja="flat", col=PAL["blanco_reja"]))])],
         roof=dict(type="zinc", slope=0.12, over=0.4, items=["tires", "stones"])),
    dict(name="L8_torre_bloque", side=-1, d0=44.5, d1=50.0, depth=8.0,
         floors=[F(2.9, "ladrillo_friso", (1, 1, 1),
                   op=[("door", 0.7, 0.9, 2.05, 0.0, dict(col=PAL["negro"], reja=True)),
                       ("win", 2.6, 1.3, 1.1, 1.0, dict(reja="flat", col=PAL["negro"]))]),
                 F(2.7, "bloque", op=[("win", 0.8, 1.2, 1.1, 0.95, dict(reja="flat", col=PAL["negro"])),
                                      ("win", 3.2, 1.2, 1.1, 0.95, dict(reja="flat", col=PAL["negro"]))], vol=0.45),
                 F(2.7, "bloque", op=[("open", 0.8, 1.2, 1.1, 0.95, {}), ("win", 3.2, 1.2, 1.1, 0.95, dict(reja="flat", col=PAL["negro"]))], vol=0.45)],
         roof=dict(type="slab", parapet=0.0, stubs=1.1, items=["tank"])),
    # ------------------------------------------------------------------ RIGHT (downhill, sunlit side)
    dict(name="R0_casa_hielo", side=1, d0=-6.0, d1=0.8, depth=8.0, hero=True,
         floors=[F(2.9, "friso", PAL["blanco"], zoc=(0.95, PAL["azul"]),
                   op=[("win", 0.8, 1.2, 1.05, 1.05, dict(reja="flat", col=PAL["azul_d"], signs=True)),
                       ("door", 2.9, 0.9, 2.05, 0.0, dict(col=PAL["azul_d"], reja=True)),
                       ("win", 4.7, 1.3, 1.1, 1.0, dict(reja="belly", col=PAL["azul_d"]))]),
                 F(2.7, "bloque", op=[("bdoor", 1.0, 1.5, 2.05, 0.0, dict(col=PAL["negro"])),
                                      ("win", 4.3, 1.3, 1.1, 0.95, dict(reja="flat", col=PAL["negro"]))], vol=0.55)],
         roof=dict(type="zinc", slope=0.1, over=0.35, items=["tires", "stones", "tank_s"])),
    dict(name="R1_casa_lima", side=1, d0=0.8, d1=7.2, depth=6.5, setback=1.35, porch=True,
         floors=[F(2.75, "friso", PAL["lima"],
                   op=[("win", 0.7, 1.5, 1.1, 1.0, dict(reja="flat", col=PAL["blanco_reja"])),
                       ("door", 3.0, 0.9, 2.05, 0.0, dict(col=PAL["verde"], reja=True)),
                       ("win", 4.6, 1.2, 1.1, 1.0, dict(reja="flat", col=PAL["blanco_reja"]))])],
         roof=dict(type="zinc", slope=0.13, over=0.95, items=["stones", "tires"])),
    dict(name="R2_herreria", side=1, d0=7.2, d1=14.0, depth=8.5, hero=True,
         floors=[F(3.1, "friso_rustico", (1, 1, 1),
                   op=[("gate", 0.6, 3.3, 2.6, 0.0, dict(col=PAL["azul"])),
                       ("door", 4.7, 0.9, 2.05, 0.0, dict(col=PAL["azul"], reja=True))]),
                 F(2.7, "bloque", op=[("win", 1.0, 1.3, 1.1, 0.95, dict(reja="belly", col=PAL["negro"])),
                                      ("win", 4.2, 1.3, 1.1, 0.95, dict(reja="flat", col=PAL["negro"]))], vol=0.5)],
         roof=dict(type="slab", parapet=0.5, items=["tank", "dish"])),
    dict(name="R3_edificio_mango", side=1, d0=14.0, d1=19.5, depth=8.5,
         floors=[F(2.9, "friso", PAL["mango"], zoc=(0.9, PAL["mango_d"]),
                   op=[("door", 0.6, 0.9, 2.05, 0.0, dict(col=PAL["vino"], reja=True)),
                       ("win", 2.4, 1.4, 1.1, 1.0, dict(reja="belly", col=PAL["negro"]))]),
                 F(2.7, "bloque", op=[("win", 0.8, 1.2, 1.1, 0.95, dict(reja="flat", col=PAL["negro"])),
                                      ("bdoor", 3.0, 1.5, 2.05, 0.0, dict(col=PAL["negro"]))], vol=0.5),
                 F(2.7, "bloque", op=[("win", 0.8, 1.2, 1.1, 0.95, dict(reja="flat", col=PAL["negro"])),
                                      ("open", 3.2, 1.3, 1.1, 0.95, {})], vol=0.5)],
         roof=dict(type="slab", parapet=0.0, stubs=1.0, items=["tank", "laundry"])),
    dict(name="R4_patio_trinitaria", side=1, d0=19.5, d1=22.0, depth=6.0, yard=True, wall_h=2.35,
         floors=[], roof=None),
    dict(name="R5_casa_rosada", side=1, d0=22.0, d1=28.5, depth=8.0,
         floors=[F(2.85, "friso_rosa", (1, 1, 1),
                   op=[("win", 0.7, 1.3, 1.1, 1.0, dict(reja="flat", col=PAL["blanco_reja"])),
                       ("door", 2.8, 0.9, 2.05, 0.0, dict(col=PAL["blanco_reja"], reja=True)),
                       ("win", 4.5, 1.3, 1.1, 1.0, dict(reja="belly", col=PAL["blanco_reja"]))]),
                 F(2.7, "bloque", op=[("win", 1.0, 1.3, 1.1, 0.95, dict(reja="flat", col=PAL["negro"])),
                                      ("win", 4.0, 1.3, 1.1, 0.95, dict(reja="flat", col=PAL["negro"]))], vol=0.5)],
         roof=dict(type="zinc", slope=0.1, over=0.35, items=["tires", "stones", "dish"])),
    dict(name="R6_casa_bloque", side=1, d0=28.5, d1=34.0, depth=7.0,
         floors=[F(2.9, "bloque", op=[("win", 0.8, 1.4, 1.1, 1.0, dict(reja="flat", col=PAL["blanco_reja"])),
                                      ("door", 3.2, 0.9, 2.05, 0.0, dict(col=PAL["rojo"], reja=True))])],
         roof=dict(type="slab", parapet=0.0, stubs=1.0, items=["blocks", "tank_s"])),
    dict(name="R7_casa_turquesa", side=1, d0=34.0, d1=41.0, depth=8.0,
         floors=[F(2.85, "friso_turq", (1, 1, 1), zoc=(0.9, PAL["turq_d"]),
                   op=[("gar", 0.6, 2.4, 2.3, 0.0, dict(open=0.0, col=PAL["blanco_reja"])),
                       ("door", 3.7, 0.9, 2.05, 0.0, dict(col=PAL["blanco_reja"], reja=True)),
                       ("win", 5.2, 1.1, 1.1, 1.0, dict(reja="flat", col=PAL["blanco_reja"]))]),
                 F(2.7, "friso", PAL["crema"], op=[("win", 1.0, 1.4, 1.1, 0.95, dict(reja="flat", col=PAL["blanco_reja"])),
                                                   ("bdoor", 4.0, 1.5, 2.05, 0.0, dict(col=PAL["blanco_reja"]))], vol=0.5)],
         roof=dict(type="zinc", slope=0.1, over=0.35, items=["tires", "stones"])),
    dict(name="R8_torre", side=1, d0=41.0, d1=47.0, depth=8.5,
         floors=[F(2.9, "friso", PAL["salmon"], zoc=(0.9, PAL["vino"]),
                   op=[("door", 0.7, 0.9, 2.05, 0.0, dict(col=PAL["negro"], reja=True)),
                       ("win", 2.6, 1.4, 1.1, 1.0, dict(reja="flat", col=PAL["negro"]))]),
                 F(2.7, "bloque", op=[("win", 0.9, 1.3, 1.1, 0.95, dict(reja="flat", col=PAL["negro"])),
                                      ("win", 3.6, 1.3, 1.1, 0.95, dict(reja="flat", col=PAL["negro"]))], vol=0.5),
                 F(2.7, "bloque", op=[("open", 0.9, 1.3, 1.1, 0.95, {}), ("win", 3.6, 1.3, 1.1, 0.95, dict(reja="flat", col=PAL["negro"]))], vol=0.5)],
         roof=dict(type="slab", parapet=0.0, stubs=1.1, items=["tank"])),
    dict(name="R9_casa_esquina", side=1, d0=47.0, d1=56.6, depth=8.0,
         floors=[F(2.9, "friso", PAL["morado"], zoc=(0.9, PAL["azul_d"]),
                   op=[("win", 0.9, 1.4, 1.1, 1.0, dict(reja="flat", col=PAL["blanco_reja"])),
                       ("door", 3.2, 0.9, 2.05, 0.0, dict(col=PAL["blanco_reja"], reja=True)),
                       ("gar", 5.4, 2.6, 2.3, 0.0, dict(open=0.0, col=PAL["gris"]))]),
                 F(2.7, "bloque", op=[("win", 1.2, 1.3, 1.1, 0.95, dict(reja="flat", col=PAL["negro"])),
                                      ("win", 5.6, 1.3, 1.1, 0.95, dict(reja="flat", col=PAL["negro"]))], vol=0.5)],
         roof=dict(type="zinc", slope=0.1, over=0.35, items=["tires", "stones", "dish"])),
]

ESCALINATA = dict(d0=19.0, d1=20.9, x0=-FACADE, run=7.6, rise=4.4)      # climbs toward -x

# far end: road turns left up a ramp between d = 50 and 56.6 ; closing house behind
JUNCTION = dict(d0=50.0, d1=56.6, ramp_x1=-16.0)
CLOSING = dict(name="C0_taller", x0=-9.5, x1=FACADE + 2.6, d0=56.6, depth=9.0)

POLES = [  # x, d, lean (rad about d axis, about x axis), lamp?
    dict(name="poste_0", x=-3.22, d=3.0, lean=(0.025, -0.02), h=8.2),
    dict(name="poste_1", x=3.25, d=10.9, lean=(-0.03, 0.035), h=8.4, lamp=False),
    dict(name="poste_2", x=-3.22, d=22.4, lean=(0.04, 0.02), h=8.2),
    dict(name="poste_luz", x=3.25, d=33.6, lean=(-0.02, -0.03), h=8.6, lamp=True),
    dict(name="poste_4", x=-3.22, d=46.2, lean=(0.03, 0.03), h=8.2),
]

CAR = dict(x=-2.15, d=17.0, length=3.95, width=1.62, height=1.38)
ZAPATOS = (0.4, 36.0, 5.2)            # (x, d, h) game landmark (0.4, 5.2, -36)


def lot_height(L):
    return CURB_H + sum(f["h"] for f in L["floors"]) if L["floors"] else L.get("wall_h", 2.3)


def lots_side(side):
    return sorted([L for L in LOTS if L["side"] == side], key=lambda L: L["d0"])
