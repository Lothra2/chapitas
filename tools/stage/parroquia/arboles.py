"""Trees of the street: mangoes over the wall and the church, and the row of dark crowns of the wedge of grass.  Crown boxes = colliders (a cap that
flies into the leaves comes down), so what is seen is what stops it."""
import cfg
from cfg import *
import math
import numpy as np
import kit as K
from kit import M
import build as BD

# x, d, radius of the crown, bottom, top, foot of the trunk (x, d), leaf cards, collider
MATAS = [dict(x=-10.4, d=3.6, r=3.4, h0=3.5, h1=8.6, pie=(-11.2, 4.6), n=430), dict(x=-9.6, d=29.6, r=5.0, h0=3.7, h1=10.6, pie=(-11.4, 30.4), n=620), dict(x=-10.4, d=42.0, r=4.8, h0=3.9, h1=10.0, pie=(-11.6, 42.4), n=420),
         dict(x=9.4, d=31.5, r=2.9, h0=2.8, h1=5.9, pie=(9.9, 31.6), n=170, w=1.0), dict(x=-13.8, d=-14.0, r=5.2, h0=5.6, h1=12.0, pie=(-22.0, -14.0), n=300, tronco=False), dict(x=-12.4, d=-37.5, r=5.0, h0=3.4, h1=10.6, pie=(-12.4, -37.5), n=300),
         dict(x=-20.0, d=71.0, r=5.5, h0=2.6, h1=9.0, pie=(-20.0, 71.0), n=200), dict(x=-32.0, d=76.0, r=6.5, h0=2.8, h1=10.5, pie=(-32.0, 76.0), n=200)]


def _celdas():
    p = os.path.join(WORK, "follaje.json"); return load_json(p)["cells"] if os.path.exists(p) else None


def build(mb, meta, detail=1.0):
    F = _celdas(); V = cfg.vecino("ucv", "veg"); rs = np.random.RandomState(2003); T = (.80, .84, .80)
    for i, t in enumerate(MATAS):
        cz = (t["h0"] + t["h1"]) / 2; rad = (t["r"], t["r"] * .97, (t["h1"] - t["h0"]) / 2)
        lobes = [(a + rs.uniform(-.2, .2), rs.uniform(.42, .56), rs.uniform(-.35, .12)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]] + [(rs.uniform(0, 6.28), .2, .42), (rs.uniform(0, 6.28), .1, .1)]
        mb.set(node="follaje", mat="follaje", nolm=True, col=(1, 1, 1)); cells = dict(a=F["mango_a"]["uv"], b=F["mango_a"]["uv"], c=F["mango_b"]["uv"]) if i != 3 else dict(a=F["saman_a"]["uv"], b=F["saman_b"]["uv"])
        lc = V.crown(mb, rs, (t["x"], t["d"], cz), rad, lobes, int(t["n"] * detail), int(t["n"] * .18), cells, 1.9 if t["r"] < 5.3 else 2.6, T, lobe_r=(.5, .62), low=-.5, ao=(.40, 1.0))
        if t.get("tronco", True):
            px, pd = t["pie"]; M(mb, "corteza", node="arboles", lm=1, nolm=False, dens=.25, col=(.8, .78, .74)); fk = np.array([px + (t["x"] - px) * .35, pd + (t["d"] - pd) * .35, t["h0"] * .62]); V.limb(mb, [(px, pd, -.05), (px, pd, .5), fk], [t["r"] * .10, t["r"] * .074, t["r"] * .062], n=8)
            for j in range(5):
                e = lc[j].copy(); e[2] -= .3; V.limb(mb, [fk - [0, 0, .2], fk + (e - fk) * .5 + [0, 0, .45], e], [t["r"] * .042, t["r"] * .027, .04], n=5)
        if i < 4:
            r = t["r"] * .93; meta.box((t["x"] - r, t["d"] - r, t["h0"] + .1), (t["x"] + r, t["d"] + r, t["h1"] - .4), "prop", "mata_%d" % i)
    # crotons and weeds
    mb.set(node="matas", mat="follaje", nolm=True, col=(1, 1, 1))
    for x, d, k, h in ((-8.45, -1.9, "mata_b", .75), (-8.40, -3.2, "mata_a", .85), (-8.45, -5.0, "mata_b", .7), (-8.40, -8.8, "mata_a", .8), (-8.45, -10.6, "mata_b", .7), (-8.45, 28.9, "mata_a", .6), (-8.4, 33.0, "mata_a", .55), (-8.45, 39.0, "mata_b", .6), (8.45, 5.0, "mata_a", .6), (8.5, 14.0, "mata_a", .7), (8.45, 22.5, "mata_b", .6), (8.6, 29.0, "mata_a", .8)):
        V.plant(mb, rs, F, k, (x, d, CURB_H if x < 0 else .08), h, (.9, .9, .85))
    for _ in range(26):
        d = rs.uniform(65, 78); x = rs.uniform(-26, -7.5); V.plant(mb, rs, F, "mata_a", (x, d, .1), rs.uniform(.5, 1.1), (.8, .85, .7), n=2)
    mb.set(nolm=False)
