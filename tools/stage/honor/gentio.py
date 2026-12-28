"""Places for the people of the stands (stage.json `gentio`, the game brings the people): pure data, best places first.

p    = for a seated person the middle of the seat, y at the top of the step they sit on; for the others the ground between the feet.
pies = height of the step where the feet of a seated person rest: that is where they stand up, 0.42 m in front of the seat.
mira = the point they face.  Seated people turn at most 12 degrees from the direction of their row (the head does the rest), so that no heel goes
       into the step they sit on.  What each one can do there without going through anything is measured by tools/gente/cabe.py.
"""
import cfg
from cfg import *
import math, sys

JUEGO = (0.0, 4.0)                 # (x, d): between the plate and the pitcher, what everybody follows
ATRAS = 0.23                       # the seat is this far behind the edge of the step


def _mira(x, d, frente, tope=12.0, hacia=JUEGO):
    """Point 4 m ahead: towards `hacia`, but at most `tope` degrees away from the direction (fx, fd) the row looks to."""
    a0 = math.atan2(frente[1], frente[0]); a = math.atan2(hacia[1] - d, hacia[0] - x)
    k = (a - a0 + math.pi) % (2 * math.pi) - math.pi
    k = max(-math.radians(tope), min(math.radians(tope), k))
    return x + 4 * math.cos(a0 + k), d + 4 * math.sin(a0 + k)


def lugares():
    ob, op, oa = filas_oeste(); es = filas_este(); sb, sp, sa = filas_sur()
    out = []

    def pon(x, d, h, que, mira, pies=None):
        out.append(dict(p=[round(x, 3), round(h, 3), round(-d, 3)], mira=[round(mira[0], 2), round(-mira[1], 2)], que=que, **({} if pies is None else dict(pies=round(pies, 3)))))

    def oeste(fila, d, alta=False):                                    # seated on row `fila` (0 = the first tread, where the feet of row 1 go)
        a, b, h = (oa if alta else ob)[fila]
        esc = ESC_O2 if alta else ESC_O1
        assert all(abs(d - e) > 0.95 for e in esc), ("escalera", fila, d)
        assert not alta or all(not (v0 - 0.5 < d < v1 + 0.5) for v0, v1 in VOMITORIOS), ("vomitorio", d)
        pon(a - ATRAS, d, h, "sienta", _mira(a - ATRAS, d, (1, 0)), (oa[fila - 1][2] if fila else op[2]) if alta else ob[fila - 1][2])

    def este(fila, d):
        a, b, h = es[fila]
        assert all(abs(d - e) > 0.95 for e in ESC_E), ("escalera", fila, d)
        pon(a + ATRAS, d, h, "sienta", _mira(a + ATRAS, d, (-1, 0)), es[fila - 1][2])

    def sur(fila, x, baja=False):
        a, b, h = (sb if baja else sa)[fila]
        assert all(abs(x - e) > 0.95 for e in ESC_S), ("escalera", fila, x)
        pon(x, a - ATRAS, h, "sienta", _mira(x, a - ATRAS, (0, 1)), sb[fila - 1][2] if baja else (sa[fila - 1][2] if fila else sp[2]))

    def pie(x, d, h, que, hacia=JUEGO):
        pon(x, d, h, que, hacia)
    x0 = GO["x"] - 0.50                                                # standing on the first tread, at the railing
    # ---- the eighteen best: what the batter, the menu, the pitcher and the replay cameras see
    oeste(1, 31.90); oeste(1, 30.70); oeste(2, 31.30)                  # left edge of the batter's picture
    este(1, 31.60); este(1, 30.85)                                     # right edge
    sur(1, -7.60); sur(1, -6.40); sur(2, -7.00)                        # behind home, the pitcher sees them
    sur(0, 5.30); sur(0, 6.05)
    oeste(2, 20.85); oeste(2, 19.65); oeste(3, 20.25); oeste(1, 21.45)
    import build as BD
    pie(-9.55, 35.32, float(BD.h_norte(-9.55, 35.32)), "mira"); pie(-8.50, 35.20, float(BD.h_norte(-8.50, 35.20)), "charla", (-9.55, 33.2))      # two heads over the boards, behind the fence
    pie(x0, 28.75, ob[0][2], "mira")
    oeste(3, 16.60)
    # ---- the second half
    oeste(3, 15.90); oeste(5, 23.50); oeste(5, 22.30); oeste(6, 22.90)
    sur(3, -5.55); sur(1, 9.35, baja=True); sur(1, 8.65, baja=True)
    oeste(1, 11.00); oeste(1, 9.80); oeste(2, 10.40)
    este(1, 20.70); este(2, 20.10)
    pie(op[0] - 0.45, 21.55, op[2], "charla", (op[0] - 0.55, 20.8)); pie(op[0] - 0.60, 20.80, op[2], "charla", (op[0] - 0.40, 21.55))        # the aisle under the roof
    oeste(1, 16.55, alta=True)
    pie(x0, 7.60, ob[0][2], "mira"); pie(x0 + 0.02, 6.80, ob[0][2], "mira", (0.0, 9.6))
    oeste(2, 4.30); oeste(2, 3.55)
    este(1, 9.10)
    return out


def parado(g):
    """Where a seated person stands up to celebrate (the game moves them 0.42 m toward the point they face)."""
    dx, dz = g["mira"][0] - g["p"][0], g["mira"][1] - g["p"][2]; k = 0.42 / math.hypot(dx, dz)
    return g["p"][0] + dx * k, g["p"][2] + dz * k


def revisa(L):
    """Nobody covers the cap, stands on the court or steps on a neighbour; everybody has room to stand up."""
    import build as BD
    cam = CAMS["bateador"]["pos"]; malas = []
    for i, g in enumerate(L):
        x, y, z = g["p"]
        az = math.degrees(math.atan2(x - cam[0], cam[2] - z))
        if z < 0 and abs(az) < 7:
            malas.append("%d covers the cap" % i)
        if abs(x) < 13.3 and -33.95 < z < 8.3:
            malas.append("%d is on the court" % i)
        for j, q in enumerate(L[:i]):
            if math.dist(q["p"], g["p"]) <= 0.62:
                malas.append("%d and %d are too close" % (j, i))
        if g["que"] != "sienta":
            continue
        sx, sz = parado(g)
        for a in range(8):
            c, q = 0.30 * math.cos(a * math.pi / 4), 0.30 * math.sin(a * math.pi / 4)
            h = BD.piso_en(sx + c, -(sz + q))
            if h < g["pies"] - 0.01:
                malas.append("%d has no tread to stand on: %.2f under the feet, %.2f around" % (i, g["pies"], h)); break
        if abs(BD.piso_en(sx, -sz) - g["pies"]) > 0.01:
            malas.append("%d stands on %.2f and not on %.2f" % (i, BD.piso_en(sx, -sz), g["pies"]))
        for j, q in enumerate(L):
            if j != i:
                t = math.hypot(q["p"][0] - sx, q["p"][2] - sz)
                if t < 0.55:
                    malas.append("%d stands up %.2f m from %d" % (i, t, j))
                if q["que"] == "sienta" and j < i:
                    b = parado(q); t = math.hypot(b[0] - sx, b[1] - sz)
                    if t < 0.55:
                        malas.append("%d and %d stand up %.2f m apart" % (j, i, t))
    return malas


if __name__ == "__main__":
    L = lugares()
    for i, g in enumerate(L):
        print(i, g)
    m = revisa(L)
    print(len(L), "places;", "all good" if not m else "\n".join(m))
    sys.exit(bool(m))
