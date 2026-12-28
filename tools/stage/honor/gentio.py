"""Places for the people of the stands (stage.json `gentio`, the game brings the people): pure data, best places first.

p    = for a seated person the middle of the seat, y at the top of the step they sit on (the feet rest on the step below);
       for the others the ground between the feet.
mira = the point they face.  Seated people turn at most 38 degrees from the direction of their row, so the feet stay on the step.
"""
import cfg
from cfg import *
import math

JUEGO = (0.0, 4.0)                 # (x, d): between the plate and the pitcher, what everybody follows
ATRAS = 0.23                       # the seat is this far behind the edge of the step


def _mira(x, d, frente, tope=38.0, hacia=JUEGO):
    """Point 4 m ahead: towards `hacia`, but at most `tope` degrees away from the direction (fx, fd) the row looks to."""
    a0 = math.atan2(frente[1], frente[0]); a = math.atan2(hacia[1] - d, hacia[0] - x)
    k = (a - a0 + math.pi) % (2 * math.pi) - math.pi
    k = max(-math.radians(tope), min(math.radians(tope), k))
    return x + 4 * math.cos(a0 + k), d + 4 * math.sin(a0 + k)


def lugares():
    ob, op, oa = filas_oeste(); es = filas_este(); sb, sp, sa = filas_sur()
    out = []

    def pon(x, d, h, que, mira):
        out.append(dict(p=[round(x, 3), round(h, 3), round(-d, 3)], mira=[round(mira[0], 2), round(-mira[1], 2)], que=que))

    def oeste(fila, d, alta=False):                                    # seated on row `fila` (0 = the first tread, where the feet of row 1 go)
        a, b, h = (oa if alta else ob)[fila]
        esc = ESC_O2 if alta else ESC_O1
        assert all(abs(d - e) > 0.95 for e in esc), ("escalera", fila, d)
        assert not alta or all(not (v0 - 0.5 < d < v1 + 0.5) for v0, v1 in VOMITORIOS), ("vomitorio", d)
        pon(a - ATRAS, d, h, "sienta", _mira(a - ATRAS, d, (1, 0)))

    def este(fila, d):
        a, b, h = es[fila]
        assert all(abs(d - e) > 0.95 for e in ESC_E), ("escalera", fila, d)
        pon(a + ATRAS, d, h, "sienta", _mira(a + ATRAS, d, (-1, 0)))

    def sur(fila, x, baja=False):
        a, b, h = (sb if baja else sa)[fila]
        assert all(abs(x - e) > 0.95 for e in ESC_S), ("escalera", fila, x)
        pon(x, a - ATRAS, h, "sienta", _mira(x, a - ATRAS, (0, 1), tope=30.0))

    def pie(x, d, h, que, hacia=JUEGO):
        pon(x, d, h, que, hacia)
    x0 = GO["x"] - 0.50                                                # standing on the first tread, at the railing
    # ---- the eighteen best: what the batter, the menu, the pitcher and the replay cameras see
    oeste(1, 31.75); oeste(1, 31.05); oeste(2, 31.45)                  # left edge of the batter's picture
    este(1, 31.60); este(1, 30.85)                                     # right edge
    sur(1, -7.35); sur(1, -6.65); sur(2, -7.05)                        # behind home, the pitcher sees them
    sur(0, 5.30); sur(0, 6.05)
    oeste(2, 20.60); oeste(2, 19.90); oeste(3, 20.30); oeste(1, 21.35)
    import build as BD
    pie(-9.55, 35.32, float(BD.h_norte(-9.55, 35.32)), "mira"); pie(-8.80, 35.20, float(BD.h_norte(-8.80, 35.20)), "charla", (-9.55, 33.2))      # two heads over the boards, behind the fence
    pie(x0, 28.75, ob[0][2], "mira")
    oeste(3, 16.60)
    # ---- the second half
    oeste(3, 15.90); oeste(5, 23.30); oeste(5, 22.55); oeste(6, 22.95)
    sur(3, -5.55); sur(1, 9.35, baja=True); sur(1, 8.65, baja=True)
    oeste(1, 10.75); oeste(1, 10.05); oeste(2, 10.45)
    este(1, 20.70); este(2, 20.10)
    pie(op[0] - 0.45, 21.55, op[2], "charla", (op[0] - 0.55, 20.8)); pie(op[0] - 0.60, 20.80, op[2], "charla", (op[0] - 0.40, 21.55))        # the aisle under the roof
    oeste(1, 16.55, alta=True)
    pie(x0, 7.60, ob[0][2], "mira"); pie(x0 - 0.05, 6.85, ob[0][2], "mira")
    oeste(2, 4.30); oeste(2, 3.55)
    este(1, 9.10)
    return out


if __name__ == "__main__":
    L = lugares()
    cam = CAMS["bateador"]["pos"]
    for i, g in enumerate(L):
        x, y, z = g["p"]
        az = math.degrees(math.atan2(x - cam[0], cam[2] - z))
        print(i, g, "acimut %.1f" % az)
        assert not (z < 0 and abs(az) < 7), "tapa la chapa"
        assert not (abs(x) < 13.3 and -33.95 < z < 8.3), "dentro de la cancha"
        for q in L[:i]:
            assert math.dist(q["p"], g["p"]) > 0.62, (q, g)
