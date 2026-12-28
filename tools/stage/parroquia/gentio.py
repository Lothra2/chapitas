"""The people of a Friday night: where they stand, what they do and which way they look (key `gentio` of stage.json; the game puts the bodies).

Not a crowd: small groups with a beer beside the cars.  Every match the game chooses which groups came, so there are quiet nights and lively ones.

Rules: nobody in the playing corridor, nobody in front of an open boot, 0.4 m from walls, cars and each other (0.7 for who
dances alone, a free circle of 1.35 m for a couple), a window of 6 degrees to each side of the middle of the batter's frame stays free, and
the seats of the bench are for the team.  Two `baila` places side by side are a couple.

    python3 gentio.py          checks the rules on the built stage and draws previews/gentio.jpg (seen from above)"""
import cfg
from cfg import *
from cosas import SILLAS
from build import xl
import math
import numpy as np

RONDA = 1.35                                                                    # radius that a couple needs
NEON = dict(rosa=(1.0, .10, .42), azul=(.10, .34, 1.0), verde=(.14, 1.0, .30), ambar=(1.0, .52, .10), morado=(.52, .16, 1.0), rojo=(1.0, .07, .05))


def gente(meta):
    """Small groups beside the cars.  The game picks which ones came that night (`grupo`): the names that start with b are the ones the
    batter sees, the ones with l the pitcher sees.  `trago` is what they have in the hand."""
    C = {c["id"]: c for c in meta.carros}
    en = lambda i, u, v: (lambda q: (float(q[0]), float(q[1])))(C[i]["F"] @ np.array([u, v, 0, 1.0]))      # u to the right of the car, v from its bumper to its nose
    der = lambda i, u, v: en(i, -u, v)                                                                     # the same pocket for the cars of the right
    G = []

    def pon(p, que, mira=None, neon=None, k=.8, y=0.0, trago=None, grupo=None, cuerpo=None):
        G.append(dict(p=p, que=que, mira=mira or (0.0, 0.0), neon=neon, k=k, y=y, trago=trago, grupo=grupo, cuerpo=cuerpo))

    def grupo(nombre, ps, trago="botella", neon=None, k=.8, y=0.0, abre=.42):
        """Two or three that talk.  They face each other, in a V open to the street (`abre`): nobody turns the back on the game and their faces are seen."""
        uni = lambda v: v / max(1e-6, float(np.hypot(*v)))
        for i, p in enumerate(ps):
            p = np.array(p, float); c = np.mean([q for j, q in enumerate(ps) if j != i], 0)
            calle = np.array([0.0, p[1] + (-1.5 if nombre[0] == "b" else 1.5)])                          # towards who looks at them: the batter or the pitcher
            m = p + 2 * uni(uni(c - p) * (1 - abre) + uni(calle - p) * abre)
            pon(tuple(map(float, p)), "charla", tuple(map(float, m)), neon, k, y, trago if isinstance(trago, (str, type(None))) else trago[i], nombre)

    def pareja(nombre, x, d, neon=None, k=.8):
        """Two that dance salsa together: they travel and turn in a circle of RONDA metres around (x, d)."""
        pon((x - .5, d), "baila", (x + .5, d), neon, k, grupo=nombre); pon((x + .5, d), "baila", (x - .5, d), neon, k, grupo=nombre)
    # ---- what the batter sees, from near to far
    pon((3.96, 9.95), "mira", (2.07, 9.30), "ambar", .7, trago="botella", grupo="b_azul")                        # alone, between the blue car and the jeep: there is room for one
    grupo("b_rojo", [(-3.50, 9.85), (-4.42, 10.15)], trago=("botella", "lata"), neon="azul", k=.45)          # in the empty place, near the red car
    grupo("b_negro", [(3.30, 18.35), (3.42, 19.98), (4.05, 19.12)], trago=("botella", "lata", "botella"), neon="morado", k=.7)
    grupo("b_naranja", [(3.30, 27.35), (3.46, 28.36)], neon="verde", k=.7)
    grupo("b_chivo", [(-3.24, 26.95), (-3.36, 27.96)], trago=("botella", "lata"), neon="verde", k=.6)
    pareja("b_salsa", -4.46, 12.62, "azul", .75); pon((-4.32, 14.27), "mira", (-4.46, 12.62), "azul", .9, trago="botella", grupo="b_salsa")
    # ---- what the pitcher sees: the hot dog cart, the chairs, the first boots behind the plate
    a = math.radians(-24); K_ = np.array([-4.62, -6.35]); carro = lambda u, v: (K_[0] + math.cos(a) * u - math.sin(a) * v, K_[1] + math.sin(a) * u + math.cos(a) * v)
    pon(carro(-.05, -.95), "mira", carro(-.1, 1.2), "ambar", .7)                                             # the one who sells never misses a Friday
    grupo("l_perros", [carro(-.45, 1.05), carro(.52, 1.14)], trago=("lata", None), neon="ambar")
    pareja("l_salsa", -3.0, -10.75, "rosa", .30)
    for (x, d, yaw), g, c in ((SILLAS[0], "l_sillas", 1), (SILLAS[1], "l_sillas", 2), (SILLAS[4], "l_salsa", 3), (SILLAS[7], "l_muro", 1)):     # the biggest body does not fit between the arms
        pon((x, d), "sienta", (x - 2 * math.sin(yaw), d + 2 * math.cos(yaw)), "rosa" if x > 0 else None, .5, y=.40, trago="botella", grupo=g, cuerpo=c)
    pon((-6.0, .15), "mira", (-2.2, 2.4), trago="lata", grupo="l_muro")                                      # standing beside the one of the chair
    grupo("l_vino", [(3.26, -10.98), (4.10, -10.62)], neon="ambar", k=.5)
    grupo("l_reja", [(7.95, -2.55), (8.05, -3.52)], trago=("botella", "lata"))                                # by the fence
    grupo("l_faroles", [(-7.75, -4.95), (-7.72, -5.92)], y=CURB_H)                                            # on the sidewalk, under the lanterns of the church
    grupo("l_carro", [(5.72, 5.60), (6.66, 6.06), (5.82, 6.80)], trago=("botella", None, "lata"), neon="azul", k=.35)      # beside the blue car
    return G


def json_de(meta):
    out = []
    for g in gente(meta):
        e = dict(p=[round(g["p"][0], 3), round(g["y"], 3), round(-g["p"][1], 3)], mira=[round(g["mira"][0], 3), round(-g["mira"][1], 3)], que=g["que"])
        if g["que"] == "sienta":
            e["pies"] = 0.0
        if g["neon"] and g["k"]:
            e["neon"] = [round(c * g["k"], 3) for c in NEON[g["neon"]]]
        for k in ("trago", "grupo", "cuerpo"):
            if g[k] is not None:
                e[k] = g[k]
        out.append(e)
    return out


def _caja(b, x, z):
    """Distance from a point to a collider seen from above (negative inside)."""
    c, s = math.cos(b["rotY"] if "rotY" in b else 0.0), math.sin(b.get("rotY", 0.0)); dx, dz = x - b["center"][0], z - b["center"][2]; u = c * dx - s * dz; v = s * dx + c * dz
    du, dv = abs(u) - b["size"][0] / 2, abs(v) - b["size"][2] / 2
    return math.hypot(max(du, 0), max(dv, 0)) if du > 0 or dv > 0 else max(du, dv)


def parejas(G):
    """The same pairs that the game makes: {i: j} both ways."""
    par = {}
    for i, g in enumerate(G):
        if g["que"] != "baila" or i in par:
            continue
        c = [(math.hypot(g["p"][0] - h["p"][0], g["p"][2] - h["p"][2]), j) for j, h in enumerate(G) if j != i and h["que"] == "baila" and j not in par]
        c = [q for q in c if .4 < q[0] < 1.9]
        if c:
            j = min(c)[1]; par[i] = j; par[j] = i
    return par


def revisa(meta):
    G = json_de(meta); mal = []; ojo = CAMS["bateador"]["pos"]; par = parejas(G)
    puestos = [m["p"] for n, m in meta.landmarks.items() if n.startswith("spot_")]
    med = len(puestos) // 2; cavas = [((puestos[i][0] + puestos[i + 1][0]) / 2 + .15 * np.sign(puestos[i][0]), (puestos[i][2] + puestos[i + 1][2]) / 2) for i in (1, med + 1)]
    # one body: (indices, centre, radius it needs to a wall, name)
    Q = []
    for i, g in enumerate(G):
        x, y, z = g["p"]
        if i in par:
            if par[i] > i:
                h = G[par[i]]["p"]; Q.append(((i, par[i]), (x + h[0]) / 2, (z + h[2]) / 2, RONDA, "couple"))
        else:
            Q.append(((i,), x, z, .70 if g["que"] == "baila" else .40, g["que"]))
    for a, (I, x, z, m, que) in enumerate(Q):
        q = "%s %s (%.2f, %.2f)" % ("+".join(map(str, I)), que, x, -z); g = G[I[0]]
        if -36 < z < 3 + (m if m > 1 else 0) and abs(x) - (m if m > 1 else 0) < 3.05:
            mal.append(q + " in the corridor")
        for b in meta.colliders:
            if b["tag"] == "ground" or b["center"][1] - b["size"][1] / 2 > 2.0:
                continue
            e = _caja(b, x, z)
            if e < m - 1e-6 and not (que == "sienta" and b["tag"] == "prop" and e > .05):
                mal.append(q + " %.2f m from %s" % (e, b["name"]))
        if m > 1 and x - m < xl(-z):
            mal.append(q + " trips on the kerb")
        for J, u, w, n, h in Q[a + 1:]:
            if math.hypot(x - u, z - w) < max(m, n) + .25:
                mal.append(q + " too close to %s (%.2f)" % ("+".join(map(str, J)), math.hypot(x - u, z - w)))
        for p in puestos:
            if math.hypot(x - p[0], z - p[2]) < max(.75, m + .25):
                mal.append(q + " on the bench of the team (%.2f)" % math.hypot(x - p[0], z - p[2]))
        for p in cavas:
            if math.hypot(x - p[0], z - p[1]) < max(.55, m + .2):
                mal.append(q + " on a cooler of the team")
        for n, M in meta.landmarks.items():                                    # boots of the batter's side, and those of the pitcher's side
            if n.startswith("maleta_"):
                a_ = np.array([M["p"][0], M["p"][2]]); L = np.linalg.norm(a_); t = float(np.dot((x, z), a_) / L); s = abs(float(x * a_[1] - z * a_[0]) / L)
                if 0 < t < L and s < (max(.78, m) if L - t < 4.5 else .45):                     # far from the boot the cap is still over their heads
                    mal.append(q + " %.2f m from the line of %s" % (s, n))
        az = math.degrees(math.atan2(x - ojo[0], ojo[2] - z))
        if z < ojo[2] and abs(az) < (6.5 if z > -24 else 5.2):
            mal.append(q + " az %.1f" % az)
    return G, mal


def dibujo(meta, G, path):
    import cv2
    k = 26; W, H = int(18 * k), int(54 * k); im = np.full((H, W, 3), 34, np.uint8); P = lambda x, z: (int((x + 9) * k), int((z + 32) * k))
    for b in meta.colliders:
        c, s = math.cos(b.get("rotY", 0)), math.sin(b.get("rotY", 0)); hx, hz = b["size"][0] / 2, b["size"][2] / 2
        q = [P(b["center"][0] + c * u + s * v, b["center"][2] - s * u + c * v) for u, v in ((-hx, -hz), (hx, -hz), (hx, hz), (-hx, hz))]
        if b["tag"] != "ground":
            cv2.polylines(im, [np.array(q)], True, dict(car=(200, 160, 60), prop=(120, 120, 120), wall=(90, 90, 200), pole=(60, 200, 200)).get(b["tag"], (255, 255, 255)), 1, cv2.LINE_AA)
    for x in (-3.05, 3.05):
        cv2.line(im, P(x, -32), P(x, 3), (70, 70, 70), 1)
    for n, m in meta.landmarks.items():
        if n.startswith("spot_"):
            cv2.circle(im, P(m["p"][0], m["p"][2]), 5, (90, 200, 90), 1, cv2.LINE_AA)
        elif n.startswith("maleta_"):
            cv2.circle(im, P(m["p"][0], m["p"][2]), int(m["r"] * k), (200, 90, 200), 1, cv2.LINE_AA); cv2.line(im, P(m["p"][0], m["p"][2]), P(0, 0), (80, 50, 80), 1, cv2.LINE_AA)
    cv2.circle(im, P(0, 0), 4, (255, 255, 255), -1)
    for i, g in enumerate(G):
        x, y, z = g["p"]; c = tuple(int(60 + 195 * v) for v in reversed(g.get("neon", (.6, .6, .6)))); cv2.circle(im, P(x, z), int(.25 * k), c, -1, cv2.LINE_AA); a = math.atan2(g["mira"][1] - z, g["mira"][0] - x)
        cv2.line(im, P(x, z), P(x + .55 * math.cos(a), z + .55 * math.sin(a)), (255, 255, 255), 1, cv2.LINE_AA); cv2.putText(im, "%d%s" % (i, g["que"][0]), (P(x, z)[0] + 7, P(x, z)[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, .36, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, im, [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    import build as BD
    mb, meta = BD.build(); G, mal = revisa(meta); print(len(G), "people"); print("\n".join(mal) or "all rules kept"); dibujo(meta, G, os.path.join(PREV, "gentio.jpg"))
