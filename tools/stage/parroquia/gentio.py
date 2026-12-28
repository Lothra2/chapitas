"""The people of a Friday night: where they stand, what they do and which way they look (key `gentio` of stage.json; the game puts the bodies).

Rules: nobody in the playing corridor, nobody between an open boot and home plate, 0.4 m from walls, cars and each other (0.75 for who
dances), a window of 6 degrees to each side of the middle of the batter's frame stays free, and the seats of the bench are for the team.

    python3 gentio.py          checks the rules on the built stage and draws previews/gentio.jpg (seen from above)"""
import cfg
from cfg import *
import math
import numpy as np

NEON = dict(rosa=(1.0, .10, .42), azul=(.10, .34, 1.0), verde=(.14, 1.0, .30), ambar=(1.0, .52, .10), morado=(.52, .16, 1.0), rojo=(1.0, .07, .05))


def gente(meta):
    C = {c["id"]: c for c in meta.carros}
    en = lambda i, u, v: (lambda q: (float(q[0]), float(q[1])))(C[i]["F"] @ np.array([u, v, 0, 1.0]))      # u to the right of the car, v from its bumper to its nose
    der = lambda i, u, v: en(i, -u, v)                                                                     # the same pocket for the cars of the right
    G = []

    def pon(p, que, mira=None, neon=None, k=.8, y=0.0, orden=50):
        G.append(dict(p=p, que=que, mira=mira or (0.0, 0.0), neon=neon, k=k, y=y, orden=orden))

    def grupo(ps, que="charla", neon=None, k=.8, orden=50, centro=None, ys=None):
        ps = [tuple(p) for p in ps]; c = centro or tuple(np.mean(ps, 0))
        for i, p in enumerate(ps):
            pon(p, que if isinstance(que, str) else que[i], c if (que if isinstance(que, str) else que[i]) in ("charla", "brinda", "baila") else None, neon, k, 0.0 if ys is None else ys[i], orden + i)
    # ---- what the batter sees: the pockets between the cars
    grupo([en("L0", 1.32, 1.90), en("L0", 1.40, 2.78)], ("brinda", "charla"), "rosa", .5, 1)
    grupo([der("R0", 1.30, 2.05), der("R0", 1.42, 2.95)], ("charla", "brinda"), "ambar", .9, 3)
    grupo([en("L1", 1.42, 2.72), en("L1", 1.30, 3.62)], ("mira", "charla"), "azul", .9, 5, centro=en("L1", 1.40, 2.6))
    grupo([der("R1", 1.36, 2.72), der("R1", 1.32, 3.60)], ("mira", "charla"), "morado", 1.2, 7, centro=der("R1", 1.44, 2.5))
    pon((-4.62, 4.72), "baila", (-4.2, 6.2), "rosa", 1.1, orden=9); pon((4.62, 5.86), "baila", (4.0, 7.2), "azul", 1.1, orden=10)
    pon(en("L2", 1.42, 2.80), "mira", None, "ambar", .8, orden=17); pon(der("R2", 1.40, 3.0), "mira", None, "morado", .3, orden=18)
    pon(en("L3", 1.42, 2.90), "mira", None, "verde", .8, orden=25); pon(der("R3", 1.40, 2.9), "mira", None, "verde", .8, orden=26)
    grupo([(-7.75, 9.7), (-7.72, 10.65)], "charla", None, .0, 21, ys=[CURB_H, CURB_H])                    # on the sidewalk, against the gate
    # ---- what the pitcher sees: the cart, the chairs, the first boots behind the plate
    a = math.radians(-24); K_ = np.array([-4.62, -6.35]); carro = lambda u, v: (K_[0] + math.cos(a) * u - math.sin(a) * v, K_[1] + math.sin(a) * u + math.cos(a) * v)
    pon(carro(-.05, -.95), "mira", carro(-.1, 1.2), "ambar", .7, orden=11); grupo([carro(-.45, 1.05), carro(.42, 1.12)], ("mira", "charla"), "ambar", .8, 12)
    G[-2]["mira"] = carro(-.3, 0); G[-1]["mira"] = carro(-.45, 1.05)
    for (x, d, yaw), o in (((-3.35, -8.05, 2.4), 14), ((-3.05, -9.3, 1.75), 15), ((3.35, -9.8, 1.9), 16), ((4.55, -4.6, 2.75), 19), ((-6.35, 1.3, -1.35), 24)):
        pon((x, d), "sienta", (x - 2 * math.sin(yaw), d + 2 * math.cos(yaw)), "rosa" if x > 0 else None, .5, y=.40, orden=o)
    grupo([(-4.55, -9.75), (-4.05, -10.95), (-5.35, -10.75)], ("baila", "baila", "baila"), "azul", .7, 20)
    grupo([der("A0", -1.40, 2.0), der("A0", -1.45, 2.95)], ("charla", "brinda"), "ambar", .8, 13)
    grupo([der("A1", -1.40, 2.3), der("A1", -1.40, 3.2)], ("mira", "charla"), None, 0, 27)
    grupo([en("A2", -1.45, 2.4), en("A2", -1.40, 3.3)], ("brinda", "charla"), "azul", .9, 28)
    return sorted(G, key=lambda g: g["orden"])


def json_de(meta):
    out = []
    for g in gente(meta):
        e = dict(p=[round(g["p"][0], 3), round(g["y"], 3), round(-g["p"][1], 3)], mira=[round(g["mira"][0], 3), round(-g["mira"][1], 3)], que=g["que"])
        if g["neon"] and g["k"]:
            e["neon"] = [round(c * g["k"], 3) for c in NEON[g["neon"]]]
        out.append(e)
    return out


def _caja(b, x, z):
    """Distance from a point to a collider seen from above (negative inside)."""
    c, s = math.cos(b["rotY"] if "rotY" in b else 0.0), math.sin(b.get("rotY", 0.0)); dx, dz = x - b["center"][0], z - b["center"][2]; u = c * dx - s * dz; v = s * dx + c * dz
    du, dv = abs(u) - b["size"][0] / 2, abs(v) - b["size"][2] / 2
    return math.hypot(max(du, 0), max(dv, 0)) if du > 0 or dv > 0 else max(du, dv)


def revisa(meta):
    G = json_de(meta); mal = []; ojo = CAMS["bateador"]["pos"]
    puestos = [m["p"] for n, m in meta.landmarks.items() if n.startswith("spot_")]
    med = len(puestos) // 2; cavas = [((puestos[i][0] + puestos[i + 1][0]) / 2 + .15 * np.sign(puestos[i][0]), (puestos[i][2] + puestos[i + 1][2]) / 2) for i in (1, med + 1)]
    for i, g in enumerate(G):
        x, y, z = g["p"]; m = .75 if g["que"] == "baila" else .40; q = "%d %s (%.2f, %.2f)" % (i, g["que"], x, z)
        if abs(x) < 3.05 and -36 < z < 3:
            mal.append(q + " in the corridor")
        for b in meta.colliders:
            if b["tag"] == "ground" or b["center"][1] - b["size"][1] / 2 > 2.0:
                continue
            e = _caja(b, x, z)
            if e < m - 1e-6 and not (g["que"] == "sienta" and b["tag"] == "prop" and e > .05):
                mal.append(q + " %.2f m from %s" % (e, b["name"]))
        for j, h in enumerate(G):
            if j > i and math.hypot(x - h["p"][0], z - h["p"][2]) < max(m, .75 if h["que"] == "baila" else .4) + .25:
                mal.append(q + " too close to %d" % j)
        for p in puestos:
            if math.hypot(x - p[0], z - p[2]) < .75:
                mal.append(q + " on the bench of the team (%.2f)" % math.hypot(x - p[0], z - p[2]))
        for p in cavas:
            if math.hypot(x - p[0], z - p[1]) < .55:
                mal.append(q + " on a cooler of the team")
        for n, M in meta.landmarks.items():                                    # boots of the batter's side, and those of the pitcher's side
            if n.startswith("maleta_"):
                a = np.array([M["p"][0], M["p"][2]]); L = np.linalg.norm(a); t = float(np.dot((x, z), a) / L); s = abs(float(x * a[1] - z * a[0]) / L)
                if 0 < t < L and s < .78:
                    mal.append(q + " %.2f m from the line of %s" % (s, n))
        az = math.degrees(math.atan2(x - ojo[0], ojo[2] - z))
        if z < ojo[2] and abs(az) < 6.5:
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
