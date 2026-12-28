"""What La Parroquia promises on top of the common contract (called by ../validate.py)."""
import math
import numpy as np


def checks(J, T, H):
    C, L = J["colliders"], J["landmarks"]

    def dist(b, x, z):
        """Distance from a point to a box seen from above, negative inside."""
        a = b.get("rotY", 0.0); c, s = math.cos(a), math.sin(a); dx, dz = x - b["center"][0], z - b["center"][2]; u, v = abs(c * dx - s * dz) - b["size"][0] / 2, abs(s * dx + c * dz) - b["size"][2] / 2
        return math.hypot(max(u, 0), max(v, 0)) if u > 0 or v > 0 else max(u, v)

    def cajas(x, y, z, r=0.0):
        return [b for b in C if b["tag"] != "ground" and abs(y - b["center"][1]) <= b["size"][1] / 2 and dist(b, x, z) <= r]
    # ---- the street: flat, one floor, nothing in the way of the game
    piso = [b for b in C if b["tag"] == "ground"]
    if len(piso) != 1 or abs(piso[0]["center"][1] + piso[0]["size"][1] / 2) > 1e-6:
        H.bad("one flat ground box is expected, got %d" % len(piso))
    m = T.mean(1); lo = (np.abs(m[:, 0]) < 3.0) & (m[:, 2] < 4.0) & (m[:, 2] > -36.0) & (m[:, 1] < -0.02)
    if lo.any():
        H.bad("%d triangles below the street" % int(lo.sum()))
    for z in np.arange(3.0, -36.1, -0.5):
        for x in (-2.95, -1.5, 0.0, 1.5, 2.95):
            for y in (0.2, 1.0, 2.2, 3.5):
                q = cajas(x, y, z)
                if q:
                    H.bad("collider %s in the corridor at (%.2f, %.1f, %.1f)" % (q[0].get("name"), x, y, z))
    t = J.get("terreno") or {}
    if t.get("brocal", 0) is not None or t.get("carroDoble") is not False or len(t.get("puestos", [])) != 3 or not (2.9 <= t.get("media", 0) <= 3.1) or not (4.5 <= t.get("perdida", 0) <= 6.0):
        H.bad("terreno: %s" % t)
    # ---- open boots: the prize sticks out of the car, and the hole behind it is open
    M = {k: v for k, v in L.items() if k.startswith("maleta_")}
    if len(M) < 6 or any(v.get("premio") != "doble" or not (0.45 <= v.get("r", 0) <= 0.7) for v in M.values()):
        H.bad("at least six open boots with premio doble: %s" % {k: (v.get("premio"), v.get("r")) for k, v in M.items()})
    if [k for k, v in L.items() if isinstance(v, dict) and v.get("premio") and not k.startswith("maleta_")]:
        H.bad("another prize landmark besides the boots")
    for k, v in M.items():
        x, y, z = v["p"]
        if not (-31.0 < z < -4.0 and 3.05 < abs(x) + v["r"] and abs(x) < 4.6 and 0.6 < y < 1.6):
            H.bad("%s is at %s" % (k, v["p"]))
        d = min(dist(b, x, z) for b in C if b.get("name", "").startswith("carro_" + v.get("carro", "?")) and abs(y - b["center"][1]) <= b["size"][1] / 2 + .3)
        if d > v["r"]:
            H.bad("%s does not touch its car (%.2f m)" % (k, d))
        a = np.array([x, y, z]); q = H.seg_hit(T, (0.0, 1.3, 0.0), tuple(a + (np.array([0.0, 1.3, 0.0]) - a) * (v["r"] * .6 / np.linalg.norm(np.array([0.0, 1.3, 0.0]) - a))))
        if q is not None:
            H.bad("%s: something stands between home and the boot" % k)
    # ---- where the team waits
    sits = 0
    for i in range(10):
        s = L.get("spot_%d" % i)
        if not s:
            H.bad("spot_%d missing" % i); continue
        x, y, z = s["p"]
        if not (3.2 <= abs(x) <= 4.8 and abs(y) < .01 and -6.6 <= z <= 2.7) or cajas(x, .9, z, .28):
            H.bad("spot_%d: %s %s" % (i, s["p"], [b.get("name") for b in cajas(x, .9, z, .28)]))
        if s.get("sit"):
            sits += 1; f = s.get("facing", 0.0); sx, sz = x - .232 * math.sin(f), z - .232 * math.cos(f); top = H.seg_hit(T, (sx, 1.2, sz), (sx, -.05, sz)); h = None if top is None else 1.2 - top * 1.25
            if s.get("asiento") != "propio" or h is None or abs(h - .385) > .012:
                H.bad("spot_%d: the seat under it is at %s m (0.385 wanted)" % (i, None if h is None else round(h, 3)))
    # ---- night
    F = J.get("farol") or {}
    if F.get("cuelga") or F.get("nodo") not in J.get("_nodes", ()):
        H.bad("farol: it hangs from nothing and its node is in the GLB: %s" % F)
    else:
        p = np.array(F["p"], float); near = np.linalg.norm(T.mean(1) - p, axis=1).min()
        if near > .6:
            H.bad("the lamp of the farol is %.2f m from its light" % near)
        for q in ((0.0, .02, 0.0), (0.0, 1.0, -10.0), (0.0, 1.7, 0.0), (0.0, .68, 1.25), (-2.5, .02, -14.0), (2.8, .02, -8.0)):
            d = np.array(q) - p; d /= np.linalg.norm(d)
            if H.seg_hit(T, tuple(p + d * .55), tuple(np.array(q) - d * .05)) is not None:
                H.bad("the farol does not reach %s" % (q,))
    if J.get("lights") != []:
        H.bad("lights must stay empty")
    for r in (J.get("noche") or {}).get("rutas", []):
        for p in r["puntos"]:
            if math.hypot(p[0], p[2]) > 103:
                H.bad("a route goes beyond the painted distance: %s" % p)
    # ---- the people of the party
    G = J.get("gentio") or []; ojo = J["cameras"]["bateador"]["pos"]; que = ("baila", "charla", "mira", "sienta", "brinda")
    if not 28 <= len(G) <= 40:
        H.bad("gentio has %d places" % len(G))
    X = sorted({p["p"][0] for p in J["probes"]}); Z = sorted({p["p"][2] for p in J["probes"]})
    for i, g in enumerate(G):
        x, y, z = g["p"]; n = "gentio %d (%s %.2f, %.2f)" % (i, g.get("que"), x, z)
        if g.get("que") not in que or len(g["mira"]) != 2 or (abs(x) < 3.05 and -36 < z < 3):
            H.bad(n + " breaks the contract")
        if z < ojo[2] and abs(math.degrees(math.atan2(x - ojo[0], ojo[2] - z))) < 6:
            H.bad(n + " is in front of the cap")
        if X and not (X[0] - 1.5 <= x <= X[-1] + 1.5 and Z[0] - 3 <= z <= Z[-1] + 3):
            H.bad(n + " is far from the probes")
        if g["que"] == "sienta":
            top = H.seg_hit(T, (x, y + .6, z), (x, y - .4, z))
            if top is None or abs(y + .6 - top - y) > .06:
                H.bad(n + ": no seat under it (%s)" % (None if top is None else round(y + .6 - top, 3)))
    # ---- the light people take has to be sane everywhere
    if J["probes"]:
        q = np.array([[p["sh"][0][0] * .2126 + p["sh"][0][1] * .7152 + p["sh"][0][2] * .0722] for p in J["probes"]])[:, 0] / 3.5449
        if q.min() < .004 or q.max() > .45:
            H.bad("probe luminance out of range: %.4f .. %.4f" % (q.min(), q.max()))
        print("  probes: mean luminance %.3f .. %.3f, median %.3f" % (q.min(), q.max(), np.median(q)))
    # ---- the cameras need clear air
    marcas = dict(plate=(0.0, .6, 0.0), mound=(0.0, 1.2, -10.0), crate=(0.0, .3, 1.25))
    for name, cam in J["cameras"].items():
        p = np.array(cam["pos"], float); look = np.array(cam["look"], float); f = (look - p) / np.linalg.norm(look - p); near = min(float(np.sqrt(((T - p) ** 2).sum(2)).min()), float(np.linalg.norm(T.mean(1) - p, axis=1).min())); msg = []
        if near < .35:
            msg.append("geometry %.2f m from the lens" % near)
        h = H.seg_hit(T, p, p + (look - p) * .97)
        if h is not None:
            msg.append("the line to its target is cut after %.1f m" % (h * .97 * np.linalg.norm(look - p)))
        for k, q in marcas.items():
            q = np.array(q)
            if (q - p) @ f > 1.0 and H.seg_hit(T, p, p + (q - p) * .98) is not None:
                msg.append(k + " hidden")
        for w in msg:
            H.bad("camera %s: %s" % (name, w))
    print("  parroquia: %d open boots, %d seats, %d people, %d routes" % (len(M), sits, len(G), len((J.get("noche") or {}).get("rutas", []))))
