"""What the simulation fixes for the Cancha de Honor and what the brief adds to the contract (called by ../validate.py)."""
import math
import numpy as np


def checks(J, T, H):
    C, L = J["colliders"], J["landmarks"]

    def box_at(x, y, z, tags=None):
        return [c for c in C if abs(c.get("rotY", 0)) < 1e-6 and (not tags or c.get("tag") in tags)
                and all(abs(p - cc) <= ss / 2 + 1e-6 for p, cc, ss in zip((x, y, z), c["center"], c["size"]))]

    def suelo(x, y, z, d=1.2):
        """Height of the first surface under (x, y + d, z)."""
        t = H.seg_hit(T, (x, y + d, z), (x, y - 0.4, z))
        return None if t is None else y + d - t * (d + 0.4)
    # ---- the court is flat and empty, the stands stop the cap, the fence is the home run line
    lo = (np.abs(T.mean(1)[:, 0]) < 13.2) & (T.mean(1)[:, 2] < 8.0) & (T.mean(1)[:, 2] > -33.5) & (T.mean(1)[:, 1] < -0.02)
    if lo.any():
        H.bad("%d triangles below the court" % int(lo.sum()))
    for z in np.arange(3.0, -29.0, -2.0):
        for x in np.arange(-9.0, 9.1, 3.0):
            hit = [c for c in box_at(x, 0.5, z) if c.get("tag") != "ground"]
            if hit and abs(x) < 3.2:
                H.bad("collider over the court at (%.1f, 0.5, %.1f): %s" % (x, z, hit[0].get("name")))
        for sx in (-1, 1):
            if not box_at(sx * 13.62, 0.30, z):
                H.bad("nothing stops a ground cap at x %+.2f z %.1f" % (sx * 13.62, z))
    if not box_at(0.0, 0.25, -34.05) and not box_at(0.0, 0.25, -33.98):
        H.bad("no fence at z = -34")
    t = J.get("terreno") or {}
    if len(t.get("puestos", [])) != 3 or not (9 <= t.get("tope", 0) <= 14):
        H.bad("terreno: %s" % t)
    # ---- prizes: the two halves of the goal
    napa = [k for k, v in L.items() if isinstance(v, dict) and v.get("premio")]
    if sorted(napa) != ["arco_1", "arco_2"] or any(L[k]["premio"] != "napa" for k in napa):
        H.bad("prize landmarks: %s" % napa)
    for k in napa:
        p = L[k]["p"]
        if abs(abs(p[0]) - 0.75) > 0.1 or abs(p[1] - 1.0) > 0.1 or not (-31.4 < p[2] < -30.0):
            H.bad("%s is at %s" % (k, p))
    # ---- benches
    sits = 0
    for i in range(10):
        sp = L.get("spot_%d" % i)
        if not sp:
            H.bad("spot_%d missing" % i); continue
        x, y, z = sp["p"]
        if not (3.1 < abs(x) < 4.3 and abs(y) < 0.01 and -8.01 <= z <= 2.41):
            H.bad("spot_%d is out of the range of the cameras: %s" % (i, sp["p"]))
        if sp.get("sit"):
            sits += 1
            f = sp.get("facing", 0.0)
            alturas = [suelo(x - r * math.sin(f), y, z - r * math.cos(f)) for r in (0.17, 0.232, 0.30)]          # two planks with a gap between them
            h = max([v for v in alturas if v is not None], default=None)
            if sp.get("asiento") != "propio" or h is None or abs(h - 0.385) > 0.012:
                H.bad("spot_%d: the seat under it is at %s m (0.385 wanted)" % (i, h))
    # ---- places for the people of the stands: on the concrete, out of the court, not between the batter and the cap
    cam = J["cameras"]["bateador"]["pos"]
    G = J.get("gentio") or []
    if not 30 <= len(G) <= 40:
        H.bad("gentio: %d places" % len(G))
    for i, g in enumerate(G):
        x, y, z = g["p"]
        h = suelo(x, y, z, 1.0)
        if h is None or abs(h - y) > 0.03:
            H.bad("gentio %d (%s) floats: the floor is at %s, not %.2f" % (i, g["que"], h, y))
        if g["que"] == "sienta":
            dx, dz = g["mira"][0] - x, g["mira"][1] - z; n = math.hypot(dx, dz)
            hp = suelo(x + 0.45 * dx / n, y - 0.4, z + 0.45 * dz / n, 1.2)
            if hp is None or not 0.30 < y - hp < 0.50:
                H.bad("gentio %d: the feet of the seat are %s m below" % (i, None if hp is None else round(y - hp, 2)))
        if abs(x) < 13.3 and -33.95 < z < 8.3:
            H.bad("gentio %d stands on the court" % i)
        if z < 0 and abs(math.degrees(math.atan2(x - cam[0], cam[2] - z))) < 7:
            H.bad("gentio %d is behind the cap" % i)
    if J.get("lights") != [] or J["sun"].get("disco") is not False or not J["sun"].get("alcance"):
        H.bad("floodlit court: lights [], sun.disco false and sun.alcance wanted")
    # ---- clear air for the cameras.  The threads of the nets and of the fence do not count
    marks = dict(plate=(0.0, 0.6, 0.0), mound=(0.0, 1.2, -10.0), crate=(0.0, 0.3, 1.25))
    for name, cam in J["cameras"].items():
        p = np.array(cam["pos"], float); look = np.array(cam["look"], float)
        near = float(np.sqrt((((T - p[None, None]) ** 2).sum(2)).min())); dc = float(np.linalg.norm(T.mean(1) - p[None], axis=1).min())
        fwd = (look - p) / np.linalg.norm(look - p)
        msg = []
        if min(near, dc) < 0.35:
            msg.append("geometry %.2f m from the lens" % min(near, dc))
        h = H.seg_hit(T, p, p + (look - p) * 0.97)
        if h is not None:
            msg.append("the line to its target is cut after %.1f m" % (h * 0.97 * np.linalg.norm(look - p)))
        for mk, q in marks.items():
            q = np.array(q)
            if np.dot(q - p, fwd) > 1.0 and H.seg_hit(T, p, p + (q - p) * 0.98) is not None:
                msg.append("%s hidden" % mk)
        print("  camera %-9s nearest vertex %.2f m %s" % (name, near, "| " + "; ".join(msg) if msg else "clear"))
        for m in msg:
            H.bad("camera %s: %s" % (name, m))
    print("  honor: %d seats on the benches, %d places in the stands, prize %s" % (sits, len(G), [L[k]["p"] for k in napa]))
