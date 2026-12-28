"""Step: validate what was published (public/assets/stage/<stage> and, with Las Minas, public/assets/props).

 1. Container checks straight from the files: size caps and phone budgets, extensions (no Draco / KTX2 / Meshopt),
    every image is WebP, lightmapped meshes carry TEXCOORD_1 inside 0..1, draw calls, triangle counts.
 2. stage.json against the contract: sun, lightmap block, the full probe grid, collider tags, landmarks, the clear
    corridor in front of the plate.
 3. Every GLB re-imported into an empty Blender scene (nothing of the build pipeline is reused): meshes, triangles,
    materials, textures, UV sets, `lm` extras, and the prop contracts (sizes, origins, axes).

    python3 validate.py [stage] [--noblender]      stage: lasminas (default), ucv, parroquia or honor; exit code 0 when nothing is wrong

What only one stage promises is checked in <stage>/checks.py: def checks(J, T, H), with H = this module (bad, seg_hit, ...).
"""
import os, sys, json, math, struct
_stage = [a for a in sys.argv[1:] if not a.startswith("--")]
if _stage:
    os.environ["CHAPITAS_STAGE"] = _stage[0]            # before lib/common.py is read
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
from common import *

CAP = 30e6                                   # hard cap for any single file
SPECS = dict(
    lasminas=dict(stage_glb=14e6, lightmaps=4e6, draws=149, tris=None, sky=None, props=True,
                  nodes=("ropa", "matas", "follaje", "zapatos", "backdrop_valle", "backdrop_fondo"),
                  landmarks=("zapatos_cable", "carro", "bodega", "escalinata", "poste_luz", "spot_0"),
                  corridor=(1.2, 3.0, -45.0), road_z=(-50.0, 6.0)),
    # the phone budgets of the later stages: 75k triangles, 80 draw calls, 8 MB of GLB, 1.2 MB of lightmaps, 2 MB of sky
    ucv=dict(stage_glb=8e6, lightmaps=1.2e6, draws=80, tris=75000, sky=2e6, props=False,
             nodes=("escena", "follaje", "matas", "ropa", "letreros", "balancin", "backdrop_avila", "backdrop_fondo") + tuple("pipote_%d" % i for i in range(1, 8))
             + tuple("balancin%s_%s" % (j, n) for j in "AB" for n in ("viga", "manivela", "biela", "barra")),
             landmarks=("balancin", "radio", "mosaico", "pancarta", "letras_escuela") + tuple("pipote_%d" % i for i in range(1, 8)) + tuple("spot_%d" % i for i in range(10)),
             corridor=(2.97, 4.0, -36.0), road_z=(-36.0, 4.0)),
    # the row of cars with their trunks open is the picture of this place: it gets more triangles than the others
    parroquia=dict(stage_glb=9e6, lightmaps=1.2e6, draws=95, tris=115000, sky=2e6, props=False,
                   nodes=("escena", "follaje", "backdrop_fondo"),
                   landmarks=("radio",) + tuple("spot_%d" % i for i in range(8)),
                   corridor=(2.9, 4.0, -36.0), road_z=(-36.0, 4.0)),
    honor=dict(stage_glb=8e6, lightmaps=1.2e6, draws=85, tris=90000, sky=2e6, props=False,
               nodes=("escena", "mallas", "red_norte", "red_sur", "marcador_led", "ropa_amarrada", "follaje_norte", "follaje_sur", "backdrop"),
               landmarks=("arco", "radio", "marcador") + tuple("spot_%d" % i for i in range(10)),
               corridor=(3.1, 4.0, -29.3), road_z=(-29.3, 4.0)),
)
SPEC = SPECS[STAGE]
BUDGET = dict(stage_glb=SPEC["stage_glb"], lightmaps=SPEC["lightmaps"], draws=SPEC["draws"])
BAD_EXT = ("KHR_draco_mesh_compression", "KHR_texture_basisu", "EXT_meshopt_compression")
TAGS = {"wall", "ground", "car", "roof", "pole", "prop"}
problems = []


def bad(msg):
    problems.append(msg)
    print("  PROBLEM:", msg)


class Glb:
    def __init__(self, path):
        self.path = path
        b = open(path, "rb").read()
        assert b[:4] == b"glTF", path
        jl = struct.unpack("<I", b[12:16])[0]
        self.J = json.loads(b[20:20 + jl])
        self.bin0 = 20 + jl + 8
        self.b = b

    def acc(self, i):
        a = self.J["accessors"][i]; bv = self.J["bufferViews"][a["bufferView"]]
        dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8, 5120: np.int8, 5122: np.int16}[a["componentType"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        off = self.bin0 + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        isz = np.dtype(dt).itemsize * n
        st = bv.get("byteStride", 0) or isz
        if st != isz:
            raw = np.frombuffer(self.b, np.uint8, st * (a["count"] - 1) + isz, off)
            idx = (np.arange(a["count"])[:, None] * st + np.arange(isz)[None]).ravel()
            v = np.frombuffer(raw[idx].tobytes(), dt).reshape(a["count"], n)
        else:
            v = np.frombuffer(self.b, dt, a["count"] * n, off).reshape(a["count"], n)
        v = v.astype(np.float64) if dt != np.uint32 and dt != np.uint16 or a["type"] != "SCALAR" else v
        if a.get("normalized"):
            v = v / {np.uint8: 255.0, np.uint16: 65535.0, np.int8: 127.0, np.int16: 32767.0}[dt]
        return v

    def world(self):
        """node index -> 4x4 world matrix"""
        N = self.J["nodes"]; M = {}

        def local(n):
            if "matrix" in n:
                return np.array(n["matrix"], float).reshape(4, 4).T
            m = np.eye(4)
            if "scale" in n:
                m = m @ np.diag(list(n["scale"]) + [1.0])
            if "rotation" in n:
                x, y, z, w = n["rotation"]
                r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
                rm = np.eye(4); rm[:3, :3] = r; m = rm @ m
            if "translation" in n:
                t = np.eye(4); t[:3, 3] = n["translation"]; m = t @ m
            return m

        def walk(i, P):
            M[i] = P @ local(N[i])
            for c in N[i].get("children", []):
                walk(c, M[i])
        for r in self.J["scenes"][self.J.get("scene", 0)]["nodes"]:
            walk(r, np.eye(4))
        return M

    def images_ok(self):
        ok = True
        for im in self.J.get("images", []):
            if im.get("mimeType") != "image/webp":
                bad("%s: image %s is %s" % (os.path.basename(self.path), im.get("name"), im.get("mimeType"))); ok = False
        return ok

    def meshes(self):
        """yield (node name, node extras, primitive, world positions)"""
        M = self.world()
        for i, n in enumerate(self.J["nodes"]):
            if "mesh" not in n or i not in M:
                continue
            for pr in self.J["meshes"][n["mesh"]]["primitives"]:
                P = self.acc(pr["attributes"]["POSITION"])
                Pw = P @ M[i][:3, :3].T + M[i][:3, 3]
                yield n["name"], n.get("extras") or {}, pr, Pw


def check_container(path, name):
    size = os.path.getsize(path)
    if size >= CAP:
        bad("%s is %.1f MB (hard cap 30 MB)" % (name, size / 1e6))
    g = Glb(path)
    for e in g.J.get("extensionsUsed", []):
        if e in BAD_EXT:
            bad("%s uses %s" % (name, e))
    g.images_ok()
    return g, size


def stage_checks():
    print("== stage files")
    J = load_json(os.path.join(OUT_STAGE, "stage.json"))
    total_draws = 0; total_tris = 0
    lmsizes = 0
    for f in J["lightmaps"]["files"]:
        p = os.path.join(OUT_STAGE, f)
        from PIL import Image
        im = Image.open(p)
        lmsizes += os.path.getsize(p)
        if im.format != "WEBP" or im.size != (J["lightmaps"]["size"],) * 2:
            bad("%s: %s %s" % (f, im.format, im.size))
        a = np.asarray(im.convert("RGB"))
        print("  %s %dx%d %d bytes, mean 8-bit value %.1f, clipped texels %.3f %%" % (f, im.size[0], im.size[1], os.path.getsize(p), a.mean(), 100.0 * (a.max(2) >= 255).mean()))
    if lmsizes > BUDGET["lightmaps"]:
        bad("lightmaps are %.2f MB in total (budget %.1f MB)" % (lmsizes / 1e6, BUDGET["lightmaps"] / 1e6))
    for k in ("sky", "sky_1k"):
        p = os.path.join(OUT_STAGE, J[k])
        if not os.path.exists(p) or os.path.getsize(p) >= CAP:
            bad("%s missing or too large" % J[k])
        else:
            print("  %s %d bytes" % (J[k], os.path.getsize(p)))
            if k == "sky" and SPEC["sky"] and os.path.getsize(p) > SPEC["sky"]:
                bad("%s is %.2f MB (budget %.1f MB)" % (J[k], os.path.getsize(p) / 1e6, SPEC["sky"] / 1e6))
    cw, cz0, cz1 = SPEC["corridor"]
    tri_all = []
    nlm = len(J["lightmaps"]["files"])
    corridor = 0
    for f in J["files"]:
        g, size = check_container(os.path.join(OUT_STAGE, f), f)
        if size > BUDGET["stage_glb"]:
            bad("%s is %.2f MB (budget %.0f MB)" % (f, size / 1e6, BUDGET["stage_glb"] / 1e6))
        draws = 0; tris = 0; lmc = {}
        for name, ex, pr, Pw in g.meshes():
            draws += 1
            idx = g.acc(pr["indices"]).reshape(-1, 3).astype(np.int64); tris += len(idx)
            at = pr["attributes"]
            lm = ex.get("lm")
            if lm is not None:
                lmc[lm] = lmc.get(lm, 0) + 1
                if lm not in range(nlm):
                    bad("%s: lm index %s but %d lightmap files" % (name, lm, nlm))
                if "TEXCOORD_1" not in at:
                    bad("%s: lm extra but no TEXCOORD_1" % name)
                else:
                    uv = g.acc(at["TEXCOORD_1"])
                    if uv.min() < -1e-4 or uv.max() > 1 + 1e-4:
                        bad("%s: lightmap uv outside 0..1 (%.4f .. %.4f)" % (name, uv.min(), uv.max()))
                if "TEXCOORD_0" not in at:
                    bad("%s: TEXCOORD_1 without TEXCOORD_0 (some importers drop it)" % name)
            if not np.isfinite(Pw).all():
                bad("%s: non-finite positions" % name)
            # the corridor in front of the plate must stay clear (ground and paint on it excepted).  The overhead service cables
            # cross the street from 4.17 m up and the sneakers hang at 5.2 m: they are reported, not counted as obstacles.
            T = Pw[idx]
            c = T.mean(1)
            if not name.startswith("backdrop"):
                tri_all.append(T)
            col = (np.abs(c[:, 0]) < cw) & (c[:, 2] < cz0) & (c[:, 2] > cz1) & (c[:, 1] > 0.03)
            inside = col & (c[:, 1] < 4.0)
            if inside.any() and not name.startswith("backdrop") and not (STAGE != "lasminas" and name.startswith("pipote")):
                corridor += int(inside.sum())
                bad("%s: %d triangles inside the clear corridor (|x| < %.2f, z %+.0f .. %.0f, 0.03 < y < 4.0)" % (name, int(inside.sum()), cw, cz0, cz1))
            over = col & (c[:, 1] >= 4.0) & (c[:, 1] < 12.0)
            if over.any() and not name.startswith("backdrop"):
                print("  (overhead above the corridor: %s, lowest point %.2f m)" % (name, float(T[over][:, :, 1].min())))
        total_draws += draws; total_tris += tris
        print("  %s %.2f MB, %d draw calls, %d triangles, %d materials, %d textures, lightmapped meshes per atlas %s, extensions %s"
              % (f, size / 1e6, draws, tris, len(g.J["materials"]), len(g.J.get("images", [])), dict(sorted(lmc.items())), g.J.get("extensionsUsed")))
        names = {n["name"] for n in g.J["nodes"]}
        J["_nodes"] = sorted(names)
        J["_mesh_nodes"] = sorted(n["name"] for n in g.J["nodes"] if "mesh" in n)
        for need in SPEC["nodes"]:
            if need not in names:
                bad("%s: node %s is missing" % (f, need))
    if total_draws > BUDGET["draws"]:
        bad("%d draw calls (budget %d)" % (total_draws, BUDGET["draws"]))
    if SPEC["tris"] and total_tris > SPEC["tris"]:
        bad("%d triangles (budget %d)" % (total_tris, SPEC["tris"]))
    print("== stage.json")
    if NIGHT:
        f = J.get("farol") or {}
        if len(f.get("p", [])) != 3 or len(f.get("color", [])) != 3 or not f.get("intensidad", 0) > 0:
            bad("a night stage needs its key lamp (farol: p, color, intensidad): %s" % f)
        J.setdefault("sun", dict(dir_to_sun=[0, 1, 0], color=[0, 0, 0], intensity=0.0))
    else:
        s = np.array(J["sun"]["dir_to_sun"]); want = sun_dir_game()
        if abs(np.linalg.norm(s) - 1) > 1e-3 or np.abs(s - want).max() > 2e-3 or J["sun"]["intensity"] != SUN_STRENGTH:
            bad("sun block does not match the contract: %s" % J["sun"])
        if DARK and J["sun"].get("disco") is not False:
            bad("floodlit stage: sun.disco must be false")
    lm = J["lightmaps"]
    if lm.get("encoding") != "srgb" or not (0.05 < lm.get("Lmax", 0) < 4):
        bad("lightmap block: %s" % {k: lm.get(k) for k in ("encoding", "Lmax")})
    P = J["probes"]
    xs = sorted({p["p"][0] for p in P}); ys = sorted({p["p"][1] for p in P}); zs = sorted({p["p"][2] for p in P})
    regular = DARK or (xs == [-2, 0, 2] and ys == [0.5, 1.5] and len(zs) == 17)               # the later stages choose their own grid (meta.probe_grid)
    if len(P) != len(xs) * len(ys) * len(zs) or not regular or any(np.array(p["sh"]).shape != (9, 3) for p in P):
        bad("probe grid is not a full grid of SH9 (3 x 2 x 17 in the first stages): %d probes, x %s y %s nz %d" % (len(P), xs, ys, len(zs)))
    sh = np.array([p["sh"] for p in P])
    if not np.isfinite(sh).all() or (sh[:, 0] <= 0).any():
        bad("probe SH has non-finite or non-positive DC terms")
    tags = {}
    for c in J["colliders"]:
        tags[c.get("tag")] = tags.get(c.get("tag"), 0) + 1
        if c.get("type") != "box" or len(c["center"]) != 3 or len(c["size"]) != 3 or min(c["size"]) <= 0:
            bad("collider %s" % c)
        # nothing tall on the roadway except the car, or the oil drums where there is no car
        cx, cy, cz = c["center"]; sx, sy, sz = c["size"]
        if c.get("tag") not in ("ground", "car", "roof") and not str(c.get("name", "")).startswith("pipote") and abs(cx) + sx / 2 < 3.0 and cz - sz / 2 > SPEC["road_z"][0] and cz + sz / 2 < SPEC["road_z"][1] and cy + sy / 2 > 0.3 and abs(c.get("rotY", 0)) < 1e-6:
            bad("collider on the roadway: %s" % c)
    if set(tags) - TAGS:
        bad("collider tags outside the game's set: %s" % (set(tags) - TAGS))
    for k in SPEC["landmarks"]:
        if k not in J["landmarks"]:
            bad("landmark %s missing" % k)
    if STAGE == "lasminas":
        z = J["landmarks"]["zapatos_cable"]["p"]
        if abs(z[0] - 0.4) > 0.1 or abs(z[1] - 5.2) > 0.05 or abs(z[2] + 36) > 0.3:
            bad("zapatos_cable landmark is at %s" % z)
    if STAGE == "ucv":
        ucv_checks(J, np.concatenate(tri_all))
    own = os.path.join(SROOT, "checks.py")
    if STAGE != "lasminas" and os.path.exists(own):
        import importlib.util
        spec = importlib.util.spec_from_file_location("stage_checks_own", own)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        mod.checks(J, np.concatenate(tri_all), sys.modules[__name__])
    print("  sun %s color %s intensity %s | Lmax %s encoding %s | exposure_hint %s | probes %d | colliders %s | roofs %d | landmarks %d | lights %d (baked: %d)"
          % (J["sun"]["dir_to_sun"], J["sun"]["color"], J["sun"]["intensity"], lm["Lmax"], lm["encoding"], J["exposure_hint"], len(P), dict(sorted(tags.items())), len(J["roofs"]),
             len(J["landmarks"]), len(J.get("lights", [])), len(J.get("lights_baked", []))))
    return J


def seg_hit(T, a, b):
    """First hit of the segment a -> b with the triangles T (n, 3, 3): fraction 0..1 or None (Moller-Trumbore)."""
    a = np.asarray(a, float); d = np.asarray(b, float) - a
    e1 = T[:, 1] - T[:, 0]; e2 = T[:, 2] - T[:, 0]
    pv = np.cross(d[None], e2); det = (e1 * pv).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = a[None] - T[:, 0]; u = (tv * pv).sum(1) * inv
    qv = np.cross(tv, e1); v = (d[None] * qv).sum(1) * inv; t = (e2 * qv).sum(1) * inv
    m = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < 1.0)
    return float(t[m].min()) if m.any() else None


def ucv_checks(J, T):
    """What the simulation fixes for this stage and what the brief adds to the contract."""
    C = J["colliders"]

    def boxes_at(x, y, z, tags=None):
        out = []
        for c in C:
            if abs(c.get("rotY", 0)) > 1e-6 or (tags and c.get("tag") not in tags):
                continue
            if all(abs(p - cc) <= ss / 2 + 1e-6 for p, cc, ss in zip((x, y, z), c["center"], c["size"])):
                out.append(c)
        return out
    # the roadway is flat and empty, the sidewalks are 0.15 high, something stops a cap at |x| = 3.9, a wall closes the end
    for z in np.arange(3.5, -35.6, -1.5):
        for sx in (-1, 1):
            if not boxes_at(sx * 3.45, 0.10, z, ("ground",)):
                bad("no sidewalk (ground box up to 0.15) at x %+.2f z %.1f" % (sx * 3.45, z))
            if boxes_at(sx * 3.45, 0.16, z, ("ground",)):
                bad("sidewalk higher than 0.15 at x %+.2f z %.1f" % (sx * 3.45, z))
            if not boxes_at(sx * 4.0, 0.40, z, ("wall", "prop", "pole")):
                bad("nothing stops a ground cap at x %+.2f z %.1f" % (sx * 4.0, z))
        for x in (-2.5, 0.0, 2.5):
            hit = [c for c in boxes_at(x, 0.5, z) if not str(c.get("name", "")).startswith("pipote")]
            if hit:
                bad("collider over the roadway at (%.1f, 0.5, %.1f): %s" % (x, z, hit[0].get("name")))
    if not any(c["tag"] == "wall" and c["center"][2] < -56 and abs(c["center"][0]) <= c["size"][0] / 2 and c["size"][1] >= 3 for c in C):
        bad("nothing closes the end of the street behind z = -56")
    if any(c.get("tag") == "car" for c in C) or any(n.startswith("carro") for n in J.get("_nodes", ())):
        bad("no cars in this street")
    # the oil drums: a box each, on the line of the double, clear of the middle of the street, and a prize that is won by contact
    drums = sorted((c for c in C if str(c.get("name", "")).startswith("pipote_")), key=lambda c: c["name"])
    if [c["name"] for c in drums] != ["pipote_%d" % i for i in range(1, 8)]:
        bad("the drums are not pipote_1 .. pipote_7: %s" % [c["name"] for c in drums])
    for c in drums[:6]:
        if not (-2.95 < c["center"][0] - c["size"][0] / 2 and c["center"][0] + c["size"][0] / 2 < -0.95 and -18.0 < c["center"][2] < -16.0):
            bad("%s is out of its place: %s" % (c["name"], c["center"]))
    # geometry check of the same: nothing below the street plane between the curbs
    c = T.mean(1)
    lo = (np.abs(c[:, 0]) < 2.97) & (c[:, 2] < 4.0) & (c[:, 2] > -36.0) & (c[:, 1] < -0.02)
    if lo.any():
        bad("%d triangles below the street plane" % int(lo.sum()))
    # spots, seats, prize landmark, moving parts, birds
    L = J["landmarks"]
    sits = 0
    for i in range(10):
        sp = L.get("spot_%d" % i)
        if not sp:
            continue
        x, y, z = sp["p"]
        if not (3.0 < abs(x) < 3.9 and abs(y - 0.15) < 0.01 and -8.01 <= z <= 2.41):
            bad("spot_%d is not on a sidewalk between z 2.4 and -8: %s" % (i, sp["p"]))
        if sp.get("sit"):
            sits += 1
            if sp.get("asiento") != "propio":
                bad("spot_%d: sit without asiento propio" % i)
            f = sp.get("facing", 0.0)
            sx_, sz_ = x - 0.232 * math.sin(f), z - 0.232 * math.cos(f)                     # where the game puts the hips
            top = seg_hit(T, (sx_, y + 1.2, sz_), (sx_, y - 0.05, sz_))
            h = None if top is None else 1.2 - top * 1.25
            if h is None or abs(h - 0.385) > 0.012:
                bad("spot_%d: the seat surface under it is at %s m above the sidewalk (0.385 wanted)" % (i, None if h is None else round(h, 3)))
    b = L.get("balancin", {})
    if b.get("premio") != "jonron" or abs(b.get("r", 0) - 0.9) > 1e-6:
        bad("landmarks.balancin must be the home run: %s" % b)
    prizes = {k: v for k, v in L.items() if isinstance(v, dict) and "premio" in v and k != "balancin"}
    if sorted(prizes) != ["pipote_%d" % i for i in range(1, 8)] or any(v["premio"] != "doble" or not v.get("solido") for v in prizes.values()):
        bad("the other prizes must be the seven drums, doubles won by contact: %s" % prizes)
    A = J.get("animados") or {}
    for jk in ("balancinA", "balancinB"):
        a = A.get(jk)
        if not a:
            bad("animados.%s missing" % jk); continue
        for k in ("eje", "pivote_viga", "centro_manivela", "radio_manivela", "cola", "largo_biela", "barra", "nodos"):
            if k not in a:
                bad("animados.%s.%s missing" % (jk, k))
        if not all(k in (a.get("barra") or {}) for k in ("x", "z")):
            bad("animados.%s.barra needs x and z" % jk)
        if all(k in a for k in ("pivote_viga", "centro_manivela", "radio_manivela", "cola", "largo_biela")):
            # the linkage must close at rest and stay solvable through a whole turn of the crank
            pv, cc, tail = (np.array(a[k], float) for k in ("pivote_viga", "centro_manivela", "cola"))
            ax = np.array(a["eje"], float); r, lb = a["radio_manivela"], a["largo_biela"]
            u = np.array(a["u"], float); up = np.array(a["arriba"], float)                 # the plane of the mechanism
            lt = np.linalg.norm(tail - pv)
            if np.abs(np.cross(u, up) - ax).max() > 1e-3:
                bad("animados.%s: eje is not u x arriba" % jk)
            rest = np.array(a["pasador_reposo"], float)
            if np.abs(cc + r * (math.cos(a["angulo_manivela_reposo"]) * u + math.sin(a["angulo_manivela_reposo"]) * up) - rest).max() > 2e-3 or abs(np.linalg.norm(tail - rest) - lb) > 2e-3:
                bad("animados.%s: the rest pose does not agree with the crank radius / pitman length" % jk)
            worst = -9.0
            for th in np.linspace(0, 2 * math.pi, 145):
                dist = np.linalg.norm(cc + r * (math.cos(th) * u + math.sin(th) * up) - pv)
                worst = max(worst, dist - (lt + lb), abs(lt - lb) - dist)
            if worst > -1e-3:
                bad("animados.%s: the four bar linkage does not close for every crank angle (margin %.4f m)" % (jk, -worst))
            for nk, nn in a.get("nodos", {}).items():
                if nn not in J.get("_nodes", ()):
                    bad("animados.%s: node %s is not in the GLB" % (jk, nn))
                elif nn in J.get("_mesh_nodes", ()):
                    bad("animados.%s: node %s carries a mesh (the game freezes mesh matrices, it has to move a parent)" % (jk, nn))
    if J.get("vida") != dict(guacamayas=True, papagayos=False, zamuros=True):
        bad("vida block: %s" % J.get("vida"))
    if J.get("lights") != []:
        bad("lights must stay empty")
    # the cameras of the game need clear air: nothing near the lens, nothing between the lens and what it looks at
    marks = dict(plate=(0.0, 0.6, 0.0), mound=(0.0, 1.2, -10.0), crate=(0.0, 0.3, 1.25))
    for name, cam in J["cameras"].items():
        p = np.array(cam["pos"], float); look = np.array(cam["look"], float)
        near = np.sqrt((((T - p[None, None]) ** 2).sum(2)).min()) if len(T) else 9.0
        dc = np.linalg.norm(T.mean(1) - p[None], axis=1).min()
        fwd = (look - p) / np.linalg.norm(look - p)
        msg = []
        if min(near, dc) < 0.35:
            msg.append("geometry %.2f m from the lens" % min(near, dc))
        h = seg_hit(T, p, p + (look - p) * 0.97)
        if h is not None:
            msg.append("the line to its target is cut after %.1f m" % (h * 0.97 * np.linalg.norm(look - p)))
        for mk, q in marks.items():
            q = np.array(q)
            if np.dot(q - p, fwd) > 1.0 and seg_hit(T, p, p + (q - p) * 0.98) is not None:
                msg.append("%s hidden" % mk)
        print("  camera %-9s nearest vertex %.2f m %s" % (name, near, "| " + "; ".join(msg) if msg else "clear"))
        for m in msg:
            bad("camera %s: %s" % (name, m))
    print("  ucv: %d sit spots with their own seat, prize landmark balancin at %s, animados %s" % (sits, b.get("p"), sorted(k for k in A if not k.startswith("_"))))


def props_checks():
    print("== props")
    PJ = load_json(os.path.join(OUT_PROPS, "props.json"))
    out = {}
    for name, e in PJ["props"].items():
        g, size = check_container(os.path.join(OUT_PROPS, e["file"]), e["file"])
        if size != e["bytes"]:
            bad("%s: props.json says %d bytes, file has %d" % (e["file"], e["bytes"], size))
        row = {}
        for nm, ex, pr, Pw in g.meshes():
            idx = g.acc(pr["indices"]).reshape(-1, 3)
            row[nm] = dict(tris=len(idx), lo=Pw.min(0), hi=Pw.max(0), attrs=sorted(pr["attributes"]))
            print("  %-10s %-10s %6d tris  bbox %s .. %s  %s" % (e["file"], nm, len(idx), np.round(Pw.min(0), 4), np.round(Pw.max(0), 4), ",".join(a.replace("TEXCOORD", "UV") for a in sorted(pr["attributes"]))))
        out[name] = row
    # contracts
    def near(a, b, tol):
        return bool(np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= tol))
    if "gavera" in out:
        r = out["gavera"]["gavera"]
        if not (near(r["lo"], (-0.24, 0.0, -0.16), 0.004) and near(r["hi"], (0.24, 0.26, 0.16), 0.004)):
            bad("gavera is not 0.48 x 0.26 x 0.32 with its origin at the bottom centre: %s .. %s" % (r["lo"], r["hi"]))
    if "palo" in out:
        r = list(out["palo"].values())[0]
        if not (abs(r["lo"][1]) < 0.004 and abs(r["hi"][1] - 1.15) < 0.006 and max(abs(r["lo"][0]), r["hi"][0], abs(r["lo"][2]), r["hi"][2]) < 0.03):
            bad("palo is not 1.15 m along +Y from the knob: %s .. %s" % (r["lo"], r["hi"]))
    if "chapa" in out:
        for nm in ("chapa_hi", "chapa_lo"):
            if nm not in out["chapa"]:
                bad("chapa.glb has no node %s" % nm); continue
            r = out["chapa"][nm]; s = r["hi"] - r["lo"]
            if not (0.028 < s[0] < 0.034 and 0.028 < s[2] < 0.034 and 0.004 < s[1] < 0.008):
                bad("%s is not a 32 mm cap with its axis along +Y: size %s" % (nm, s))
        if len(PJ["props"]["chapa"].get("designs", [])) != 6:
            bad("chapa: expected 6 designs")
    if "botella" in out:
        r = list(out["botella"].values())[0]; s = r["hi"] - r["lo"]
        if not (0.15 < s[1] < 0.32 and abs(r["lo"][1]) < 0.004):
            bad("botella: unexpected size %s" % s)
    return PJ


def blender_reimport(J, PJ):
    print("== re-import in an empty Blender scene")
    import bpy
    import emulate
    emulate.import_stage(os.path.join(OUT_STAGE, J["files"][0]))
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        emulate.report(J)
    txt = buf.getvalue()
    for line in txt.splitlines():
        if "images:" in line:
            continue
        print(" ", line.strip())
        if "PROBLEM" in line:
            problems.append(line.strip())
    for name, e in PJ["props"].items():
        emulate.import_stage(os.path.join(OUT_PROPS, e["file"]))
        for o in sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: o.name):
            me = o.data; me.calc_loop_triangles()
            mats = [m.name for m in me.materials if m]
            tex = sorted({n.image.name for m in me.materials if m and m.node_tree for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image})
            bb = np.array([o.matrix_world @ __import__("mathutils").Vector(c) for c in o.bound_box])
            lo, hi = bb.min(0), bb.max(0)                      # Blender axes: game (x, y, z) = (x, z, -y)
            print("  %-12s %-10s %6d tris, materials %s, %d textures, uv sets %d, size (game x y z) %.4f %.4f %.4f"
                  % (e["file"], o.name, len(me.loop_triangles), mats, len(tex), len(me.uv_layers), hi[0] - lo[0], hi[2] - lo[2], hi[1] - lo[1]))
            if not mats or not tex:
                bad("%s / %s: no material or no texture after re-import" % (e["file"], o.name))
            if e["tris"].get(o.name) != len(me.loop_triangles):
                bad("%s / %s: props.json says %s triangles, re-import has %d" % (e["file"], o.name, e["tris"].get(o.name), len(me.loop_triangles)))


def main():
    J = stage_checks()
    PJ = props_checks() if SPEC["props"] else dict(props={})
    if "--noblender" not in sys.argv:
        blender_reimport(J, PJ)
    print("== %d problem(s)" % len(problems))
    return len(problems) == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
