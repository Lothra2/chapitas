"""Step: validate what was published (public/assets/stage/lasminas and public/assets/props).

 1. Container checks straight from the files: size caps and phone budgets, extensions (no Draco / KTX2 / Meshopt),
    every image is WebP, lightmapped meshes carry TEXCOORD_1 inside 0..1, draw calls, triangle counts.
 2. stage.json against the contract: sun, lightmap block, the full probe grid, collider tags, landmarks, the clear
    corridor in front of the plate.
 3. Every GLB re-imported into an empty Blender scene (nothing of the build pipeline is reused): meshes, triangles,
    materials, textures, UV sets, `lm` extras, and the prop contracts (sizes, origins, axes).

    python3 validate.py            exit code 0 when nothing is wrong
"""
import os, sys, json, math, struct
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
from common import *

CAP = 30e6                                   # hard cap for any single file
BUDGET = dict(stage_glb=14e6, lightmaps=4e6, draws=150)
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
        bad("lightmaps are %.2f MB in total (budget 4 MB)" % (lmsizes / 1e6))
    for k in ("sky", "sky_1k"):
        p = os.path.join(OUT_STAGE, J[k])
        if not os.path.exists(p) or os.path.getsize(p) >= CAP:
            bad("%s missing or too large" % J[k])
        else:
            print("  %s %d bytes" % (J[k], os.path.getsize(p)))
    nlm = len(J["lightmaps"]["files"])
    corridor = 0
    for f in J["files"]:
        g, size = check_container(os.path.join(OUT_STAGE, f), f)
        if size > BUDGET["stage_glb"]:
            bad("%s is %.2f MB (budget 14 MB)" % (f, size / 1e6))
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
            col = (np.abs(c[:, 0]) < 1.2) & (c[:, 2] < 3.0) & (c[:, 2] > -45.0) & (c[:, 1] > 0.03)
            inside = col & (c[:, 1] < 4.0)
            if inside.any() and not name.startswith("backdrop"):
                corridor += int(inside.sum())
                bad("%s: %d triangles inside the clear corridor (|x| < 1.2, z +3 .. -45, 0.03 < y < 4.0)" % (name, int(inside.sum())))
            over = col & (c[:, 1] >= 4.0) & (c[:, 1] < 12.0)
            if over.any() and not name.startswith("backdrop"):
                print("  (overhead above the corridor: %s, lowest point %.2f m)" % (name, float(T[over][:, :, 1].min())))
        total_draws += draws; total_tris += tris
        print("  %s %.2f MB, %d draw calls, %d triangles, %d materials, %d textures, lightmapped meshes per atlas %s, extensions %s"
              % (f, size / 1e6, draws, tris, len(g.J["materials"]), len(g.J.get("images", [])), dict(sorted(lmc.items())), g.J.get("extensionsUsed")))
        names = {n["name"] for n in g.J["nodes"]}
        for need in ("ropa", "matas", "follaje", "zapatos", "backdrop_valle", "backdrop_fondo"):
            if need not in names:
                bad("%s: node %s is missing" % (f, need))
    if total_draws >= BUDGET["draws"]:
        bad("%d draw calls (budget < 150)" % total_draws)
    print("== stage.json")
    s = np.array(J["sun"]["dir_to_sun"]); want = sun_dir_game()
    if abs(np.linalg.norm(s) - 1) > 1e-3 or np.abs(s - want).max() > 2e-3 or J["sun"]["intensity"] != 4.0:
        bad("sun block does not match the contract: %s" % J["sun"])
    lm = J["lightmaps"]
    if lm.get("encoding") != "srgb" or not (0.05 < lm.get("Lmax", 0) < 4):
        bad("lightmap block: %s" % {k: lm.get(k) for k in ("encoding", "Lmax")})
    P = J["probes"]
    xs = sorted({p["p"][0] for p in P}); ys = sorted({p["p"][1] for p in P}); zs = sorted({p["p"][2] for p in P})
    if len(P) != len(xs) * len(ys) * len(zs) or xs != [-2, 0, 2] or ys != [0.5, 1.5] or len(zs) != 17 or any(np.array(p["sh"]).shape != (9, 3) for p in P):
        bad("probe grid is not the full 3 x 2 x 17 grid of SH9: %d probes, x %s y %s nz %d" % (len(P), xs, ys, len(zs)))
    sh = np.array([p["sh"] for p in P])
    if not np.isfinite(sh).all() or (sh[:, 0] <= 0).any():
        bad("probe SH has non-finite or non-positive DC terms")
    tags = {}
    for c in J["colliders"]:
        tags[c.get("tag")] = tags.get(c.get("tag"), 0) + 1
        if c.get("type") != "box" or len(c["center"]) != 3 or len(c["size"]) != 3 or min(c["size"]) <= 0:
            bad("collider %s" % c)
        # nothing tall on the roadway except the car
        cx, cy, cz = c["center"]; sx, sy, sz = c["size"]
        if c.get("tag") not in ("ground", "car", "roof") and abs(cx) + sx / 2 < 3.0 and cz - sz / 2 > -50 and cz + sz / 2 < 6 and cy + sy / 2 > 0.3 and abs(c.get("rotY", 0)) < 1e-6:
            bad("collider on the roadway: %s" % c)
    if set(tags) - TAGS:
        bad("collider tags outside the game's set: %s" % (set(tags) - TAGS))
    for k in ("zapatos_cable", "carro", "bodega", "escalinata", "poste_luz", "spot_0"):
        if k not in J["landmarks"]:
            bad("landmark %s missing" % k)
    z = J["landmarks"]["zapatos_cable"]["p"]
    if abs(z[0] - 0.4) > 0.1 or abs(z[1] - 5.2) > 0.05 or abs(z[2] + 36) > 0.3:
        bad("zapatos_cable landmark is at %s" % z)
    print("  sun %s color %s intensity %s | Lmax %s encoding %s | exposure_hint %s | probes %d | colliders %s | roofs %d | landmarks %d | lights %d (baked: %d)"
          % (J["sun"]["dir_to_sun"], J["sun"]["color"], J["sun"]["intensity"], lm["Lmax"], lm["encoding"], J["exposure_hint"], len(P), dict(sorted(tags.items())), len(J["roofs"]),
             len(J["landmarks"]), len(J.get("lights", [])), len(J.get("lights_baked", []))))
    return J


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
    PJ = props_checks()
    if "--noblender" not in sys.argv:
        blender_reimport(J, PJ)
    print("== %d problem(s)" % len(problems))
    return len(problems) == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
