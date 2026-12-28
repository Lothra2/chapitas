"""Step: bake.

Lightmaps: all the diffuse light that the game does not compute at run time, i.e. everything except the direct light of
the sun lamp: sky, light bounced from sunlit and sky-lit surfaces, the bare bulbs, the glowing windows and the bright
valley behind the lookout.  No surface colour (the value is the radiance L = E / pi of a white diffuse surface),
geometric normals (normal maps are left to the run-time lights), denoised with OpenImageDenoise, stored as
srgb_oetf(clamp(L / Lmax)) in 8 bit WebP; the game uses it as a standard lightMap with intensity pi * Lmax.

    pass A : sun lamp off                      -> diffuse direct + indirect      (sky, bulbs, glow, backdrop)
    pass B : sun lamp only, everything else off -> diffuse indirect only          (bounced sun light)

A night place has no sun: its run-time key light is one lamp (meta.farol) and takes the place of the sun in both passes.

Probes: SH9 of the radiance seen from every point of the gameplay grid (three.js SphericalHarmonics3 order), again
without the sun disc, so that moving objects get the same ambient as the baked walls next to them.

    python3 bake.py              everything (lightmaps + probes), writes work/stage_results.json and public lm_*.webp
    python3 bake.py test N S     quick timing / look test: atlas resolution N, S samples, nothing published
    python3 bake.py probes       only the probe grid
    python3 bake.py encode       encode the lightmaps of the last bake again (no rendering)

The stage is chosen with CHAPITAS_STAGE (default lasminas), see lib/common.py.
"""
import os, sys, math, json, time, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np, cv2
from scipy import ndimage
import bpy
from mathutils import Vector
from common import *
import bl, scene, matlib, stage_export

SAMPLES_A = int(os.environ.get("BAKE_SA", "200"))
SAMPLES_B = int(os.environ.get("BAKE_SB", "160"))
PROBE_RES = (64, 32)
PROBE_SAMPLES = 192
RESULTS = os.path.join(WORK, "stage_results.json")
# Per stage.  Las Minas keeps exactly what it was published with (2 MB per atlas, quality 97 then 95); the later stages
# have a phone budget for both atlases together and take the best single quality that fits it.
LM_TOTAL_MAX = {"ucv": 1_200_000, "parroquia": 1_200_000, "honor": 1_200_000}.get(STAGE)
LM_QUALITIES = (97, 95, 93, 91, 89, 87, 85, 82, 79, 76, 72)
LM_CONTENT = {"lasminas": "L = E/pi of all diffuse light except the direct sun lamp: sky, bounced sun, baked bulbs, glowing windows, valley backdrop"}.get(
    STAGE, "L = E/pi of all diffuse light except the direct sun lamp: sky, sun light bounced by the ground, the walls and the trees, the bright backdrop"
    if not NIGHT else "L = E/pi of all diffuse light except the direct light of the key lamp (farol): sky, every other lamp, neon, windows, the bounced light of the key lamp")
BK = os.path.join(WORK, "bake")
os.makedirs(BK, exist_ok=True)


def log(*a):
    print("[bake %7.1fs]" % (time.time() - T0), *a, flush=True)


T0 = time.time()


# ----------------------------------------------------------------------------------------------------------------------
def prep_materials(img):
    """Diffuse-only versions of the stage materials (no metal, no specular, no normal map: lightmaps carry irradiance on
    the geometric surface) + the image node that receives the bake."""
    nodes = []
    for m in bpy.data.materials:
        if not m.node_tree:
            continue
        nt = m.node_tree
        for n in nt.nodes:
            if n.type == "BSDF_PRINCIPLED":
                for sock in ("Metallic", "Normal", "Coat Weight"):
                    if sock in n.inputs:
                        for l in list(n.inputs[sock].links):
                            nt.links.remove(l)
                n.inputs["Metallic"].default_value = 0.0
                if "Specular IOR Level" in n.inputs:
                    n.inputs["Specular IOR Level"].default_value = 0.0
                if "Coat Weight" in n.inputs:
                    n.inputs["Coat Weight"].default_value = 0.0
                n.inputs["Roughness"].default_value = 1.0
                for l in list(n.inputs["Roughness"].links):
                    nt.links.remove(l)
        tn = nt.nodes.new("ShaderNodeTexImage"); tn.name = "bake_target"; tn.image = img
        for n in nt.nodes:
            n.select = False
        tn.select = True; nt.nodes.active = tn
        nodes.append(tn)
    return nodes


def set_emission(on):
    for m in bpy.data.materials:
        if not m.node_tree:
            continue
        for n in m.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED" and "Emission Strength" in n.inputs:
                if "_es0" not in n:
                    n["_es0"] = n.inputs["Emission Strength"].default_value
                n.inputs["Emission Strength"].default_value = n["_es0"] if on else 0.0


def join(obs, k):
    sel = [ob for key, ob in obs.items() if key[2] == k and not key[1].startswith("luz_")]
    bpy.ops.object.select_all(action="DESELECT")
    for ob in sel:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = sel[0]
    if len(sel) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = "lm%d" % k
    return ob


def coverage(mb, lmuv, k, size):
    """Chart-id image (bottom-up rows like Blender, -1 = empty) rasterised from the lightmap UVs."""
    ids = np.full((size, size), -1, np.int32)
    for key, g in mb.groups.items():
        if key[2] != k or key not in lmuv:
            continue
        P, UV, COL, CH, ST, BORROW, T = g.arrays()
        uv = lmuv[key] * size
        pts = np.round(uv[T] * 16.0).astype(np.int32)                 # (nt, 3, 2) fixed point
        ch = CH[T[:, 0]]
        for t in range(len(T)):
            if ch[t] >= 0:
                cv2.fillConvexPoly(ids, pts[t], int(ch[t]) + 1, lineType=cv2.LINE_8, shift=4)
    return ids


def fill_from(valid, *arrs):
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return [a[idx[0], idx[1]] for a in arrs]


def oidn(img, guide=None, tag="x"):
    """OpenImageDenoise through Blender's compositor (HDR). img: (H, W, 3) float32, bottom-up. guide: optional albedo-like image."""
    def save(a, name):
        h, w = a.shape[:2]
        im = bpy.data.images.new(name, w, h, alpha=False, float_buffer=True)
        im.pixels.foreach_set(np.concatenate([a, np.ones((h, w, 1), np.float32)], -1).astype(np.float32).reshape(-1)); im.update()
        p = os.path.join(BK, name + ".exr")
        im.filepath_raw = p; im.file_format = "OPEN_EXR"; im.save()
        bpy.data.images.remove(im)
        return bpy.data.images.load(p)
    h, w = img.shape[:2]
    src = save(img, "den_in_" + tag)
    sc = bpy.data.scenes.new("den_" + tag)
    nt = bpy.data.node_groups.new("den_" + tag, "CompositorNodeTree")
    sc.compositing_node_group = nt
    im = nt.nodes.new("CompositorNodeImage"); im.image = src
    dn = nt.nodes.new("CompositorNodeDenoise")
    nt.links.new(im.outputs[0], dn.inputs[0])
    if "HDR" in dn.inputs:
        dn.inputs["HDR"].default_value = True
    if guide is not None:
        gi = nt.nodes.new("CompositorNodeImage"); gi.image = save(guide, "den_guide_" + tag)
        nt.links.new(gi.outputs[0], dn.inputs["Albedo"])
    out = nt.nodes.new("NodeGroupOutput")
    nt.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    nt.links.new(dn.outputs[0], out.inputs[0])
    sc.render.engine = "CYCLES"; sc.cycles.samples = 1; sc.cycles.device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y = w, h; sc.render.resolution_percentage = 100
    sc.render.use_compositing = True
    sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"
    sc.render.filepath = os.path.join(BK, "den_out_" + tag + ".exr")
    cam = bpy.data.cameras.new("dc"); co = bpy.data.objects.new("dc", cam); sc.collection.objects.link(co); sc.camera = co
    win = bpy.context.window
    bpy.ops.render.render(write_still=True, scene=sc.name)
    r = bl.read_image(sc.render.filepath)[::-1, :, :3].copy()          # back to bottom-up
    bpy.data.scenes.remove(sc)
    return r


def read_px(img):
    w, h = img.size
    a = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(a)
    return a.reshape(h, w, 4)[..., :3].copy()


def borrowed_decals(mb):
    return [key for key, g in mb.groups.items()
            if key[2] >= 0 and g.BORROW and matlib.resolve(key[1]).get("decal") and all(bool(np.all(x)) for x in g.BORROW)]


def build_scene(B, samples):
    sc, obs, sun = scene.make(B["mb"], B["lmuv"], samples=samples)
    c = sc.cycles
    ad = float(os.environ.get("BAKE_ADAPT", "0.03"))
    c.use_adaptive_sampling = ad > 0; c.use_denoising = False
    if ad > 0:
        c.adaptive_threshold = ad; c.adaptive_min_samples = 16
    c.max_bounces = 5; c.diffuse_bounces = 4; c.glossy_bounces = 1; c.transmission_bounces = 2; c.transparent_max_bounces = 6
    c.sample_clamp_indirect = 6.0
    bulbs = scene.lamps(sc, B["meta"])
    farol = getattr(B["meta"], "farol", None)
    if NIGHT and farol:
        sun = scene.lamp(sc, scene.farol_lamp(farol))            # the key lamp plays the part of the sun
    elif sun is not None and getattr(B["meta"], "alcance", None):
        sun = scene.beam(sc, sun, B["meta"].alcance)             # floodlights: the key light ends at the edge of the court
    if sun is not None:
        sun.visible_camera = False
    # Decals that borrow the lightmap of the surface they lie on (every vertex borrowed) take no part in the bake: their own
    # result would land on the texels of their host, black wherever they are transparent, and they would shade it from 5 mm.
    # Glow cards (halo_*) are painted light: they are added on screen and light nothing.
    for key in borrowed_decals(B["mb"]) + [k for k in list(obs) if k[1].startswith("halo_")]:
        if key in obs:
            bpy.data.objects.remove(obs.pop(key), do_unlink=True)
    for key, ob in obs.items():
        if scene.is_source(key[1]):
            ob.visible_diffuse = False                           # the lamps above stand in for the tiny emissive meshes
            if DARK:
                ob.visible_shadow = False                        # and they do not stand in front of them
    return sc, obs, sun, bulbs


def bake_lightmaps(B, size=None, sa=SAMPLES_A, sb=SAMPLES_B, publish=True):
    mb, lmuv, meta = B["mb"], B["lmuv"], B["meta"]
    full = B.get("lm_size", 2048)
    size = size or full
    atlases = sorted({k[2] for k in mb.groups if k[2] >= 0})
    sc, obs, sun, bulbs = build_scene(B, sa)
    world_bg = sc.world.node_tree.nodes["Background"] if "Background" in sc.world.node_tree.nodes else [n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND"][0]
    imgs = {k: bpy.data.images.new("lm%d" % k, size, size, alpha=False, float_buffer=True) for k in atlases}
    nodes = prep_materials(imgs[atlases[0]])
    joined = {k: join(obs, k) for k in atlases}
    backdrop = [ob for key, ob in obs.items() if key[0] == "backdrop"]
    log("scene ready: atlases", atlases, "size", size, "samples", sa, sb)
    bk = sc.render.bake
    bk.margin = 2; bk.margin_type = "EXTEND"; bk.use_clear = True; bk.target = "IMAGE_TEXTURES"

    def run(pass_filter, samples, tag):
        sc.cycles.samples = samples
        res = {}
        for k in atlases:
            for tn in nodes:
                tn.image = imgs[k]
            bpy.ops.object.select_all(action="DESELECT")
            joined[k].select_set(True); bpy.context.view_layer.objects.active = joined[k]
            t = time.time()
            bpy.ops.object.bake(type="DIFFUSE", pass_filter=pass_filter, margin=2, margin_type="EXTEND", use_clear=True, uv_layer="UVMap_lm", target="IMAGE_TEXTURES")
            res[k] = read_px(imgs[k])
            log("pass %s atlas %d: %.1f s   mean %.4f" % (tag, k, time.time() - t, float(res[k].mean())))
        return res

    # ---- pass A: everything but the sun
    sun.hide_render = True
    A = run({"DIRECT", "INDIRECT"}, sa, "A (sky, bulbs, glow)")
    # ---- pass B: bounced sun light only
    sun.hide_render = False
    world_bg.inputs[1].default_value = 0.0
    for ob in bulbs + backdrop:
        ob.hide_render = True
    set_emission(False)
    Bn = run({"INDIRECT"}, sb, "B (bounced sun)")
    out = {}
    stats = {}
    for k in atlases:
        L = A[k] + Bn[k]
        ids = coverage(mb, lmuv, k, size)
        valid = ndimage.binary_dilation(ids >= 0, iterations=1)
        rng = np.random.default_rng(5)
        pal = rng.uniform(0.15, 0.85, (int(ids.max()) + 2, 3)).astype(np.float32)
        (Lf, idf) = fill_from(valid, L, np.where(ids >= 0, ids, 0))
        idf2 = fill_from(ids >= 0, ids)[0]
        np.save(os.path.join(BK, "lm%d_raw.npy" % k), Lf.astype(np.float32))
        D = oidn(Lf.astype(np.float32), pal[idf2 + 1], "lm%d" % k)
        D = np.maximum(D, 0.0)
        # never let the denoiser pull values across chart borders: refill the gaps from the chart interiors
        D = fill_from(valid, D)[0]
        out[k] = D
        cov = ids >= 0
        lum_ = D[cov] @ np.array([0.2126, 0.7152, 0.0722])
        stats[k] = dict(mean=float(lum_.mean()), p50=float(np.percentile(lum_, 50)), p99=float(np.percentile(lum_, 99)), p999=float(np.percentile(lum_, 99.9)), max=float(D[cov].max()),
                        coverage=float(cov.mean()), noise_before=float(np.std((Lf - cv2.blur(Lf, (3, 3)))[cov])), noise_after=float(np.std((D - cv2.blur(D, (3, 3)))[cov])))
        log("atlas %d stats %s" % (k, json.dumps({a: round(b, 4) for a, b in stats[k].items()})))
        np.save(os.path.join(BK, "lm%d.npy" % k), D.astype(np.float32))
    return out, stats


def encode_and_publish(out, stats, B):
    # Lmax: high enough to keep the pool of light around the bare bulbs, low enough to keep 8 bit precision in the shade
    allv = np.concatenate([out[k].reshape(-1, 3).max(1)[::5] for k in out])
    pc = {q: float(np.percentile(allv, q)) for q in (50, 99, 99.9, 99.95, 99.99)}
    log("radiance percentiles (max channel):", json.dumps({str(k): round(v, 4) for k, v in pc.items()}))
    Lmax = round(float(np.clip(pc[99.95] * 1.02, 0.3, {"honor": 1.3}.get(STAGE, 0.8))), 3)      # floodlights on a floor need more room
    files = []
    total = 0
    ladder = (97, 95)
    if LM_TOTAL_MAX is not None:                                                 # one quality for all atlases: the best that fits the budget
        for q in LM_QUALITIES:
            size = 0
            for k in sorted(out):
                u8 = (srgb_oetf(np.clip(out[k] / Lmax, 0, 1))[::-1] * 255.0 + 0.5).astype(np.uint8)
                size += len(cv2.imencode(".webp", np.ascontiguousarray(u8[:, :, ::-1]), [cv2.IMWRITE_WEBP_QUALITY, q])[1])
            log("quality %d: %d bytes for %d atlases (budget %d)" % (q, size, len(out), LM_TOTAL_MAX))
            if size <= LM_TOTAL_MAX:
                break
        ladder = (q,)
    for k in sorted(out):
        img = srgb_oetf(np.clip(out[k] / Lmax, 0, 1))[::-1]                      # top row = v 1 (glTF / flipY false)
        u8 = (img * 255.0 + 0.5).astype(np.uint8)
        name = "lm_%d.webp" % k
        dst = os.path.join(OUT_STAGE, name); tmp = dst + ".tmp.webp"
        for q in ladder:
            cv2.imwrite(tmp, np.ascontiguousarray(u8[:, :, ::-1]), [cv2.IMWRITE_WEBP_QUALITY, q])
            if os.path.getsize(tmp) <= 2_000_000:
                break
        os.replace(tmp, dst)
        cv2.imwrite(os.path.join(PREV, "lm_%d.jpg" % k), cv2.resize(u8[:, :, ::-1], (1024, 1024), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
        files.append(name); total += os.path.getsize(dst)
        log("published", dst, os.path.getsize(dst), "bytes  q", q)
    info = dict(files=files, Lmax=Lmax, encoding="srgb", size=int(out[sorted(out)[0]].shape[0]), uv="TEXCOORD_1 (glTF convention, flipY=false)",
                intensity_hint="PI * Lmax", content=LM_CONTENT,
                mesh_extras="lm (atlas index)", bytes=total, texel_density_px_per_m={str(k): v.get("density") for k, v in (B.get("packinfo") or {}).items()},
                samples=[SAMPLES_A, SAMPLES_B], stats={str(k): {a: round(b, 4) for a, b in v.items()} for k, v in stats.items()})
    return info


# ----------------------------------------------------------------------------------------------------------------------
# probes
# ----------------------------------------------------------------------------------------------------------------------
def sh_basis(d):
    """three.js SphericalHarmonics3 basis order for unit directions d (..., 3) in game coordinates."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([0.282095 * np.ones_like(x), 0.488603 * y, 0.488603 * z, 0.488603 * x, 1.092548 * x * y, 1.092548 * y * z,
                     0.315392 * (3 * z * z - 1), 1.092548 * x * z, 0.546274 * (x * x - y * y)], -1)


def probe_lamps(sc, meta):
    """Lamps are invisible to the probe camera.  Returns f(p) -> SH9 of the direct light of the baked lamps that reach p."""
    L = [l for l in meta.lights if l.get("baked") and l.get("type") in ("point", "spot", "area")]
    dg = bpy.context.evaluated_depsgraph_get()

    def f(p):
        out = np.zeros((9, 3))
        for l in L:
            v = np.asarray(l["p"], float) - p
            d2 = float(v @ v)
            if d2 < 0.02:
                continue
            w = v / math.sqrt(d2)
            E = l["intensity"] / max(d2, 0.15)
            if l["type"] == "area":
                aim = np.asarray(l["hacia"], float) - np.asarray(l["p"], float)
                cs = float(-(w @ (aim / np.linalg.norm(aim))))
                E = l["intensity"] * l["size"][0] * l["size"][1] * max(0.0, cs) / max(d2, 0.15)
            if l["type"] == "spot":
                aim = np.asarray(l.get("hacia") or (l["p"][0], l["p"][1] - 1.0, l["p"][2]), float) - np.asarray(l["p"], float)
                cs = float(-(w @ (aim / np.linalg.norm(aim))))
                c0, c1 = scene.cone_cos(l.get("cone_deg", 150.0) / 2.0, l.get("penumbra", 0.6))
                k = min(1.0, max(0.0, (cs - c0) / max(1e-6, c1 - c0)))
                E *= k * k * (3.0 - 2.0 * k)
            if E < 2e-4:
                continue
            # what stands between them (the glass and the housing of the lamp itself are within 25 cm of it)
            o, t = Vector(g2b(p)), Vector(g2b(w))
            far, hit = math.sqrt(d2) - 0.25, False
            for _ in range(6):
                ok, loc, _n, _i, ob, _m = sc.ray_cast(dg, o, t, distance=max(0.01, far))
                if not ok:
                    break
                # leaves and glass let it through (objects are called node__material__lm)
                if ob.visible_shadow and not matlib.MATS.get(ob.name.split("__")[1], {}).get("alpha"):
                    hit = True
                    break
                far -= (loc - o).length + 0.01
                o = loc + t * 0.01
                if far <= 0.01:
                    break
            if hit:
                continue
            out += E * sh_basis(w)[:, None] * np.asarray(l["color"], float)[None, :]
        return out
    return f


def bake_probes(B, sc=None, obs=None):
    meta = B["meta"]
    if sc is None:
        sc, obs, sun, bulbs = build_scene(B, PROBE_SAMPLES)
        prep_materials(bpy.data.images.new("dummy", 4, 4))
    W, H = PROBE_RES
    c = sc.cycles
    c.samples = PROBE_SAMPLES; c.use_adaptive_sampling = False; c.use_denoising = False
    sc.render.film_transparent = False
    cam = bpy.data.cameras.new("probe"); co = bpy.data.objects.new("probe", cam); sc.collection.objects.link(co); sc.camera = co
    cam.type = "PANO"; cam.panorama_type = "EQUIRECTANGULAR"; cam.clip_start = 0.01; cam.clip_end = 5000
    cam.longitude_min, cam.longitude_max = -math.pi, math.pi; cam.latitude_min, cam.latitude_max = -math.pi / 2, math.pi / 2
    co.rotation_euler = (math.pi / 2, 0, math.pi)
    sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"
    az = np.radians(-180.0 + (np.arange(W) + 0.5) / W * 360.0); el = np.radians(90.0 - (np.arange(H) + 0.5) / H * 180.0)
    AZ, EL = np.meshgrid(az, el)
    d = np.stack([-np.sin(AZ) * np.cos(EL), np.sin(EL), np.cos(AZ) * np.cos(EL)], -1)          # game space
    dom = (np.cos(EL) * (2 * math.pi / W) * (math.pi / H))[..., None]
    Y = sh_basis(d)                                                                             # (H, W, 9)
    car = [ob for key, ob in obs.items() if key[0] == "carro"]
    if STAGE == "lasminas":
        import layout as LY
        cx, cd, cl, cw, chh = LY.CAR["x"], LY.CAR["d"], LY.CAR["length"], LY.CAR["width"], LY.CAR["height"]
    elif "carro" in meta.landmarks:                                              # the landmark of the parked car: p (game), size = [width, height, length]
        lk = meta.landmarks["carro"]
        cx, cd = lk["p"][0], -lk["p"][2]
        cw, chh, cl = lk["size"]
    else:                                                                        # nothing parked where people walk
        cx = cd = 1e6; cw = chh = cl = 0.0
    grid = dict(x=[-2.0, 0.0, 2.0], y=[0.5, 1.5], z=[3.0 - 3.0 * i for i in range(17)])
    grid.update(getattr(meta, "probe_grid", None) or {})
    direct = probe_lamps(sc, meta) if DARK else None
    piso = getattr(meta, "probe_piso", None) or {}                                # (x, z) -> height of the steps there: no probe is taken inside them
    probes = []
    path = os.path.join(BK, "probe.exr")
    t = time.time()
    for z in grid["z"]:
        for y in grid["y"]:
            for x in grid["x"]:
                inside = abs(x - cx) < cw / 2 + 0.25 and abs(-z - cd) < cl / 2 + 0.25 and y < chh + 0.25
                for ob in car:
                    ob.hide_render = inside
                yy = max(y, piso.get((x, z), 0.0) + 0.55) if (x, z) in piso else y
                co.location = tuple(g2b((x, yy, z)))
                sc.render.filepath = path
                bpy.ops.render.render(write_still=True)
                img = bl.read_image(path)[..., :3]
                img = np.minimum(img, 40.0)
                sh = np.einsum("hwc,hwk->kc", img * dom, Y)
                if direct is not None:
                    sh = sh + direct(np.array([x, yy, z], float))
                probes.append(dict(p=[x, y, z], sh=[[round(float(v), 5) for v in row] for row in sh]))
    for ob in car:
        ob.hide_render = False
    log("probes: %d in %.1f s" % (len(probes), time.time() - t))
    amb = np.mean([np.array(p["sh"][0]) for p in probes], 0) / 3.5449
    info = dict(grid=grid, count=len(probes), basis="three.js SphericalHarmonics3 (radiance SH9, game axes)",
                content="radiance seen from the point: sky, sunlit and shaded surfaces, bulbs; the sun disc itself is not in it (the sun is the run-time directional light)" if not NIGHT else
                        "radiance seen from the point plus the direct light of every baked lamp that reaches it; the key lamp itself (farol) is not in it",
                mean_ambient_radiance=[round(float(v), 4) for v in amb], resolution=list(PROBE_RES), samples=PROBE_SAMPLES)
    return probes, info


def check(B):
    """Do the published lightmaps still belong to the current build?  (same lightmap UVs for every lightmapped group)"""
    p = os.path.join(BK, "baked_build.pkl")
    if not os.path.exists(p):
        print("no baked build recorded"); return False
    with open(p, "rb") as f:
        O = pickle.load(f)
    ok = True
    worst = 0.0
    for key, uv in O["lmuv"].items():
        g0 = O["mb"].groups[key]
        if g0.lm < 0 or len(uv) == 0:
            continue
        P0 = g0.arrays()[0]
        key = ({"casas_fondo": "casas_cerro"}.get(key[0], key[0]), key[1], key[2])        # node renamed after the bake
        if key not in B["lmuv"]:
            print("  group missing now:", key); ok = False; continue
        P1 = B["mb"].groups[key].arrays()[0]; uv1 = B["lmuv"][key]
        n = len(uv)
        if len(uv1) < n or not np.allclose(P1[:n], P0, atol=1e-6):
            print("  geometry of a baked group changed:", key, len(uv), len(uv1)); ok = False; continue
        worst = max(worst, float(np.abs(uv1[:n] - uv).max()))
    ok = ok and worst < 1e-6
    print("lightmaps match the current build:", ok, " max uv difference %.2e" % worst)
    return ok


def main():
    B = stage_export.load_build()
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    res = load_json(RESULTS) if os.path.exists(RESULTS) else {}
    if mode == "test":
        size = int(sys.argv[2]) if len(sys.argv) > 2 else 512
        s = int(sys.argv[3]) if len(sys.argv) > 3 else 16
        out, stats = bake_lightmaps(B, size=size, sa=s, sb=s, publish=False)
        for k in out:
            u8 = (srgb_oetf(np.clip(out[k] / 0.6, 0, 1))[::-1] * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(PREV, "lm_test_%d.jpg" % k), u8[:, :, ::-1])
        return
    if mode == "check":
        return check(B)
    if mode == "encode":                                    # encode the last bake again (work/bake/lm*.npy), e.g. after a budget change
        st = res["lminfo"]["stats"]
        out = {int(k): np.load(os.path.join(BK, "lm%d.npy" % int(k))) for k in sorted(st)}
        res["lminfo"] = encode_and_publish(out, {int(k): v for k, v in st.items()}, B)
        save_json(RESULTS, res)
        return
    if mode in ("full", "lightmaps"):
        import shutil
        shutil.copyfile(os.path.join(WORK, "stage_build.pkl"), os.path.join(BK, "baked_build.pkl"))      # what the lightmaps belong to
        out, stats = bake_lightmaps(B)
        res["lminfo"] = encode_and_publish(out, stats, B)
        save_json(RESULTS, res)
        bpy.ops.wm.read_factory_settings(use_empty=True)
    if mode in ("full", "probes"):
        probes, pinfo = bake_probes(B)
        res["probes"] = probes; res["probes_info"] = pinfo
        save_json(RESULTS, res)
    log("done")


if __name__ == "__main__":
    sys.exit(3 if main() is False else 0)
