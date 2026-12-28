"""Pruning before the export: triangles that no camera of the game can see are not shipped.

The game looks at this street from a corridor (|x| < 3, from behind the plate to d 34).  Every triangle is drawn with its own number from a
grid of points of that corridor (360 degrees each) and from the exact cameras of the game; a triangle stays when some pixel shows it, or when it
shares an edge with one that shows, or when the shadow map of the street lamp needs it (single sided surfaces cast with their back faces).
Leaves, decals, glass, glow cards and the painted distance are never touched.

    python3 poda.py [--px 1024]        writes work/poda.npz, used by export.py while the geometry stays the same"""
import cfg
from cfg import *
import sys, time, hashlib, pickle, math
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np
import matlib

FILE = os.path.join(WORK, "poda.npz")
NUNCA = ("halo_", "luz_", "backdrop", "decals", "letras", "placas", "vidrio", "carro_vidrio", "malla", "puas", "follaje", "monte")


def intocable(key):
    m = matlib.resolve(key[1]); return bool(m.get("alpha") or m.get("decal") or m.get("unlit")) or key[1].startswith(NUNCA) or key[0].startswith("backdrop")


def huella(mb):
    h = hashlib.sha1()
    for k in sorted(k for k in mb.groups if not k[1].startswith(NUNCA)):      # what is never pruned may change without looking again
        P, _, _, _, _, _, T = mb.groups[k].arrays(); h.update(repr(k).encode()); h.update(np.round(P, 4).tobytes()); h.update(T.tobytes())
    return h.hexdigest()


def miradas():
    c = [(x, y, z) for z in (7.4, 4.4, 1.4, -1.4, -4.4, -7.6, -11, -14.4, -18, -22, -26, -30, -33.5) for y in (.45, 1.55, 3.2, 6.4) for x in ((-2.8, -1.0, 1.0, 2.8) if y < 3 else (-2.2, 0, 2.2))]
    return c


def main():
    import bpy, bl
    from mathutils import Vector
    px = int(sys.argv[sys.argv.index("--px") + 1]) if "--px" in sys.argv else 1024; t0 = time.time()
    B = pickle.load(open(os.path.join(WORK, "stage_build.pkl"), "rb")); mb = B["mb"]; keys = sorted(mb.groups); off = {}; n = 0; Ps, Ts, ids, dob = [], [], [], []; nv = 0
    for k in keys:
        P, _, _, _, _, _, T = mb.groups[k].arrays(); off[k] = n; m = matlib.resolve(k[1])
        if not intocable(k) and len(T):
            Ps.append(P); Ts.append(T + nv); ids.append(np.arange(n, n + len(T))); dob.append(np.full(len(T), bool(m.get("double")))); nv += len(P)
        n += len(T)
    P = np.concatenate(Ps); T = np.concatenate(Ts); ID = np.concatenate(ids); D = np.concatenate(dob)
    sc = bl.reset(); me = bpy.data.meshes.new("todo"); me.from_pydata(P.tolist(), [], T.tolist()); at = me.attributes.new("num", "FLOAT", "FACE"); at.data.foreach_set("value", (ID + 1).astype(np.float32)); ob = bpy.data.objects.new("todo", me); sc.collection.objects.link(ob)

    def mat(nombre, modo):                                                      # modo: frente (only front faces), ambas, dorso (only back faces)
        m = bpy.data.materials.new(nombre); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); o = nt.nodes.new("ShaderNodeOutputMaterial"); e = nt.nodes.new("ShaderNodeEmission"); a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_name = "num"; nt.links.new(a.outputs["Fac"], e.inputs["Strength"])
        if modo == "ambas":
            nt.links.new(e.outputs[0], o.inputs[0]); return m
        g = nt.nodes.new("ShaderNodeNewGeometry"); tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader"); nt.links.new(g.outputs["Backfacing"], mx.inputs[0]); a_, b_ = (e, tr) if modo == "frente" else (tr, e); nt.links.new(a_.outputs[0], mx.inputs[1]); nt.links.new(b_.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], o.inputs[0]); return m
    me.materials.append(mat("simple", "frente")); me.materials.append(mat("doble", "ambas")); me.polygons.foreach_set("material_index", D.astype(np.int32)); me.update()
    c = sc.cycles; sc.render.engine = "CYCLES"; c.samples = 1; c.use_adaptive_sampling = False; c.use_denoising = False; c.max_bounces = 0; c.transparent_max_bounces = 64; c.pixel_filter_type = "BOX"; c.filter_width = .01; sc.render.use_persistent_data = True; sc.render.film_transparent = False
    sc.world = bpy.data.worlds.new("w"); sc.world.use_nodes = True; sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0; sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"; sc.render.image_settings.color_mode = "RGB"; sc.view_settings.view_transform = "Raw"
    visto = np.zeros(n + 1, bool); f = os.path.join(WORK, "poda.exr"); cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = .01; cam.clip_end = 400

    def tira(seed):
        c.seed = seed; sc.render.filepath = f; bpy.ops.render.render(write_still=True); v = bl.read_image(f)[..., 0]; i = np.unique(np.round(v).astype(np.int64)); i = i[(i > 0) & (i <= n)]; antes = int(visto.sum()); visto[i] = True; return int(visto.sum()) - antes
    cam.type = "PANO"; cam.panorama_type = "EQUIRECTANGULAR"; sc.render.resolution_x, sc.render.resolution_y = px * 2, px; sc.render.resolution_percentage = 100; co.rotation_euler = (math.pi / 2, 0, 0); q = miradas()
    for i, p in enumerate(q):
        co.location = Vector(g2b(p)); g = tira(i)
        if i % 30 == 0:
            print("   %d/%d  +%d  %d seen  %.0f s" % (i, len(q), g, visto.sum(), time.time() - t0), flush=True)
    cam.type = "PERSP"; cam.sensor_fit = "VERTICAL"; sc.render.resolution_x, sc.render.resolution_y = 2796, 1290                        # the real cameras, at the pixels of the phone
    for i, (nom, v) in enumerate(CAMS.items()):
        cam.angle = math.radians(v["vfov"]); co.location = Vector(g2b(v["pos"])); d = Vector(g2b(v["look"])) - co.location; co.rotation_euler = d.to_track_quat("-Z", "Y").to_euler(); tira(900 + i); g = tira(950 + i)
    print("   cameras: %d seen  %.0f s" % (visto.sum(), time.time() - t0), flush=True)
    ojos = visto.copy(); F = meta_farol(B["meta"]); me.materials[0] = mat("dorso", "dorso"); me.update(); cam.angle = math.radians(2 * F["angulo"] + 6); co.location = Vector(g2b(F["p"])); d = Vector(g2b(F["hacia"])) - co.location; co.rotation_euler = d.to_track_quat("-Z", "Y").to_euler(); sc.render.resolution_x = sc.render.resolution_y = 4096
    for i in range(3):
        g = tira(990 + i)
    print("   shadows of the lamp: +%d  %.0f s" % (visto.sum() - ojos.sum(), time.time() - t0), flush=True)
    queda = {}
    for k in keys:
        G = mb.groups[k]; Pk, _, _, _, _, _, Tk = G.arrays(); s = visto[1 + off[k]:1 + off[k] + len(Tk)].copy()
        if intocable(k):
            s[:] = True
        else:                                                                   # neighbours across an edge, by position
            _, u = np.unique(np.round(Pk, 4), axis=0, return_inverse=True); u = u.reshape(-1)[Tk]; e = np.sort(np.concatenate([u[:, [0, 1]], u[:, [1, 2]], u[:, [2, 0]]]), 1); c_ = e[:, 0].astype(np.int64) * (u.max() + 1) + e[:, 1]; vis = np.tile(s, 3); ok = np.isin(c_, np.unique(c_[vis])).reshape(3, -1).any(0); s = s | ok
        queda["%s|%s|%d" % k] = np.packbits(s); queda["n|%s|%s|%d" % k] = np.array(len(s))
    tot = sum(int(np.unpackbits(queda["%s|%s|%d" % k])[:int(queda["n|%s|%s|%d" % k])].sum()) for k in keys)
    np.savez_compressed(FILE, huella=huella(mb), **queda); print("kept %d of %d triangles, %.0f s" % (tot, n, time.time() - t0))


def meta_farol(meta):
    return meta.farol


class Podado:
    """The same group with fewer triangles (only what stage_export.write_glb reads)."""

    def __init__(self, g, ok):
        self.node, self.mat, self.lm = g.node, g.mat, g.lm; P, UV, COL, CH, ST, BO, T = g.arrays(); T = T[ok]; u, inv = np.unique(T, return_inverse=True); self.usados = u; T = inv.reshape(-1, 3); self._a = (P[u], UV[u], COL[u], CH[u], ST[u], BO[u], T); self.extras = {}
        N = np.concatenate(g.extras["N"]) if (g.extras or {}).get("N") else ()
        if len(N) == len(P):                                                    # like write_glb: half authored groups get computed normals
            self.extras["N"] = [N[u]]

    def arrays(self):
        return self._a


def aplica(mb, lmuv):
    """(groups, lmuv) without what is never seen; None when the file does not belong to this geometry."""
    if not os.path.exists(FILE):
        return None
    Z = np.load(FILE, allow_pickle=False)
    if str(Z["huella"]) != huella(mb):
        return None
    G, L = {}, {}
    for k, g in mb.groups.items():
        if k[1].startswith(NUNCA):
            ok = np.ones(sum(len(t) for t in g.T), bool)
        else:
            n = int(Z["n|%s|%s|%d" % k]); ok = np.unpackbits(Z["%s|%s|%d" % k])[:n].astype(bool)
        if not ok.any():
            continue
        q = Podado(g, ok); G[k] = q
        if k in lmuv:
            L[k] = lmuv[k][q.usados]
    return G, L


if __name__ == "__main__":
    main()
