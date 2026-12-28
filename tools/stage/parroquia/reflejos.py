"""Step (after the bake): what the puddles, the paint and the chrome reflect.

The game reflects sky.hdr everywhere.  Its part below 10 degrees is never seen on screen, the painted shells cover it, so that is where the
street goes: a panorama from the middle of the street with every lamp, neon and boot on, without the key lamp (its highlight is computed
at run time).  Run sky.py again to get the plain sky back (the bake wants that one).

    python3 reflejos.py [samples]        needs work/stage_build.pkl; rewrites sky.hdr and sky_1k.hdr, previews/reflejos.jpg"""
import cfg
from cfg import *
import sys, math, time
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np, cv2
import bpy
import bl, scene, stage_export
import sky as SK

OJO = (0.0, 1.15, -1.6)             # between the first cars of both rows, at the height of a boot
TOPE = 9.0                          # radiance of the brightest thing (a tube of neon seen from near)
EL0, EL1 = 9.4, 11.6                # degrees: street below, sky above


def panorama(samples, W=1536, H=768):
    B = stage_export.load_build(); meta = B["meta"]; sc, obs, sun = scene.make(B["mb"], None, samples=samples); scene.lamps(sc, meta)
    for key, ob in obs.items():
        if scene.is_source(key[1]):
            ob.visible_shadow = ob.visible_diffuse = False
        if key[1].startswith("halo_"):
            ob.hide_render = True
    for m in bpy.data.materials:                                          # the level meters are a flat patch here: about what their little lamps add up to
        if m.name.startswith("luz_eq"):
            for n in m.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    n.inputs["Emission Color"].default_value = (.35, 1.0, .25, 1); n.inputs["Emission Strength"].default_value = .5
        if m.name.startswith("luz_f_torre"):
            for n in m.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    n.inputs["Emission Strength"].default_value = 2.4
    cam = bpy.data.cameras.new("pano"); co = bpy.data.objects.new("pano", cam); sc.collection.objects.link(co); sc.camera = co; cam.type = "PANO"; cam.panorama_type = "EQUIRECTANGULAR"; cam.clip_start, cam.clip_end = .02, 5000
    cam.longitude_min, cam.longitude_max = -math.pi, math.pi; cam.latitude_min, cam.latitude_max = -math.pi / 2, math.pi / 2; co.rotation_euler = (math.pi / 2, 0, math.pi); co.location = tuple(g2b(OJO))
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100; sc.render.film_transparent = False; sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"
    p = os.path.join(WORK, "reflejos.exr"); sc.render.filepath = p; bpy.ops.render.render(write_still=True); return bl.read_image(p)[..., :3].astype(np.float32)


def main():
    s = int(sys.argv[1]) if len(sys.argv) > 1 else 72; t = time.time(); P = np.clip(panorama(s), 0, TOPE); print("panorama %.0f s, brightest %.2f" % (time.time() - t, P.max())); S = SK.Sky(); H0, W0 = P.shape[:2]
    P = np.exp(cv2.bilateralFilter(np.log(np.maximum(P, 1e-4)), 5, .30, 1.6)); P = np.concatenate([P[:, -8:], P, P[:, :8]], 1)
    for name, (w, h) in dict(sky=(1536, 768), sky_1k=(1024, 512)).items():
        old = cv2.imread(os.path.join(OUT_STAGE, name + ".hdr"), cv2.IMREAD_UNCHANGED)[:, :, ::-1]; EL, AZ = SK.grid(h, w); dx, dz = np.cos(AZ), np.sin(AZ)
        a = np.arctan2(-dx, dz); X = ((a + math.pi) / (2 * math.pi) * W0 - .5 + 8).astype(np.float32); Y = ((.5 - EL / math.pi) * H0 - .5).astype(np.float32); src = P if w >= W0 else cv2.GaussianBlur(P, (0, 0), .6)
        R = cv2.remap(src, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); k = SK.ss(EL0, EL1, np.degrees(EL))[..., None]; L = R * (1 - k) + S.sample(EL, AZ) * k; L = np.where(k >= 1, old, L)
        SK.save_hdr(os.path.join(OUT_STAGE, name + ".hdr"), L.astype(np.float32)); q = lambda im: [round(float(v), 4) for v in np.minimum(im, 2.5)[int(h * .22):int(h * .49)].mean((0, 1))]
        print(name, os.path.getsize(os.path.join(OUT_STAGE, name + ".hdr")) // 1024, "KB   light of the air", q(old), "->", q(L), "  mean of the lower half", [round(float(v), 4) for v in L[h // 2:].mean((0, 1))])
        if name == "sky":
            v = (np.clip(L * 2.2, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8); cv2.imwrite(os.path.join(PREV, "reflejos.jpg"), v[:, :, ::-1])


if __name__ == "__main__":
    main()
