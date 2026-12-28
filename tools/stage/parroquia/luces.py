"""Authoring aid: the street from above, once per lamp (direct light only), to see what every lamp does and which shadows it throws.

    python3 luces.py [--d -10 20] [--x -9 9] [--px 26] [--solo name,name]      -> previews/luces.jpg"""
import cfg
from cfg import *
import argparse, pickle, math
import numpy as np, cv2, bpy
import bl, scene


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--d", type=float, nargs=2, default=(-12, 26)); ap.add_argument("--x", type=float, nargs=2, default=(-9, 9)); ap.add_argument("--px", type=float, default=16); ap.add_argument("--solo", default=""); ap.add_argument("--s", type=int, default=12); ap.add_argument("--ev", type=float, default=1.0); ap.add_argument("--h", type=float, default=5.9)
    a = ap.parse_args(); B = pickle.load(open(os.path.join(WORK, "stage_build.pkl"), "rb")); meta = B["meta"]; sc, obs, _ = scene.make(B["mb"], None, with_sky=False, samples=a.s)
    for key, ob in obs.items():
        if scene.is_source(key[1]) or key[1].startswith("halo_"):
            ob.hide_render = True
    L = [dict(scene.farol_lamp(meta.farol), name="FAROL")] + [l for l in meta.lights if l.get("baked")]
    if a.solo:
        L = [l for l in L if any(l["name"].startswith(s) for s in a.solo.split(","))]
    O = [scene.lamp(sc, l) for l in L]; c = sc.cycles; c.max_bounces = 0; c.use_denoising = True; W, H = a.x[1] - a.x[0], a.d[1] - a.d[0]
    cam = bpy.data.cameras.new("t"); co = bpy.data.objects.new("t", cam); sc.collection.objects.link(co); sc.camera = co; cam.type = "ORTHO"; cam.ortho_scale = max(W, H); cam.clip_start = .01; cam.clip_end = 50; co.location = ((a.x[0] + a.x[1]) / 2, (a.d[0] + a.d[1]) / 2, a.h); co.rotation_euler = (0, 0, 0)
    r = sc.render; r.resolution_x, r.resolution_y, r.resolution_percentage = int(W * a.px), int(H * a.px), 100; r.image_settings.file_format = "OPEN_EXR"; r.filepath = os.path.join(WORK, "luces.exr"); im = []
    for l, ob in zip(L, O):
        for o in O:
            o.hide_render = o is not ob
        bpy.ops.render.render(write_still=True); x = bl.read_image(r.filepath)[..., :3]; m = float(x.max(2).mean()); u = (srgb_oetf(np.clip(x * 2 ** a.ev, 0, 1)) * 255).astype(np.uint8)[..., ::-1].copy()
        cv2.putText(u, "%s %.4f" % (l["name"], m), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1); im.append(u)
    n = max(1, int(1900 // im[0].shape[1])); im += [np.zeros_like(im[0])] * (-len(im) % n); s = np.vstack([np.hstack(im[i:i + n]) for i in range(0, len(im), n)]); cv2.imwrite(os.path.join(PREV, "luces.jpg"), s, [cv2.IMWRITE_JPEG_QUALITY, 88]); print(s.shape, len(L), "lamps")


main()
