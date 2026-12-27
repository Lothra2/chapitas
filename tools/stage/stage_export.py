"""Step: export stage.glb (+ stage_far.glb if needed) and stage.json from the procedural build."""
import os, sys, json, math, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
from common import *
import matlib, glbio
from meshkit import compute_normals
import stage_build
import layout as LY

FAR_NODES = {"backdrop"}        # nodes that go to stage_far.glb when the main file would exceed the size cap
SIZE_CAP = 30 * 1000 * 1000


def load_build():
    """Geometry comes from the cached build when present (written by stage_assemble.py), else it is rebuilt."""
    cache = os.path.join(WORK, "stage_build.pkl")
    if os.path.exists(cache) and os.environ.get("STAGE_REBUILD") != "1":
        with open(cache, "rb") as f:
            return pickle.load(f)
    mb, meta, infos = stage_build.build()
    return dict(mb=mb, meta=meta, lmuv=None, lminfo=None)


def write_glb(path, mb, lmuv, keys):
    g = glbio.GLB()
    parents = {}
    stats = dict(tris=0, verts=0, draws=0)
    for key in keys:
        grp = mb.groups[key]
        P, UV, COL, CH, ST, BORROW, T = grp.arrays()
        if len(T) == 0:
            continue
        N = compute_normals(P, T)
        m = matlib.resolve(grp.mat)
        mi = g.material(grp.mat, m)
        if grp.node not in parents:
            parents[grp.node] = g.add_empty(grp.node)
        extras = {}
        uv1 = None
        if grp.lm >= 0 and lmuv is not None and key in lmuv:
            extras["lm"] = int(grp.lm)
            uv1 = lmuv[key]
        if m.get("decal"):
            extras["decal"] = True
        if m.get("unlit"):
            extras["backdrop"] = True
        name = f"{grp.node}_{grp.mat}" + (f"_lm{grp.lm}" if grp.lm >= 0 else "")
        has_col = not np.allclose(COL, 1.0)
        g.add_mesh(name, P, T, N=N, UV=UV if (m.get("base_tex") or m.get("nrm_tex") or m.get("orm_tex")) else None, UV1=uv1,
                   COL=COL if has_col else None, material=mi, extras=extras or None, parent=parents[grp.node])
        stats["tris"] += len(T); stats["verts"] += len(P); stats["draws"] += 1
    size = g.save(path)
    stats["bytes"] = size
    return stats


def main():
    B = load_build()
    mb, meta, lmuv = B["mb"], B["meta"], B.get("lmuv")
    keys = sorted(mb.groups.keys(), key=lambda k: (k[0], k[1], k[2]))
    near = [k for k in keys if k[0] not in FAR_NODES]
    far = [k for k in keys if k[0] in FAR_NODES]
    out = os.path.join(OUT_STAGE, "stage.glb")
    st = write_glb(out, mb, lmuv, keys)
    files = ["stage.glb"]
    if st["bytes"] > SIZE_CAP and far:
        st = write_glb(out, mb, lmuv, near)
        st2 = write_glb(os.path.join(OUT_STAGE, "stage_far.glb"), mb, lmuv, far)
        files.append("stage_far.glb")
        print("far:", st2)
    elif os.path.exists(os.path.join(OUT_STAGE, "stage_far.glb")):
        os.remove(os.path.join(OUT_STAGE, "stage_far.glb"))
    print("stage.glb:", st)
    # ---------------------------------------------------------------- stage.json
    skyj = load_json(os.path.join(WORK, "sky.json")) if os.path.exists(os.path.join(WORK, "sky.json")) else {}
    sd = sun_dir_game()
    J = dict(
        name="lasminas", title="Las Minas de Baruta", units="meters", up="+Y",
        files=files,
        sun=dict(dir_to_sun=[round(float(x), 5) for x in sd], color=[round(float(x), 4) for x in skyj.get("sun_color", [1.0, 0.8, 0.5])], intensity=SUN_STRENGTH,
                 elevation_deg=SUN_ELEV_DEG, angular_diameter_deg=0.53),
        sky="sky.hdr", sky_1k="sky_1k.hdr",
        sky_info=dict(convention="three.js equirect (u=atan2(z,x)/2pi+0.5, v=asin(y)/pi+0.5), no rotation needed", intensity=1.0,
                      sun_uv=skyj.get("sun_uv_three"), sun_sky_ratio=skyj.get("ratio_used"), source=skyj.get("source")),
        exposure_hint=B.get("exposure_hint", 2.0),
        lightmaps=dict(files=[], Lmax=None, encoding="srgb", uv="TEXCOORD_1 (glTF convention, flipY=false)", intensity_hint="PI * Lmax") if not B.get("lminfo") else B["lminfo"],
        colliders=meta.colliders, roofs=meta.roofs, landmarks=meta.landmarks,
        probes=B.get("probes", []), probes_info=B.get("probes_info", {}),
        lights=meta.lights, bounds=getattr(meta, "bounds", None),
        cameras=dict(batter=CAM_BATTER, pitcher=CAM_PITCHER),
        stats=st,
    )
    for k in ("backdrop", "fog_hint", "notes"):
        if B.get(k):
            J[k] = B[k]
    with open(os.path.join(OUT_STAGE, "stage.json"), "w") as f:
        json.dump(J, f, separators=(",", ":"))
    print("stage.json written:", len(meta.colliders), "colliders", len(meta.roofs), "roofs", len(meta.landmarks), "landmarks")


if __name__ == "__main__":
    main()
