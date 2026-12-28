"""Step: export stage.glb (+ stage_far.glb if needed) and stage.json from the procedural build."""
import os, sys, json, math, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
from common import *
import matlib, glbio
from meshkit import compute_normals
import stage_build
import layout as LY

EXPOSURE_HINT = 2.0             # toneMappingExposure for AgX that matches the previews (Blender AgX, +1 stop)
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


def write_glb(path, mb, lmuv, keys, meta=None):
    g = glbio.GLB()
    parents = {}
    stats = dict(tris=0, verts=0, draws=0)
    bd = getattr(meta, "backdrop", None) or {}
    for key in keys:
        grp = mb.groups[key]
        P, UV, COL, CH, ST, BORROW, T = grp.arrays()
        if len(T) == 0:
            continue
        m = matlib.resolve(grp.mat)
        unlit = bool(m.get("unlit"))
        N = None if unlit else compute_normals(P, T)
        Nc = (getattr(grp, "extras", None) or {}).get("N")
        if Nc and not unlit:                        # authored shading normals (foliage cards): one array per added piece
            Nc = np.concatenate(Nc)
            if len(Nc) == len(P):
                N = Nc / np.maximum(np.linalg.norm(Nc, axis=1, keepdims=True), 1e-20)
        mi = g.material(grp.mat, m)
        pp = (getattr(meta, "parent_pivots", None) or {}).get(grp.node)
        if grp.node not in parents:
            # a node that the game moves as a whole: the parent empty sits at the pivot and the meshes are relative to it.
            # The extra must not be called `pivot`: three.js (GLTFLoader, r188) reads userData.pivot of every node that has
            # children as an [x, y, z] array and subtracts it from the position, so `pivot: true` gives NaN.
            parents[grp.node] = g.add_empty(grp.node) if pp is None else g.add_empty(grp.node, extras=dict(articulado=True), translation=np.asarray(pp, float))
        if pp is not None:
            P = P - np.asarray(pp, float)[None, :]
        extras = {}
        uv1 = None
        if grp.lm >= 0 and lmuv is not None and key in lmuv:
            extras["lm"] = int(grp.lm)
            uv1 = lmuv[key]
        if m.get("decal"):
            extras["decal"] = True
        tr = None
        if unlit:
            extras.update(backdrop=True, fog=False, shadow=False)
            org = (bd.get("meshes", {}).get(grp.mat) or {}).get("origin")
            if org is not None:
                tr = g2b(org)                       # node origin far along the view so that three.js sorts the shell first
                P = P - tr[None, :]
        piv = (getattr(meta, "pivots", None) or {}).get(grp.node)
        if piv is not None and tr is None:
            tr = np.asarray(g2b(piv), float)        # mesh origin = its pivot (e.g. the knot of the sneakers on the cable)
            P = P - tr[None, :]
            extras["pivot"] = True                  # on a mesh node without children: three.js leaves it alone (see above)
        name = grp.mat if grp.mat.startswith(grp.node + "_") else f"{grp.node}_{grp.mat}"
        name += f"_lm{grp.lm}" if grp.lm >= 0 else ""
        has_col = not np.allclose(COL, 1.0)
        g.add_mesh(name, P, T, N=N, UV=UV if (m.get("base_tex") or m.get("nrm_tex") or m.get("orm_tex") or uv1 is not None or grp.mat.startswith("luz_led")) else None, UV1=uv1,
                   COL=COL if has_col else None, material=mi, extras=extras or None, parent=parents[grp.node], translation=tr)
        stats["tris"] += len(T); stats["verts"] += len(P); stats["draws"] += 1
    tmp = path + ".tmp"
    size = g.save(tmp)
    os.replace(tmp, path)                           # atomic: the game may be loading the previous file
    stats["bytes"] = size
    return stats


def main():
    B = load_build()
    mb, meta, lmuv = B["mb"], B["meta"], B.get("lmuv")
    keys = sorted(mb.groups.keys(), key=lambda k: (k[0], k[1], k[2]))
    near = [k for k in keys if k[0] not in FAR_NODES]
    far = [k for k in keys if k[0] in FAR_NODES]
    out = os.path.join(OUT_STAGE, "stage.glb")
    st = write_glb(out, mb, lmuv, keys, meta)
    files = ["stage.glb"]
    if st["bytes"] > SIZE_CAP and far:
        st = write_glb(out, mb, lmuv, near, meta)
        st2 = write_glb(os.path.join(OUT_STAGE, "stage_far.glb"), mb, lmuv, far, meta)
        files.append("stage_far.glb")
        print("far:", st2)
    elif os.path.exists(os.path.join(OUT_STAGE, "stage_far.glb")):
        os.remove(os.path.join(OUT_STAGE, "stage_far.glb"))
    print("stage.glb:", st)
    # ---------------------------------------------------------------- stage.json
    skyj = load_json(os.path.join(WORK, "sky.json")) if os.path.exists(os.path.join(WORK, "sky.json")) else {}
    res = os.path.join(WORK, "stage_results.json")
    R = load_json(res) if os.path.exists(res) else {}
    sd = sun_dir_game()
    lm = R.get("lminfo") or dict(files=[], Lmax=None, encoding="srgb", uv="TEXCOORD_1 (glTF convention, flipY=false)", intensity_hint="PI * Lmax")
    r3 = lambda v: [round(float(x), 3) for x in v]
    baked = [dict(name=l["name"], type=l.get("type", "point"), p=r3(l["p"]), color=l["color"], intensity=l["intensity"], range=l.get("range", 7.0), note=l.get("note", ""))
             for l in meta.lights if l.get("baked")]
    live = [dict(name=l["name"], p=r3(l["p"]), color=l["color"], intensity=l["intensity"], range=l.get("range", 7.0)) for l in meta.lights if not l.get("baked")]
    notes = [
        "Lightmaps hold L = E/pi of ALL diffuse light except the direct sun lamp (sky, bounced sun, bulbs, valley glow): use them as lightMap with intensity PI*Lmax and "
        "do not add diffuse IBL on lightmapped meshes (specular IBL only).",
        "The sun is the only run-time light the stage needs; its shadow map has to cover the whole street (z +8 .. -62) because the lightmaps contain no direct sun.",
        "lights is the list of lights to create at run time (empty: every lamp of the stage is already in the lightmaps and in the probes); lights_baked says where they are.",
        "Probes: SH9 radiance in three.js SphericalHarmonics3 order, sun disc excluded, sunlit surfaces included.",
        "backdrop_* meshes are unlit and carry their own aerial perspective: draw them with material.fog = false (node extras fog:false), no shadows.",
        "An unoccluded upward facing surface has lightmap radiance of about %s (E_sky/pi); a wall in open shade about 0.07." % (
            [round(float(x) / math.pi, 3) for x in skyj.get("E_sky_h", [0.52, 0.47, 0.55])]),
        "Nodes meant to move at run time (no lightmap, lit like dynamic objects): 'ropa' (every garment is its own connected piece, a 4 x 4 vertex grid whose "
        "first row is the edge it hangs from), 'matas' (leaf cards of the potted plants, one quad each), 'follaje' (the trinitaria, one quad per card), "
        "'zapatos' (the sneakers; node origin = the knot on the cable, see landmarks.zapatos_cable.pivot).",
        "Meshes with extras decal:true (signs, posters, murals, street stains, patches, manholes) are alpha blended quads 3-4 mm in front of the surface whose "
        "lightmap they reuse; give them polygonOffset if they flicker at a distance.",
    ]
    J = dict(
        name="lasminas", title="Las Minas de Baruta", units="meters", up="+Y",
        files=files,
        sun=dict(dir_to_sun=[round(float(x), 5) for x in sd], color=[round(float(x), 4) for x in skyj.get("sun_color", [1.0, 0.8, 0.5])], intensity=SUN_STRENGTH,
                 elevation_deg=SUN_ELEV_DEG, angular_diameter_deg=0.53),
        sky="sky.hdr", sky_1k="sky_1k.hdr",
        sky_info=dict(convention="three.js equirect (u=atan2(z,x)/2pi+0.5, v=asin(y)/pi+0.5), no rotation needed", intensity=1.0,
                      sun_uv=skyj.get("sun_uv_three"), sun_sky_ratio=skyj.get("ratio_used"), source=skyj.get("source"),
                      E_sky_horizontal=skyj.get("E_sky_h"), note="the sun disc is not in the map: it is the directional light"),
        exposure_hint=EXPOSURE_HINT,
        exposure_info="AgX tone mapping, toneMappingExposure = exposure_hint (the previews in tools/stage/previews use Blender AgX at +1 stop)",
        lightmaps=lm,
        colliders=meta.colliders, roofs=meta.roofs, landmarks=meta.landmarks,
        probes=R.get("probes", []), probes_info=R.get("probes_info", {}),
        lights=live, lights_baked=baked, bounds=getattr(meta, "bounds", None),
        backdrop=getattr(meta, "backdrop", None),
        fog_hint=dict(note="The street itself is clear air (about 1e-4 per metre); the haze of the valley is baked into the backdrop. Keep scene fog light and off for backdrop_*.",
                      extinction_per_m=1.1e-4, color_toward_sun=[1.0, 0.61, 0.30], color_away_from_sun=[0.34, 0.33, 0.35]),
        cameras=dict(batter=CAM_BATTER, pitcher=CAM_PITCHER),
        notes=notes,
        stats=st,
    )
    tmp = os.path.join(OUT_STAGE, "stage.json.tmp")
    with open(tmp, "w") as f:
        json.dump(J, f, separators=(",", ":"))
    os.replace(tmp, os.path.join(OUT_STAGE, "stage.json"))
    print("stage.json written:", len(meta.colliders), "colliders", len(meta.roofs), "roofs", len(meta.landmarks), "landmarks", len(J["probes"]), "probes", os.path.getsize(os.path.join(OUT_STAGE, "stage.json")), "bytes")
    # ---------------------------------------------------------------- budgets
    lmb = sum(os.path.getsize(os.path.join(OUT_STAGE, f)) for f in lm.get("files", []) if os.path.exists(os.path.join(OUT_STAGE, f)))
    print("budgets: stage.glb %.2f MB (<= 14)   lightmaps %.2f MB (<= 4)   draw calls %d (< 150)   tris %d" % (st["bytes"] / 1e6, lmb / 1e6, st["draws"], st["tris"]))
    for ok, what in ((st["bytes"] <= 14e6, "stage.glb over 14 MB"), (lmb <= 4e6, "lightmaps over 4 MB"), (st["draws"] < 150, "150 draw calls or more")):
        if not ok:
            print("  BUDGET EXCEEDED:", what)


if __name__ == "__main__":
    main()
