"""Step: export stage.glb and stage.json of the UCV stage.

Same files and the same stage.json contract as Las Minas (the GLB writer is the shared one in tools/stage/stage_export.py)
plus what this stage adds: `animados` (the two pump jacks), `vida`, `aire`, `shadow_hint`, `piso_abierto` and the prize landmark
`balancin`.

    python3 export.py            writes public/assets/stage/ucv/stage.glb and stage.json (atomically)
    python3 export.py --dry      writes them to work/export_dry/ instead (size and draw call check before a bake)
"""
import cfg
from cfg import *
import os, sys, json, math
import numpy as np
import stage_export as SE

EXPOSURE_HINT = 2.2             # toneMappingExposure for AgX, set by the game team in the real engine (1.25, 1.7 and 2.1 were compared from the
                                # batting and menu cameras; the game adds contrast and saturation after it)
PREVIEW_EV = 0.32               # what the Blender pictures of this stage use (previews/*_view.png and emu_*.png, Blender AgX)
BUDGET = dict(tris=75000, draws=80, glb=8e6, lightmaps=1.2e6, sky=2e6)


def main():
    dry = "--dry" in sys.argv
    out_dir = OUT_STAGE if not dry else os.path.join(WORK, "export_dry")
    os.makedirs(out_dir, exist_ok=True)
    B = SE.load_build()
    mb, meta, lmuv = B["mb"], B["meta"], B.get("lmuv")
    keys = sorted(mb.groups.keys(), key=lambda k: (k[0], k[1], k[2]))
    st = SE.write_glb(os.path.join(out_dir, "stage.glb"), mb, lmuv, keys, meta)
    print("stage.glb:", st)
    skyj = load_json(os.path.join(WORK, "sky.json"))
    res = os.path.join(WORK, "stage_results.json")
    R = load_json(res) if os.path.exists(res) else {}
    sd = sun_dir_game()
    lm = R.get("lminfo") or dict(files=[], Lmax=None, encoding="srgb", uv="TEXCOORD_1 (glTF convention, flipY=false)", intensity_hint="PI * Lmax")
    E = skyj["E_sky_h"]
    open_floor = [round(float(x) / math.pi, 3) for x in E]
    bd = dict(meta.backdrop)
    bd["factor"] = cfg_K()
    bd["note"] = ("Unlit shells around the batting camera: El Avila with its cloud belt and the city in front of it (backdrop_avila, 4096 x 1024 for the 52 degrees the "
                  "batter looks at) and a low ring of hills, trees and roofs all around (backdrop_fondo). The textures hold scene radiance divided by `factor` (the "
                  "material's baseColorFactor is `factor`, above 1 on purpose, so the sunlit clouds keep their brightness next to sky.hdr); the aerial perspective is "
                  "painted in: fog off, no shadows, no tone change. Above the upper edge the shells fade into sky.hdr, which is the same sky they were painted over.")
    notes = [
        "Lightmaps hold L = E/pi of ALL diffuse light except the direct sun lamp (sky, bounced sun, the backdrop): use them as lightMap with intensity PI*Lmax and "
        "do not add diffuse IBL on lightmapped meshes (specular IBL only).",
        "The sun is the only run-time light. It stands 41 degrees high in the west (-X, a little toward +Z): every shadow of the picture is cast toward +X, 1.09 m per metre "
        "of height. shadow_hint is the box the shadow map has to cover: the lightmaps contain no direct sun.",
        "The leaf shade on the street comes from `follaje*` (the crowns of the saman, of the other trees and of the royal palms): let those meshes cast alpha tested shadows "
        "(alphaTest 0.4, both sides), otherwise the street is evenly lit and the place loses its afternoon.",
        "lights is empty: nothing to create at run time. Probes: SH9 radiance in three.js SphericalHarmonics3 order, sun disc excluded, sunlit surfaces included.",
        "An unoccluded upward facing surface has lightmap radiance of about %s (E_sky/pi, also in piso_abierto as luminance); a wall in open shade about 0.12." % open_floor,
        "Nodes that the game moves (no lightmap, light them like dynamic objects): `follaje*` (sprays of leaves: every card is one connected quad that starts on its "
        "branch, with authored normals that point out of its crown; palm fronds are one or two strips each), `matas` (small plants, the leaves of the hedge, what fell "
        "from the trees, one quad per card), `ropa` (the banner of the tournament: one connected 21 x 5 grid that hangs from its top edge), and the pump jacks, see animados.",
        "`pipote_1` .. `pipote_7` are the oil drums (six in the pile, the last one is the trash bin): each one is a node with its pivot at its foot, so the game can rock it when a cap hits it. They keep the lightmap of "
        "the drum at rest. Their landmarks have premio 'doble' and solido true: the prize is won by hitting the drum's own box, not by passing near it.",
        "animados: every moving part of a pump jack is a parent node (extras.articulado = true) placed at its pivot with identity rotation at rest; rotate / move that node, "
        "not the mesh under it. They were present, at rest, while the light was baked, but carry no lightmap themselves.",
        "Meshes with extras decal:true (signs, flyers, stains, the coloured fields of the mosaic, street patches) are alpha blended and sit 3 to 8 mm in front of the "
        "surface whose lightmap they reuse: polygonOffset, no depth write, no shadow casting.",
        "Sit spots (asiento: 'propio') have their own seat modelled under them, seat surface 0.385 m above the sidewalk: two concrete benches and a school chair.",
        "landmarks.balancin is the horse head of the yellow pump jack AT REST; it travels about +-0.55 m up and down with the stroke (cabeza_reposo and the linkage in animados).",
    ]
    J = dict(
        name=STAGE_ID, title=TITLE, units="meters", up="+Y",
        files=["stage.glb"],
        sun=dict(dir_to_sun=[round(float(x), 5) for x in sd], color=[round(float(x), 4) for x in skyj["sun_color"]], intensity=SUN_STRENGTH,
                 elevation_deg=SUN_ELEV_DEG, angular_diameter_deg=0.53),
        sky="sky.hdr", sky_1k="sky_1k.hdr",
        sky_info=dict(convention="three.js equirect (u=atan2(z,x)/2pi+0.5, v=asin(y)/pi+0.5), no rotation needed", intensity=1.0,
                      sun_uv=skyj.get("sun_uv_three"), sun_sky_ratio=skyj.get("ratio_used"), source=skyj.get("source"),
                      E_sky_horizontal=skyj.get("E_sky_h"), size=[1792, 896], note="the sun disc is not in the map: it is the directional light"),
        exposure_hint=EXPOSURE_HINT,
        exposure_info="AgX tone mapping, toneMappingExposure = exposure_hint: chosen in the real engine, where the game adds contrast and saturation after it "
                      "(the Blender pictures in tools/stage/ucv/previews use Blender's AgX at %+.2f stop)" % PREVIEW_EV,
        lightmaps=lm,
        colliders=meta.colliders, roofs=meta.roofs, landmarks=meta.landmarks,
        probes=R.get("probes", []), probes_info=R.get("probes_info", {}),
        lights=[], lights_baked=[],
        bounds=meta.bounds,
        backdrop=bd,
        fog_hint=dict(note="Clear dry afternoon: the street has no visible haze (about 2e-5 per metre); the blue distance of the mountain is painted into the backdrop. "
                           "Keep scene fog off or very light, and off for backdrop_*.",
                      extinction_per_m=2.0e-5, color_toward_sun=[0.36, 0.42, 0.50], color_away_from_sun=[0.21, 0.29, 0.41]),
        aire=dict(calima=0.35, azul=1.0, rayos=0.3),
        aire_info="Suggested air for the game's Air (gfx/air.ts), in times Las Minas at five: a clear dry afternoon has about a third of that dust and weak light "
                  "shafts, the blue of the distance is the same. Delete the key to get the defaults.",
        cameras=dict(batter=CAMS["bateador"], **CAMS),
        shadow_hint=dict(min=[-20.0, -0.3, -62.0], max=[6.5, 18.5, 18.0],
                         note="world box (casters and receivers) for the sun shadow map: the royal palms west of the walkway are 18 m tall and their shade reaches the "
                              "school wall; the saman shades the walkway and the west half of the street"),
        piso_abierto=round(float(np.dot(E, [0.2126, 0.7152, 0.0722]) / math.pi), 3),
        vida=dict(guacamayas=True, papagayos=False, zamuros=True),
        hojas=dict(frente=0.7, paso=0.22),
        # the first fielder waits on the side of the school, out of the frame of the pitcher, so the lane of the drums stays open; the second one shows beside the pile
        terreno=dict(carroDoble=False, puestos=[[1.85, -15.6], [-0.9, -20.5], [1.0, -29.0]]),
        animados=meta.animados,
        notes=notes,
        stats=st,
    )
    tmp = os.path.join(out_dir, "stage.json.tmp")
    with open(tmp, "w") as f:
        json.dump(tidy(J), f, separators=(",", ":"), ensure_ascii=False)
    os.replace(tmp, os.path.join(out_dir, "stage.json"))
    print("stage.json written:", len(meta.colliders), "colliders", len(meta.roofs), "roofs", len(meta.landmarks), "landmarks", len(J["probes"]), "probes",
          os.path.getsize(os.path.join(out_dir, "stage.json")), "bytes")
    lmb = sum(os.path.getsize(os.path.join(OUT_STAGE, f)) for f in lm.get("files", []) if os.path.exists(os.path.join(OUT_STAGE, f)))
    sky = os.path.getsize(os.path.join(OUT_STAGE, "sky.hdr")) if os.path.exists(os.path.join(OUT_STAGE, "sky.hdr")) else 0
    print("budgets: stage.glb %.2f MB (<= 8)   lightmaps %.2f MB (<= 1.2)   sky.hdr %.2f MB (<= 2)   draw calls %d (<= 80)   tris %d (<= 75000)"
          % (st["bytes"] / 1e6, lmb / 1e6, sky / 1e6, st["draws"], st["tris"]))
    ok = True
    for good, what in ((st["bytes"] <= BUDGET["glb"], "stage.glb over 8 MB"), (lmb <= BUDGET["lightmaps"], "lightmaps over 1.2 MB"), (st["draws"] <= BUDGET["draws"], "more than 80 draw calls"),
                       (st["tris"] <= BUDGET["tris"], "more than 75000 triangles"), (sky <= BUDGET["sky"], "sky.hdr over 2 MB")):
        if not good:
            print("  BUDGET EXCEEDED:", what); ok = False
    return ok


def tidy(v):
    """Plain JSON numbers: numpy scalars become floats, float noise (14.000000000000002) is rounded away."""
    if isinstance(v, dict):
        return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [tidy(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 6)
    return v


def cfg_K():
    p = os.path.join(WORK, "backdrop.json")
    return load_json(p)["K"] if os.path.exists(p) else 1.0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
