"""Step: export stage.glb and stage.json of the Cancha de Honor stage.

Same files and the same contract as the other stages (the GLB writer is the shared one in tools/stage/stage_export.py) plus what a wide
court under floodlights adds: `terreno`, `menudo`, `noche`, sun.disco = false, sun.alcance (the edge of the beam) and the prize arco (a mouth, not a sphere).

    python3 export.py            writes public/assets/stage/honor/stage.glb and stage.json (atomically)
    python3 export.py --dry      writes them to work/export_dry/ instead (sizes, draw calls and simulation before a bake)
"""
import cfg
from cfg import *
import os, sys, json, math
import numpy as np
import stage_export as SE

EXPOSURE_HINT = 1.85            # toneMappingExposure for AgX, chosen in the real engine
BUDGET = dict(tris=90000, draws=85, glb=8e6, lightmaps=1.2e6, sky=2e6)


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
    E = np.array(skyj["E_sky_h"])
    bd = dict(meta.backdrop)
    bd["factor"] = cfg_K()
    bd["note"] = ("Unlit shells around the batting camera: El Avila at nightfall with the lit cross and the lights of the city (backdrop_avila) and a low ring of hills, trees, "
                  "windows and the light towers of the baseball stadium (backdrop_fondo). Textures hold scene radiance divided by `factor`; fog off, no shadows.")
    notes = [
        "Lightmaps hold L = E/pi of ALL diffuse light except the direct key light: dusk sky, every baked lamp, light bounced by the court. Use them as lightMap with "
        "intensity PI*Lmax and do not add diffuse IBL on lightmapped meshes (specular IBL only).",
        "The sun of this place is the bank of floodlights behind the east stand (three tall poles): a directional key light without a disc in the sky (sun.disco false) "
        "whose beam ends at the edge of the court: sun.alcance {centro, r0, r1}, full inside r0 and nothing outside r1, measured from the line through centro toward the light. "
        "The bake used the same beam.",
        "lights_baked lists the lamps that are already in the lightmaps and probes; nothing to create at run time.",
        "red_norte is the net of the goal at the back (the prize arco): one connected 23 x 13 grid for the back plus top and sides, no lightmap: the game shakes it.",
        "follaje: leaf cards with authored normals that point out of their crown, no lightmap, alpha tested.",
        "Meshes with extras decal:true sit 3 to 8 mm in front of the surface whose lightmap they reuse: polygonOffset, no depth write, no shadow.",
        "Boxes named poste_red and poste_banco are under the floor on purpose: no physics, only places where nobody walks.",
        "The court is sunken 3.4 m: the plaza is level with the top row of the east and south stands.",
    ]
    J = dict(
        name=STAGE_ID, title=TITLE, units="meters", up="+Y",
        files=["stage.glb"],
        terreno=meta.terreno, menudo=meta.menudo, noche=meta.noche,
        sun=dict(dir_to_sun=[round(float(x), 5) for x in sd], color=[round(float(x), 4) for x in skyj["sun_color"]], intensity=SUN_STRENGTH,
                 elevation_deg=SUN_ELEV_DEG, disco=False, alcance=meta.alcance),
        sky="sky.hdr", sky_1k="sky_1k.hdr",
        sky_info=dict(convention="three.js equirect (u=atan2(z,x)/2pi+0.5, v=asin(y)/pi+0.5), no rotation needed", intensity=1.0,
                      source=skyj.get("source"), E_sky_horizontal=skyj.get("E_sky_h"), size=[1792, 896]),
        exposure_hint=EXPOSURE_HINT,
        lightmaps=lm,
        colliders=meta.colliders, roofs=meta.roofs, landmarks=meta.landmarks,
        probes=R.get("probes", []), probes_info=R.get("probes_info", {}),
        lights=[], lights_baked=meta.lights,
        bounds=meta.bounds,
        backdrop=bd,
        aire=dict(calima=0.18, azul=0.4, rayos=0.25),
        cameras=dict(batter=CAMS["bateador"], **CAMS),
        shadow_hint=dict(min=[-20.8, -0.3, -36.4], max=[20.0, 9.5, 10.5], note="world box (casters and receivers) for the shadow map of the key light: the court, the stands and the people"),
        piso_abierto=1.0,             # the lamps light the floor, not the sky: at a low angle it mirrors the stands, the trees and the green cloth
        vida=dict(guacamayas=False, papagayos=False, zamuros=False),
        animados=meta.animados,
        gentio=__import__("gentio").lugares(),
        notes=notes,
        stats=st,
    )
    tmp = os.path.join(out_dir, "stage.json.tmp")
    with open(tmp, "w") as f:
        json.dump(tidy(J), f, separators=(",", ":"), ensure_ascii=False)
    os.replace(tmp, os.path.join(out_dir, "stage.json"))
    print("stage.json written:", len(meta.colliders), "colliders", len(meta.roofs), "roofs", len(meta.landmarks), "landmarks", len(J["probes"]), "probes",
          os.path.getsize(os.path.join(out_dir, "stage.json")), "bytes")
    size = lambda p: os.path.getsize(p) if os.path.exists(p) else 0
    lmb = sum(size(os.path.join(OUT_STAGE, f)) for f in lm.get("files", []))
    sky = size(os.path.join(OUT_STAGE, "sky.hdr"))
    print("budgets: stage.glb %.2f MB (<= 8)   lightmaps %.2f MB (<= 1.2)   sky.hdr %.2f MB (<= 2)   draw calls %d (<= %d)   tris %d (<= %d)"
          % (st["bytes"] / 1e6, lmb / 1e6, sky / 1e6, st["draws"], BUDGET["draws"], st["tris"], BUDGET["tris"]))
    ok = True
    for good, what in ((st["bytes"] <= BUDGET["glb"], "stage.glb"), (lmb <= BUDGET["lightmaps"], "lightmaps"), (st["draws"] <= BUDGET["draws"], "draw calls"),
                       (st["tris"] <= BUDGET["tris"], "triangles"), (sky <= BUDGET["sky"], "sky.hdr")):
        if not good:
            print("  BUDGET EXCEEDED:", what); ok = False
    return ok


def tidy(v):
    """Plain JSON numbers: numpy scalars become floats, float noise is rounded away."""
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
