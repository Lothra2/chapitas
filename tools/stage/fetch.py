"""Step: download every third-party (CC0) source asset and write CREDITS.md.

Only Poly Haven (CC0) is used.  Each asset lives in its own directory under tools/stage/dl/.
API answers are cached in dl/api/ so that a re-run with everything already downloaded needs no network.

    python3 fetch.py            textures + HDRI (everything the pipeline reads)
    python3 fetch.py --models   also the candidate models (none of them is used by the shipped files)
"""
import os, sys, json, subprocess, concurrent.futures as cf
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
from common import *

API = "https://api.polyhaven.com"

HDRIS = [("table_mountain_1_puresky", "8k", "sky dome / image based light (sun disc removed, re-oriented, regraded)")]

TEXTURES = [  # (id, resolution, used for)
    ("asphalt_04", "2k", "road surface"),
    ("dirty_concrete", "2k", "sidewalks"),
    ("concrete_wall_008", "2k", "structural concrete (columns, beams, slabs, stairs)"),
    ("painted_plaster_wall", "2k", "tintable painted plaster (friso)"),
    ("blue_plaster_weathered", "2k", "turquoise weathered plaster"),
    ("peeling_painted_wall", "2k", "pink peeling painted plaster"),
    ("rough_concrete", "2k", "rough cement render (friso rustico)"),
    ("damaged_plaster", "2k", "plaster with exposed brick"),
    ("rusty_metal_sheet", "2k", "galvanised / rusty zinc roofing sheets"),
    ("painted_metal_shutter", "2k", "roll-up shutters (santamaria)"),
    ("green_metal_rust", "2k", "painted metal doors and gates (re-tinted)"),
    ("weathered_planks", "2k", "wood"),
    ("dirt", "2k", "bare soil on the hillside"),
]
UNUSED_TEXTURES = [("large_red_bricks", "1k", "colour reference while authoring the procedural clay block wall")]

# Candidate models that were downloaded while planning the dressing.  The stage ended up fully procedural, so NONE of them
# is read by the pipeline or present in any shipped file; they are listed (and recorded in CREDITS.md) for completeness.
MODELS = [  # (id, resolution, what it was a candidate for)
    ("plastic_monobloc_chair_01", "2k", "monobloc chair"),
    ("trashbag", "1k", "trash bags"),
    ("old_tyre", "1k", "tyres"),
    ("hand_truck", "1k", "hand truck beside the bodega"),
    ("wooden_broom", "1k", "broom"),
    ("small_lpg_tank", "1k", "gas cylinder"),
    ("potted_plant_01", "1k", "potted plant"),
    ("potted_plant_02", "1k", "potted plant"),
    ("potted_plant_04", "1k", "potted plant"),
    ("covered_car", "2k", "car under a tarp"),
    ("dirty_football", "1k", "old ball on the sidewalk"),
    ("weed_plant_02", "1k", "weeds in cracks"),
    ("island_tree_02", "1k", "tree foliage"),
    ("shrub_03", "1k", "shrubs on the hillside"),
]


def curl(url, out):
    if os.path.exists(out) and os.path.getsize(out) > 200:
        return True
    os.makedirs(os.path.dirname(out), exist_ok=True)
    r = subprocess.run(["curl", "-s", "-f", "-L", "-m", "900", "-A", UA, "-o", out + ".part", url])
    if r.returncode == 0 and os.path.exists(out + ".part"):
        os.replace(out + ".part", out)
        return True
    print("FAILED", url)
    return False


def api(path):
    """Poly Haven API with a small on-disk cache (dl/api/<path>.json)."""
    cp = os.path.join(DL, "api", path.replace("/", "_") + ".json")
    if os.path.exists(cp):
        with open(cp) as fh:
            return json.load(fh)
    r = subprocess.run(["curl", "-s", "-f", "-m", "60", "-A", UA, f"{API}/{path}"], capture_output=True)
    j = json.loads(r.stdout.decode("utf-8"))
    os.makedirs(os.path.dirname(cp), exist_ok=True)
    with open(cp, "w") as fh:
        json.dump(j, fh)
    return j


def main():
    with_models = "--models" in sys.argv
    jobs = []
    credits = []
    for aid, res, use in HDRIS:
        url = f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/{res}/{aid}_{res}.hdr"
        jobs.append((url, os.path.join(DL, "hdri", f"{aid}_{res}.hdr")))
        credits.append((aid, "HDRI", f"https://polyhaven.com/a/{aid}", url, use, "sky.hdr, sky_1k.hdr, lm_*.webp, backdrop textures in stage.glb"))
    for aid, res, use in TEXTURES + UNUSED_TEXTURES:
        used = (aid, res, use) in TEXTURES
        f = api(f"files/{aid}")
        urls = []
        for key, short in (("Diffuse", "diff"), ("nor_gl", "nor_gl"), ("arm", "arm"), ("Displacement", "disp")):
            if key in f and res in f[key]:
                fmt = "jpg" if "jpg" in f[key][res] else list(f[key][res].keys())[0]
                u = f[key][res][fmt]["url"]
                if used:
                    jobs.append((u, os.path.join(DL, "tex", aid, f"{short}.{fmt}")))
                urls.append(u)
        note = "stage.glb (diffuse, normal and AO/rough/metal maps: " + ", ".join(os.path.basename(u) for u in urls) + ")" if used else "not shipped"
        credits.append((aid, "texture", f"https://polyhaven.com/a/{aid}", urls[0] if urls else "", use, note))
    for aid, res, use in MODELS:
        url = f"https://dl.polyhaven.org/file/ph-assets/Models/gltf/{res}/{aid}/{aid}_{res}.gltf"
        if with_models:
            f = api(f"files/{aid}")
            g = f["gltf"][res]["gltf"]
            d = os.path.join(DL, "models", aid)
            jobs.append((g["url"], os.path.join(d, os.path.basename(g["url"]))))
            for rel, inc in g.get("include", {}).items():
                jobs.append((inc["url"], os.path.join(d, rel)))
            url = g["url"]
        credits.append((aid, "model", f"https://polyhaven.com/a/{aid}", url, use, "not shipped (candidate, unused)"))
    with cf.ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(lambda j: curl(*j), jobs))
    print(f"{sum(ok)}/{len(jobs)} files present")
    lines = ["# Credits: Las Minas stage and props", "",
             "All third-party source assets are from **Poly Haven** (https://polyhaven.com) and are licensed **CC0 1.0** (public domain dedication).",
             "They were downloaded by `tools/stage/fetch.py` and then cropped, made tileable, re-graded and re-packed by the stage pipeline.",
             "No other third-party artwork is used.  Rows marked *not shipped* were downloaded while the stage was being planned and are not part of any file in `public/`.",
             "", "| Asset | Type | Page | Downloaded file | License | Used for | Shipped in |", "|---|---|---|---|---|---|---|"]
    for aid, typ, page, url, use, where in credits:
        lines.append(f"| {aid} | {typ} | {page} | {url} | CC0 1.0 | {use} | {where} |")
    lines += ["",
              "## Made by the pipeline (no third-party source)", "",
              "- Architecture, street, car, poles and cables, roofs, the far backdrop (valley, hills with ranchos, the ridge): procedural geometry (`stage_build.py`, `stage_detail.py`, `stage_car.py`, `backdrop.py`).",
              "- The hollow clay block wall, fabric, the sign / poster / mural atlas (`rotulos`), the plant atlas (`follaje`), the street decals (oil, patches, manholes, cracks): painted by code (`textures.py`, `signs.py`).",
              "- Props (gavera, chapa, palo, botella): procedural geometry and textures (`props_build.py`).",
              "- All brand and business names are invented for this game (Guacamaya, Turpial, Tómate Otra, El Ávila, Malta Catuche, Chamo Cola, Abasto El Pana, Bodega La Esquina de Goleo, Herrería El Gian).",
              "",
              "## Fonts", "",
              "Lettering on signs, posters, caps and labels is rasterised by the pipeline with fonts installed on the build machine and then distorted, weathered and chipped: "
              "Inter and Inter Display (SIL Open Font License 1.1), Caladea (Apache License 2.0 / SIL OFL 1.1 depending on the packaged version), "
              "Liberation Serif (SIL OFL 1.1) and DejaVu Sans Condensed (Bitstream Vera / public domain). No font file is shipped."]
    with open(os.path.join(OUT_STAGE, "CREDITS.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return all(ok)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
