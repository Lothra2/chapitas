"""Step: download the third-party (CC0, Poly Haven) sources of the UCV stage and write its CREDITS.md.

Files land in tools/stage/dl/ (shared with Las Minas; what is already there is not downloaded again).

    python3 fetch.py            download what is missing and write CREDITS.md into the output folder
"""
import cfg
from cfg import *
import os, sys, concurrent.futures as cf
F = cfg.generic("fetch")               # the helpers of tools/stage/fetch.py (curl with cache, API cache)

HDRIS = [("kloofendal_48d_partly_cloudy_puresky", "16k", "16k%2B",
          "sky dome, image based light and the sky behind the mountain in the backdrop (sun removed, re-oriented, regraded)")]

TEXTURES = [  # (id, resolution, used for)
    ("asphalt_02", "2k", "road surface"),
    ("dirty_concrete", "2k", "sidewalks"),
    ("concrete_pavement", "2k", "paving of the plaza and of the covered walkway"),
    ("concrete_layers_02", "2k", "board formed concrete (frames, canopy, slabs, end building, pads)"),
    ("painted_plaster_wall", "2k", "tintable painted plaster"),
    ("green_metal_rust", "2k", "painted steel: doors, furniture, the pump jacks (re-tinted)"),
    ("leafy_grass", "2k", "lawns"),
    ("dirt", "2k", "soil in the planters"),
    ("bark_brown_02", "2k", "tree trunks and branches"),
]
MODELS = []                                 # no third-party model: the leaf clusters of the crowns are painted by foliage.py


def main():
    jobs, credits = [], []
    for aid, res, folder, use in HDRIS:
        url = f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/{folder}/{aid}_{res}.hdr"
        jobs.append((url, os.path.join(DL, "hdri", f"{aid}_{res}.hdr")))
        credits.append((aid, "HDRI", f"https://polyhaven.com/a/{aid}", url, use, "sky.hdr, sky_1k.hdr, lm_*.webp, backdrop textures in stage.glb"))
    for aid, res, use in TEXTURES:
        f = F.api(f"files/{aid}")
        urls = []
        for key, short in (("Diffuse", "diff"), ("nor_gl", "nor_gl"), ("arm", "arm"), ("Displacement", "disp")):
            if key in f and res in f[key]:
                fmt = "jpg" if "jpg" in f[key][res] else list(f[key][res].keys())[0]
                u = f[key][res][fmt]["url"]
                jobs.append((u, os.path.join(DL, "tex", aid, f"{short}.{fmt}")))
                urls.append(u)
        credits.append((aid, "texture", f"https://polyhaven.com/a/{aid}", urls[0] if urls else "", use,
                        "stage.glb (maps derived from " + ", ".join(os.path.basename(u) for u in urls) + ")"))
    for aid, res, use in MODELS:
        f = F.api(f"files/{aid}")
        g = f["gltf"][res]["gltf"]
        d = os.path.join(DL, "models", aid)
        jobs.append((g["url"], os.path.join(d, os.path.basename(g["url"]))))
        for rel, inc in g.get("include", {}).items():
            jobs.append((inc["url"], os.path.join(d, rel)))
        credits.append((aid, "model", f"https://polyhaven.com/a/{aid}", g["url"], use, "stage.glb (as pixels of the foliage atlas only; no geometry of the model is shipped)"))
    with cf.ThreadPoolExecutor(6) as ex:
        ok = list(ex.map(lambda j: F.curl(*j), jobs))
    print(f"{sum(ok)}/{len(jobs)} files present")
    lines = ["# Credits: UCV stage (Escuela de Petróleo)", "",
             "All third-party source assets are from **Poly Haven** (https://polyhaven.com) and are licensed **CC0 1.0** (public domain dedication).",
             "They were downloaded by `tools/stage/ucv/fetch.py` and then cropped, made tileable, re-graded, rendered or re-packed by the stage pipeline.",
             "No other third-party artwork is used.",
             "", "| Asset | Type | Page | Downloaded file | License | Used for | Shipped in |", "|---|---|---|---|---|---|---|"]
    for aid, typ, page, url, use, where in credits:
        lines.append(f"| {aid} | {typ} | {page} | {url} | CC0 1.0 | {use} | {where} |")
    lines += ["",
              "## Made by the pipeline (no third-party source)", "",
              "- Architecture, street, plaza, covered walkways, the two pump jacks, the oil drums, the radio, the kiosk, furniture, trees and palms: procedural geometry (`tools/stage/ucv/*.py`).",
              "- The mountain, its clouds and the city in the backdrop: painted by code (`backdrop.py`); only the sky behind them comes from the HDRI above.",
              "- The glass mosaic (an original abstract composition), perforated blocks, louvre windows, sprays of leaves and flowers of the trees, hedge, shrubs, weeds, palm fronds, signs, flyers, banner, stains and street decals: painted by code (`textures.py`, `rotulos.py`, `foliage.py`, `detail.py`, `tools/stage/signs.py`).",
              "- The stage evokes a modern university campus in Caracas with original designs. No artwork, mural, sculpture, seal or logo of any real institution is reproduced, and all names on signs are generic or invented (Cafetín El Barril).",
              "",
              "## Fonts", "",
              "Lettering is rasterised by the pipeline with fonts installed on the build machine and then distorted and weathered: "
              "Inter and Inter Display (SIL Open Font License 1.1), Caladea (Apache License 2.0 / SIL OFL 1.1 depending on the packaged version), "
              "Carlito (SIL OFL 1.1), JetBrains Mono (SIL OFL 1.1), Liberation Mono (SIL OFL 1.1) and DejaVu Sans (Bitstream Vera / public domain). No font file is shipped."]
    os.makedirs(OUT_STAGE, exist_ok=True)
    with open(os.path.join(OUT_STAGE, "CREDITS.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return all(ok)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
