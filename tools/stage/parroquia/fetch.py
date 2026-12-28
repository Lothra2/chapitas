"""Step: download the third-party (CC0, Poly Haven) sources of La Parroquia and write its CREDITS.md.

Files land in tools/stage/dl/ (shared with the other places; what is already there is not downloaded again).

    python3 fetch.py            download what is missing and write CREDITS.md into the output folder"""
import cfg
from cfg import *
import os, sys, concurrent.futures as cf
F = cfg.generic("fetch")               # the helpers of tools/stage/fetch.py (curl with cache, API cache)

HDRIS = [("kloofendal_48d_partly_cloudy_puresky", "16k", "16k%2B", "only the shapes of the clouds of the night sky (its light and its colours are computed)")]
TEXTURES = [  # (id, resolution, used for)
    ("asphalt_04", "2k", "the street and the deck of the viaduct"),
    ("dirty_concrete", "2k", "sidewalk"),
    ("concrete_wall_008", "2k", "viaduct: girders, parapet, columns"),
    ("large_red_bricks", "2k", "brick of the parish and of the guard house"),
    ("painted_plaster_wall", "2k", "tintable plaster"),
    ("green_metal_rust", "2k", "painted steel: gate, lamp posts, fence, cart (re-tinted)"),
    ("dirt", "2k", "ground under the viaduct"),
    ("leafy_grass", "2k", "grass"),
    ("bark_brown_02", "2k", "trunks of the mangoes"),
]


def main():
    jobs, credits = [], []
    for aid, res, folder, use in HDRIS:
        url = f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/{folder}/{aid}_{res}.hdr"; jobs.append((url, os.path.join(DL, "hdri", f"{aid}_{res}.hdr")))
        credits.append((aid, "HDRI", f"https://polyhaven.com/a/{aid}", url, use, "sky.hdr, sky_1k.hdr, fondo.hdr, lm_*.webp, backdrop textures in stage.glb"))
    for aid, res, use in TEXTURES:
        f = F.api(f"files/{aid}"); urls = []
        for key, short in (("Diffuse", "diff"), ("nor_gl", "nor_gl"), ("arm", "arm"), ("Displacement", "disp")):
            if key in f and res in f[key]:
                fmt = "jpg" if "jpg" in f[key][res] else list(f[key][res].keys())[0]; u = f[key][res][fmt]["url"]; jobs.append((u, os.path.join(DL, "tex", aid, f"{short}.{fmt}"))); urls.append(u)
        credits.append((aid, "texture", f"https://polyhaven.com/a/{aid}", urls[0] if urls else "", use, "stage.glb (maps derived from " + ", ".join(os.path.basename(u) for u in urls) + ")"))
    with cf.ThreadPoolExecutor(6) as ex:
        ok = list(ex.map(lambda j: F.curl(*j), jobs))
    print(f"{sum(ok)}/{len(jobs)} files present")
    lines = ["# Credits: La Parroquia (calle Los Estadios, a Friday night)", "",
             "All third-party source assets are from **Poly Haven** (https://polyhaven.com) and are licensed **CC0 1.0** (public domain dedication).",
             "They were downloaded by `tools/stage/parroquia/fetch.py` and then cropped, made tileable, re-graded or re-packed by the stage pipeline.",
             "No other third-party artwork is used.",
             "", "| Asset | Type | Page | Downloaded file | License | Used for | Shipped in |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {aid} | {typ} | {page} | {url} | CC0 1.0 | {use} | {where} |" for aid, typ, page, url, use, where in credits]
    lines += ["",
              "## Made by the pipeline (no third-party source)", "",
              "- The five cars (a hatchback, a compact sedan, a big old sedan, a short four wheel drive and a pick-up) are original designs: curves, panels, wheels, cabins and lamps come from code (`coche.py`, `armado.py`, `piezas.py`, `flota.py`). They carry no make, model name or badge.",
              "- The sound systems, the hot dog cart, chairs, crates, coolers, motorbikes, the church, the gate, the guard house, the wall, the viaduct, the lamp posts and the trees: procedural geometry (`tools/stage/parroquia/*.py`).",
              "- The parking building, the light towers of the stadium, the hills and the city in the distance: modelled and rendered by code (`lejos.py`).",
              "- Paint and gaps of the cars, lamps, number plates, stickers, signs, billboards, street stains, puddles, leaves, razor wire and corrugated roofing: painted by code (`carro_tex.py`, `rotulos.py`, `decals.py`, `textures.py`, `follaje.py`).",
              "- The street is based on real plans and photographs that were only looked at: none of them is part of any file. No seal, mural, emblem, logo or advertisement of a real institution or company is reproduced. All names on signs, plates, stickers and billboards are generic or invented.",
              "", "## Fonts", "",
              "Lettering is rasterised by the pipeline with fonts installed on the build machine and then weathered: Inter Display (SIL Open Font License 1.1), Caladea (Apache License 2.0), Carlito (SIL OFL 1.1) and JetBrains Mono (SIL OFL 1.1). No font file is shipped."]
    os.makedirs(OUT_STAGE, exist_ok=True)
    with open(os.path.join(OUT_STAGE, "CREDITS.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return all(ok)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
