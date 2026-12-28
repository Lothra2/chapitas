"""Step: download the CC0 sources of the Cancha de Honor stage from Poly Haven into tools/stage/dl (shared by all stages) and write CREDITS.md.

    python3 fetch.py            downloads what is missing, writes public/assets/stage/honor/CREDITS.md
    python3 fetch.py --creditos only the credits
"""
import cfg
from cfg import *
import subprocess, sys

HDRI = {"belfast_sunset_puresky": "8k"}                                         # the dusk: colour and clouds, graded in sky.py
TEX = dict(
    concrete_layers_02="board marked concrete of the stands, the porticos and the roof",
    rough_concrete="grain of the painted court and of the worn concrete",
    dirty_concrete="floor of the court under the paint, smooth walls",
    concrete_pavement="cracks and grain of the court, plaza",
    dirt="bare ground under the trees",
    leafy_grass="grass around the court",
    bark_brown_02="trunks and limbs of the trees",
    weathered_planks="team benches and crates",
)
FILES = ("diff", "nor_gl", "arm", "disp")
WEB = "https://polyhaven.com/a/"
SRC = "https://dl.polyhaven.org/file/ph-assets/"


def get(url, dst):
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    subprocess.run(["curl", "-sSfL", "-A", UA, "-o", tmp, url], check=True)
    os.replace(tmp, dst)
    print("got", os.path.basename(dst), os.path.getsize(dst))


def creditos():
    L = ["# Credits: Cancha de Honor stage (UCV, nightfall)", "",
         "All third-party source assets are from **Poly Haven** (https://polyhaven.com) and are licensed **CC0 1.0** (public domain dedication).",
         "They were downloaded by `tools/stage/honor/fetch.py` and then cropped, made tileable, re-graded, rendered or re-packed by the stage pipeline.",
         "No other third-party artwork is used.", "",
         "| Asset | Type | Page | Downloaded file | License | Used for | Shipped in |", "|---|---|---|---|---|---|---|"]
    for n, r in HDRI.items():
        L.append("| %s | HDRI | %s%s | %sHDRIs/hdr/%s/%s_%s.hdr | CC0 1.0 | sky at nightfall, light of the sky and the sky behind the mountain (mirrored, turned, re-graded) | sky.hdr, sky_1k.hdr, lm_*.webp, backdrop textures in stage.glb |" % (n, WEB, n, SRC, r, n, r))
    for n, uso in TEX.items():
        L.append("| %s | texture | %s%s | %sTextures/jpg/2k/%s/%s_diff_2k.jpg | CC0 1.0 | %s | stage.glb (maps derived from %s) |" % (n, WEB, n, SRC, n, n, uso, ", ".join("%s_%s_2k.jpg" % (n, f) for f in FILES)))
    L += ["", "## Made by the pipeline (no third-party source)", "",
          "- The court, the three stands, the porticos and the roof, the goals and their nets, the fence, the lamps, the end of the Olympic tribune, the parking building, the benches, the boombox, the bicycles and the trees: procedural geometry (`tools/stage/honor/*.py`), measured on public plans and photographs. No photograph is shipped.",
          "- The mountain with the lit cross and the hotel, the lights of the city and the towers of the baseball stadium: painted by code (`backdrop.py`); only the sky behind them comes from the HDRI above.",
          "- Paint of the court, stains, leaves, twigs, signs, sponsor boards, flyers, graffiti, banner, bibs and the scoreboard: painted by code (`textures.py`, `foliage.py`, `letreros.py`, `tools/stage/signs.py`).",
          "- The stage evokes a real sports court of a university campus in Caracas. No artwork, sculpture, seal or logo of any real institution or team is reproduced, and all the brands and names on the signs are invented.",
          "", "## Sound", "",
          "- `amb_honor_noche` and `premio_arco` are built by `tools/audio/ambience_honor.py`: synthesis by code plus the CC0 recordings listed in the credits of the game's audio.",
          "", "## Fonts", "",
          "Lettering is rasterised by the pipeline with fonts installed on the build machine and then distorted and weathered: Inter and Inter Display (SIL Open Font License 1.1), Caladea (Apache License 2.0 / SIL OFL 1.1 depending on the packaged version), Carlito (SIL OFL 1.1) and DejaVu Sans (Bitstream Vera / public domain). No font file is shipped.", ""]
    os.makedirs(OUT_STAGE, exist_ok=True)
    with open(os.path.join(OUT_STAGE, "CREDITS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("CREDITS.md written")


def main():
    creditos()
    if "--creditos" in sys.argv:
        return
    for name, res in HDRI.items():
        get(SRC + "HDRIs/hdr/%s/%s_%s.hdr" % (res, name, res), os.path.join(DL, "hdri", "%s_%s.hdr" % (name, res)))
    for t in TEX:
        for f in FILES:
            get(SRC + "Textures/jpg/2k/%s/%s_%s_2k.jpg" % (t, t, f), os.path.join(DL, "tex", t, f + ".jpg"))


if __name__ == "__main__":
    main()
