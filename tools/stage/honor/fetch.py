"""Step: download the CC0 sources of the Cancha de Honor stage from Poly Haven into tools/stage/dl (shared by all stages).

    python3 fetch.py            downloads what is missing
"""
import cfg
from cfg import *
import subprocess

HDRI = {"belfast_sunset_puresky": "8k"}                                         # the dusk: colour and clouds, graded in sky.py
TEX = ["concrete_wall_008", "rough_concrete", "concrete_layers_02", "dirty_concrete", "concrete_pavement", "dirt", "leafy_grass",
       "bark_brown_02", "weathered_planks", "large_red_bricks"]


def get(url, dst):
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    subprocess.run(["curl", "-sSfL", "-A", UA, "-o", tmp, url], check=True)
    os.replace(tmp, dst)
    print("got", os.path.basename(dst), os.path.getsize(dst))


def main():
    for name, res in HDRI.items():
        get("https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/%s/%s_%s.hdr" % (res, name, res), os.path.join(DL, "hdri", "%s_%s.hdr" % (name, res)))
    G = generic("fetch")
    for t in TEX:
        if not os.path.isdir(os.path.join(DL, "tex", t)):
            print("texture", t, "is missing: python3 ../fetch.py downloads the shared ones")
    return G is not None


if __name__ == "__main__":
    main()
