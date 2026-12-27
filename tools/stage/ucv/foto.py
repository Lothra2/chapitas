"""Step (optional): the picture of the place for the game's menu, public/assets/stage/ucv/foto.webp (800 x 450).

It is cut out of the path traced preview of the batting camera (previews/bateador_view.png, written by
`../preview.py --final`).  An existing foto.webp is kept unless --force is given: the game team may have replaced it
with a screenshot taken in the game, with people in it.
"""
import cfg
from cfg import *
import os, sys
from PIL import Image


def main():
    src = os.path.join(PREV, "bateador_view.png")
    dst = os.path.join(OUT_STAGE, "foto.webp")
    if not os.path.exists(src):
        print("no", src, "- run the previews first"); return 1
    if os.path.exists(dst) and "--force" not in sys.argv:
        print("kept the existing", dst); return 0
    im = Image.open(src).convert("RGB")
    w, h = im.size
    ch = int(round(h * 0.86))                    # the upper part: the mountain, the pump jacks and the mosaic, less asphalt
    cw = int(round(ch * 16 / 9))
    x0 = min(w - cw, (w - cw) // 2 + int(0.03 * w))
    im = im.crop((x0, 0, x0 + cw, ch)).resize((800, 450), Image.LANCZOS)
    tmp = dst + ".tmp.webp"
    im.save(tmp, "WEBP", quality=86, method=6)
    os.replace(tmp, dst)
    print("wrote", dst, os.path.getsize(dst), "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
