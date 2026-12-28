"""Contact sheet of previews: hoja.py out.jpg img1 img2 ... (two columns)."""
import sys
from PIL import Image
o, f = sys.argv[1], sys.argv[2:]; ims = [Image.open(p).convert("RGB") for p in f]; w, h = ims[0].size; n = 2; S = Image.new("RGB", (w * n, h * ((len(ims) + n - 1) // n)))
for i, im in enumerate(ims):
    S.paste(im.resize((w, h)), ((i % n) * w, (i // n) * h))
S.save(o, quality=90)
