"""Step: the leaf cluster atlas -> work/tex/u_follaje_base.webp + work/follaje.json (the painter of the UCV stage, same trees).

Here the leaves are brighter in the picture and darker in their vertex colours (CLARO), so that arboles.alumbra has room above for the street lamps."""
import cfg
from cfg import *
import numpy as np

CLARO = 2.2


def main():
    from PIL import Image
    cfg.vecino("ucv", "foliage").make(); p = os.path.join(WORK, "tex", "u_follaje_base.webp"); im = np.asarray(Image.open(p).convert("RGBA")).astype(np.float32) / 255
    lin = np.where(im[..., :3] <= .04045, im[..., :3] / 12.92, ((im[..., :3] + .055) / 1.055) ** 2.4) * CLARO; lin = lin / (1 + np.maximum(lin.max(-1, keepdims=True) - .8, 0)); q = np.clip(np.where(lin <= .0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-9) ** (1 / 2.4) - .055), 0, 1)
    Image.fromarray((np.dstack([q, im[..., 3]]) * 255 + .5).astype(np.uint8), "RGBA").save(p, quality=88, alpha_quality=92, method=5); print("u_follaje", im.shape, os.path.getsize(p) // 1024, "KB")


if __name__ == "__main__":
    main()
