"""Step (after the bake): smooths the light of long thin pieces.

The denoiser of the bake works on the whole atlas.  A pier cap is a strip a dozen texels wide between other pieces, there it takes the noise of the
samples for detail and leaves it, and the cap looks like gravel.  This averages every face of those pieces with its own neighbours only.

    python3 limpia.py        rewrites the lightmaps that needed it (running it again changes nothing that can be seen)"""
import cfg
from cfg import *
import io
import numpy as np, cv2
from PIL import Image
import stage_export

MATERIALES = ("viaducto", "friso"); ATLAS = (1,); TOPE = 1.2e6; RUIDO = 3.0; SIGMA = 3.0; BORDE = 4


def main():
    B = stage_export.load_build(); mb, lmuv = B["mb"], B["lmuv"]
    for at in ATLAS:
        p = os.path.join(OUT_STAGE, "lm_%d.webp" % at); I = np.asarray(Image.open(p).convert("RGB")).astype(np.float32); N = I.shape[0]; ocupado = np.zeros((N, N), np.uint8); grupos = []
        for k in sorted(mb.groups):
            if k[2] != at or k not in lmuv:
                continue
            P, _, _, CH, _, _, T = mb.groups[k].arrays(); U = np.asarray(lmuv[k]); U = np.round(np.stack([U[:, 0], 1 - U[:, 1]], 1) * N * 16).astype(np.int32)
            for t in T:
                cv2.fillConvexPoly(ocupado, U[t], 1, shift=4)
            if k[1] in MATERIALES:
                n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); n = np.round(n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None] * 2.4).astype(int); _, inv = np.unique(np.column_stack([CH[T[:, 0]], n]), axis=0, return_inverse=True); inv = inv.reshape(-1)
                grupos += [(k[1], U, T[inv == j]) for j in range(inv.max() + 1)]
        O = I.copy(); hechos = 0
        for mat, U, T in grupos:
            q = U[T].reshape(-1, 2) / 16; x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - BORDE - 2, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + BORDE + 2, N); m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            for t in T:
                cv2.fillConvexPoly(m, U[t] - np.array([x0, y0]) * 16, 1, shift=4)
            dentro = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
            if dentro.sum() < 40:
                continue
            a = I[y0:y1, x0:x1]; r = np.abs(a - cv2.medianBlur(a.astype(np.uint8), 5).astype(np.float32)).mean(2)[dentro].mean()
            if r < RUIDO:
                continue
            w = dentro.astype(np.float32); s = SIGMA if min(m.shape) > 8 else SIGMA / 2; f = cv2.GaussianBlur(a * w[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-4)[..., None]
            libre = (cv2.dilate(m, np.ones((2 * BORDE + 1,) * 2, np.uint8)) > 0) & ((m > 0) | (ocupado[y0:y1, x0:x1] == 0)) & (cv2.GaussianBlur(w, (0, 0), s) > 1e-3); O[y0:y1, x0:x1][libre] = f[libre]; hechos += 1; print("  %s atlas %d (%d, %d) %d texels, noise %.1f" % (mat, at, x0, y0, dentro.sum(), r))
        if hechos:
            otro = sum(os.path.getsize(os.path.join(OUT_STAGE, "lm_%d.webp" % i)) for i in (0, 1) if i != at); im = Image.fromarray(np.clip(np.round(O), 0, 255).astype(np.uint8))
            for q in (96, 95, 94, 93, 92, 91, 90):
                b = io.BytesIO(); im.save(b, "WEBP", quality=q, method=6)
                if otro + b.tell() <= TOPE * .985:
                    break
            with open(p + ".tmp", "wb") as h:
                h.write(b.getvalue())
            os.replace(p + ".tmp", p); print("lm_%d.webp: %d faces smoothed, %d bytes, quality %d" % (at, hechos, b.tell(), q))


if __name__ == "__main__":
    main()
