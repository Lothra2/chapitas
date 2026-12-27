"""Lightmap atlas packing for the explicit charts created by meshkit.

For every atlas index the base texel density (texels per metre) is found by bisection so that all charts,
scaled by their own density factor and padded, fit a square atlas using a skyline bottom-left packer.
"""
import math
import numpy as np


def _skyline_pack(rects, W, H):
    """rects: list of (w, h). Returns list of (x, y) or None."""
    sky = [(0, 0, W)]           # segments (x, y, w)
    out = [None] * len(rects)
    order = sorted(range(len(rects)), key=lambda i: (-rects[i][1], -rects[i][0]))
    for i in order:
        w, h = rects[i]
        best = None
        for si in range(len(sky)):
            x = sky[si][0]
            if x + w > W:
                break
            # height needed across the spanned segments
            y = 0; rem = w; k = si
            while rem > 0:
                if k >= len(sky):
                    y = None; break
                y = max(y, sky[k][1]); rem -= sky[k][2]; k += 1
            if y is None or y + h > H:
                continue
            if best is None or y < best[0] or (y == best[0] and x < best[1]):
                best = (y, x, si)
        if best is None:
            return None
        y, x, si = best
        out[i] = (x, y)
        # update skyline
        new = (x, y + h, w)
        end = x + w
        k = si
        tail = []
        while k < len(sky) and sky[k][0] < end:
            sx, sy, sw = sky[k]
            if sx + sw > end:
                tail.append((end, sy, sx + sw - end))
            k += 1
        sky[si:k] = [new] + tail
        # merge neighbours of equal height
        m = []
        for s in sky:
            if m and m[-1][1] == s[1] and m[-1][0] + m[-1][2] == s[0]:
                m[-1] = (m[-1][0], m[-1][1], m[-1][2] + s[2])
            else:
                m.append(s)
        sky = m
    return out


def pack(mb, size=2048, pad=2, dmax=96.0, min_px=2, verbose=True):
    """Assign atlas rectangles to all charts and return ({group key: uv array}, info)."""
    info = {}
    atlases = sorted({c.lm for c in mb.charts})
    for lm in atlases:
        charts = [c for c in mb.charts if c.lm == lm and c.smax >= c.smin]
        if not charts:
            continue

        def sizes(D):
            r = []
            for c in charts:
                es, et = max(c.smax - c.smin, 0.0), max(c.tmax - c.tmin, 0.0)
                d = D * c.dens
                wi = max(min_px, int(math.ceil(es * d))); hi = max(min_px, int(math.ceil(et * d)))
                lim = size - 2 * pad - 2
                wi, hi = min(wi, lim), min(hi, lim)
                rot = hi > wi
                if rot:
                    wi, hi = hi, wi
                r.append((wi + 2 * pad, hi + 2 * pad, rot))
            return r

        lo, hi_d = 1.0, dmax
        best = None
        for it in range(14):
            D = (lo + hi_d) / 2
            r = sizes(D)
            area = sum(a * b for a, b, _ in r)
            pos = None if area > size * size else _skyline_pack([(a, b) for a, b, _ in r], size, size)
            if pos is None:
                hi_d = D
            else:
                lo = D; best = (D, r, pos)
        if best is None:
            D = 1.0; r = sizes(D); pos = _skyline_pack([(a, b) for a, b, _ in r], size, size)
            assert pos is not None, "lightmap packing failed"
            best = (D, r, pos)
        D, r, pos = best
        used = 0
        for c, (w, h, rot), (x, y) in zip(charts, r, pos):
            c.x, c.y, c.w, c.h, c.rot = x, y, w, h, rot
            used += w * h
        info[lm] = dict(density=round(D, 2), charts=len(charts), fill=round(used / (size * size), 3))
        if verbose:
            print(f"lightmap atlas {lm}: {len(charts)} charts, base density {D:.1f} px/m, fill {used / (size * size):.2f}")
    # ---- per-vertex uv
    cs = {c.id: c for c in mb.charts}
    n = len(mb.charts)
    A = np.zeros((n + 1, 9))      # smin, tmin, es, et, x, y, wi, hi, rot
    for c in mb.charts:
        es, et = max(c.smax - c.smin, 0.0), max(c.tmax - c.tmin, 0.0)
        wi, hi = c.w - 2 * pad, c.h - 2 * pad
        A[c.id] = (c.smin, c.tmin, es, et, c.x + pad, c.y + pad, wi, hi, 1.0 if c.rot else 0.0)
    out = {}
    for key, g in mb.groups.items():
        if g.lm < 0:
            continue
        P, UV, COL, CH, ST, BORROW, T = g.arrays()
        if len(P) == 0:
            continue
        a = A[np.where(CH >= 0, CH, n)]
        fs = np.where(a[:, 2] > 1e-9, (ST[:, 0] - a[:, 0]) / np.maximum(a[:, 2], 1e-9), 0.5)
        ft = np.where(a[:, 3] > 1e-9, (ST[:, 1] - a[:, 1]) / np.maximum(a[:, 3], 1e-9), 0.5)
        fs = np.clip(fs, 0, 1); ft = np.clip(ft, 0, 1)
        rot = a[:, 8] > 0.5
        fx = np.where(rot, ft, fs); fy = np.where(rot, fs, ft)
        # chart edges sit a quarter texel inside the outer texel centres
        px = a[:, 4] + 0.25 + fx * (a[:, 6] - 0.5)
        py = a[:, 5] + 0.25 + fy * (a[:, 7] - 0.5)
        out[key] = np.stack([px / size, py / size], 1)
    return out, info
