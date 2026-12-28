"""Detail / dressing pass for the Las Minas stage: grilles, windows, doors, shutters, balconies, corrugated zinc
roofs and everything that lives on the roofs.  All functions build into a meshkit.MB (numpy only)."""
import math, random, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import numpy as np
from meshkit import V, unit
import matlib
from layout import PAL, CURB_H

OX = (0.22, 0.10, 0.05)          # rust
ALU = (0.55, 0.56, 0.57)


# =================================================================================================
# small primitives
# =================================================================================================
def rod(mb, a, b, w, d=None, chart=None, st=(0, 0), col=None, up=None, uvs=0.0, caps=False):
    """4-sided bar from a to b (cross section w x d), flat shaded; lightmap point borrowed from chart/st."""
    a = np.asarray(a, float); b = np.asarray(b, float); d = w if d is None else d
    ax = b - a; L = np.linalg.norm(ax)
    if L < 1e-6:
        return
    ax = ax / L
    if up is None:
        up = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([0, 1.0, 0])
    ex = unit(np.cross(ax, up)); ey = np.cross(ex, ax)
    cs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    c0 = [a + ex * (cx * w / 2) + ey * (cy * d / 2) for cx, cy in cs]; c1 = [p + ax * L for p in c0]
    P = []; T = []; UV = []
    side = [w, d, w, d]; acc = 0.0
    for i in range(4):
        j = (i + 1) % 4; k = len(P)
        P += [c0[j], c0[i], c1[i], c1[j]]; T += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
        UV += [[0, acc + side[i]], [0, acc], [L, acc], [L, acc + side[i]]]
        acc += side[i]
    if caps:
        k = len(P); P += [c0[0], c0[1], c0[2], c0[3]]; T += [[k, k + 1, k + 2], [k, k + 2, k + 3]]; UV += [[0, 0]] * 4
        k = len(P); P += [c1[3], c1[2], c1[1], c1[0]]; T += [[k, k + 1, k + 2], [k, k + 2, k + 3]]; UV += [[0, 0]] * 4
    n = len(P)
    P = mb._xf(P)
    ch = None if mb.nolm else chart
    mb.g().add(P, np.asarray(UV) * uvs, mb.col if col is None else col, ch, np.tile(np.asarray(st, float), (n, 1)), T, ch is not None)


def wbox(mb, P, u0, u1, v0, v1, t0, t1, faces="FTBLR", chart=None, st=None, col=None, mat=None):
    """Box in wall coordinates (u along, v up, t outward).  chart=None + st -> borrowed point; chart='new' -> own chart."""
    old = mb.mat
    if mat:
        mb.mat = mat
    s = matlib.uvs(mb.mat)
    du, dv, dt = u1 - u0, v1 - v0, t1 - t0
    F = {"F": ([P(u0, v0, t1), P(u1, v0, t1), P(u1, v1, t1), P(u0, v1, t1)], du, dv),
         "K": ([P(u1, v0, t0), P(u0, v0, t0), P(u0, v1, t0), P(u1, v1, t0)], du, dv),
         "T": ([P(u0, v1, t1), P(u1, v1, t1), P(u1, v1, t0), P(u0, v1, t0)], du, dt),
         "B": ([P(u0, v0, t0), P(u1, v0, t0), P(u1, v0, t1), P(u0, v0, t1)], du, dt),
         "L": ([P(u0, v0, t0), P(u0, v0, t1), P(u0, v1, t1), P(u0, v1, t0)], dt, dv),
         "R": ([P(u1, v0, t1), P(u1, v0, t0), P(u1, v1, t0), P(u1, v1, t1)], dt, dv)}
    own = mb.new_chart() if chart == "new" else None
    off = 0.0
    for f in faces:
        pts, a, b = F[f]
        if a <= 1e-6 or b <= 1e-6:
            continue
        uv = np.array([[0, 0], [a, 0], [a, b], [0, b]]) * s
        if own is not None:
            mb.quad(*pts, chart=own, st=[[off, 0], [off + a, 0], [off + a, b], [off, b]], uv=uv, col=col)
            off += a + 0.05
        elif chart is not None and st is not None:
            mb.quad(*pts, chart=chart, st=[st] * 4, uv=uv, col=col)
        else:
            mb.quad(*pts, uv=uv, col=col, chart=None if mb.nolm else "new")
    mb.mat = old
    return own


def _hole(hi):
    a0, b0, a1, b1 = hi["inner"]
    return hi["P"], hi["u0"], hi["v0"], hi["w"], hi["h"], hi["depth"], hi["chart"], ((a0 + a1) / 2, (b0 + b1) / 2)


def back_quad(mb, hi, mat, col=(1, 1, 1), part=(0, 0, 1, 1), t_extra=0.0, uv_local=False):
    """Back plane of an opening (fraction part = fu0, fv0, fu1, fv1)."""
    P, u0, v0, w, h, dp, ch, _ = _hole(hi)
    a0, b0, a1, b1 = hi["inner"]
    f = part
    U0, U1 = u0 + w * f[0], u0 + w * f[2]; V0, V1 = v0 + h * f[1], v0 + h * f[3]
    S0, S1 = a0 + (a1 - a0) * f[0], a0 + (a1 - a0) * f[2]; T0, T1 = b0 + (b1 - b0) * f[1], b0 + (b1 - b0) * f[3]
    old = mb.mat; mb.mat = mat
    s = matlib.uvs(mat)
    t = -(dp + t_extra)
    mb.quad(P(U0, V0, t), P(U1, V0, t), P(U1, V1, t), P(U0, V1, t), chart=ch, st=[[S0, T0], [S1, T0], [S1, T1], [S0, T1]],
            uv=np.array([[U0, V0], [U1, V0], [U1, V1], [U0, V1]]) * s, col=np.append(np.asarray(col, float)[:3], 1.0))
    mb.mat = old


def fquad(mb, p0, p1, p2, p3, toward, **kw):
    """Quad whose front side faces the point 'toward' (p0 -> p1 stays the u direction)."""
    p = [np.asarray(q, float) for q in (p0, p1, p2, p3)]
    n = np.cross(p[1] - p[0], p[3] - p[0])
    if n @ (np.asarray(toward, float) - p[0]) < 0:
        p = [p[1], p[0], p[3], p[2]]
        for k in ("st", "uv"):
            if kw.get(k) is not None:
                v = kw[k]; kw[k] = [v[1], v[0], v[3], v[2]]
    return mb.quad(*p, **kw)


def room(mb, hi, depth=2.2, mu=(0.6, 0.6), mt=0.3, wall=("bloque", (0.8, 0.78, 0.76)), floor=("concreto", (0.6, 0.58, 0.55)),
         ceil=("concreto", (0.62, 0.6, 0.58)), dens=0.35, back=None):
    """Dim room behind an opening: floor, ceiling, side walls and back wall, lightmapped at reduced density.
    The darkness comes from the bake (little sky reaches it), not from a black material.
    Returns dict with the bounds in wall coordinates and fl(u, t) -> (chart, st) for props that borrow the floor lighting."""
    P, u0, v0, w, h, dp, ch, st = _hole(hi)
    W, HF = hi.get("lim", (1e9, 1e9))
    ul = hi.get("ulim", (0.14, W - 0.14))
    ua, ub = max(u0 - mu[0], ul[0]), min(u0 + w + mu[1], ul[1])
    va, vb = 0.02 if v0 > 0.05 else v0, min(v0 + h + mt, HF - 0.06)
    t0, t1 = -(dp + (0.012 if v0 > 0.05 else 0.0)), -(dp + depth)
    c = P((ua + ub) / 2, (va + vb) / 2, (t0 + t1) / 2)
    old = (mb.mat, mb.col.copy(), mb.dens)
    mb.set(dens=old[2] * dens)

    def q(a, b, c_, d, mc, st_=None):
        mb.set(mat=mc[0], col=mc[1])
        return fquad(mb, a, b, c_, d, c, uvs=matlib.uvs(mc[0]), st=st_)
    D = t0 - t1
    chf = q(P(ua, va, t0), P(ub, va, t0), P(ub, va, t1), P(ua, va, t1), floor, [[0, 0], [ub - ua, 0], [ub - ua, D], [0, D]])
    q(P(ua, vb, t0), P(ub, vb, t0), P(ub, vb, t1), P(ua, vb, t1), ceil)
    q(P(ua, va, t1), P(ua, va, t0), P(ua, vb, t0), P(ua, vb, t1), wall)
    q(P(ub, va, t0), P(ub, va, t1), P(ub, vb, t1), P(ub, vb, t0), wall)
    chb = q(P(ua, va, t1), P(ub, va, t1), P(ub, vb, t1), P(ua, vb, t1), back or wall, [[0, 0], [ub - ua, 0], [ub - ua, vb - va], [0, vb - va]])
    mb.set(mat=old[0], col=old[1], dens=old[2])
    return dict(P=P, ua=ua, ub=ub, va=va, vb=vb, t0=t0, t1=t1, c=c, fl=lambda u, t: (chf, (u - ua, t0 - t)), bk=lambda u, v: (chb, (u - ua, v - va)))


def ball(mb, c, r, n=8, m=5, col=None):
    """Small UV sphere (no lightmap unless the builder state says otherwise; used for bulbs)."""
    c = np.asarray(c, float)
    P = [c + (0, 0, -r)]
    for i in range(1, m):
        th = -np.pi / 2 + np.pi * i / m
        for j in range(n):
            ph = 2 * np.pi * j / n
            P.append(c + r * np.array([math.cos(th) * math.cos(ph), math.cos(th) * math.sin(ph), math.sin(th)]))
    P.append(c + (0, 0, r))
    T = []
    for j in range(n):
        T.append([0, 1 + (j + 1) % n, 1 + j])
        T.append([len(P) - 1, 1 + (m - 2) * n + j, 1 + (m - 2) * n + (j + 1) % n])
    for i in range(m - 2):
        for j in range(n):
            a_ = 1 + i * n + j; b_ = 1 + i * n + (j + 1) % n; c_ = b_ + n; d_ = a_ + n
            T += [[a_, b_, c_], [a_, c_, d_]]
    k = len(P)
    mb.g().add(mb._xf(P), np.zeros((k, 2)), mb.col if col is None else col, None, np.zeros((k, 2)), T, False)


# =================================================================================================
# grilles
# =================================================================================================
def reja(mb, hi, style, col, rng, lod=0):
    P, u0, v0, w, h, dp, ch, st = _hole(hi)
    old = (mb.mat, mb.col.copy())
    mb.set(mat="hierro", col=col)
    R = lambda a, b, s=0.012, d=None: rod(mb, a, b, s, d, chart=ch, st=st)
    m = 0.015
    ua, ub, va, vb = u0 + m, u0 + w - m, v0 + m, v0 + h - m
    nb = max(2, int(round((ub - ua) / (0.115 if lod == 0 else 0.15))))
    us = np.linspace(ua, ub, nb + 1)
    if style == "belly":
        prof = [(1.0, 0.0), (0.46, 0.0), (0.30, 0.12), (0.07, 0.16), (0.0, 0.02)]
        t = 0.012
        for u in us:
            pts = [P(u, va + (vb - va) * f, t + b) for f, b in prof]
            for a, b in zip(pts[:-1], pts[1:]):
                R(a, b)
        for f, b in ((1.0, 0.0), (0.46, 0.0), (0.07, 0.16), (0.0, 0.02)):
            vv = va + (vb - va) * f
            R(P(ua, vv, t + b), P(ub, vv, t + b), 0.007, 0.028)
    else:
        t = -0.03
        gap = (u0 + w * 0.5 - 0.21, u0 + w * 0.5 + 0.21, va + 0.30) if style == "counter" else None
        for u in us:
            if gap and gap[0] - 0.02 < u < gap[1] + 0.02:
                R(P(u, gap[2], t), P(u, vb, t))
            else:
                R(P(u, va, t), P(u, vb, t))
        v1, v2 = va + (vb - va) * 0.30, va + (vb - va) * 0.70
        for vv in [va, vb] + ([v1, v2] if h > 0.8 else []):
            R(P(ua, vv, t), P(ub, vv, t), 0.007, 0.028)
        if gap:
            R(P(gap[0], gap[2], t), P(gap[1], gap[2], t), 0.007, 0.028)
        if lod == 0 and h > 0.8 and style != "counter":
            pat = rng.choice(["x", "x", "o", "none"])
            if pat == "x":
                for i in range(0, nb, 2):
                    j = min(i + 2, nb)
                    R(P(us[i], v1, t), P(us[j], v2, t), 0.009)
                    R(P(us[i], v2, t), P(us[j], v1, t), 0.009)
            elif pat == "o":
                vm = (v1 + v2) / 2
                for i in range(0, nb):
                    uc = (us[i] + us[i + 1]) / 2; r = (us[i + 1] - us[i]) / 2 - 0.006
                    ang = np.linspace(0, 2 * np.pi, 9)
                    pts = [P(uc + r * math.cos(a), vm + r * math.sin(a), t) for a in ang]
                    for a, b in zip(pts[:-1], pts[1:]):
                        R(a, b, 0.008)
    mb.set(mat=old[0], col=old[1])


# =================================================================================================
# windows / doors / shutters / balconies
# =================================================================================================
ROOMC = [(0.78, 0.72, 0.58), (0.62, 0.74, 0.70), (0.80, 0.66, 0.60), (0.74, 0.76, 0.66), (0.82, 0.80, 0.74)]
CURTAINS = [(0.80, 0.78, 0.70), (0.78, 0.55, 0.55), (0.82, 0.74, 0.42), (0.50, 0.62, 0.74), (0.72, 0.70, 0.66), (0.55, 0.70, 0.52)]


def window(mb, hi, ex, rng, lod=0, meta=None, M=None):
    P, u0, v0, w, h, dp, ch, st = _hole(hi)
    kind = ex.get("glass") or rng.choice(["slide", "slide", "louver", "louver", "curtain", "curtain", "open"])
    fc = ex.get("frame_col", ALU)
    tb = -dp + 0.012
    R = lambda a, b, s=0.03, d=0.02, c=fc: rod(mb, a, b, s, d, chart=ch, st=st, col=np.append(np.asarray(c, float), 1.0))
    old = (mb.mat, mb.col.copy())
    if kind == "slide":
        back_quad(mb, hi, "vidrio")
    elif kind == "louver":
        back_quad(mb, hi, "interior")
        n = max(4, int(h / 0.105))
        mb.set(mat="vidrio", col=(1, 1, 1))
        for k in range(n):
            va = v0 + 0.03 + (h - 0.06) * k / n; vb2 = va + (h - 0.06) / n * 0.92
            for (ua, ub) in ((u0 + 0.03, u0 + w / 2 - 0.015), (u0 + w / 2 + 0.015, u0 + w - 0.03)):
                mb.quad(P(ua, va, -dp + 0.085), P(ub, va, -dp + 0.085), P(ub, vb2, -dp + 0.02), P(ua, vb2, -dp + 0.02), chart=ch, st=[st] * 4)
    elif kind in ("curtain", "tv", "luz"):
        if kind == "curtain":
            back_quad(mb, hi, "interior")
            c = np.array(rng.choice(CURTAINS)); f0, f1 = (0.0, rng.uniform(0.55, 1.0)) if rng.random() < 0.5 else (rng.uniform(0.0, 0.45), 1.0)
            nf = 7
            for k in range(nf):
                a = f0 + (f1 - f0) * k / nf; b = f0 + (f1 - f0) * (k + 1) / nf
                back_quad(mb, hi, "tela", c * (0.82 + 0.3 * ((k * 7) % 3) / 2.0), part=(a, 0.0, b, 1.0), t_extra=-0.004)
        else:
            back_quad(mb, hi, "luz_tv" if kind == "tv" else "luz_interior")
            if meta is not None and M is not None:
                pw = (M @ np.append(P(u0 + w / 2, v0 + h / 2, -dp), 1.0))[:3]
                meta.lights.append(dict(name=f"ventana_{kind}_{len(meta.lights)}", type="area", p=[round(pw[0], 3), round(pw[2], 3), round(-pw[1], 3)],
                                        color=[0.45, 0.6, 1.0] if kind == "tv" else [1.0, 0.6, 0.28], intensity=1.0 if kind == "tv" else 0.8, range=4.0, baked=True,
                                        note="glow of a %s behind a window; emissive material '%s'" % ("TV" if kind == "tv" else "lamp", "luz_tv" if kind == "tv" else "luz_interior")))
    else:
        room(mb, hi, depth=2.0 + 0.4 * rng.random(), wall=("friso", ROOMC[int(rng.random() * len(ROOMC))]), floor=("concreto", (0.55, 0.5, 0.46)), ceil=("friso", (0.8, 0.8, 0.78)))
    mb.set(mat="hierro")
    if kind != "open" and lod == 0:
        R(P(u0 + w / 2, v0, tb), P(u0 + w / 2, v0 + h, tb))
        for uu in (u0 + 0.015, u0 + w - 0.015):
            R(P(uu, v0, tb), P(uu, v0 + h, tb))
        for vv in (v0 + 0.015, v0 + h - 0.015):
            R(P(u0, vv, tb), P(u0 + w, vv, tb), 0.02, 0.03)
    mb.set(mat=old[0], col=old[1])


def door(mb, hi, ex, rng, lod=0):
    P, u0, v0, w, h, dp, ch, st = _hole(hi)
    col = np.asarray(ex.get("col", PAL["negro"]), float)
    back_quad(mb, hi, "metal_pintado", col)
    old = (mb.mat, mb.col.copy())
    mb.set(mat="hierro", col=col * 0.85)
    t = -dp + 0.008
    R = lambda a, b, s=0.045, d=0.016, c=None: rod(mb, a, b, s, d, chart=ch, st=st, col=c)
    if lod == 0:
        # stile-and-rail relief on the sheet metal leaf
        for uu in (u0 + 0.025, u0 + w - 0.025):
            R(P(uu, v0, t), P(uu, v0 + h, t), 0.016, 0.045)
        for vv in (v0 + 0.03, v0 + h * 0.42, v0 + h * 0.72, v0 + h - 0.03):
            R(P(u0, vv, t), P(u0 + w, vv, t), 0.016, 0.045)
        # small barred window in the upper panel
        wa, wb, wv0, wv1 = u0 + w * 0.28, u0 + w * 0.72, v0 + h * 0.76, v0 + h * 0.93
        mb.set(mat="interior", col=(1, 1, 1))
        mb.quad(P(wa, wv0, t), P(wb, wv0, t), P(wb, wv1, t), P(wa, wv1, t), chart=ch, st=[st] * 4)
        mb.set(mat="hierro", col=col * 0.85)
        for uu in np.linspace(wa, wb, 5):
            R(P(uu, wv0, t + 0.012), P(uu, wv1, t + 0.012), 0.01, 0.01)
        # lock + handle
        mb.set(col=(0.25, 0.25, 0.26))
        wbox(mb, P, u0 + w - 0.13, u0 + w - 0.06, v0 + 0.98, v0 + 1.12, t, t + 0.03, chart=ch, st=st)
        R(P(u0 + w - 0.095, v0 + 0.88, t + 0.04), P(u0 + w - 0.095, v0 + 0.96, t + 0.04), 0.014, 0.014)
    if ex.get("reja"):
        gc = np.asarray(ex.get("reja_col", PAL["negro"] if rng.random() < 0.5 else PAL["blanco_reja"]), float)
        mb.set(mat="hierro", col=gc)
        tg = -0.012
        G = lambda a, b, s=0.012, d=None: rod(mb, a, b, s, d, chart=ch, st=st)
        for uu in (u0 + 0.02, u0 + w - 0.02):
            G(P(uu, v0 + 0.02, tg), P(uu, v0 + h - 0.02, tg), 0.035, 0.035)
        for vv in (v0 + 0.05, v0 + h * 0.45, v0 + h - 0.03):
            G(P(u0, vv, tg), P(u0 + w, vv, tg), 0.02, 0.035)
        nbar = max(4, int(w / (0.12 if lod == 0 else 0.18)))
        for uu in np.linspace(u0 + 0.02, u0 + w - 0.02, nbar + 1)[1:-1]:
            G(P(uu, v0 + 0.05, tg), P(uu, v0 + h - 0.03, tg))
        # sheet metal kick panel
        mb.quad(P(u0 + 0.03, v0 + 0.05, tg - 0.004), P(u0 + w - 0.03, v0 + 0.05, tg - 0.004), P(u0 + w - 0.03, v0 + h * 0.45, tg - 0.004), P(u0 + 0.03, v0 + h * 0.45, tg - 0.004),
                chart=ch, st=[st] * 4, col=np.append(gc * 0.92, 1.0))
    mb.set(mat=old[0], col=old[1])


def gate(mb, hi, ex, rng, lod=0):
    """Big double-leaf sheet metal gate (herrería)."""
    P, u0, v0, w, h, dp, ch, st = _hole(hi)
    col = np.asarray(ex.get("col", PAL["azul"]), float)
    back_quad(mb, hi, "metal_pintado", col)
    old = (mb.mat, mb.col.copy())
    mb.set(mat="hierro", col=col * 0.8)
    t = -dp + 0.01
    R = lambda a, b, s, d: rod(mb, a, b, s, d, chart=ch, st=st)
    for uu in (u0 + 0.03, u0 + w / 2 - 0.03, u0 + w / 2 + 0.03, u0 + w - 0.03):
        R(P(uu, v0, t), P(uu, v0 + h, t), 0.02, 0.05)
    for vv in (v0 + 0.04, v0 + h * 0.5, v0 + h - 0.04):
        R(P(u0, vv, t), P(u0 + w, vv, t), 0.02, 0.05)
    # diagonal braces on each leaf
    for (ua, ub) in ((u0 + 0.03, u0 + w / 2 - 0.03), (u0 + w / 2 + 0.03, u0 + w - 0.03)):
        R(P(ua, v0 + 0.04, t), P(ub, v0 + h * 0.5, t), 0.018, 0.04)
        R(P(ua, v0 + h * 0.5, t), P(ub, v0 + h - 0.04, t), 0.018, 0.04)
    # open grille strip along the top
    mb.set(col=(0.25, 0.25, 0.26))
    wbox(mb, P, u0 + w / 2 - 0.07, u0 + w / 2 + 0.07, v0 + 1.0, v0 + 1.16, t, t + 0.035, chart=ch, st=st)
    mb.set(mat=old[0], col=old[1])


def shutter(mb, hi, ex, op):
    """Roll-up shutter (santamaría): guides, bottom bar, padlocks."""
    P, u0, v0, w, h, dp, ch, st = _hole(hi)
    col = np.asarray(ex.get("col", PAL["gris"]), float)
    back_quad(mb, hi, "santamaria", col, part=(0, op, 1, 1))
    old = (mb.mat, mb.col.copy())
    mb.set(mat="hierro", col=col * 0.7)
    t = -dp + 0.012
    for uu in (u0 + 0.03, u0 + w - 0.03):
        rod(mb, P(uu, v0, t), P(uu, v0 + h, t), 0.035, 0.06, chart=ch, st=st)
    vb = v0 + h * op + 0.03
    rod(mb, P(u0 + 0.06, vb, t + 0.005), P(u0 + w - 0.06, vb, t + 0.005), 0.035, 0.06, chart=ch, st=st)
    mb.set(col=(0.3, 0.3, 0.31))
    for uu in (u0 + w * 0.3, u0 + w * 0.7):
        rod(mb, P(uu - 0.06, vb + 0.05, t + 0.03), P(uu + 0.06, vb + 0.05, t + 0.03), 0.012, 0.012, chart=ch, st=st)
    if op < 0.02:
        mb.set(col=(0.62, 0.52, 0.2))
        for uu in (u0 + 0.14, u0 + w - 0.14):
            wbox(mb, P, uu - 0.03, uu + 0.03, v0 + 0.02, v0 + 0.09, t + 0.02, t + 0.045, chart=ch, st=st)
    mb.set(mat=old[0], col=old[1])


def balcony(mb, hi, L, col, rng, meta=None, M=None, lod=0):
    P, u0, v0, w, h, dp, ch, st = _hole(hi)
    ua, ub = u0 - 0.35, u0 + w + 0.35
    out = 0.62
    old = (mb.mat, mb.col.copy(), mb.dens)
    mb.set(mat="concreto", col=(0.86, 0.84, 0.8), dens=old[2] * 0.8)
    wbox(mb, P, ua, ub, v0 - 0.13, v0, 0.0, out, faces="FTBLR", chart="new")
    mb.set(mat="hierro", col=col, dens=old[2])
    # railing: lightmap borrowed from the slab is not available -> use the wall point in front of the door
    R = lambda a, b, s=0.012, d=None: rod(mb, a, b, s, d, chart=ch, st=st)
    hr = 0.92
    t1 = out - 0.03
    path = [(ua + 0.03, 0.02), (ua + 0.03, t1), (ub - 0.03, t1), (ub - 0.03, 0.02)]
    for (a, b) in zip(path[:-1], path[1:]):
        for vv, s, d in ((v0 + hr, 0.03, 0.03), (v0 + 0.09, 0.008, 0.03), (v0 + hr - 0.14, 0.008, 0.03)):
            R(P(a[0], vv, a[1]), P(b[0], vv, b[1]), s, d)
        Lseg = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(2, int(Lseg / (0.115 if lod == 0 else 0.16)))
        for k in range(n + 1):
            f = k / n
            R(P(a[0] + (b[0] - a[0]) * f, v0, a[1] + (b[1] - a[1]) * f), P(a[0] + (b[0] - a[0]) * f, v0 + hr, a[1] + (b[1] - a[1]) * f))
    # a towel or a rug drying over the rail
    if rng.random() < 0.7:
        c = np.array(rng.choice(CURTAINS + [(0.7, 0.2, 0.18), (0.2, 0.35, 0.6)]))
        uc = rng.uniform(ua + 0.3, ub - 0.7); tw = rng.uniform(0.45, 0.7); hl = rng.uniform(0.35, 0.6)
        mb.set(mat="tela", col=c)
        mb.quad(P(uc, v0 + hr - hl, t1 + 0.03), P(uc + tw, v0 + hr - hl, t1 + 0.03), P(uc + tw, v0 + hr + 0.02, t1 + 0.02), P(uc, v0 + hr + 0.02, t1 + 0.02), chart=ch, st=[st] * 4,
                uv=np.array([[0, 0], [tw, 0], [tw, hl], [0, hl]]) * matlib.uvs("tela"))
        mb.quad(P(uc, v0 + hr + 0.02, t1 - 0.02), P(uc + tw, v0 + hr + 0.02, t1 - 0.02), P(uc + tw, v0 + hr - hl * 0.6, t1 - 0.03), P(uc, v0 + hr - hl * 0.6, t1 - 0.03), chart=ch, st=[st] * 4,
                uv=np.array([[0, 0], [tw, 0], [tw, hl], [0, hl]]) * matlib.uvs("tela"))
    mb.set(mat=old[0], col=old[1], dens=old[2])
    if meta is not None and M is not None:
        lo = (M @ np.append(P(ua, v0 - 0.13, 0.0), 1.0))[:3]; hi2 = (M @ np.append(P(ub, v0, out), 1.0))[:3]
        meta.box(np.minimum(lo, hi2), np.maximum(lo, hi2), "wall", L["name"] + "_balcon")
    return dict(ua=ua, ub=ub, out=out, v=v0)


# =================================================================================================
# roofs
# =================================================================================================
def zinc_roof(mb, W, w0, w1, z0, z1, rng, margin=0.12, eave_under=True, rust=0.35):
    """Corrugated sheets laid in overlapping rows.  Local frame: u across, w up the slope. Returns the top chart id."""
    s = matlib.uvs("zinc")
    Lw = w1 - w0
    slope = (z1 - z0) / Lw
    nrows = max(1, int(math.ceil(Lw / 2.7)))
    row_len = Lw / nrows + 0.14
    pitch = 0.10; amp = 0.011
    sheet_w = 0.9; step = 0.8
    ch_top = mb.new_chart(name="zinc")
    ch_bot = mb.new_chart(name="zinc_under") if eave_under else None
    ua, ub = -margin, W + margin
    nsheets = max(1, int(math.ceil((ub - ua - (sheet_w - step)) / step)))
    step = (ub - ua - (sheet_w - step)) / nsheets
    old = (mb.mat, mb.col.copy())
    mb.set(mat="zinc")
    for r in range(nrows):
        wa = w0 + r * (Lw / nrows) - (0.0 if r == 0 else 0.14)
        wb = w0 + (r + 1) * (Lw / nrows)
        for k in range(nsheets):
            us = ua + k * step
            ncol = int(round(sheet_w / (pitch / 2)))
            j = np.arange(ncol + 1)
            u = us + j * (pitch / 2)
            lift = 0.012 * (nrows - 1 - r) + rng.uniform(0, 0.006) + (0.004 if k % 2 else 0.0)
            kink = rng.uniform(-0.012, 0.012)
            zoff = amp * np.where(j % 2 == 0, 1.0, -1.0) + lift
            wa_k = wa - (rng.uniform(0.0, 0.05) if r == 0 else 0.0)
            Pa = np.stack([u, np.full_like(u, wa_k), z0 + slope * (wa_k - w0) + zoff + (kink if r == 0 else 0)], 1)
            Pb = np.stack([u, np.full_like(u, wb), z0 + slope * (wb - w0) + zoff], 1)
            Pn = np.concatenate([Pa, Pb]); n1 = ncol + 1
            T = []
            for i in range(ncol):
                T += [[i, i + 1, n1 + i + 1], [i, n1 + i + 1, n1 + i]]
            t = rng.random()
            g = rng.uniform(0.82, 1.0)
            c = np.array([g, g, g]) if t > rust else np.array([0.80, 0.60, 0.46]) * rng.uniform(0.8, 1.05)
            st = Pn[:, :2].copy()
            mb.raw(Pn, T, UV=st * s + [rng.random(), rng.random()], ST=st, chart=ch_top, col=np.append(c, 1.0))
            if eave_under and r == 0:
                Pu = Pn.copy(); Pu[:, 2] -= 0.004
                stu = st.copy(); stu[:, 1] += Lw + 0.3
                mb.raw(Pu, [[a, c2, b] for a, b, c2 in T], UV=st * s + 0.37, ST=stu, chart=ch_bot, col=np.append(c * 0.8, 1.0))
    mb.set(mat=old[0], col=old[1])
    return ch_top


def torus(mb, c, R, r, n=10, m=6, tilt=(0, 0), chart=None, st=(0, 0), col=None):
    c = np.asarray(c, float)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); b = np.linspace(0, 2 * np.pi, m, endpoint=False)
    A, B = np.meshgrid(a, b, indexing="ij")
    Pn = np.stack([(R + r * np.cos(B)) * np.cos(A), (R + r * np.cos(B)) * np.sin(A), r * np.sin(B)], -1).reshape(-1, 3)
    cx, sx = math.cos(tilt[0]), math.sin(tilt[0]); cy, sy = math.cos(tilt[1]), math.sin(tilt[1])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Pn = Pn @ (Ry @ Rx).T + c
    T = []
    for i in range(n):
        for j in range(m):
            p0 = i * m + j; p1 = ((i + 1) % n) * m + j; p2 = ((i + 1) % n) * m + (j + 1) % m; p3 = i * m + (j + 1) % m
            T += [[p0, p1, p2], [p0, p2, p3]]
    k = len(Pn)
    ch = None if mb.nolm else chart
    mb.g().add(mb._xf(Pn), np.zeros((k, 2)), mb.col if col is None else col, ch, np.tile(np.asarray(st, float), (k, 1)), T, ch is not None)


def rock(mb, c, s, rng, chart=None, st=(0, 0), col=None):
    """Lumpy stone (subdivided octahedron, 32 tris)."""
    v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    f = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    verts = list(v); T = []; cache = {}

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            verts.append(unit(verts[a] + verts[b])); cache[key] = len(verts) - 1
        return cache[key]
    for a, b, c2 in f:
        ab, bc, ca = mid(a, b), mid(b, c2), mid(c2, a)
        T += [[a, ab, ca], [ab, b, bc], [ca, bc, c2], [ab, bc, ca]]
    Pn = np.array(verts)
    Pn = Pn * (1 + np.array([rng.uniform(-0.25, 0.25) for _ in range(len(Pn))]))[:, None]
    Pn = Pn * np.array([s * rng.uniform(0.8, 1.3), s * rng.uniform(0.8, 1.3), s * rng.uniform(0.5, 0.8)]) + np.asarray(c, float)
    k = len(Pn)
    ch = None if mb.nolm else chart
    mb.g().add(mb._xf(Pn), Pn[:, :2] * 0.7, mb.col if col is None else col, ch, np.tile(np.asarray(st, float), (k, 1)), T, ch is not None)


def tank(mb, c, r=0.55, h=1.15, col=(0.03, 0.12, 0.42), n=14):
    """Blue plastic water tank (ribbed body + conical lid) on a block base."""
    c = np.asarray(c, float)
    old = (mb.mat, mb.col.copy(), mb.dens)
    mb.set(mat="bloque", col=(1, 1, 1), dens=old[2] * 0.6)
    mb.obox(c + V(0, 0, 0.1), (r * 0.9, r * 0.9, 0.1), faces="xXyYZ", one_chart=True, uvs=matlib.uvs("bloque"))
    mb.set(mat="plastico", col=col)
    z = c[2] + 0.2
    ch = mb.new_chart(name="tanque")
    nb = 4
    for k in range(nb):
        za, zb = z + h * k / nb, z + h * (k + 1) / nb
        mb.cyl((c[0], c[1], za), (c[0], c[1], za + 0.03), r * 0.97, r, n=n, caps=(False, False), chart=ch)
        mb.cyl((c[0], c[1], za + 0.03), (c[0], c[1], zb - 0.03), r, r, n=n, caps=(False, False), chart=ch)
        mb.cyl((c[0], c[1], zb - 0.03), (c[0], c[1], zb), r, r * 0.97, n=n, caps=(False, False), chart=ch)
    mb.cyl((c[0], c[1], z + h), (c[0], c[1], z + h + 0.2), r * 0.97, r * 0.3, n=n, caps=(False, False), chart=ch)
    mb.set(col=(0.02, 0.02, 0.025))
    mb.cyl((c[0], c[1], z + h + 0.2), (c[0], c[1], z + h + 0.27), r * 0.32, r * 0.32, n=n, caps=(False, True), chart=ch)
    mb.set(mat=old[0], col=old[1], dens=old[2])
    return z + h + 0.27


def dish(mb, c, az, rng):
    """Small generic offset satellite dish on a short mast (no lightmap)."""
    c = np.asarray(c, float)
    old = (mb.mat, mb.col.copy(), mb.nolm)
    mb.set(mat="galvanizado", col=(1, 1, 1), nolm=True)
    mb.tube([c, c + V(0, 0, 0.55)], 0.022, n=5)
    hub = c + V(0, 0, 0.55)
    el = math.radians(38)
    d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
    ex = unit(np.cross(d, V(0, 0, 1))); ey = np.cross(ex, d)
    mb.set(mat="plastico", col=(0.62, 0.62, 0.6))
    n = 12; R = 0.33
    ctr = hub + d * 0.10
    ring1 = [ctr + (ex * math.cos(a) + ey * math.sin(a) * 1.1) * R * 0.55 + d * 0.035 for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    ring2 = [ctr + (ex * math.cos(a) + ey * math.sin(a) * 1.1) * R + d * 0.11 for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    Pn = np.array([ctr] + ring1 + ring2); T = []
    for i in range(n):
        j = (i + 1) % n
        T += [[0, 1 + i, 1 + j], [1 + i, 1 + n + i, 1 + n + j], [1 + i, 1 + n + j, 1 + j]]
    T2 = T + [[a, c2, b] for a, b, c2 in T]
    mb.g().add(mb._xf(np.concatenate([Pn, Pn + d * 0.004])), np.zeros((2 * len(Pn), 2)), mb.col, None, np.zeros((2 * len(Pn), 2)),
               T + [[a + len(Pn), c2 + len(Pn), b + len(Pn)] for a, b, c2 in T], False)
    mb.set(mat="galvanizado", col=(1, 1, 1))
    lnb = ctr + d * 0.42 - ey * 0.30
    mb.tube([ctr - ey * R * 1.05 + d * 0.1, lnb], 0.01, n=4)
    mb.obox(lnb, (0.03, 0.03, 0.05))
    mb.set(mat=old[0], col=old[1], nolm=old[2])


def antenna(mb, c, h, az, rng):
    """Old rooftop TV aerial (yagi) on a thin mast."""
    c = np.asarray(c, float)
    old = (mb.mat, mb.col.copy(), mb.nolm)
    mb.set(mat="galvanizado", col=(0.9, 0.9, 0.9), nolm=True)
    lean = V(rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), 1.0)
    top = c + lean * h
    mb.tube([c, top], 0.014, n=4)
    d = V(math.cos(az), math.sin(az), 0); s = V(-math.sin(az), math.cos(az), 0)
    b0, b1 = top - d * 0.55, top + d * 0.75
    rod(mb, b0 + V(0, 0, -0.05), b1 + V(0, 0, -0.05), 0.012)
    for k, f in enumerate(np.linspace(0, 1, 7)):
        p = b0 + (b1 - b0) * f + V(0, 0, -0.05)
        ln = 0.48 - 0.2 * f
        rod(mb, p - s * ln, p + s * ln, 0.007)
    mb.set(mat=old[0], col=old[1], nolm=old[2])


CLOTHES = [(0.85, 0.84, 0.8), (0.75, 0.15, 0.13), (0.12, 0.25, 0.55), (0.9, 0.75, 0.2), (0.2, 0.5, 0.35), (0.85, 0.5, 0.6), (0.3, 0.3, 0.33), (0.55, 0.75, 0.85), (0.9, 0.45, 0.15)]


def laundry(mb, a, b, rng, sag=0.12, x0=0.25, x1=None, hmax=1.0, cols=None, libre=None):
    """Clothes line with drying laundry between two points (no lightmap; lit by IBL / probes in the game).
    Garments hang between x0 and x1 metres along the line (default: all of it), and none in the stretch `libre` = (d0, d1) of the street:
    somebody stands there."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    old = (mb.mat, mb.col.copy(), mb.nolm, mb.node)
    mb.set(mat="negro", col=(1, 1, 1), nolm=True)
    n = 10
    t = np.linspace(0, 1, n + 1)
    line = a[None] * (1 - t)[:, None] + b[None] * t[:, None]
    line[:, 2] -= sag * 4 * t * (1 - t)
    mb.tube(line, 0.004, n=3, smooth=False)
    L = np.linalg.norm(b - a); d = (b - a) / L
    side = unit(np.cross(d, V(0, 0, 1)))
    # the garments live in their own node: the game hangs each one (a separate piece of mesh) from its top edge and moves it in the wind
    mb.set(node="ropa", mat="tela")
    s = matlib.uvs("tela")
    x = x0; ng = 0
    while x < (L - 0.5 if x1 is None else x1):
        wd = rng.uniform(0.35, 0.85); ht = rng.uniform(0.45, hmax)
        if rng.random() < 0.2:
            x += wd * 0.6
            continue
        col = np.array(rng.choice(CLOTHES)) * rng.uniform(0.8, 1.05)
        if cols:
            col = np.array(cols[ng % len(cols)], float); ng += 1
        sway = rng.uniform(-0.12, 0.12)
        nu, nv = 3, 3
        Pn = []; UV = []
        for j in range(nv + 1):
            for i in range(nu + 1):
                f = (x + wd * i / nu) / L
                top = a * (1 - f) + b * f; top = top.copy(); top[2] -= sag * 4 * f * (1 - f)
                fv = j / nv
                bil = math.sin(i / nu * math.pi) * 0.05 * fv
                p = top + V(0, 0, -ht * fv) + side * (sway * fv * fv * ht + bil)
                Pn.append(p); UV.append([wd * i / nu * s, ht * fv * s])
        T = []
        for j in range(nv):
            for i in range(nu):
                p0 = j * (nu + 1) + i
                T += [[p0, p0 + nu + 1, p0 + nu + 2], [p0, p0 + nu + 2, p0 + 1]]
        Pw = mb._xf(np.array(Pn))
        if not libre or Pw[:, 1].max() < libre[0] or Pw[:, 1].min() > libre[1]:
            mb.g().add(Pw, np.array(UV), np.append(col, 1.0), None, np.zeros((len(Pn), 2)), T, False)
        x += wd + rng.uniform(0.02, 0.25)
    mb.set(node=old[3], mat=old[0], col=old[1], nolm=old[2])


def rebar(mb, c, rng, n=4, h=0.9, spread=0.085):
    """Rusty starter bars sticking out of a column stub (no lightmap)."""
    old = (mb.mat, mb.col.copy(), mb.nolm)
    mb.set(mat="hierro", col=OX, nolm=True)
    c = np.asarray(c, float)
    for k in range(n):
        o = c + V(spread * (1 if k % 2 else -1), spread * (1 if k // 2 else -1), 0)
        hh = h * rng.uniform(0.6, 1.15)
        bend = V(rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), 0)
        mb.tube([o, o + V(0, 0, hh * 0.55) + bend * 0.25, o + V(0, 0, hh) + bend], 0.007, n=3, smooth=False)
    mb.set(mat=old[0], col=old[1], nolm=old[2])


def roof_items(mb, L, info, rng, lod=0):
    """Everything that sits on a roof.  Local house frame (u, w, z)."""
    R = L.get("roof") or {}
    items = list(R.get("items", []))
    W = info["W"]; depth = L.get("depth", 7.5)
    rf = info.get("roof")
    if not rf:
        return
    wf = info["floors"][-1]["wf"]
    old = (mb.mat, mb.col.copy(), mb.dens, mb.nolm)
    if rf["type"] == "zinc":
        w0, w1, z0, z1, ch = rf["w0"], rf["w1"], rf["z0"], rf["z1"], rf["chart"]
        zr = lambda w: z0 + (z1 - z0) * (w - w0) / (w1 - w0)
        npl = 0
        # things that hold the sheets down
        for it in items:
            cnt = dict(tires=rng.randint(2, 4), stones=rng.randint(5, 9), blocks=3).get(it, 0)
            for _ in range(cnt):
                u = rng.uniform(0.3, W - 0.3); w = rng.uniform(w0 + 0.25, min(w1 - 0.3, w0 + 4.5))
                st = (u, w); z = zr(w) + 0.012
                if it == "tires":
                    mb.set(mat="caucho", col=(1, 1, 1))
                    torus(mb, (u, w, z + 0.085), 0.24, 0.085, n=10 if lod == 0 else 8, m=6 if lod == 0 else 5, tilt=(math.atan((z1 - z0) / (w1 - w0)), 0), chart=ch, st=st)
                elif it == "stones":
                    if rng.random() < 0.45:
                        mb.set(mat="bloque", col=(0.9, 0.9, 0.9))
                        a = rng.uniform(0, 3.14); dv = V(math.cos(a), math.sin(a), 0) * 0.15
                        rod(mb, V(u, w, z + 0.075) - dv, V(u, w, z + 0.075) + dv, 0.2, 0.15, chart=ch, st=st, uvs=matlib.uvs("bloque"), caps=True)
                    else:
                        mb.set(mat="concreto", col=(0.75, 0.72, 0.68))
                        rock(mb, (u, w, z + 0.05), rng.uniform(0.09, 0.16), rng, chart=ch, st=st)
        if "dish" in items:
            dish(mb, (rng.uniform(0.5, W - 0.5), w0 + rng.uniform(0.5, 1.2), zr(w0 + 0.8)), rng.uniform(0, 6.28), rng)
        if "tank_s" in items:
            u = rng.uniform(1.0, W - 1.0); w = min(w1 - 1.0, w0 + 3.6)
            tank(mb, (u, w, zr(w) - 0.02), r=0.42, h=0.85, n=12)
        if rng.random() < 0.6 or lod == 0:
            antenna(mb, (rng.uniform(0.4, W - 0.4), min(w1 - 0.5, w0 + rng.uniform(2.0, 4.0)), zr(w0 + 3.0)), rng.uniform(1.8, 3.2), rng.uniform(0, 6.28), rng)
    else:
        z = rf["z"]
        if "tank" in items:
            u = rng.uniform(1.0, W - 1.0); w = rng.uniform(wf + 2.2, min(depth - 1.0, wf + 4.5))
            tank(mb, (u, w, z))
            if rng.random() < 0.5:
                tank(mb, (u + 1.25 if u < W / 2 else u - 1.25, w + rng.uniform(-0.3, 0.3), z), col=(0.035, 0.10, 0.36))
        if "tank_s" in items:
            tank(mb, (rng.uniform(0.8, W - 0.8), rng.uniform(wf + 1.6, wf + 3.5), z), r=0.42, h=0.85, n=12)
        if "dish" in items:
            dish(mb, (rng.uniform(0.4, W - 0.4), wf + 0.35, z + R.get("parapet", 0.0)), rng.uniform(0, 6.28), rng)
        if "blocks" in items or "crates" in items:
            mb.set(mat="bloque", col=(0.95, 0.95, 0.95), dens=old[2] * 0.5)
            u = rng.uniform(0.8, W - 1.6); w = wf + rng.uniform(0.8, 2.0)
            for k in range(rng.randint(2, 4)):
                mb.box((u, w + k * 0.02, z + k * 0.2), (u + 0.9 - 0.3 * (k > 1), w + 0.42, z + (k + 1) * 0.2), faces="xXyYZ", one_chart=True, uvs=matlib.uvs("bloque"))
        if "laundry" in items:
            # two posts + line
            mb.set(mat="galvanizado", col=(0.8, 0.8, 0.8), nolm=True)
            ua, ub = 0.5, W - 0.5; w = min(depth - 0.8, wf + rng.uniform(1.2, 2.2))
            for uu in (ua, ub):
                mb.tube([(uu, w, z), (uu, w, z + 1.9)], 0.02, n=4)
            mb.set(nolm=old[3])
            laundry(mb, (ua, w, z + 1.85), (ub, w, z + 1.85), rng)
        for (uc, wc, zt) in info.get("stubs", []):
            rebar(mb, (uc, wc, zt), rng, h=rng.uniform(0.6, 1.1))
        if rng.random() < 0.7 or lod == 0:
            antenna(mb, (rng.uniform(0.4, W - 0.4), rng.uniform(wf + 0.5, depth - 0.5), z), rng.uniform(2.2, 3.6), rng.uniform(0, 6.28), rng)
    mb.set(mat=old[0], col=old[1], dens=old[2], nolm=old[3])


def eave_beams(mb, W, wf, w0, z0, slope, rng, chart=None):
    """Timber purlin and rafter tails under a zinc eave."""
    old = (mb.mat, mb.col.copy())
    mb.set(mat="madera", col=(1, 1, 1))
    s = matlib.uvs("madera")
    zq = lambda w: z0 + slope * (w - w0) - 0.016
    n = max(2, int(W / 1.3))
    for k in range(n + 1):
        u = 0.15 + (W - 0.3) * k / n
        a = (u, w0 + 0.06, zq(w0 + 0.06) - 0.06); b = (u, wf + 0.25, zq(wf + 0.25) - 0.06)
        rod(mb, a, b, 0.06, 0.11, uvs=s, caps=True, chart=chart, st=(u, w0 + 0.2))
    for w in (w0 + 0.16,):
        rod(mb, (-0.1, w, zq(w) - 0.03), (W + 0.1, w, zq(w) - 0.03), 0.05, 0.05, uvs=s, caps=True, chart=chart, st=(W / 2, w))
    mb.set(mat=old[0], col=old[1])
