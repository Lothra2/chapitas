"""Step: the street decal atlas of La Parroquia -> work/tex/decals_*.webp + work/decals.json.

Oil, patches, manholes, cracks and cement come from the generic painter (tools/stage/signs.py) and are laid out again to make room for what this
street needs: puddles, tyre marks, the worn line of the middle, leaves of the mangoes, the rubbish of a Friday and wet asphalt around the coolers."""
import cfg
from cfg import *
import math
import numpy as np, cv2
import signs
from texkit import TEXDIR, fnoise, save_webp

S = 1024
# name: (px rect x0, y0, x1, y1), (size in metres along the rect's x, y)
CELDAS = dict(
    aceite_1=((0, 0, 256, 256), (1.3, 1.3)), aceite_2=((256, 0, 448, 192), (.85, .85)), aceite_3=((448, 0, 640, 192), (.95, .95)), charco_a=((640, 0, 1024, 256), (2.25, 1.5)),
    raya=((256, 196, 640, 216), (3.0, .156)), raya_b=((256, 222, 640, 242), (3.0, .156)), alcantarilla=((0, 256, 320, 576), (1.05, 1.05)), parche=((320, 256, 704, 544), (2.2, 1.65)), charco_b=((704, 256, 1024, 448), (1.6, .96)),
    tapa=((944, 448, 1024, 568), (.30, .45)), parche_2=((320, 544, 704, 640), (2.6, .65)), hojas=((704, 448, 944, 688), (1.5, 1.5)), cemento=((0, 580, 160, 680), (.9, .56)), basura=((160, 580, 320, 680), (1.28, .80)),
    zanja=((0, 688, 1024, 784), (5.9, .553)), grieta=((0, 784, 704, 931), (4.5, .94)), frenazo=((0, 938, 704, 982), (4.6, .29)), frenazo_b=((0, 984, 704, 1022), (4.6, .25)), mojado=((704, 784, 1024, 1024), (1.6, 1.2)))


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def ruido(h, w, beta, seed, lo=1, hi=None):
    n = max(h, w); m = 1 << int(math.ceil(math.log2(n))); return fnoise(m, beta, seed, lo=lo, **(dict(hi=hi) if hi else {}))[:h, :w]


def main():
    signs.make_decals(); d0 = load_json(os.path.join(WORK, "decals.json"))["cells"]; T = lambda n: os.path.join(TEXDIR, n)
    old = [cv2.imread(T("decals_%s.webp" % k), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255 for k in ("base", "nrm", "orm")]
    old = [cv2.resize(o, (S, S), interpolation=cv2.INTER_CUBIC) if o.shape[0] != S else o for o in old]; Q = 2; B = np.zeros((S * Q, S * Q, 4), np.float32); N = np.zeros((S * Q, S * Q, 3), np.float32); N[...] = (1, .5, .5); O = np.zeros((S * Q, S * Q, 3), np.float32); O[...] = (0, .9, 1)     # BGR(A) like cv2
    for k, (r, _) in CELDAS.items():
        if k in d0:
            u0, v0, u1, v1 = d0[k]["uv"]; a, b, c, d = int(round(u0 * S)), int(round((1 - v1) * S)), int(round(u1 * S)), int(round((1 - v0) * S)); x0, y0, x1, y1 = [v * Q for v in r]
            for src, dst in zip(old, (B, N, O)):
                p = src[b:d, a:c]
                if p.shape[2] == 4:                                             # premultiplied, or the empty texels bleed in
                    q = p.copy(); q[..., :3] *= q[..., 3:]; q = cv2.resize(q, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA); q[..., :3] /= np.maximum(q[..., 3:], 1e-3); p = np.clip(q, 0, 1)
                else:
                    p = cv2.resize(p, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
                dst[y0:y1, x0:x1] = p
    lin = lambda *c: srgb_oetf(np.array(c, np.float32))[::-1]
    def celda(k):
        r, m = CELDAS[k]; x0, y0, x1, y1 = [v * Q for v in r]; h, w = y1 - y0, x1 - x0; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); return (slice(y0, y1), slice(x0, x1)), h, w, (xx + .5) / w * m[0], (yy + .5) / h * m[1], m
    def pon(sl, a, col, rough=None, metal=0.0):
        a = np.clip(a, 0, 1).astype(np.float32); b = B[sl]; a0 = b[..., 3]; out = a + a0 * (1 - a); c = np.asarray(col, np.float32); c = c if c.ndim == 3 else c[None, None]
        b[..., :3] = np.where(out[..., None] > 1e-5, (c * a[..., None] + b[..., :3] * (a0 * (1 - a))[..., None]) / np.maximum(out, 1e-5)[..., None], b[..., :3]); b[..., 3] = out
        if rough is not None:
            O[sl][..., 1] = O[sl][..., 1] * (1 - a) + np.asarray(rough, np.float32) * a; O[sl][..., 0] = O[sl][..., 0] * (1 - a) + metal * a
    def hoja(sl, m, rs, n, zona=None, claro=1.0):
        """Mango leaves: long, dry, a few still green."""
        h, w = B[sl].shape[:2]; k = w / m[0]
        for i in range(n):
            x, y = rs.uniform(.1, .9) * m[0], rs.uniform(.1, .9) * m[1]
            if zona is not None and not zona(x, y):
                continue
            L, W, a = rs.uniform(.09, .17), rs.uniform(.024, .038), rs.uniform(0, 2 * math.pi); cur = rs.uniform(-.25, .25); t = np.linspace(0, 1, 9); half = W * np.sin(np.pi * t ** .8) * .5
            ax = np.stack([(t - .5) * L, cur * L * (t - .5) ** 2 * 2], 1); p = np.concatenate([ax + np.stack([0 * t, half], 1), (ax - np.stack([0 * t, half], 1))[::-1]]); R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); f = lambda q: np.round(((q @ R.T + [x, y]) * k) * 8).astype(np.int32)
            col = np.array([(.20, .115, .035), (.13, .07, .025), (.26, .17, .04), (.10, .12, .025), (.30, .21, .07)][rs.randint(5)]) * rs.uniform(.7, 1.15) * claro; mk = np.zeros((h, w), np.uint8); sm = np.zeros((h, w), np.uint8)
            cv2.fillPoly(sm, [f(p) + np.array([24, 28])], 255, lineType=cv2.LINE_AA, shift=3); pon(sl, cv2.GaussianBlur(sm.astype(np.float32) / 255, (0, 0), 2.2) * .5, lin(.004, .004, .004), .95)
            cv2.fillPoly(mk, [f(p)], 255, lineType=cv2.LINE_AA, shift=3); pon(sl, mk.astype(np.float32) / 255, lin(*col), .75); mk[:] = 0; cv2.polylines(mk, [f(ax)], False, 255, 2, cv2.LINE_AA, 3); pon(sl, mk.astype(np.float32) / 255 * .6, lin(*(col * 1.5)), .75)
    # ---- puddles: water over a dark wet rim; flat normal, almost a mirror
    for k, bl_, seed in (("charco_a", ((.82, .78, .46, .30), (1.36, .70, .50, .27), (1.72, .92, .24, .17), (.48, .58, .22, .14), (1.10, 1.02, .30, .16)), 5), ("charco_b", ((.62, .50, .34, .19), (.98, .46, .32, .16), (.36, .40, .16, .11), (1.22, .56, .14, .10)), 9)):
        sl, h, w, X, Y, m = celda(k); f = np.zeros((h, w), np.float32)
        for x, y, a, b in bl_:
            f += np.exp(-(((X - x) / a) ** 2 + ((Y - y) / b) ** 2) * 1.35)
        f += .44 * (ruido(h, w, 1.9, seed, 2, 14) - .5) + .20 * (ruido(h, w, 1.1, seed + 1, 10, 90) - .5); bor = ss(0, .10, np.minimum(np.minimum(X, m[0] - X), np.minimum(Y, m[1] - Y)))
        hum = ss(.08, .52, f) * bor; pon(sl, .66 * hum, lin(.0100, .0094, .0090), .90 - .46 * ss(.22, .62, f))
        g = ruido(h, w, .55, seed + 2, 34, 260); q = ruido(h, w, 1.3, seed + 3, 5, 40)                                              # the stones of the asphalt come through where it is shallow
        niv = f + .50 * (g - .5) * ss(.95, .55, f) + .16 * (q - .5); pel = ss(.54, .64, niv) * bor
        pon(sl, pel * (.52 + .30 * ss(.58, .92, f)), lin(.0075, .0075, .0085), .13 + .16 * q * ss(1.0, .6, f)); sed = ss(.40, .47, f) * ss(.58, .50, f); pon(sl, sed * .22 * q, lin(.075, .062, .046), .95)
        agua = ss(.52, .72, niv)[..., None]; N[sl] = N[sl] * (1 - agua) + np.array([1, .5, .5], np.float32) * agua; hoja(sl, m, np.random.RandomState(seed), 9 if k == "charco_a" else 5)
    # ---- wet asphalt around the coolers: drips and a trail
    sl, h, w, X, Y, m = celda("mojado"); f = np.exp(-(((X - .70) / .42) ** 2 + ((Y - .55) / .30) ** 2)) + .8 * np.exp(-(((X - 1.12) / .26) ** 2 + ((Y - .72) / .16) ** 2)) + .45 * (ruido(h, w, 1.7, 21, 3, 30) - .5)
    pon(sl, ss(.34, .60, f) * .66 * ss(0, .12, np.minimum(np.minimum(X, m[0] - X), np.minimum(Y, m[1] - Y))), lin(.011, .011, .0115), .30); rs = np.random.RandomState(4)
    for _ in range(60):
        x, y, r = rs.normal(.8, .34), rs.normal(.6, .24), rs.uniform(.006, .022); pon(sl, ss(r, r * .75, np.hypot(X - x, Y - y)) * .7, lin(.010, .010, .011), .15)
    # ---- tyre marks
    for k, seed, a0 in (("frenazo", 31, .80), ("frenazo_b", 37, .50)):
        sl, h, w, X, Y, m = celda(k); st = cv2.GaussianBlur(np.random.RandomState(seed).rand(h, w).astype(np.float32), (0, 0), sigmaX=60, sigmaY=.9); st = (st - st.min()) / np.ptp(st); v = (Y / m[1] - .5) * 2; surco = 1 - .55 * sum(np.exp(-((v - c) / .045) ** 2) for c in (-.42, 0, .42)); gr = ruido(h, w, .9, seed, 20)
        a = a0 * ss(1.0, .80, abs(v)) * surco * (.45 + .75 * st) * ss(0, .9, X) * ss(m[0], m[0] - 1.8, X) * (.55 + .6 * gr); pon(sl, a, lin(.010, .010, .011), .72)
    # ---- the line of the middle, almost gone
    for k, seed in (("raya", 41), ("raya_b", 43)):
        sl, h, w, X, Y, m = celda(k); n = ruido(h, w, 1.35, seed, 6); g = ruido(h, w, .8, seed + 1, 60); e = np.minimum(np.minimum(X, m[0] - X) / .05, np.minimum(Y - .012, m[1] - .012 - Y) / .012)
        pon(sl, ss(.0, 1.0, e) * ss(.42, .62, n * .75 + g * .32) * .62, lin(.52, .43, .20), .80)
    sl, h, w, X, Y, m = celda("hojas"); hoja(sl, m, np.random.RandomState(51), 34)
    # ---- the rubbish of a Friday: napkins, a squashed cup, straws, caps
    sl, h, w, X, Y, m = celda("basura"); rs = np.random.RandomState(61); k = w / m[0]
    for i in range(4):
        x, y, r = rs.uniform(.2, 1.08), rs.uniform(.16, .64), rs.uniform(.045, .075); an = np.sort(rs.uniform(0, 6.28, 9)); p = np.stack([x + r * rs.uniform(.7, 1.15, 9) * np.cos(an), y + r * rs.uniform(.6, 1.0, 9) * np.sin(an)], 1); mk = np.zeros((h, w), np.uint8); cv2.fillPoly(mk, [np.round(p * k * 8).astype(np.int32)], 255, cv2.LINE_AA, 3); a = mk.astype(np.float32) / 255; pon(sl, cv2.GaussianBlur(np.roll(a, (4, 3), (0, 1)), (0, 0), 3) * .6, lin(.004, .004, .004), .95); pon(sl, a, srgb_oetf(np.clip(.40 + .5 * ruido(h, w, 1.8, 70 + i, 5)[..., None] * np.array([.95, .98, 1.0]), 0, .85)).astype(np.float32), .9)
    x, y = .72, .60; pon(sl, ss(.062, .058, np.hypot((X - x) / 1.25, Y - y)), lin(.55, .56, .57), .35); pon(sl, ss(.050, .046, np.hypot((X - x) / 1.25, Y - y)), lin(.34, .35, .36), .4)
    for i in range(3):
        x, y, a = rs.uniform(.2, 1.0), rs.uniform(.15, .65), rs.uniform(0, 3.1); mk = np.zeros((h, w), np.uint8); q = np.array([[x, y], [x + .15 * math.cos(a), y + .15 * math.sin(a)]]); cv2.line(mk, *[tuple(int(v * k) for v in z) for z in q], 255, 3, cv2.LINE_AA); pon(sl, mk.astype(np.float32) / 255, lin(*[(.55, .04, .03), (.62, .60, .55), (.05, .16, .42)][i]), .4)
    for i in range(16):
        x, y = rs.uniform(.08, 1.2), rs.uniform(.08, .72); r = np.hypot(X - x, Y - y); pon(sl, ss(.0155, .0135, r), lin(*[(.40, .03, .02), (.42, .30, .05), (.04, .20, .06), (.45, .45, .46)][i % 4]), .35, .7); pon(sl, ss(.0100, .0085, r) * .5, lin(.35, .33, .30), .4, .4)
    B8 = cv2.resize(np.dstack([B[..., :3] * B[..., 3:], B[..., 3:]]), (S, S), interpolation=cv2.INTER_AREA); al = B8[..., 3]; rgb = B8[..., :3] / np.maximum(al, 1e-3)[..., None]
    g = al.copy(); acc = rgb * g[..., None]; s = 4                               # bleed the colour outwards, so that the mip levels have no dark halo
    q = cv2.GaussianBlur(acc, (0, 0), s) / np.maximum(cv2.GaussianBlur(g, (0, 0), s), 1e-4)[..., None]; rgb = np.where((al > .02)[..., None], rgb, np.where((cv2.GaussianBlur(g, (0, 0), s) > 1e-3)[..., None], q, rgb))
    save_webp(T("decals_base.webp"), np.dstack([np.clip(rgb[..., ::-1], 0, 1), al]), 86); N2 = cv2.resize(N, (512, 512), interpolation=cv2.INTER_AREA); O2 = cv2.resize(O, (512, 512), interpolation=cv2.INTER_AREA); save_webp(T("decals_nrm.webp"), N2[..., ::-1], 88); save_webp(T("decals_orm.webp"), O2[..., ::-1], 88)
    cells = {k: dict(uv=[r[0] / S, 1 - r[3] / S, r[2] / S, 1 - r[1] / S], size=list(m)) for k, (r, m) in CELDAS.items()}; save_json(os.path.join(WORK, "decals.json"), dict(size=[S, S], cells=cells))
    a = al[..., None]; v = np.clip(rgb * a + srgb_oetf(np.array([.03, .03, .031], np.float32)) * (1 - a), 0, 1); cv2.imwrite(os.path.join(PREV, "decals.jpg"), (np.hstack([v ** .75, np.dstack([cv2.resize(O2[..., 1], (S, S))] * 3)]) * 255).astype(np.uint8)); print({n: os.path.getsize(T("decals_%s.webp" % n)) for n in ("base", "nrm", "orm")})


if __name__ == "__main__":
    main()
