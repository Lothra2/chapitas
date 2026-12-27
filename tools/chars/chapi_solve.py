"""Monocular 3D joint solve for one video.

MediaPipe gives accurate 2D landmarks but its metric "world" landmarks are hip-centred, weak-perspective
and biased in depth.  Here the body joints are re-solved in true camera space as a sparse non-linear
least-squares problem over the whole clip:

  * reprojection of every joint onto its 2D landmark through a pinhole camera (the phone is ~1.7 m away,
    so real perspective matters),
  * constant bone lengths (subject-specific, estimated from the clip, left/right symmetric),
  * a weak prior on bone direction from the MediaPipe world landmarks (it mostly decides the depth sign),
  * acceleration smoothness (weak for the fast arm, stronger for trunk and legs),
  * foot contacts: planted feet do not move and sit on the floor plane; nothing goes below the floor,
  * hands clasped while they are together (set position / both hands on the stick).

The floor plane comes from the gravity direction (vertical vanishing point) and one unknown camera height.
Camera space: x right, y down, z forward (metres).
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

# landmark indices (MediaPipe pose)
LSH, RSH, LEL, REL, LWR, RWR = 11, 12, 13, 14, 15, 16
LPK, RPK, LIX, RIX = 17, 18, 19, 20
LHIP, RHIP, LKN, RKN, LAN, RAN, LHE, RHE, LTO, RTO = 23, 24, 25, 26, 27, 28, 29, 30, 31, 32

JOINTS = [LSH, RSH, LEL, REL, LWR, RWR, LPK, RPK, LIX, RIX, LHIP, RHIP, LKN, RKN, LAN, RAN, LHE, RHE, LTO, RTO]
JI = {j: i for i, j in enumerate(JOINTS)}
NJ = len(JOINTS)

# (a, b, sigma_len [m], sigma_prior [m])   lengths are tied left/right through SYM
BONES = [
    (LSH, LEL, 0.006, 0.07), (RSH, REL, 0.006, 0.07), (LEL, LWR, 0.006, 0.07), (REL, RWR, 0.006, 0.07),
    (LHIP, LKN, 0.006, 0.06), (RHIP, RKN, 0.006, 0.06), (LKN, LAN, 0.006, 0.06), (RKN, RAN, 0.006, 0.06),
    (LAN, LHE, 0.006, 0.04), (RAN, RHE, 0.006, 0.04), (LHE, LTO, 0.008, 0.05), (RHE, RTO, 0.008, 0.05),
    (LAN, LTO, 0.008, 0.05), (RAN, RTO, 0.008, 0.05),
    (LSH, RSH, 0.008, 0.05), (LHIP, RHIP, 0.005, 0.04),
    (LSH, LHIP, 0.030, 0.06), (RSH, RHIP, 0.030, 0.06), (LSH, RHIP, 0.035, 0.06), (RSH, LHIP, 0.035, 0.06),
    (LWR, LPK, 0.008, 0.04), (RWR, RPK, 0.008, 0.04), (LWR, LIX, 0.008, 0.04), (RWR, RIX, 0.008, 0.04),
    (LPK, LIX, 0.008, 0.03), (RPK, RIX, 0.008, 0.03),
]
MIRROR = {LSH: RSH, LEL: REL, LWR: RWR, LPK: RPK, LIX: RIX, LHIP: RHIP, LKN: RKN, LAN: RAN, LHE: RHE, LTO: RTO}
MIRROR.update({v: k for k, v in list(MIRROR.items())})

# reprojection sigma (px at 1080x1920) per joint class and acceleration sigma (m / frame^2 at 30 fps)
SIG_PX = {LSH: 5, RSH: 5, LEL: 5, REL: 5, LWR: 5, RWR: 5, LPK: 9, RPK: 9, LIX: 9, RIX: 9,
          LHIP: 6, RHIP: 6, LKN: 5, RKN: 5, LAN: 5, RAN: 5, LHE: 7, RHE: 7, LTO: 7, RTO: 7}
SIG_ACC = {LSH: 0.012, RSH: 0.012, LEL: 0.03, REL: 0.03, LWR: 0.05, RWR: 0.05, LPK: 0.05, RPK: 0.05, LIX: 0.05, RIX: 0.05,
           LHIP: 0.008, RHIP: 0.008, LKN: 0.015, RKN: 0.015, LAN: 0.02, RAN: 0.02, LHE: 0.02, RHE: 0.02, LTO: 0.02, RTO: 0.02}
# landmark heights above the floor for a flat bare foot (m)
FLAT_H = {'ankle': 0.075, 'heel': 0.030, 'toe': 0.018}


def bone_lengths(wld, vis, scale):
    """Median bone lengths from the world landmarks (confident frames), symmetrised and scaled."""
    L = {}
    for a, b, _, _ in BONES:
        d = np.linalg.norm(wld[:, a] - wld[:, b], axis=-1)
        w = (vis[:, a] > 0.6) & (vis[:, b] > 0.6)
        L[(a, b)] = float(np.median(d[w])) if w.sum() > 5 else float(np.median(d))
    out = {}
    for (a, b), v in L.items():
        m = (MIRROR[a], MIRROR[b])
        if m not in L:
            m = (m[1], m[0])
        out[(a, b)] = 0.5 * (v + L.get(m, v)) * scale
    return out


def solve(img, wld, vis, spread_px, up, focal, size, scale, contacts, hands_together=(), init_trans=None,
          lengths=None, iters=60, verbose=1, w_prior=1.0, fixed_len_scale=None):
    """
    img: (T,33,2) pixel coordinates, wld: (T,33,3) MediaPipe world landmarks, vis: (T,33)
    spread_px: (T,33) disagreement between estimator passes in px (down-weights unreliable frames)
    up: unit 'up' vector in camera coords; scale: metric scale applied to the world landmarks
    contacts: dict side('L'/'R') -> list of (f0, f1, kind) with kind in {'flat','toe'} (inclusive frames)
    hands_together: list of (f0, f1, dist) frames where the wrists stay `dist` metres apart
    Returns dict(X=(T,33,3) camera-space joints (solved ones replaced), h_cam, lengths, cost)
    """
    T = img.shape[0]
    W, H = size
    cx, cy = W / 2.0, H / 2.0
    wl = wld * scale
    if lengths is None:
        lengths = bone_lengths(wld, vis, scale)
    # ---- initial guess: world landmarks placed in camera space
    X0 = (wl + init_trans[:, None, :])[:, JOINTS]            # (T,NJ,3)
    nX = T * NJ * 3
    hi = nX                                                   # index of camera height variable
    # initial camera height: flat feet at the start
    feet0 = []
    for side, a, h, t in (('L', LAN, LHE, LTO), ('R', RAN, RHE, RTO)):
        for f0, f1, kind in contacts.get(side, []):
            if kind == 'flat':
                fr = np.arange(f0, min(f1, T - 1) + 1)
                feet0.append(-(X0[fr, JI[h]] @ up) + FLAT_H['heel'])
                feet0.append(-(X0[fr, JI[t]] @ up) + FLAT_H['toe'])
    h0 = float(np.median(np.concatenate(feet0))) if feet0 else 1.2
    x0 = np.concatenate([X0.ravel(), [h0]])

    def vid(t, j, c):
        return (t * NJ + JI[j]) * 3 + c

    rows, cols = [], []        # sparsity
    blocks = []                # residual evaluators
    nres = [0]

    def add_sparsity(r_idx, c_idx):
        rows.append(np.asarray(r_idx).ravel()); cols.append(np.asarray(c_idx).ravel())

    tt = np.arange(T)

    # (1) reprojection ------------------------------------------------------------------
    inside = (img[..., 0] > -0.05 * W) & (img[..., 0] < 1.05 * W) & (img[..., 1] > -0.05 * H) & (img[..., 1] < 1.05 * H)
    w_rep = np.zeros((T, NJ))
    for j in JOINTS:
        w = np.clip(vis[:, j], 0.0, 1.0) ** 1.0
        w = np.where(inside[:, j], w, w * 0.15)
        w = w / (1.0 + (spread_px[:, j] / 12.0) ** 2)
        w_rep[:, JI[j]] = np.sqrt(np.maximum(w, 1e-3)) / SIG_PX[j]
    uv = img[:, JOINTS, :2]
    r0 = nres[0]; nres[0] += T * NJ * 2
    base = (np.arange(T * NJ) * 3)
    for k in range(2):
        ridx = r0 + np.arange(T * NJ) * 2 + k
        add_sparsity(ridx, base + k); add_sparsity(ridx, base + 2)

    def f_rep(X, h):
        z = np.maximum(X[..., 2], 0.2)
        ru = (focal * X[..., 0] / z + cx - uv[..., 0]) * w_rep
        rv = (focal * X[..., 1] / z + cy - uv[..., 1]) * w_rep
        r = np.stack([ru, rv], axis=-1)
        # robust: soft-L1 style squashing
        return (np.sign(r) * np.sqrt(2 * (np.sqrt(1 + (r / 3.0) ** 2) - 1)) * 3.0).ravel()
    blocks.append(f_rep)

    # (2) bone lengths + (3) world-landmark prior on the bone vector ---------------------
    ia = np.array([JI[a] for a, b, _, _ in BONES]); ib = np.array([JI[b] for a, b, _, _ in BONES])
    Ls = np.array([lengths[(a, b)] for a, b, _, _ in BONES])
    sl = np.array([s for _, _, s, _ in BONES]); sp = np.array([s for _, _, _, s in BONES])
    NB = len(BONES)
    r0 = nres[0]; nres[0] += T * NB
    for bi in range(NB):
        ridx = r0 + tt * NB + bi
        for c in range(3):
            add_sparsity(ridx, (tt * NJ + ia[bi]) * 3 + c); add_sparsity(ridx, (tt * NJ + ib[bi]) * 3 + c)

    def f_len(X, h):
        d = np.linalg.norm(X[:, ia] - X[:, ib], axis=-1)
        return ((d - Ls) / sl).ravel()
    blocks.append(f_len)

    pri = wl[:, [a for a, b, _, _ in BONES]] - wl[:, [b for a, b, _, _ in BONES]]      # (T,NB,3)
    # prior confidence: lower when the bone's landmarks are not visible
    va = vis[:, [a for a, b, _, _ in BONES]]; vb = vis[:, [b for a, b, _, _ in BONES]]
    wp = np.sqrt(np.clip(np.minimum(va, vb), 0.05, 1.0)) * w_prior / sp
    r0 = nres[0]; nres[0] += T * NB * 3
    for bi in range(NB):
        for c in range(3):
            ridx = r0 + (tt * NB + bi) * 3 + c
            add_sparsity(ridx, (tt * NJ + ia[bi]) * 3 + c); add_sparsity(ridx, (tt * NJ + ib[bi]) * 3 + c)

    def f_pri(X, h):
        return (((X[:, ia] - X[:, ib]) - pri) * wp[..., None]).ravel()
    blocks.append(f_pri)

    # (4) acceleration smoothness ---------------------------------------------------------
    sacc = np.array([SIG_ACC[j] for j in JOINTS])
    r0 = nres[0]; nres[0] += (T - 2) * NJ * 3
    t1 = np.arange(1, T - 1)
    for ji in range(NJ):
        for c in range(3):
            ridx = r0 + ((t1 - 1) * NJ + ji) * 3 + c
            for dt in (-1, 0, 1):
                add_sparsity(ridx, ((t1 + dt) * NJ + ji) * 3 + c)

    def f_acc(X, h):
        a = X[2:] - 2 * X[1:-1] + X[:-2]
        return (a / sacc[None, :, None]).ravel()
    blocks.append(f_acc)

    # (5,6) contacts ------------------------------------------------------------------------
    cvel = []      # (t, joint) pairs: X[t+1,j] == X[t,j]
    chgt = []      # (t, joint, height)
    for side, a, hl, to in (('L', LAN, LHE, LTO), ('R', RAN, RHE, RTO)):
        for f0, f1, kind in contacts.get(side, []):
            f1 = min(f1, T - 1)
            js = [(a, FLAT_H['ankle']), (hl, FLAT_H['heel']), (to, FLAT_H['toe'])] if kind == 'flat' else [(to, FLAT_H['toe'])]
            for j, hh in js:
                for t in range(f0, f1 + 1):
                    chgt.append((t, JI[j], hh))
                    if t < f1:
                        cvel.append((t, JI[j]))
    cvel = np.array(cvel).reshape(-1, 2); chgt = np.array(chgt, float).reshape(-1, 3)
    SIG_CV, SIG_CH = 0.0025, 0.006
    r0 = nres[0]; nres[0] += len(cvel) * 3
    for c in range(3):
        ridx = r0 + np.arange(len(cvel)) * 3 + c
        add_sparsity(ridx, (cvel[:, 0] * NJ + cvel[:, 1]) * 3 + c)
        add_sparsity(ridx, ((cvel[:, 0] + 1) * NJ + cvel[:, 1]) * 3 + c)

    def f_cvel(X, h):
        return ((X[cvel[:, 0] + 1, cvel[:, 1]] - X[cvel[:, 0], cvel[:, 1]]) / SIG_CV).ravel()
    blocks.append(f_cvel)

    ct = chgt[:, 0].astype(int); cj = chgt[:, 1].astype(int); chh = chgt[:, 2]
    r0 = nres[0]; nres[0] += len(chgt)
    ridx = r0 + np.arange(len(chgt))
    for c in range(3):
        add_sparsity(ridx, (ct * NJ + cj) * 3 + c)
    add_sparsity(ridx, np.full(len(chgt), hi))

    def f_chgt(X, h):
        return ((X[ct, cj] @ up + h - chh) / SIG_CH)
    blocks.append(f_chgt)

    # (7) nothing below the floor (hinge) for foot points -----------------------------------------
    fj = np.array([JI[j] for j in (LAN, RAN, LHE, RHE, LTO, RTO)])
    fmin = np.array([0.06, 0.06, 0.02, 0.02, 0.008, 0.008])
    r0 = nres[0]; nres[0] += T * len(fj)
    for k in range(len(fj)):
        ridx = r0 + tt * len(fj) + k
        for c in range(3):
            add_sparsity(ridx, (tt * NJ + fj[k]) * 3 + c)
        add_sparsity(ridx, np.full(T, hi))

    def f_floor(X, h):
        hgt = X[:, fj] @ up + h - fmin
        return (np.minimum(hgt, 0.0) / 0.004).ravel()
    blocks.append(f_floor)

    # (8) hands together -------------------------------------------------------------------------
    ht = []
    for f0, f1, dist in hands_together:
        for t in range(f0, min(f1, T - 1) + 1):
            ht.append((t, dist))
    ht = np.array(ht, float).reshape(-1, 2)
    htt = ht[:, 0].astype(int)
    r0 = nres[0]; nres[0] += len(ht)
    ridx = r0 + np.arange(len(ht))
    for c in range(3):
        add_sparsity(ridx, (htt * NJ + JI[LWR]) * 3 + c); add_sparsity(ridx, (htt * NJ + JI[RWR]) * 3 + c)

    def f_hands(X, h):
        d = np.linalg.norm(X[htt, JI[LWR]] - X[htt, JI[RWR]], axis=-1)
        return (d - ht[:, 1]) / 0.01
    blocks.append(f_hands)

    # (9) keep knees / elbows from folding the wrong way is handled by the prior; mild depth anchor of the
    #     pelvis to the initial guess keeps the whole body from drifting along the view ray.
    r0 = nres[0]; nres[0] += T
    ridx = r0 + tt
    for j in (LHIP, RHIP):
        add_sparsity(ridx, (tt * NJ + JI[j]) * 3 + 2)
    zc0 = 0.5 * (X0[:, JI[LHIP], 2] + X0[:, JI[RHIP], 2])

    def f_anchor(X, h):
        return (0.5 * (X[:, JI[LHIP], 2] + X[:, JI[RHIP], 2]) - zc0) / 0.25
    blocks.append(f_anchor)

    M = nres[0]
    rr = np.concatenate(rows); cc = np.concatenate(cols)
    spars = coo_matrix((np.ones(len(rr), np.int8), (rr, cc)), shape=(M, nX + 1)).tocsr()
    spars.data[:] = 1

    def fun(x):
        X = x[:nX].reshape(T, NJ, 3); h = x[hi]
        return np.concatenate([b(X, h) for b in blocks])

    res = least_squares(fun, x0, jac_sparsity=spars, method='trf', x_scale='jac', max_nfev=iters, verbose=verbose,
                        ftol=1e-5, xtol=1e-6, gtol=1e-8)
    X = res.x[:nX].reshape(T, NJ, 3)
    out = wl + init_trans[:, None, :]
    out[:, JOINTS] = X
    # per-block cost summary
    costs = {}
    names = ['reproj', 'length', 'prior', 'accel', 'contact_vel', 'contact_h', 'floor', 'hands', 'anchor']
    for n, b in zip(names, blocks):
        r = b(X, res.x[hi])
        costs[n] = float((r ** 2).sum())
    # reprojection error in px
    z = X[..., 2]
    du = focal * X[..., 0] / z + cx - uv[..., 0]; dv = focal * X[..., 1] / z + cy - uv[..., 1]
    rep = np.hypot(du, dv)
    return dict(X=out, h_cam=float(res.x[hi]), lengths=lengths, costs=costs, reproj_px=rep, nfev=res.nfev, joints=JOINTS)
