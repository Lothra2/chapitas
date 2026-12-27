"""Core gameplay sound effects: bat hits, cap impacts, swings, releases, UI.

Run:  python3 sfx_core.py            (builds + exports + contact sheets)
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import aio, analysis, registry
from lib.dsp import (SR, rng, secs, modal, strike, white, pink, bp, hp, lp, reson, env_exp, hann_env, morph_bp,
                     mix_into, db2lin, sine, peq, saturate, fade, env_points, trim_tail, lp_res, TWO_PI)
from lib.phys import (cap_modes, cap_tick, stick_modes, crate_knock, crate_modes, bounce_times, wobble_times,
                      whoosh, place, STICK_F)
from lib.registry import seed_of
from functools import partial

strike = partial(strike, taper=0.008)     # SFX: never end a still-ringing buffer on a step


# ---------------------------------------------------------------------------
# bat on cap
# ---------------------------------------------------------------------------
def _wood(n, seed, pos, tc, tau_scale=1.0, thock=0.35, lo_cut=0):
    f, tau, a = stick_modes(seed, pos=pos, lo_cut=lo_cut, tau_scale=tau_scale)
    y = strike(f, tau, a, n, tc=tc, seed=seed + 1)
    y /= np.max(np.abs(y)) + 1e-12
    if thock > 0:  # stick + hands as a lump: short low thump
        r = rng(seed + 2)
        ft = r.uniform(190.0, 260.0)
        th = strike([ft, ft * 1.71], [0.011, 0.007], [1.0, 0.4], n, tc=tc * 2.5, seed=seed + 3)
        y += thock * th / (np.max(np.abs(th)) + 1e-12)
    return y


def hit_clean(i):
    """Stick squarely on the cap: sharp wooden TAC + the cap leaving ringing."""
    s = seed_of("hit_clean", i)
    r = rng(s)
    n = secs(r.uniform(0.24, 0.30))
    wood = _wood(n, s, pos=r.uniform(0.74, 0.86), tc=r.uniform(0.00013, 0.00020), thock=0.42)
    # cap rings freely while it flies off, spinning: slight flutter
    f, tau, a = cap_modes(s + 20, tau_scale=r.uniform(1.25, 1.6), bright=0.2)
    ring = strike(f, tau, a, n, tc=0.00009, seed=s + 21)
    ring /= np.max(np.abs(ring)) + 1e-12
    t = np.arange(n) / SR
    spin = r.uniform(55.0, 90.0)
    ring *= 1.0 - 0.28 * (0.5 + 0.5 * np.sin(TWO_PI * spin * t + r.uniform(0, 6.28)))
    # contact crack: broadband, a few hundred microseconds
    nc = secs(0.006)
    crack = hp(white(nc, s + 30), 1200.0, 2) * env_exp(nc, 0.0007)
    crack /= np.max(np.abs(crack)) + 1e-12
    # the wooden TAC must lead: it carries the first 10 ms, the ring is the tail
    y = 1.45 * wood + 0.50 * ring
    y[:nc] += 1.25 * crack
    y = saturate(y, 4.0, "tanh", oversample=2)
    return y


def hit_weak(i):
    """Off the tip or near the hands: duller, more wood, little ring."""
    s = seed_of("hit_weak", i)
    r = rng(s)
    n = secs(r.uniform(0.20, 0.26))
    pos = r.choice([0.97, 0.35, 0.93])
    wood = _wood(n, s, pos=pos, tc=r.uniform(0.00040, 0.00060), tau_scale=1.35, thock=0.75)
    # low modes of the stick speak more
    f = STICK_F[:4] * (1 + r.normal(0, 0.02, 4))
    low = strike(f, [0.030, 0.024, 0.018, 0.014], [0.7, 1.0, 0.8, 0.5], n, tc=0.0006, seed=s + 5)
    low /= np.max(np.abs(low)) + 1e-12
    cf, ctau, ca = cap_modes(s + 20, tau_scale=r.uniform(0.35, 0.5), bright=-0.6)
    ring = strike(cf, ctau, ca, n, tc=0.00035, seed=s + 21)
    ring /= np.max(np.abs(ring)) + 1e-12
    y = 0.8 * wood + 0.7 * low + 0.22 * ring
    return y


def hit_foul(i):
    """Glancing contact: thin tick, almost no wood body."""
    s = seed_of("hit_foul", i)
    r = rng(s)
    n = secs(r.uniform(0.10, 0.15))
    f, tau, a = stick_modes(s, pos=r.uniform(0.6, 0.9), lo_cut=1500, tau_scale=0.55)
    wood = strike(f, tau, a, n, tc=0.00010, seed=s + 1)
    wood /= np.max(np.abs(wood)) + 1e-12
    tick = cap_tick(n, s + 7, tc=0.00007, tau_scale=r.uniform(0.5, 0.75), bright=0.6, click=0.7)
    # scrape of the skirt teeth along the wood: 3-5 micro ticks in ~4 ms
    y = 0.30 * wood + 0.9 * tick
    for k in range(int(r.integers(2, 5))):
        tt = 0.0008 * (k + 1) * r.uniform(0.8, 1.3)
        place(y, cap_tick(secs(0.03), s + 40 + k, tc=0.00006, tau_scale=0.2, bright=0.8, click=0.3), tt, 0.35 * 0.7 ** k)
    return y


# ---------------------------------------------------------------------------
# cap into the crate = STRIKE
# ---------------------------------------------------------------------------
def chapa_gavera(i):
    s = seed_of("chapa_gavera", i)
    r = rng(s)
    total = r.uniform(0.48, 0.68)
    n = secs(total)
    y = np.zeros(n)
    n_knocks = [3, 4, 2, 3][i % 4]
    # first impact: fast cap into a wall, whole crate jolts
    t = 0.0
    k0 = crate_knock(secs(0.20), s + 1, "wall", tc=r.uniform(0.00055, 0.00075), boxy=0.75)
    place(y, k0, t, 1.0)
    jolt = strike([r.uniform(105, 135), r.uniform(170, 200)], [0.022, 0.014], [1.0, 0.5], secs(0.12), tc=0.0025, seed=s + 2)
    place(y, jolt / (np.max(np.abs(jolt)) + 1e-12), t, 0.55)
    place(y, cap_tick(secs(0.05), s + 3, tc=0.00016, tau_scale=0.22, bright=-0.2, click=0.35), t, 0.42)
    # ricochets inside: walls / dividers / bottom, quickly losing energy
    gap = r.uniform(0.045, 0.075)
    lvl = 1.0
    for k in range(1, n_knocks):
        t += gap * r.uniform(0.85, 1.2)
        lvl *= r.uniform(0.42, 0.6)
        where = "bottom" if k == n_knocks - 1 else r.choice(["wall", "rim", "wall"])
        kn = crate_knock(secs(0.14), s + 10 * k, where, tc=r.uniform(0.0006, 0.0010), boxy=0.6)
        place(y, kn, t, lvl)
        place(y, cap_tick(secs(0.04), s + 10 * k + 1, tc=0.00018, tau_scale=0.2, bright=-0.1, click=0.3), t, 0.45 * lvl)
        gap *= r.uniform(0.6, 0.8)
    # settling: the cap chatters on the plastic bottom
    t += 0.03
    settle = r.uniform(0.20, 0.34)
    wt, wu = wobble_times(settle, f_start=r.uniform(28, 40), f_end=r.uniform(110, 150))
    for j, (tt, u) in enumerate(zip(wt, wu)):
        amp = lvl * 0.5 * u ** 0.8 * r.uniform(0.7, 1.1)
        kn = crate_knock(secs(0.05), s + 200 + j % 5, "bottom", tc=0.0009, boxy=0.4)
        place(y, kn, t + tt, 0.55 * amp)
        place(y, cap_tick(secs(0.02), s + 300 + j % 7, tc=0.0002, tau_scale=0.12, bright=0.0, click=0.2), t + tt, 0.5 * amp)
    return trim_tail(y, -62.0, 0.012)


def chapa_gavera_borde(i):
    """Cap clips the rim and skips off: stiff plastic tick + cap ring."""
    s = seed_of("chapa_gavera_borde", i)
    r = rng(s)
    n = secs(r.uniform(0.34, 0.42))
    y = np.zeros(n)
    place(y, crate_knock(secs(0.12), s + 1, "rim", tc=0.00035, boxy=0.25), 0.0, 1.0)
    ring = cap_tick(secs(0.16), s + 2, tc=0.00010, tau_scale=0.85, bright=0.3, click=0.5)
    place(y, ring, 0.0, 0.85)
    # lands on the ground a moment later
    t2 = r.uniform(0.17, 0.24)
    place(y, cap_tick(secs(0.06), s + 3, tc=0.00008, tau_scale=0.3, bright=0.2, click=0.6), t2, 0.40)
    place(y, cap_tick(secs(0.04), s + 4, tc=0.00008, tau_scale=0.2, bright=0.2, click=0.6), t2 + r.uniform(0.04, 0.06), 0.2)
    return trim_tail(y, -62.0, 0.012)


# ---------------------------------------------------------------------------
# cap on asphalt
# ---------------------------------------------------------------------------
def chapa_piso(i):
    s = seed_of("chapa_piso", i)
    r = rng(s)
    wobble = [False, True, False, True, True][i % 5]
    first_gap = [0.20, 0.16, 0.27, 0.12, 0.22][i % 5]
    times, vels = bounce_times(first_gap, r.uniform(0.48, 0.62), n_max=9, seed=s + 1)
    end = times[-1]
    wdur = r.uniform(0.30, 0.50) if wobble else 0.0
    n = secs(end + wdur + 0.12)
    y = np.zeros(n)
    for k, (t, v) in enumerate(zip(times, vels)):
        gap_next = (times[k + 1] - t) if k + 1 < len(times) else 0.03
        flat = r.random() < 0.4  # flat slap vs edge hit
        # the cap rings in the air until the next contact
        tau_scale = float(np.clip(gap_next / 0.09, 0.12, 0.75))
        tick = cap_tick(secs(min(0.14, gap_next + 0.02)), s + 10 + k, tc=0.00012 if flat else 0.00007,
                        tau_scale=tau_scale, bright=-0.5 if flat else 0.5, click=0.9 if flat else 0.6)
        # asphalt grit: tiny broadband click, no resonance
        ng = secs(0.003)
        grit = bp(white(ng, s + 50 + k), 1500.0, 9000.0) * env_exp(ng, 0.0005)
        tick[:ng] += 0.5 * grit / (np.max(np.abs(grit)) + 1e-12)
        tick = fade(tick, 0.0, 0.006)  # the next contact damps the ring
        place(y, tick, t, v ** 0.85 * r.uniform(0.8, 1.1))
    if wobble:
        wt, wu = wobble_times(wdur, f_start=r.uniform(20, 30), f_end=r.uniform(120, 170))
        base = vels[-1] ** 0.85 * 0.9
        for j, (tt, u) in enumerate(zip(wt, wu)):
            tk = cap_tick(secs(0.03), s + 100 + j % 9, tc=0.00008, tau_scale=0.10 + 0.25 * u, bright=0.3, click=0.5)
            place(y, tk, end + 0.01 + tt, base * (0.25 + 0.75 * u) * r.uniform(0.75, 1.1))
    return trim_tail(y, -60.0, 0.015)


# ---------------------------------------------------------------------------
# air
# ---------------------------------------------------------------------------
def swing(i):
    s = seed_of("swing", i)
    r = rng(s)
    n = secs(r.uniform(0.17, 0.24))
    y = whoosh(n, s, f_lo=r.uniform(260, 340), f_hi=r.uniform(1300, 1800), q=1.5, skew=r.uniform(0.52, 0.62),
               tone=0.45, tone_f=(140.0, r.uniform(300, 380)), rise=1.0)
    y = hp(y, 110.0, 2)
    return fade(y, 0.004, 0.02)


def swing_fuerte(i):
    s = seed_of("swing_fuerte", i)
    r = rng(s)
    n = secs(r.uniform(0.25, 0.31))
    y = whoosh(n, s, f_lo=r.uniform(200, 260), f_hi=r.uniform(1900, 2500), q=1.3, skew=r.uniform(0.5, 0.58),
               tone=0.6, tone_f=(150.0, r.uniform(420, 520)), rise=1.2)
    y += 0.5 * lp(whoosh(n, s + 5, 90, 320, q=1.2, skew=0.55), 400.0)
    y = hp(y, 80.0, 2)
    return fade(y, 0.004, 0.03)


def lanzamiento(i):
    """Release: sleeve/arm whoosh plus the finger flick off the cap."""
    s = seed_of("lanzamiento", i)
    r = rng(s)
    n = secs(r.uniform(0.15, 0.19))
    arm = whoosh(n, s, f_lo=r.uniform(180, 240), f_hi=r.uniform(900, 1200), q=1.1, skew=0.6, tone=0.0)
    arm = lp(arm, 2600.0, 2)
    # cloth: soft crackly noise, low level
    cloth = bp(white(n, s + 1), 1500.0, 6000.0) * hann_env(n, 0.5) ** 2
    cloth *= 0.5 + 0.5 * np.abs(lp(white(n, s + 2), 90.0))  # slow roughness
    y = arm / (np.max(np.abs(arm)) + 1e-12) + 0.10 * cloth / (np.max(np.abs(cloth)) + 1e-12)
    # flick at the peak of the arm speed: nail on tinplate, cap already free
    t_f = n / SR * 0.60
    flick = cap_tick(secs(0.05), s + 3, tc=0.00016, tau_scale=0.45, bright=0.1, click=0.25)
    snap = bp(white(secs(0.006), s + 4), 900.0, 4000.0) * env_exp(secs(0.006), 0.0012)
    place(y, flick, t_f, 0.42)
    place(y, snap / (np.max(np.abs(snap)) + 1e-12), t_f - 0.0005, 0.30)
    return fade(hp(y, 120.0, 2), 0.006, 0.025)


# ---------------------------------------------------------------------------
# UI: same sound world (cap tick, wood knock, bottle tap)
# ---------------------------------------------------------------------------
def _bottle_tap(n, seed, f0=2150.0, tau=0.035, tc=0.00025):
    r = rng(seed)
    f = np.array([f0, f0 * 1.52, f0 * 2.31, f0 * 3.07, f0 * 4.18]) * (1 + r.normal(0, 0.01, 5))
    y = strike(f, tau * np.array([1.0, 0.8, 0.55, 0.4, 0.3]), [1.0, 0.55, 0.4, 0.22, 0.12], n, tc=tc, seed=seed + 1)
    return y / (np.max(np.abs(y)) + 1e-12)


def ui_click():
    s = seed_of("ui_click")
    return cap_tick(secs(0.06), s, tc=0.00009, tau_scale=0.30, bright=0.2, click=0.5)


def ui_elegir():
    s = seed_of("ui_elegir")
    n = secs(0.17)
    y = 0.9 * _bottle_tap(n, s, 2150.0, 0.030)
    place(y, cap_tick(secs(0.05), s + 1, tc=0.00009, tau_scale=0.35, click=0.4), 0.0, 0.45)
    return y


def ui_atras():
    s = seed_of("ui_atras")
    n = secs(0.13)
    f, tau, a = stick_modes(s, pos=0.5, tau_scale=1.1)
    y = strike(f * 0.8, tau, a, n, tc=0.0005, seed=s + 1)
    return y / (np.max(np.abs(y)) + 1e-12)


def ui_error():
    s = seed_of("ui_error")
    n = secs(0.19)
    y = np.zeros(n)
    place(y, crate_knock(secs(0.09), s + 1, "bottom", tc=0.0011, boxy=0.7), 0.0, 1.0)
    place(y, crate_knock(secs(0.09), s + 2, "bottom", tc=0.0012, boxy=0.7), 0.085, 0.8)
    return y


def ui_listo():
    s = seed_of("ui_listo")
    n = secs(0.195)
    y = np.zeros(n)
    place(y, _bottle_tap(secs(0.10), s, 1760.0, 0.022), 0.0, 0.8)
    place(y, _bottle_tap(secs(0.13), s + 1, 2637.0, 0.028), 0.065, 1.0)
    place(y, cap_tick(secs(0.05), s + 2, tc=0.00009, tau_scale=0.4, click=0.4), 0.065, 0.4)
    return y


FAMILIES = {
    # key: (function, n_variants, bitrate, suggested gain)
    "hit_clean": (hit_clean, 4, 160, 1.0),
    "hit_weak": (hit_weak, 3, 128, 0.85),
    "hit_foul": (hit_foul, 3, 160, 0.7),
    "chapa_gavera": (chapa_gavera, 4, 160, 1.0),
    "chapa_gavera_borde": (chapa_gavera_borde, 2, 160, 0.85),
    "chapa_piso": (chapa_piso, 5, 160, 0.8),
    "swing": (swing, 4, 128, 0.8),
    "swing_fuerte": (swing_fuerte, 2, 128, 0.95),
    "lanzamiento": (lanzamiento, 3, 128, 0.7),
}
SINGLES = {
    "ui_click": (ui_click, 160, 0.6),
    "ui_elegir": (ui_elegir, 160, 0.7),
    "ui_atras": (ui_atras, 128, 0.7),
    "ui_error": (ui_error, 128, 0.8),
    "ui_listo": (ui_listo, 160, 0.7),
}


def build(only=None, sheets=True):
    report = []
    for key, (fn, nv, br, gain) in FAMILIES.items():
        if only and key not in only:
            continue
        sounds = [fn(i) for i in range(nv)]
        sounds = registry.export_sfx_family(key, sounds, gain=gain, bitrate=br)
        if sheets:
            analysis.contact_sheet([(f"{key}_{i + 1}", x) for i, x in enumerate(sounds)],
                                   os.path.join(aio.ANA_DIR, f"sfx_{key}.png"), key)
        report += [analysis.describe(x, f"{key}_{i + 1}") for i, x in enumerate(sounds)]
    ui = []
    for key, (fn, br, gain) in SINGLES.items():
        if only and key not in only:
            continue
        x = registry.export_sfx_family(key, [fn()], gain=gain, bitrate=br, fade_out=0.006)[0]
        ui.append((key, x))
        report.append(analysis.describe(x, key))
    if ui and sheets:
        analysis.contact_sheet(ui, os.path.join(aio.ANA_DIR, "sfx_ui.png"), "UI", cols=5)
    return report


if __name__ == "__main__":
    only = set(sys.argv[1:]) or None
    rep = build(only)
    for r in rep:
        print(r)
    registry.build_manifest()
