"""World sound effects: cap against wall / car / zinc roof, car alarm,
catches, fielding, footsteps, the broomstick on the ground, a hand clap and
the pump jacks of the UCV.

Run:  python3 sfx_world.py [keys...]
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.signal import fftconvolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import aio, analysis, registry
from lib.dsp import (SR, TWO_PI, rng, secs, strike, white, bp, hp, lp, reson, env_exp, hann_env, pulse, peq,
                     saturate, fade, env_points, trim_tail, mix_into)
from lib.phys import cap_tick, bounce_times, place
from lib.registry import seed_of
from functools import partial

strike = partial(strike, taper=0.008)     # SFX: never end a still-ringing buffer on a step


def _norm(x):
    return x / (np.max(np.abs(x)) + 1e-12)


# ---------------------------------------------------------------------------
# cap against things
# ---------------------------------------------------------------------------
def chapa_pared(i):
    """Painted block wall: rigid and dead, so a hard click with a little
    plaster knock; then the cap drops to the pavement."""
    s = seed_of("chapa_pared", i)
    r = rng(s)
    fall = r.uniform(0.28, 0.42)                     # 0.4-0.9 m drop
    times, vels = bounce_times(r.uniform(0.07, 0.11), r.uniform(0.42, 0.55), n_max=4, seed=s + 1)
    y = np.zeros(secs(fall + times[-1] + 0.16))
    tick = cap_tick(secs(0.10), s + 2, tc=0.00008, tau_scale=0.55, bright=0.3, click=0.9)
    nk = secs(0.03)
    knock = strike([r.uniform(380, 520), r.uniform(900, 1200), r.uniform(1900, 2500)], [0.007, 0.004, 0.0025],
                   [1.0, 0.7, 0.4], nk, tc=0.00030, seed=s + 3)
    grit = bp(white(nk, s + 4), 1800.0, 8000.0) * env_exp(nk, 0.0015)
    place(y, tick, 0.0, 1.0)
    place(y, _norm(knock), 0.0, 0.95)
    place(y, _norm(grit), 0.0, 0.35)
    for k, (t, v) in enumerate(zip(times, vels)):
        gap = (times[k + 1] - t) if k + 1 < len(times) else 0.03
        tk = cap_tick(secs(min(0.12, gap + 0.02)), s + 10 + k, tc=0.0001, tau_scale=float(np.clip(gap / 0.09, 0.12, 0.7)),
                      bright=0.0, click=0.7)
        place(y, fade(tk, 0.0, 0.006), fall + t, 0.42 * v ** 0.85)
    return trim_tail(y, -60.0, 0.015)


def chapa_carro(i):
    """Car body panel (0.75 mm steel, painted and lined): a short 'tonk' at
    170-1500 Hz under the cap's own tick. Variant 2 is a hood: rings longer."""
    s = seed_of("chapa_carro", i)
    r = rng(s)
    hood = i % 2 == 1
    n = secs(0.60 if hood else 0.44)
    nm = 14
    f = np.sort(np.exp(r.uniform(np.log(170.0), np.log(1500.0), nm)))
    emph = np.exp(-0.5 * (np.log2(f / (420.0 if hood else 520.0)) / 1.0) ** 2)
    a = (0.12 + emph) * np.exp(r.normal(0, 0.35, nm))
    tau = r.uniform(18.0, 40.0, nm) * (1.8 if hood else 1.0) / (np.pi * f)
    panel = _norm(strike(f, tau, a, n, tc=0.00035, seed=s + 1))
    tink = _norm(strike(r.uniform(1800.0, 4200.0, 5), r.uniform(0.008, 0.02, 5), [1, .8, .6, .5, .4], n, tc=0.00012, seed=s + 2))
    y = panel + 0.35 * tink
    place(y, cap_tick(secs(0.09), s + 3, tc=0.00009, tau_scale=0.5, bright=0.2, click=0.8), 0.0, 0.6)
    t2 = r.uniform(0.09, 0.14)                       # one light re-bounce on the panel
    place(y, _norm(strike(f, tau * 0.8, a, secs(0.2), tc=0.0004, seed=s + 5)), t2, 0.28)
    place(y, cap_tick(secs(0.06), s + 6, tc=0.0001, tau_scale=0.4, click=0.6), t2, 0.25)
    return trim_tail(saturate(y, 2.0, "tanh", oversample=2), -60.0, 0.015)


def chapa_techo(i):
    """Corrugated zinc roof sheet: bright dense ring that buzzes against its
    nails, then the cap skitters down the corrugations."""
    s = seed_of("chapa_techo", i)
    r = rng(s)
    n = secs(r.uniform(1.05, 1.25))
    nm = 46
    f = np.sort(np.exp(r.uniform(np.log(160.0), np.log(6500.0), nm)))
    emph = np.exp(-0.5 * (np.log2(f / 1300.0) / 1.6) ** 2)
    a = (0.2 + emph) * np.exp(r.normal(0, 0.45, nm))
    tau = 0.16 * (600.0 / np.maximum(f, 300.0)) ** 0.55 * r.uniform(0.5, 1.4, nm)
    sheet = _norm(strike(f, tau, a, n, tc=0.00010, seed=s + 1))
    low = _norm(strike(f[:6], tau[:6] * 1.2, a[:6], n, tc=0.0004, seed=s + 2))
    buzz = bp(white(n, s + 3), 1500.0, 7000.0) * np.maximum(0.0, low) ** 1.5
    y = sheet + 0.5 * _norm(buzz)
    place(y, cap_tick(secs(0.08), s + 4, tc=0.00007, tau_scale=0.5, bright=0.4, click=0.8), 0.0, 0.45)
    t0, dur = r.uniform(0.16, 0.22), r.uniform(0.45, 0.62)
    rate0, rate1 = r.uniform(16, 22), r.uniform(38, 52)
    tt = np.arange(secs(dur)) / SR
    ph = np.cumsum(rate0 + (rate1 - rate0) * (tt / dur) ** 1.3) / SR
    idx = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
    for j, k in enumerate(idx):
        u = k / len(tt)
        g = (0.30 - 0.14 * u) * r.uniform(0.6, 1.1)
        place(y, cap_tick(secs(0.03), s + 20 + j % 7, tc=0.00008, tau_scale=0.18, bright=0.2, click=0.5), t0 + k / SR, g)
        ex = strike(f[8:30], tau[8:30] * 0.25, a[8:30], secs(0.08), tc=0.00015, seed=s + 60 + j % 5)
        place(y, _norm(ex), t0 + k / SR, g * 0.5)
    return trim_tail(saturate(y, 2.5, "tanh", oversample=2), -60.0, 0.02)


# ---------------------------------------------------------------------------
# car alarm
# ---------------------------------------------------------------------------
ALARM_T = 4.5        # loop length; the first and last 0.25 s are silent, so the
                     # file (pre-roll + loop + post-roll) also works as a plain one-shot


def _piezo(f):
    """Piezo siren driven by a square wave through a small horn."""
    x = pulse(f, None, 0.5)
    y = bp(x, 1300.0, 6500.0, 2)
    y = peq(y, 2750.0, 7.0, 2.2)
    y = peq(y, 4100.0, 3.0, 3.0)
    return saturate(y, 6.0, "tanh", oversample=4)


def alarma_carro():
    n = secs(ALARM_T)
    y = np.zeros(n)
    seg = 0.97
    t = np.arange(secs(seg)) / SR
    saw_up = lambda rate: (t * rate) % 1.0
    tri_ = lambda rate: 1.0 - np.abs(2.0 * ((t * rate) % 1.0) - 1.0)
    pats = [
        1500.0 * (3200.0 / 1500.0) ** saw_up(5.0),                       # wail: rising sweeps
        np.where((t * 8.0) % 1.0 < 0.5, 2900.0, 2050.0),                 # hi-lo
        1600.0 * (3400.0 / 1600.0) ** tri_(10.0),                        # yelp
        3400.0 * (1400.0 / 3400.0) ** saw_up(14.0),                      # fast falling zaps
    ]
    gate = fade(np.ones(secs(seg - 0.03)), 0.004, 0.006)
    for k, f in enumerate(pats):
        tone = _piezo(f)[: len(gate)] * gate
        mix_into(y, tone, secs(0.25 + k * seg), 1.0)
    # the street answers: two discrete reflections from the facing buildings
    out = y.copy()
    for d, g, cut in ((0.037, 0.22, 3500.0), (0.083, 0.12, 2400.0)):
        e = lp(y, cut, 2)
        out[secs(d):] += g * e[: n - secs(d)]
    out[: secs(0.25)] = 0.0
    tail = secs(ALARM_T - 0.25)                       # the closing 0.25 s (= the file's pre-roll) stays silent
    out[tail:] = 0.0
    out[tail - secs(0.03): tail] *= np.linspace(1.0, 0.0, secs(0.03))
    return out


def alarma_off():
    """Disarm: two short chirps."""
    n = secs(0.34)
    y = np.zeros(n)
    for k, t0 in enumerate((0.0, 0.17)):
        m = secs(0.07)
        f = 2500.0 + 700.0 * np.linspace(0.0, 1.0, m) ** 0.5
        mix_into(y, _piezo(f) * fade(np.ones(m), 0.002, 0.012), secs(t0), 1.0)
    e = lp(y, 3000.0, 2)
    y[secs(0.04):] += 0.18 * e[: n - secs(0.04)]
    return fade(y, 0.0, 0.03)


# ---------------------------------------------------------------------------
# hands and feet
# ---------------------------------------------------------------------------
def atrapada(i):
    """Bare-hand catch: palm slap with the cap instantly damped, fingers close."""
    s = seed_of("atrapada", i)
    r = rng(s)
    y = np.zeros(secs(r.uniform(0.20, 0.27)))
    ns = secs(0.045)
    slap = bp(white(ns, s + 1), 180.0, r.uniform(2200, 3200), 2) * env_exp(ns, r.uniform(0.006, 0.010))
    thud = strike([r.uniform(140, 190), r.uniform(260, 340)], [0.012, 0.008], [1.0, 0.5], ns, tc=0.0012, seed=s + 2)
    place(y, _norm(slap), 0.0, 0.9)
    place(y, _norm(thud), 0.0, 0.6)
    place(y, cap_tick(secs(0.03), s + 3, tc=0.00018, tau_scale=0.10, bright=-0.6, click=0.3), 0.0005, 0.42)
    t2 = r.uniform(0.045, 0.075)
    pat = bp(white(secs(0.03), s + 4), 300.0, 2600.0, 2) * env_exp(secs(0.03), 0.006)
    place(y, _norm(pat), t2, 0.35)
    place(y, cap_tick(secs(0.02), s + 5, tc=0.0002, tau_scale=0.07, bright=-0.8, click=0.2), t2 + 0.004, 0.16)
    return fade(hp(y, 110.0, 2), 0.0005, 0.02)


def fildeada(i):
    """Picking the cap off the asphalt on the run: gritty drag, pinch, pat."""
    s = seed_of("fildeada", i)
    r = rng(s)
    y = np.zeros(secs(r.uniform(0.34, 0.44)))
    ds = r.uniform(0.07, 0.11)
    nd = secs(ds)
    rough = np.abs(lp(white(nd, s + 2), 300.0, 2))
    rough = 0.35 + 0.65 * rough / (rough.max() + 1e-12)
    drag = bp(white(nd, s + 1), 2500.0, 9000.0, 2) * hann_env(nd, 0.35) ** 0.8 * rough
    place(y, _norm(drag), 0.0, 0.55)
    nails = bp(white(nd, s + 3), 700.0, 3000.0, 2) * hann_env(nd, 0.4) ** 1.5
    place(y, _norm(nails), 0.0, 0.22)
    for j in range(int(r.integers(3, 6))):           # the cap chatters on the grit while it is dragged
        place(y, cap_tick(secs(0.025), s + 10 + j, tc=0.0001, tau_scale=0.14, bright=0.1, click=0.5),
              r.uniform(0.005, ds - 0.01), r.uniform(0.25, 0.5))
    t2 = ds + r.uniform(0.02, 0.05)
    npat = secs(0.04)
    pat = bp(white(npat, s + 5), 220.0, 2400.0, 2) * env_exp(npat, 0.007)
    place(y, _norm(pat), t2, 0.6)
    place(y, cap_tick(secs(0.03), s + 6, tc=0.00016, tau_scale=0.10, bright=-0.5, click=0.3), t2 + 0.001, 0.4)
    return fade(hp(y, 120.0, 2), 0.002, 0.03)


def zapatos(i):
    """Sneaker step on asphalt: heel thump, forefoot slap, grit. Variants 3
    and 6 are scuffs (planting the foot / pivot)."""
    s = seed_of("zapatos", i)
    r = rng(s)
    scuff = i in (2, 5)
    y = np.zeros(secs(r.uniform(0.27, 0.32) if scuff else r.uniform(0.20, 0.26)))
    nh = secs(0.07)
    heel = strike([r.uniform(85, 115), r.uniform(170, 230), r.uniform(330, 420)], [0.018, 0.012, 0.007], [1.0, 0.6, 0.3],
                  nh, tc=r.uniform(0.004, 0.006), seed=s + 1)
    hn = lp(white(nh, s + 2), r.uniform(900, 1400), 2) * env_exp(nh, 0.008)
    place(y, _norm(heel), 0.0, 1.0)
    place(y, _norm(hn), 0.0, 0.35)
    t2 = r.uniform(0.055, 0.09)
    nf = secs(0.06)
    fore = bp(white(nf, s + 3), 250.0, r.uniform(2600, 3800), 2) * env_exp(nf, r.uniform(0.007, 0.011))
    place(y, _norm(fore), t2, 0.55)
    ng = secs(0.17 if scuff else 0.09)
    rough = np.abs(lp(white(ng, s + 5), 180.0, 2))
    g = bp(white(ng, s + 4), 1800.0, 7500.0, 2) * hann_env(ng, 0.3) ** 1.2 * (0.3 + 0.7 * rough / (rough.max() + 1e-12))
    place(y, _norm(g), t2 if scuff else t2 - 0.01, 0.38 if scuff else 0.16)
    return fade(hp(y, 55.0, 2), 0.001, 0.03)


# ---------------------------------------------------------------------------
# the broomstick on the ground, a hand clap
# ---------------------------------------------------------------------------
# free pine rod 1.2 m x 23 mm lying loose (nobody holds it): bending modes 2..10
ROD_F = np.array([175.0, 343.0, 568.0, 848.0, 1184.0, 1577.0, 2025.0, 2525.0, 3080.0])


def _rod_hit(s, n, end=0.0, tc=0.00028, damp=1.0, low=1.0):
    """One impact of the loose stick on asphalt. end: 0 = right at the tip
    (every mode moves there), towards 0.5 = flatter hit that favours the low
    modes.  The asphalt itself gives no ring, only a short gritty tick."""
    r = rng(s)
    f = ROD_F * (1.0 + r.normal(0, 0.015, len(ROD_F)))
    k = np.arange(len(f)) + 2
    shape = np.abs(np.cos(np.pi * (k + 0.5) * end)) + 0.2
    body = np.exp(-0.5 * (np.log2(f / 700.0) / 1.1) ** 2)            # the hollow "clack" sits around 350-1200 Hz
    a = shape * (0.2 + body) * np.exp(r.normal(0, 0.2, len(f)))
    a[0] *= low
    tau = 0.034 * (600.0 / f) ** 0.7 * np.exp(r.normal(0, 0.12, len(f))) * damp
    y = _norm(strike(f, tau, a, n, tc=tc, seed=s + 1))
    nt = min(n, secs(0.006))
    tick = hp(white(nt, s + 2), 2200.0, 2) * env_exp(nt, 0.0007)
    y[:nt] += 0.30 * _norm(tick)
    return y


def palo_piso(i):
    """Broomstick dropped on the asphalt: one end lands, the other end slaps
    down, then one or two quick low bounces."""
    s = seed_of("palo_piso", i)
    r = rng(s)
    gap2 = (0.085, 0.045, 0.125)[i] * r.uniform(0.95, 1.05)         # second end lands
    first = (0.115, 0.105, 0.085)[i]                                 # first rebound gap
    times, vels = bounce_times(first, r.uniform(0.50, 0.58), n_max=(1, 2, 2)[i], jitter=0.08, seed=s + 1, min_gap=0.02)
    y = np.zeros(secs(gap2 + times[-1] + 0.30))
    n = secs(0.30)                                                   # long enough for the 175 Hz mode to die away
    place(y, _rod_hit(s + 10, n, end=0.03, tc=0.00024), 0.0, 1.0)
    place(y, _rod_hit(s + 11, n, end=0.10, tc=0.00030, low=1.4, damp=0.8), gap2, r.uniform(0.75, 0.9))
    last = len(times) - 2
    for k, (t, v) in enumerate(zip(times[1:], vels[1:])):
        # after the last rebound the stick stays on the ground, which damps it quickly
        place(y, _rod_hit(s + 20 + k, n, end=r.uniform(0.02, 0.3), tc=0.00030 + 0.00012 * k, damp=0.35 if k == last else 0.6),
              gap2 + t, 0.55 * v ** 0.8)
    y = trim_tail(hp(y, 110.0, 2), -46.0, 0.015)
    return fade(y[: secs(0.45)], 0.0003, 0.04)


def palo_toque(i):
    """The batter taps the tip of the stick on the ground while waiting:
    held in the hand (damped), soft and slow contact, a little grit."""
    s = seed_of("palo_toque", i)
    r = rng(s)
    n = secs(0.085)
    f = ROD_F[1:] * (1.0 + r.normal(0, 0.02, len(ROD_F) - 1))
    a = np.exp(-0.5 * (np.log2(f / 900.0) / 0.9) ** 2) * np.exp(r.normal(0, 0.2, len(f)))
    tau = 0.011 * (600.0 / f) ** 0.7                                  # the hand damps the rod
    y = _norm(strike(f, tau, a, n, tc=(0.00055, 0.00075)[i], seed=s + 1))
    th = strike([r.uniform(150, 190)], [0.008], [1.0], n, tc=0.0012, seed=s + 2)    # tip pressing into the ground
    y += 0.35 * _norm(th)
    ng = secs(0.012)
    grit = bp(white(ng, s + 3), 2500.0, 7500.0) * env_exp(ng, 0.002)
    y[:ng] += 0.12 * _norm(grit)
    return fade(hp(y, 110.0, 2), 0.0002, 0.02)


def palma(i):
    """One dry hand clap from a teammate: variant 1 flat palms (bright crack),
    variant 2 slightly cupped (rounder pop)."""
    s = seed_of("palma", i)
    r = rng(s)
    n = secs(0.12)
    t = np.arange(n) / SR
    f1, f2, f3 = ((1450.0, 2700.0, 4300.0), (1050.0, 2050.0, 3500.0))[i]
    w = white(n, s)
    env = np.zeros(n)
    for dt, g in ((0.0, 1.0), (r.uniform(0.0009, 0.0015), 0.7), (r.uniform(0.0022, 0.003), 0.35)):   # the skin does not land at once
        env = np.maximum(env, np.where(t >= dt, g * np.exp(-(t - dt) / (0.0045 if i == 0 else 0.006)), 0.0))
    src = w * env
    y = 1.0 * reson(src, f1 * r.uniform(0.96, 1.04), 3.2) + 0.8 * reson(src, f2 * r.uniform(0.96, 1.04), 3.6) \
        + 0.35 * reson(src, f3, 4.0) + 0.15 * src
    pop = strike([(520.0, 380.0)[i]], [0.004], [1.0], n, tc=0.0009, seed=s + 1)       # air squeezed out between the palms
    y = _norm(y) + (0.25, 0.45)[i] * _norm(pop)
    tail = bp(white(n, s + 2), 900.0, 4500.0) * np.exp(-t / 0.022) * (t > 0.004)       # the street answers, barely
    y += 0.05 * _norm(tail)
    y = saturate(_norm(y) * 0.9, 3.0, "tanh", oversample=2)
    return fade(hp(y, 300.0, 2), 0.0002, 0.03)


# ---------------------------------------------------------------------------
# a pair of macaws crossing the sky over Baruta
# ---------------------------------------------------------------------------
def _graznido(dur, f0, s, ronca=1.0):
    """One macaw squawk: a rough voice (the folds beat irregularly, so there is a
    strong sub-octave and noise riding on every pulse) through a wide open beak."""
    r = rng(s)
    n = secs(dur)
    u = np.linspace(0.0, 1.0, n)
    jit = lp(white(n, s + 1), 55.0, 2)
    jit = jit / (np.max(np.abs(jit)) + 1e-12)
    f = f0 * (0.86 + 0.20 * np.sin(np.pi * np.clip(u * 1.25, 0, 1)) - 0.10 * u ** 2) * (1.0 + 0.035 * ronca * jit)
    ph = TWO_PI * np.cumsum(f) / SR
    src = np.zeros(n)
    for k in range(1, 14):
        src += np.sin(k * ph + r.uniform(0, 6.28)) / k ** 0.55
    sub = 0.5 + 0.5 * np.sin(ph * 0.5 + 1.1 * jit)                 # every other pulse is weaker
    roll = 0.62 + 0.38 * np.sin(TWO_PI * r.uniform(62, 78) * np.arange(n) / SR + 2.0 * jit)
    src = _norm(src) * (1.0 - 0.55 * ronca * sub) * roll
    src += 0.75 * white(n, s + 2) * np.clip(np.sin(ph), 0, 1) ** 2 * (0.4 + 0.6 * roll)
    gape = 1.0 + 0.16 * np.sin(np.pi * u)                          # the beak opens and closes
    g = float(np.mean(gape))
    y = 1.0 * reson(src, 1180.0 * g, 3.2) + 0.95 * reson(src, 2250.0 * g, 4.2) + 0.6 * reson(src, 3500.0 * g, 5.0) + 0.05 * src
    env = env_points(n, [(0.0, 0.0), (0.018, 0.9), (0.30 * dur, 1.0), (0.72 * dur, 0.75), (dur, 0.0)])
    return saturate(_norm(y * env), 7.0, "tanh", oversample=2)


def guacamayas(i):
    """Two birds answering each other far above the roofs, with the hill's echo."""
    s = seed_of("guacamayas", i)
    r = rng(s)
    y = np.zeros(secs(3.1))
    t = 0.03
    for k in range((5, 4, 6)[i]):
        otra = k % 2 == 1
        d = r.uniform(0.24, 0.46)
        g = _graznido(d, r.uniform(470, 520) if otra else r.uniform(385, 430), s + 11 * k + 3, r.uniform(0.75, 1.0))
        place(y, g, t, (0.62 if otra else 1.0) * r.uniform(0.75, 1.0))
        t += d * r.uniform(0.72, 0.95) + r.uniform(0.04, 0.24)
        if t > 2.1:
            break
    seco = lp(hp(y, 420.0, 2), 5200.0, 2)                          # the air eats the top end
    out = 0.8 * seco
    for dt, a, fc in ((0.074, 0.34, 3400.0), (0.131, 0.26, 2700.0), (0.213, 0.20, 2100.0), (0.347, 0.13, 1600.0), (0.52, 0.08, 1200.0)):
        k = secs(dt)
        eco = np.zeros(len(y))
        eco[k:] = lp(seco[:-k], fc, 2)
        out += a * eco
    return fade(trim_tail(out, -52.0), 0.004, 0.25)


# ---------------------------------------------------------------------------
# the pump jacks of the UCV
# ---------------------------------------------------------------------------
def _creak(dur, f0, f1, s, res=(620.0, 1180.0, 2050.0, 3300.0)):
    """Dry steel bearing: stick-slip pulses, each one ringing the beam a little."""
    r = rng(s)
    n = secs(dur)
    jit = lp(white(n, s + 1), 18.0, 2)
    jit = jit / (np.max(np.abs(jit)) + 1e-12)
    f = env_points(n, [(0.0, f0), (dur, f1)], kind="exp") * (1.0 + 0.16 * jit)
    ph = np.cumsum(f) / SR
    k = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
    src = np.zeros(n)
    src[k] = np.exp(r.normal(0.0, 0.45, len(k)))
    y = sum(g * reson(src, fk * r.uniform(0.96, 1.04), q) for fk, g, q in zip(res, (1.0, 0.85, 0.5, 0.22), (9.0, 13.0, 15.0, 12.0)))
    return _norm(y * hann_env(n, 0.35) ** 0.7)


def _drops(n, rate, s, lo, hi, tmin, tmax, sizes=22):
    """Rain of heavy drops: `rate` is drops per second at every sample."""
    r = rng(s)
    hit = r.random(n) < np.maximum(rate, 0.0) / SR
    k = np.nonzero(hit)[0]
    kind = r.integers(0, sizes, len(k))
    level = np.exp(r.normal(-0.4, 0.75, len(k)))
    out = np.zeros(n + secs(0.1))
    for j in range(sizes):
        f = np.exp(r.uniform(np.log(lo), np.log(hi)))
        tau = r.uniform(tmin, tmax)
        m = secs(min(0.09, tau * 7.0))
        t = np.arange(m) / SR
        # a drop is a slap and then a bubble whose pitch climbs while it closes
        g = np.sin(TWO_PI * (f * t + f * 0.35 * t * t / (m / SR))) * np.exp(-t / tau) + 0.55 * white(m, s + 900 + j) * np.exp(-t / (tau * 0.22))
        g *= 1.0 / (np.sqrt(np.sum(g * g)) + 1e-9)
        x = np.zeros(n)
        q = kind == j
        np.add.at(x, k[q], level[q])
        out[: n + m - 1] += np.convolve(x, g)[: len(out)] if len(k[q]) < 40 else fftconvolve(x, g)[: len(out)]
    return out[:n]


def premio_balancin(i):
    """The cap rings the horse head (a hollow box of 8 mm plate on a steel beam), the ground growls,
    the well blows out and the oil rains back on the lawn while the jack runs away screeching."""
    s = seed_of("premio_balancin", i)
    r = rng(s)
    n = secs(6.1)
    y = np.zeros(n)
    # 1. the clank: plate modes over the slow bell of the beam
    nm = 34
    f = np.sort(np.exp(r.uniform(np.log(150.0), np.log(3600.0), nm)))
    a = (0.18 + np.exp(-0.5 * (np.log2(f / 620.0) / 1.1) ** 2)) * np.exp(r.normal(0, 0.3, nm))
    tau = 0.34 * (500.0 / np.maximum(f, 260.0)) ** 0.7 * r.uniform(0.6, 1.4, nm)
    plate = _norm(strike(f, tau, a, secs(2.2), tc=0.00022, seed=s + 1))
    beam = _norm(strike(np.array([96.0, 187.0, 311.0, 468.0, 702.0]), np.array([0.7, 0.85, 0.6, 0.45, 0.3]), np.array([0.5, 1.0, 0.8, 0.6, 0.35]),
                        secs(2.4), tc=0.0012, seed=s + 2))
    place(y, plate, 0.0, 2.1)
    place(y, beam, 0.0, 0.85)
    place(y, cap_tick(secs(0.09), s + 3, tc=0.00007, tau_scale=0.7, bright=0.4, click=0.9), 0.0, 1.2)
    place(y, plate * 0.9, 0.118, 0.5)
    place(y, cap_tick(secs(0.08), s + 4, tc=0.00008, tau_scale=0.5, bright=0.2, click=0.6), 0.118, 0.22)
    # 2. the ground growls: most of it is under what a phone can play, so the pipe carries it higher
    t = np.arange(n) / SR
    push = env_points(n, [(0, 0), (0.14, 0), (0.33, 0.85), (0.9, 0.62), (3.0, 0.50), (4.3, 0.16), (5.2, 0.0), (6.1, 0.0)])
    chug = 1.0 + 0.42 * np.sin(TWO_PI * np.cumsum(env_points(n, [(0, 13.0), (1.2, 10.5), (4.4, 6.5), (6.1, 5.0)])) / SR + 0.8)
    low = lp(white(n, s + 5), 85.0, 2)
    pipe = sum(g * reson(white(n, s + 6 + j), fk, q) for j, (fk, g, q) in enumerate(((58.0, 1.0, 5.0), (121.0, 0.8, 6.0), (236.0, 0.75, 7.0), (355.0, 0.5, 8.0), (590.0, 0.25, 7.0))))
    y += (0.40 * _norm(low) + 0.55 * _norm(pipe)) * push * chug
    # 3. the jet: opens with a crack of pressure and then breathes
    jet = env_points(n, [(0, 0), (0.25, 0), (0.285, 1.0), (0.44, 0.66), (1.1, 0.56), (2.4, 0.46), (3.5, 0.27), (4.4, 0.07), (4.9, 0.0), (6.1, 0.0)])
    br = lp(white(n, s + 12), 7.0, 2)
    br = br / (np.std(br) + 1e-9)
    fast = lp(white(n, s + 13), 45.0, 2)
    fast = fast / (np.std(fast) + 1e-9)
    breath = np.clip(1.0 + 0.20 * br + 0.22 * fast, 0.25, 2.0)
    w = white(n, s + 14)
    body = 1.0 * bp(w, 260.0, 1100.0) + 0.80 * bp(w, 900.0, 2600.0) + 0.42 * bp(white(n, s + 15), 2400.0, 6500.0)
    y += 1.30 * _norm(body) * jet * breath
    crack = _norm(bp(white(secs(0.16), s + 16), 500.0, 5200.0) * env_exp(secs(0.16), 0.032))
    place(y, crack, 0.262, 1.0)
    # 4. what goes up comes down: oil on the lawn, on the concrete and on the hoods
    rain = env_points(n, [(0, 0), (0.95, 0), (1.5, 240.0), (2.6, 420.0), (4.4, 380.0), (5.2, 130.0), (5.95, 0.0), (6.1, 0.0)])
    y += 0.52 * _norm(_drops(n, rain, s + 20, 380.0, 1700.0, 0.004, 0.013))
    y += 0.22 * _norm(_drops(n, rain * 0.30, s + 60, 1500.0, 4200.0, 0.002, 0.006))
    # 5. the jack runs away: the bearings complain on every turn
    for k, (tk, d, f0, f1, g) in enumerate(((0.48, 0.42, 120.0, 230.0, 0.30), (1.16, 0.46, 210.0, 135.0, 0.24), (1.95, 0.52, 115.0, 195.0, 0.22),
                                          (2.92, 0.58, 170.0, 105.0, 0.18), (4.10, 0.66, 92.0, 140.0, 0.15), (5.20, 0.62, 110.0, 72.0, 0.10))):
        place(y, _creak(d, f0, f1, s + 100 + 7 * k), tk, g)
    y = saturate(_norm(y), 6.0, "tanh", oversample=2)
    return fade(y, 0.0, 0.5)


def balancin_cruje(i):
    """One stroke of the jack at rest, heard from the street: bearing, chain and a soft knock."""
    s = seed_of("balancin_cruje", i)
    r = rng(s)
    y = np.zeros(secs(1.5))
    place(y, _creak((0.62, 0.74)[i], (74.0, 118.0)[i], (112.0, 66.0)[i], s + 1, res=(480.0, 930.0, 1720.0, 2700.0)), 0.02, 1.0)
    f = np.array([142.0, 233.0, 371.0, 588.0, 940.0]) * r.uniform(0.94, 1.06)
    place(y, _norm(strike(f, np.array([0.12, 0.16, 0.11, 0.08, 0.05]), np.array([0.7, 1.0, 0.8, 0.4, 0.25]), secs(0.7), tc=0.002, seed=s + 3)), (0.70, 0.82)[i], 0.55)
    for k in range(4):
        place(y, _norm(strike(r.uniform(1500.0, 3600.0, 4), r.uniform(0.008, 0.02, 4), [1, .8, .6, .4], secs(0.12), tc=0.0002, seed=s + 10 + k)),
              (0.74, 0.86)[i] + 0.055 * k + r.uniform(0, 0.02), 0.16 * 0.75 ** k)
    return fade(trim_tail(lp(y, 4200.0, 2), -54.0), 0.004, 0.08)


FAMILIES = {
    # key: (function, n_variants, quality class, suggested gain[, peak dBFS of the loudest variant])
    "chapa_pared": (chapa_pared, 3, 160, 0.85),
    "chapa_carro": (chapa_carro, 2, 160, 0.9),
    "chapa_techo": (chapa_techo, 2, 160, 0.9),
    "atrapada": (atrapada, 3, 128, 0.9),
    "fildeada": (fildeada, 3, 160, 0.8),
    "zapatos": (zapatos, 6, 128, 0.55),
    "palo_piso": (palo_piso, 3, 160, 0.75),
    "palo_toque": (palo_toque, 2, 128, 0.45, -9.0),      # a quiet detail: baked 6 dB under the other families
    "palma": (palma, 2, 160, 0.7),
    "guacamayas": (guacamayas, 3, 128, 0.4),
    "premio_balancin": (premio_balancin, 1, 160, 0.95),
    "balancin_cruje": (balancin_cruje, 2, 128, 0.3, -9.0),
}


def build(only=None, sheets=True):
    report = []
    for key, (fn, nv, br, gain, *rest) in FAMILIES.items():
        if only and key not in only:
            continue
        sounds = registry.export_sfx_family(key, [fn(i) for i in range(nv)], gain=gain, bitrate=br,
                                            peak_dbfs=rest[0] if rest else -3.0)
        if sheets:
            analysis.contact_sheet([(f"{key}_{i + 1}", x) for i, x in enumerate(sounds)],
                                   os.path.join(aio.ANA_DIR, f"sfx_{key}.png"), key)
        report += [analysis.describe(x, f"{key}_{i + 1}") for i, x in enumerate(sounds)]
    if not only or "alarma_carro" in only:
        loop = alarma_carro()
        loop = loop / np.max(np.abs(loop)) * 10 ** (-3.0 / 20.0)
        g = registry.export_loop("alarma_carro", loop, gain=0.45, bitrate=160, category="sfx", stereo_out=False,
                                 extra={"oneShotSafe": True, "audibleFrom": 0.5, "audibleTo": 4.42})
        report.append(analysis.describe(g, "alarma_carro"))
        off = registry.export_sfx_family("alarma_off", [alarma_off()], gain=0.45, bitrate=160)[0]
        report.append(analysis.describe(off, "alarma_off"))
        if sheets:
            analysis.contact_sheet([("alarma_carro (file incl. 0.25 s guards)", g), ("alarma_off", off)],
                                   os.path.join(aio.ANA_DIR, "sfx_alarma.png"), "car alarm", cols=1, fmin=300.0)
    return report


if __name__ == "__main__":
    only = set(sys.argv[1:]) or None
    for rep in build(only):
        print(rep)
    registry.build_manifest()
