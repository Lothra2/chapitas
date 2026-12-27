"""Signature sounds of the power pitches (ids match the game's power kinds)
plus the 1.2 s charge.  All synthesised, mono, 0.6-1.2 s.

Run:  python3 sfx_powers.py [keys...]
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import aio, analysis, registry, synths as S, drums as D
from lib.dsp import (SR, TWO_PI, rng, secs, strike, white, bp, hp, lp, reson, env_exp, hann_env, saw, sine, pulse,
                     saturate, fade, env_points, morph_bp, morph_lp, db2lin)
from lib.phys import whoosh, place, stick_modes
from lib.registry import seed_of, k_weight
from functools import partial

strike = partial(strike, taper=0.008)     # SFX: never end a still-ringing buffer on a step


def _norm(x):
    return x / (np.max(np.abs(x)) + 1e-12)


def poder_carga():
    """Rising charge, exactly 1.2 s, ends at full level (the release/hit cuts it)."""
    s = seed_of("poder_carga")
    n = secs(1.2)
    u = np.arange(n) / n
    f = 98.0 * (784.0 / 98.0) ** (u ** 1.4)                   # three octaves, accelerating
    osc = 0.6 * saw(f) + 0.5 * saw(f * 1.007) + 0.35 * pulse(f * 2.0, None, 0.3)
    osc = morph_lp(osc, 500.0 * (7000.0 / 500.0) ** (u ** 1.2), q=2.5)
    rate = 7.0 + 28.0 * u ** 2                                # tremolo speeds up
    trem = 0.62 + 0.38 * np.sin(TWO_PI * np.cumsum(rate) / SR)
    air = morph_bp(white(n, s), 900.0 * (9000.0 / 900.0) ** u, q=3.0)
    y = _norm(osc) * trem * (0.15 + 0.85 * u ** 1.6) + 0.35 * _norm(air) * u ** 2
    return fade(saturate(y, 5.0, "tanh", oversample=2), 0.01, 0.008)


def poder_abeja():
    """Bee fly-by: 230 Hz wing tone with jitter, Doppler drop, zig-zag."""
    s = seed_of("poder_abeja")
    n = secs(0.95)
    t = np.arange(n) / SR
    u = t / t[-1]
    wob = lp(white(n, s + 1), 14.0, 2)
    wob /= np.std(wob) + 1e-9
    dop = 1.07 - 0.14 / (1.0 + np.exp(-(u - 0.55) * 10.0))
    f = 232.0 * dop * (1.0 + 0.035 * wob + 0.02 * np.sin(TWO_PI * 27.0 * t))
    src = saw(f) + 0.5 * saw(f * 2.01)
    y = 0.8 * reson(src, 480.0, 2.5) + 0.7 * reson(src, 1150.0, 3.0) + 0.35 * reson(src, 2300.0, 3.0) + 0.2 * src
    am = 0.72 + 0.28 * np.sin(TWO_PI * np.cumsum(f) / SR * 0.5)
    zig = 0.75 + 0.25 * np.sin(TWO_PI * 5.5 * t + 1.0)
    y = y * am * zig * hann_env(n, 0.52) ** 0.7
    y += 0.05 * _norm(bp(white(n, s + 2), 3000.0, 9000.0)) * hann_env(n, 0.5) * np.max(np.abs(y))
    return fade(hp(y, 150.0, 2), 0.02, 0.05)


def poder_flamenco():
    """Rasgueado: Bb major flurry resolving on A major (Andalusian close),
    golpe on the soundboard and two palmas."""
    s = seed_of("poder_flamenco")
    n = secs(1.15)
    y = np.zeros(n)
    Bb = [46, 53, 58, 62, 65]
    A = [45, 52, 57, 61, 64, 69]

    def strum(notes, t0, down=True, gap=0.008, vel=1.0, dur=0.12):
        order = notes if down else notes[::-1]
        for k, m in enumerate(order):
            place(y, S.nylon(m, dur, vel * (0.85 + 0.15 * (k % 2)), bright=0.8), t0 + k * gap, 1.0)

    knock = strike([185.0, 310.0, 520.0], [0.02, 0.012, 0.008], [1.0, 0.6, 0.3], secs(0.08), tc=0.0008, seed=s + 1)
    place(y, _norm(knock), 0.0, 0.7)
    strum(Bb, 0.0, True, vel=0.9)
    strum(Bb, 0.10, False, vel=0.6, dur=0.09)
    strum(Bb, 0.19, True, gap=0.006, vel=0.7, dur=0.07)
    strum(Bb, 0.25, True, gap=0.006, vel=0.8, dur=0.07)
    strum(Bb, 0.31, False, gap=0.006, vel=0.7, dur=0.08)
    strum(A, 0.40, True, gap=0.012, vel=1.0, dur=0.7)
    y = _norm(y)
    place(y, D.clap(seed=1, fc=1700.0), 0.40, 0.5)
    place(y, D.clap(seed=2, fc=1900.0), 0.575, 0.55)
    return fade(y, 0.0, 0.12)


def poder_pelicano():
    """Two heavy wing beats and a croaky two-syllable squawk."""
    s = seed_of("poder_pelicano")
    n = secs(1.0)
    y = np.zeros(n)
    for k, t0 in enumerate((0.0, 0.23)):
        m = secs(0.19)
        fl = lp(whoosh(m, s + k, f_lo=90.0, f_hi=520.0, q=1.0, skew=0.35), 900.0, 2)
        place(y, _norm(fl), t0, 0.8)
        place(y, _norm(bp(white(m, s + 5 + k), 1500.0, 5000.0) * hann_env(m, 0.3) ** 2), t0, 0.08)
    m = secs(0.52)
    tt = np.arange(m) / SR
    uu = tt / tt[-1]
    jit = lp(white(m, s + 9), 60.0, 2)
    jit /= np.std(jit) + 1e-9
    f0 = 250.0 * (165.0 / 250.0) ** uu * (1 + 0.04 * np.sin(TWO_PI * 31.0 * tt)) * (1 + 0.05 * jit)
    src = pulse(f0, None, 0.18)
    sub = 0.6 + 0.4 * np.sign(np.sin(TWO_PI * np.cumsum(f0) / SR * 0.5))      # period doubling = rasp
    src = src * sub + 0.12 * white(m, s + 10)
    v = 0.9 * reson(src, 850.0, 5.0) + 0.8 * reson(src, 1500.0, 6.0) + 0.5 * reson(src, 2600.0, 6.0)
    env = env_points(m, [(0, 0), (0.03, 1.0), (0.17, 0.75), (0.22, 0.2), (0.27, 1.0), (0.42, 0.7), (0.52, 0.0)])
    place(y, _norm(v * env), 0.44, 0.9)
    return fade(hp(y, 70.0, 2), 0.005, 0.03)


def poder_frenazo():
    """Tyre squeal that drops in pitch as the wheel grabs, then the lurch."""
    s = seed_of("poder_frenazo")
    n = secs(0.92)
    t = np.arange(n) / SR
    u = np.clip(t / 0.85, 0, 1)
    wob = lp(white(n, s + 1), 9.0, 2)
    wob /= np.std(wob) + 1e-9
    f = 1080.0 * (1.0 - 0.32 * np.clip((u - 0.62) / 0.38, 0, 1) ** 1.5) * (1 + 0.012 * wob)
    sq = saw(f) + 0.6 * saw(f * 1.482)
    sq = reson(sq, 1100.0, 4.0) + 0.6 * reson(sq, 2250.0, 5.0) + 0.3 * reson(sq, 3400.0, 5.0)
    rub = bp(white(n, s + 2), 500.0, 3800.0, 2)
    amp = env_points(n, [(0, 0), (0.025, 1.0), (0.55, 0.9), (0.78, 0.55), (0.85, 0.0)])
    judder = 0.8 + 0.2 * np.sin(TWO_PI * 38.0 * t)
    y = (0.9 * _norm(sq) + 0.45 * _norm(rub)) * amp * judder
    th = strike([70.0, 120.0, 190.0], [0.05, 0.03, 0.02], [1.0, 0.6, 0.3], secs(0.2), tc=0.004, seed=s + 3)
    place(y, _norm(th), 0.70, 0.5)
    return fade(y, 0.0, 0.03)


def poder_espiral():
    """Corkscrew: tone and air band circling faster and higher."""
    s = seed_of("poder_espiral")
    n = secs(0.95)
    u = np.arange(n) / n
    ph = TWO_PI * np.cumsum(5.0 + 13.0 * u ** 1.5) / SR
    fc = 420.0 * (1500.0 / 420.0) ** u * 2.0 ** (0.45 * np.sin(ph))
    tone = sine(fc) + 0.3 * sine(fc * 2.0)
    air = morph_bp(white(n, s), fc * 1.5, q=4.0)
    near = 0.55 + 0.45 * np.cos(ph)
    y = (0.6 * tone + 0.9 * _norm(air)) * near * hann_env(n, 0.6) ** 0.6
    return fade(y, 0.02, 0.04)


def poder_sube():
    """Slide-whistle rise with vibrato at the top."""
    s = seed_of("poder_sube")
    n = secs(0.8)
    t = np.arange(n) / SR
    u = t / t[-1]
    vib = 1 + 0.03 * np.clip((u - 0.6) / 0.4, 0, 1) * np.sin(TWO_PI * 7.5 * t)
    f = 430.0 * (1900.0 / 430.0) ** (u ** 0.85) * vib
    y = sine(f) + 0.22 * sine(2 * f) + 0.08 * sine(3 * f)
    breath = morph_bp(white(n, s), f, q=6.0)
    env = env_points(n, [(0, 0), (0.03, 0.6), (0.6, 1.0), (0.74, 0.9), (0.8, 0.0)])
    return (y + 0.25 * _norm(breath) * np.max(np.abs(y))) * env


def poder_hacha():
    """Axe: swing, the chop into a log, steel ring, fibres and chips."""
    s = seed_of("poder_hacha")
    r = rng(s)
    n = secs(0.78)
    y = np.zeros(n)
    sw = whoosh(secs(0.18), s, f_lo=160.0, f_hi=1500.0, q=1.2, skew=0.7, tone=0.5, tone_f=(120.0, 300.0))
    place(y, _norm(sw), 0.0, 0.55)
    t0 = 0.165
    f = np.array([118.0, 205.0, 330.0, 512.0, 760.0, 1090.0, 1500.0, 2100.0]) * (1 + r.normal(0, 0.03, 8))
    chop = strike(f, [0.060, 0.045, 0.032, 0.024, 0.018, 0.013, 0.009, 0.006], [1.0, 0.9, 0.8, 0.6, 0.45, 0.3, 0.2, 0.12],
                  secs(0.4), tc=0.0005, seed=s + 1)
    place(y, _norm(chop), t0, 1.0)
    crack = hp(white(secs(0.012), s + 2), 900.0, 2) * env_exp(secs(0.012), 0.0015)
    place(y, _norm(crack), t0, 0.7)
    blade = strike([2900.0, 4350.0, 6100.0], [0.03, 0.02, 0.012], [1.0, 0.6, 0.4], secs(0.12), tc=0.00008, seed=s + 3)
    place(y, _norm(blade), t0, 0.22)
    for j in range(9):
        dt = r.uniform(0.03, 0.36)
        fj, tauj, aj = stick_modes(s + 10 + j, pos=r.uniform(0.3, 0.9), tau_scale=0.5)
        tick = strike(fj * r.uniform(1.2, 2.2), tauj, aj, secs(0.04), tc=0.0002, seed=s + 30 + j)
        place(y, _norm(tick), t0 + dt, 0.22 * (1.0 - dt / 0.45) * r.uniform(0.5, 1.0))
    return fade(saturate(y, 3.0, "tanh", oversample=2), 0.004, 0.04)


def poder_teleferico():
    """Cable car: departure bell, motor hum gliding up, the cable singing and
    the sheave wheels clacking past."""
    s = seed_of("poder_teleferico")
    r = rng(s)
    n = secs(1.1)
    u = np.arange(n) / n
    f = 98.0 * (131.0 / 98.0) ** u
    hum = saw(f) + 0.8 * saw(f * 1.5) + 0.5 * pulse(f * 2.0, None, 0.4)
    hum = morph_lp(hum, 500.0 + 1300.0 * u, q=1.5)
    hum *= 0.85 + 0.15 * np.sin(TWO_PI * np.cumsum(f) / SR * 0.25)
    y = 0.55 * _norm(hum) * env_points(n, [(0, 0), (0.08, 1), (0.9, 1), (1.1, 0)])
    zing = morph_bp(white(n, s), 1800.0 * (2600.0 / 1800.0) ** u, q=14.0)
    y += 0.22 * _norm(zing) * hann_env(n, 0.5) ** 0.5
    for k in range(8):
        cl = strike(r.uniform(1200.0, 3600.0, 5), r.uniform(0.006, 0.016, 5), [1, .8, .7, .5, .4], secs(0.06),
                    tc=0.00015, seed=s + 10 + k)
        place(y, _norm(cl), 0.12 + k * 0.118, 0.22 if k % 2 == 0 else 0.15)
    bell = strike([1318.5, 2647.5, 3960.0, 5290.0], [0.22, 0.16, 0.09, 0.05], [1.0, 0.6, 0.35, 0.2], secs(0.6),
                  tc=0.0002, seed=s + 2)
    place(y, _norm(bell), 0.0, 0.5)
    return fade(y, 0.002, 0.08)


def poder_mango():
    """Mango bajito: the branch shakes, the stem snaps, the fruit drops with a
    comic falling tone and lands soft and heavy."""
    s = seed_of("poder_mango")
    n = secs(0.85)
    y = np.zeros(n)
    m = secs(0.26)
    grains = np.abs(lp(white(m, s + 1), 45.0, 2))
    grains /= grains.max() + 1e-12
    leaves = bp(white(m, s), 2500.0, 9500.0, 2) * grains ** 1.5 * hann_env(m, 0.35)
    place(y, _norm(leaves), 0.0, 0.5)
    snap = strike([1900.0, 3100.0], [0.004, 0.003], [1, .6], secs(0.02), tc=0.0001, seed=s + 2)
    place(y, _norm(snap), 0.17, 0.45)
    m2 = secs(0.30)
    tt = np.arange(m2) / SR
    f = 640.0 * (185.0 / 640.0) ** ((tt / tt[-1]) ** 0.8)
    drop = (sine(f) + 0.2 * sine(2 * f)) * env_points(m2, [(0, 0), (0.015, 1), (0.22, 0.8), (0.30, 0)])
    place(y, drop, 0.19, 0.7)
    for t0, g in ((0.50, 1.0), (0.64, 0.4)):
        th = strike([82.0, 131.0, 210.0], [0.045, 0.03, 0.018], [1.0, 0.7, 0.35], secs(0.2), tc=0.006, seed=s + 5)
        sl = lp(white(secs(0.05), s + 6), 1500.0, 2) * env_exp(secs(0.05), 0.008)
        place(y, _norm(th), t0, 0.9 * g)
        place(y, _norm(sl), t0, 0.3 * g)
    return fade(y, 0.004, 0.03)


def poder_corte():
    """Blade slice: fast rising swipe, scrape, bright steel ring."""
    s = seed_of("poder_corte")
    r = rng(s)
    n = secs(0.62)
    y = np.zeros(n)
    m = secs(0.14)
    uu = (np.arange(m) + 0.5) / m
    sw = morph_bp(white(m, s), 1400.0 * (7500.0 / 1400.0) ** uu, q=2.5) * hann_env(m, 0.65) ** 1.2
    place(y, _norm(sw), 0.0, 0.8)
    f = np.array([3120.0, 4710.0, 6230.0, 8150.0, 9900.0, 12100.0]) * (1 + r.normal(0, 0.01, 6))
    ring = strike(f, [0.16, 0.13, 0.10, 0.07, 0.05, 0.035], [1.0, 0.8, 0.7, 0.5, 0.35, 0.2], secs(0.5), tc=0.00006, seed=s + 1)
    ms = secs(0.12)
    nz = white(ms, s + 2) * hann_env(ms, 0.5)
    scr = sum(reson(nz, fi, 40.0) for fi in f[:4])
    place(y, _norm(scr), 0.03, 0.5)
    place(y, _norm(ring), 0.10, 0.75)
    return fade(hp(y, 500.0, 2), 0.003, 0.04)


def poder_aleteo():
    """Six wing beats, each a falling whoosh with a soft upstroke, speeding up."""
    s = seed_of("poder_aleteo")
    n = secs(0.92)
    y = np.zeros(n)
    t0, gap = 0.0, 0.205
    for k in range(6):
        m = secs(0.11)
        uu = (np.arange(m) + 0.5) / m
        down = lp(morph_bp(white(m, s + k), 1300.0 * (260.0 / 1300.0) ** uu, q=1.4) * hann_env(m, 0.3) ** 1.1, 2500.0, 2)
        place(y, _norm(down), t0, 0.9 * (0.75 + 0.05 * k))
        m2 = secs(0.06)
        u2 = (np.arange(m2) + 0.5) / m2
        up = morph_bp(white(m2, s + 20 + k), 500.0 * (1100.0 / 500.0) ** u2, q=1.5) * hann_env(m2, 0.5) ** 1.5
        place(y, _norm(up), t0 + gap * 0.55, 0.3)
        feath = bp(white(m, s + 40 + k), 2500.0, 7000.0, 2) * hann_env(m, 0.25) ** 2
        place(y, _norm(feath), t0, 0.10)
        t0 += gap
        gap *= 0.86
    return fade(hp(y, 90.0, 2), 0.004, 0.03)


POWERS = {
    # key: (function, quality class)
    "poder_carga": (poder_carga, 160),
    "poder_abeja": (poder_abeja, 128),
    "poder_flamenco": (poder_flamenco, 160),
    "poder_pelicano": (poder_pelicano, 128),
    "poder_frenazo": (poder_frenazo, 160),
    "poder_espiral": (poder_espiral, 128),
    "poder_sube": (poder_sube, 128),
    "poder_hacha": (poder_hacha, 160),
    "poder_teleferico": (poder_teleferico, 160),
    "poder_mango": (poder_mango, 160),
    "poder_corte": (poder_corte, 160),
    "poder_aleteo": (poder_aleteo, 128),
}


def _loud(x):
    k = k_weight(x)
    w = secs(0.2)
    p = np.convolve(k * k, np.ones(w) / w, mode="same")
    return 10 * np.log10(np.max(p) + 1e-20)


def build(only=None, sheets=True):
    report, items = [], []
    sounds = {k: fn() for k, (fn, br) in POWERS.items() if not only or k in only}
    # one perceived level for the whole set: the loudest 200 ms (K-weighted) sits at -14 dB,
    # except where that would push the peak above -3 dBFS (transient sounds stay at -3 dBFS peak)
    for k, x in sounds.items():
        x = x / np.max(np.abs(x)) * db2lin(-3.0)
        x = x * min(1.0, float(db2lin(-14.0 - _loud(x))))
        y = registry.export_sfx_family(k, [x], gain=0.8, bitrate=POWERS[k][1], fade_out=0.006, match=False, peak_dbfs=None)[0]
        items.append((k, y))
        d = analysis.describe(y, k)
        d["loud200"] = round(float(_loud(y)), 1)
        report.append(d)
    if sheets and items:
        analysis.contact_sheet(items, os.path.join(aio.ANA_DIR, "sfx_poderes.png"), "power signatures", cols=4)
    return report


if __name__ == "__main__":
    only = set(sys.argv[1:]) or None
    for rep in build(only):
        print(rep)
    registry.build_manifest()
