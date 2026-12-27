"""Synthesised drum and percussion voices (all original, no samples).

Each function returns a mono float array at unit-ish peak. Voices take a seed
so the sequencer can round-robin slightly different hits.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import signal

from .dsp import (SR, TWO_PI, rng, secs, modal, strike, white, pink, bp, hp, lp, reson, env_exp, env_ad, hann_env,
                  sine, saturate, peq, highshelf, lowshelf, lp_res, fade, db2lin, eq, pulse, env_points)


def _norm(x, pk=1.0):
    p = np.max(np.abs(x)) + 1e-12
    return x * (pk / p)


# ---------------------------------------------------------------------------
# kick
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def kick(seed=0, f_end=52.0, f_start=175.0, sweep=0.040, tau=0.16, click=0.55, drive=7.0, dur=0.50,
         knock=0.5, tight=True):
    """Punchy reggaeton kick: sine body with exponential pitch drop, a 'knock'
    in the low mids so it survives small speakers, short click on top."""
    r = rng(seed)
    n = secs(dur)
    t = np.arange(n) / SR
    f = f_end + (f_start - f_end) * np.exp(-t / sweep) + 260.0 * np.exp(-t / 0.0045)
    ph = np.cumsum(f) / SR
    body = np.sin(TWO_PI * ph)
    amp = np.minimum(1.0, t / 0.0008) * (0.25 * np.exp(-t / 0.035) + 0.75 * np.exp(-t / tau))
    body *= amp
    # knock: second partial region (beater on head), decays fast
    fk = 2.0 * f_end + (330.0 - 2.0 * f_end) * np.exp(-t / 0.018)
    kn = np.sin(TWO_PI * np.cumsum(fk) / SR + 0.6) * np.exp(-t / 0.045)
    y = body + knock * 0.45 * kn
    y = saturate(y, drive, "tanh", oversample=4)
    # click: beater attack
    nc = secs(0.012)
    c = bp(white(nc, seed + 1), 1800.0, 7500.0) * env_exp(nc, 0.0018)
    c += 0.6 * np.sin(TWO_PI * 3300.0 * t[:nc]) * env_exp(nc, 0.0009)
    y[:nc] += click * _norm(c) * 0.5
    y = hp(y, 28.0, 2)
    y = peq(y, 300.0, -3.0, 1.2)
    if tight:
        y *= np.where(t > dur - 0.06, np.clip((dur - t) / 0.06, 0, 1), 1.0)
    return _norm(y * (1.0 + r.normal(0, 0.004)))


# ---------------------------------------------------------------------------
# snares / rim / clap
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def snare(seed=0, f1=196.0, f2=318.0, tone_tau=0.055, noise_tau=0.085, bright=1.0, dur=0.32, crack=0.8, body=0.75):
    """Tight, bright reggaeton snare: two shell tones with a pitch drop,
    band-passed wire noise with a two-stage decay, and a hard crack."""
    r = rng(seed)
    n = secs(dur)
    t = np.arange(n) / SR
    drop = 1.0 + 0.55 * np.exp(-t / 0.010)
    j1, j2 = 1 + r.normal(0, 0.006), 1 + r.normal(0, 0.006)
    tone = np.sin(TWO_PI * np.cumsum(f1 * j1 * drop) / SR) * np.exp(-t / tone_tau)
    tone += 0.6 * np.sin(TWO_PI * np.cumsum(f2 * j2 * drop) / SR + 0.4) * np.exp(-t / (tone_tau * 0.7))
    w = white(n, seed + 1)
    wires = bp(w, 750.0, 11000.0, 2)
    wires = peq(wires, 1900.0, 5.0, 1.0)     # the 'crack' that reads on small speakers
    wires = peq(wires, 4800.0 * bright, 4.0, 0.9)
    wires = peq(wires, 9500.0, 1.0 * bright, 0.8)
    nenv = np.minimum(1.0, t / 0.0006) * (0.65 * np.exp(-t / (noise_tau * 0.35)) + 0.35 * np.exp(-t / noise_tau))
    wires *= nenv
    nc = secs(0.006)
    ck = hp(white(nc, seed + 2), 2500.0, 2) * env_exp(nc, 0.0007)
    y = body * _norm(tone) + 1.0 * _norm(wires)
    y[:nc] += crack * _norm(ck)
    y = saturate(y, 5.0, "tanh", oversample=4)
    y = hp(y, 140.0, 2)
    y = peq(y, 210.0, 2.5, 1.2)
    return _norm(fade(y, 0, 0.02))


@lru_cache(maxsize=None)
def rim(seed=0, f0=1720.0, dur=0.09):
    """Stick on shell / cross-stick click (the 'palito')."""
    r = rng(seed)
    f = np.array([f0, f0 * 1.47, f0 * 2.09, f0 * 2.83, 430.0]) * (1 + r.normal(0, 0.01, 5))
    y = strike(f, [0.012, 0.009, 0.006, 0.004, 0.02], [1.0, 0.7, 0.5, 0.3, 0.35], secs(dur), tc=0.00018, seed=seed)
    nc = secs(0.004)
    y[:nc] += 0.5 * _norm(hp(white(nc, seed + 3), 3000.0) * env_exp(nc, 0.0006))
    return _norm(fade(y, 0, 0.01))


@lru_cache(maxsize=None)
def clap(seed=0, dur=0.30, spread=0.011, tail=0.09, fc=1500.0):
    r = rng(seed)
    n = secs(dur)
    y = np.zeros(n)
    w = bp(white(n, seed), fc * 0.6, fc * 3.2, 2)
    w = peq(w, fc, 6.0, 1.4)
    t = np.arange(n) / SR
    env = np.zeros(n)
    offs = np.cumsum(np.concatenate([[0.0], r.uniform(0.7, 1.3, 3) * spread]))
    for k, o in enumerate(offs):
        e = np.where(t >= o, np.exp(-(t - o) / (0.004 if k < 3 else tail)), 0.0)
        env = np.maximum(env, e * (0.85 if k < 3 else 1.0))
    env = np.maximum(env, np.where(t >= offs[-1], np.exp(-(t - offs[-1]) / tail), 0.0))
    y = w * env
    return _norm(fade(hp(y, 350.0), 0, 0.03))


# ---------------------------------------------------------------------------
# hats / shakers / cymbals
# ---------------------------------------------------------------------------
_HAT_F = np.array([205.3, 304.4, 369.6, 522.7, 540.0, 800.0])


def _metal(n, seed, scale=20.0):
    r = rng(seed)
    y = np.zeros(n)
    for f in _HAT_F * scale * (1 + r.normal(0, 0.01, 6)):
        y += pulse(float(min(f, SR * 0.45)), n, 0.5, phase0=r.random())
    return y / 6.0


@lru_cache(maxsize=None)
def hat(seed=0, tau=0.028, dur=0.12, bright=1.0, open_=False):
    """Closed/open hi-hat: six inharmonic square partials + noise, high-passed."""
    if open_:
        tau, dur = max(tau, 0.14), max(dur, 0.45)
    n = secs(dur)
    t = np.arange(n) / SR
    m = _metal(n, seed, scale=17.5)
    y = 0.6 * bp(m, 6500.0, 14000.0, 2) + 0.55 * hp(white(n, seed + 1), 7500.0 * bright, 2) * 0.35
    env = np.minimum(1.0, t / 0.0004) * (0.5 * np.exp(-t / (tau * 0.4)) + 0.5 * np.exp(-t / tau))
    y = hp(y * env, 5200.0, 2)
    return _norm(fade(y, 0, 0.01))


@lru_cache(maxsize=None)
def shaker(seed=0, dur=0.085, accent=False):
    n = secs(dur * (1.25 if accent else 1.0))
    w = bp(white(n, seed), 4200.0, 12500.0, 2)
    w = peq(w, 7000.0, 4.0, 1.0)
    env = hann_env(n, 0.30 if not accent else 0.22) ** (1.4 if not accent else 1.1)
    return _norm(w * env)


@lru_cache(maxsize=None)
def guira(seed=0, dur=0.11, long_=False):
    """Metal scraper: noise with fast roughness (ridges passing the fork)."""
    d = dur * (1.9 if long_ else 1.0)
    n = secs(d)
    t = np.arange(n) / SR
    r = rng(seed)
    w = bp(white(n, seed), 3200.0, 13000.0, 2)
    w = peq(w, 5600.0, 5.0, 1.2)
    rate = r.uniform(170.0, 230.0)
    rough = 0.55 + 0.45 * np.sign(np.sin(TWO_PI * rate * t + r.uniform(0, 6.28)))
    env = hann_env(n, 0.35) ** 0.9
    return _norm(w * rough * env)


@lru_cache(maxsize=None)
def crash(seed=0, dur=2.2, tau=0.55, bright=1.0):
    """Crash cymbal: dense inharmonic partial cloud + noise. Returns stereo."""
    r = rng(seed)
    n = secs(dur)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for ch in range(2):
        nm = 70
        f = np.sort(r.uniform(np.log(380.0), np.log(13000.0), nm))
        f = np.exp(f)
        a = (f / 3000.0) ** 0.35 * np.exp(r.normal(0, 0.5, nm))
        taus = tau * (3500.0 / np.maximum(f, 900.0)) ** 0.55 * r.uniform(0.6, 1.3, nm)
        cloud = modal(f, taus, a, n, phases=r.uniform(0, TWO_PI, nm))
        nz = hp(white(n, seed + 10 + ch), 4200.0 * bright, 2) * (0.6 * np.exp(-t / (tau * 0.5)) + 0.4 * np.exp(-t / (tau * 1.4)))
        y = _norm(cloud) * 0.8 + _norm(nz) * 0.9
        y *= np.minimum(1.0, t / 0.0015)
        out[:, ch] = y
    out = hp(out, 420.0, 2)
    return out / (np.max(np.abs(out)) + 1e-12)


# ---------------------------------------------------------------------------
# latin percussion
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def timbal(seed=0, f0=392.0, dur=0.42, rimshot=True, tau=0.11, shell=0.5):
    """Timbale: single-headed metal-shell drum, bright crack, pitched ring with
    a small tension glide, metallic shell partials."""
    r = rng(seed)
    n = secs(dur)
    t = np.arange(n) / SR
    ratios = np.array([1.0, 1.59, 2.14, 2.30, 2.65, 2.92, 3.50, 3.60])
    amps = np.array([1.0, 0.55, 0.40, 0.25, 0.22, 0.18, 0.12, 0.10]) * np.exp(r.normal(0, 0.15, 8))
    glide = 1.0 + 0.045 * np.exp(-t / 0.022)
    y = np.zeros(n)
    for k, (ra, a) in enumerate(zip(ratios, amps)):
        f = f0 * ra * (1 + r.normal(0, 0.004)) * glide
        y += a * np.sin(TWO_PI * np.cumsum(f) / SR + r.uniform(0, 6.28)) * np.exp(-t / (tau / (1.0 + 0.45 * k)))
    y = _norm(y)
    if shell > 0:  # steel shell (cascara) partials
        fs = np.array([1850.0, 2640.0, 3480.0, 4720.0, 6100.0]) * (f0 / 392.0) ** 0.25 * (1 + r.normal(0, 0.01, 5))
        sh = strike(fs, [0.045, 0.035, 0.028, 0.02, 0.014], [1.0, 0.8, 0.6, 0.4, 0.25], n, tc=0.00015, seed=seed + 4)
        y += shell * _norm(sh) * 0.7
    if rimshot:
        nc = secs(0.008)
        ck = bp(white(nc, seed + 2), 1500.0, 9000.0) * env_exp(nc, 0.0011)
        y[:nc] += 0.9 * _norm(ck)
    y = saturate(y, 3.0, "tanh", oversample=2)
    return _norm(fade(hp(y, 150.0), 0, 0.03))


@lru_cache(maxsize=None)
def conga(seed=0, f0=220.0, kind="open", dur=0.5):
    """Conga strokes: open, slap, mute (heel), tip, bass."""
    r = rng(seed)
    n = secs(dur)
    t = np.arange(n) / SR
    if kind == "open":
        ratios = np.array([1.0, 1.98, 2.92, 3.90, 4.65])
        amps = np.array([1.0, 0.32, 0.16, 0.08, 0.05])
        taus = np.array([0.17, 0.09, 0.06, 0.04, 0.03])
        glide = 1.0 + 0.03 * np.exp(-t / 0.02)
        y = np.zeros(n)
        for ra, a, ta in zip(ratios, amps, taus):
            y += a * np.sin(TWO_PI * np.cumsum(f0 * ra * (1 + r.normal(0, 0.003)) * glide) / SR) * np.exp(-t / ta)
        nc = secs(0.02)
        sl = bp(white(nc, seed + 1), 500.0, 3500.0) * env_exp(nc, 0.004)
        y = _norm(y)
        y[:nc] += 0.35 * _norm(sl)
    elif kind == "slap":
        fs = f0 * np.array([1.0, 2.9, 4.1, 5.6, 7.3, 9.4]) * (1 + r.normal(0, 0.01, 6))
        y = modal(fs, [0.03, 0.035, 0.03, 0.022, 0.016, 0.012], [0.45, 1.0, 0.9, 0.6, 0.4, 0.25], n, phases=r.uniform(0, 6.28, 6))
        nc = secs(0.03)
        sl = bp(white(nc, seed + 1), 1500.0, 7000.0) * env_exp(nc, 0.005)
        y = _norm(y)
        y[:nc] += 0.8 * _norm(sl)
    elif kind == "mute":  # heel of the hand: dull thud
        y = np.sin(TWO_PI * np.cumsum(f0 * 0.62 * (1 + 0.2 * np.exp(-t / 0.01))) / SR) * np.exp(-t / 0.035)
        nc = secs(0.03)
        y[:nc] += 0.4 * _norm(lp(white(nc, seed + 1), 900.0) * env_exp(nc, 0.006))
        y = _norm(y) * 0.8
    elif kind == "tip":  # finger tips: light tap
        y = np.sin(TWO_PI * f0 * 1.9 * t) * np.exp(-t / 0.012)
        nc = secs(0.02)
        y[:nc] += 0.7 * _norm(bp(white(nc, seed + 1), 800.0, 4500.0) * env_exp(nc, 0.003))
        y = _norm(y) * 0.6
    else:  # bass tone
        y = np.sin(TWO_PI * np.cumsum(f0 * 0.5 * (1 + 0.3 * np.exp(-t / 0.015))) / SR) * np.exp(-t / 0.11)
        y = _norm(y)
    y *= np.minimum(1.0, t / 0.0012)
    return fade(hp(y, 60.0), 0, 0.03)


@lru_cache(maxsize=None)
def bongo(seed=0, f0=440.0, kind="open", dur=0.25):
    r = rng(seed)
    n = secs(dur)
    t = np.arange(n) / SR
    tau = 0.07 if kind == "open" else 0.022
    ratios = np.array([1.0, 1.62, 2.2, 2.9])
    y = np.zeros(n)
    for k, ra in enumerate(ratios):
        y += (0.6 ** k) * np.sin(TWO_PI * f0 * ra * (1 + r.normal(0, 0.004)) * t + r.uniform(0, 6.28)) * np.exp(-t / (tau / (1 + 0.5 * k)))
    nc = secs(0.012)
    y = _norm(y)
    y[:nc] += 0.6 * _norm(bp(white(nc, seed + 1), 1200.0, 8000.0) * env_exp(nc, 0.002))
    y *= np.minimum(1.0, t / 0.0008)
    return _norm(fade(hp(y, 200.0), 0, 0.02)) * (1.0 if kind == "open" else 0.6)


@lru_cache(maxsize=None)
def cowbell(seed=0, f0=560.0, open_=True, dur=0.45):
    """Hand bell (campana): inharmonic steel modes; 'open' = mouth stroke."""
    r = rng(seed)
    n = secs(dur)
    ratios = np.array([1.0, 1.505, 2.12, 2.82, 3.9, 5.3, 6.9])
    f = f0 * ratios * (1 + r.normal(0, 0.004, 7))
    if open_:
        taus = np.array([0.11, 0.14, 0.07, 0.05, 0.035, 0.02, 0.015])
        amps = np.array([1.0, 0.95, 0.5, 0.4, 0.25, 0.15, 0.1])
        tc = 0.00035
    else:  # neck / damped: higher, shorter
        f = f * 1.26
        taus = np.array([0.03, 0.035, 0.03, 0.02, 0.015, 0.01, 0.008])
        amps = np.array([0.6, 1.0, 0.7, 0.5, 0.3, 0.2, 0.12])
        tc = 0.00025
    y = strike(f, taus, amps, n, tc=tc, seed=seed + 1)
    y = saturate(_norm(y), 3.0, "tanh", oversample=2)
    return _norm(fade(hp(y, 300.0), 0, 0.03))


@lru_cache(maxsize=None)
def cascara(seed=0, accent=False, dur=0.10):
    """Stick on the steel shell of the timbal (paila)."""
    r = rng(seed)
    f = np.array([1420.0, 2130.0, 2890.0, 3760.0, 5150.0, 6900.0]) * (1 + r.normal(0, 0.012, 6))
    taus = np.array([0.020, 0.018, 0.014, 0.010, 0.007, 0.005]) * (1.5 if accent else 1.0)
    y = strike(f, taus, [0.7, 1.0, 0.8, 0.6, 0.4, 0.25], secs(dur), tc=0.00016, seed=seed + 2)
    nc = secs(0.003)
    y = _norm(y)
    y[:nc] += 0.4 * _norm(hp(white(nc, seed + 5), 3500.0) * env_exp(nc, 0.0005))
    return _norm(fade(hp(y, 700.0), 0, 0.01)) * (1.0 if accent else 0.72)


@lru_cache(maxsize=None)
def barril(seed=0, f0=118.0, kind="open", dur=0.55):
    """Bomba barrel drum (buleador): wide goat-skin head on a rum barrel -
    lower and rounder than a conga, woody shell resonance."""
    r = rng(seed)
    n = secs(dur)
    t = np.arange(n) / SR
    if kind == "bass":
        y = np.sin(TWO_PI * np.cumsum(f0 * 0.72 * (1 + 0.28 * np.exp(-t / 0.02))) / SR) * np.exp(-t / 0.13)
        nc = secs(0.03)
        y[:nc] += 0.25 * _norm(lp(white(nc, seed + 1), 700.0) * env_exp(nc, 0.006))
    elif kind == "slap":
        fs = f0 * np.array([1.0, 2.6, 3.7, 5.1, 6.8]) * (1 + r.normal(0, 0.01, 5))
        y = modal(fs, [0.04, 0.04, 0.03, 0.02, 0.014], [0.5, 1.0, 0.8, 0.5, 0.3], n, phases=r.uniform(0, 6.28, 5))
        nc = secs(0.03)
        y = _norm(y)
        y[:nc] += 0.7 * _norm(bp(white(nc, seed + 1), 900.0, 5000.0) * env_exp(nc, 0.005))
    else:
        ratios = np.array([1.0, 1.59, 2.14, 2.65, 3.16])
        amps = np.array([1.0, 0.45, 0.25, 0.12, 0.08])
        taus = np.array([0.20, 0.10, 0.07, 0.05, 0.035])
        glide = 1.0 + 0.04 * np.exp(-t / 0.025)
        y = np.zeros(n)
        for ra, a_, ta in zip(ratios, amps, taus):
            y += a_ * np.sin(TWO_PI * np.cumsum(f0 * ra * (1 + r.normal(0, 0.003)) * glide) / SR) * np.exp(-t / ta)
        nc = secs(0.02)
        y = _norm(y)
        y[:nc] += 0.3 * _norm(bp(white(nc, seed + 1), 400.0, 2500.0) * env_exp(nc, 0.004))
    wood = reson(y, 410.0, 6.0) * 0.12 if kind != "bass" else 0.0
    y = _norm(y + wood)
    y *= np.minimum(1.0, t / 0.0015)
    return _norm(fade(hp(y, 55.0), 0, 0.04))


@lru_cache(maxsize=None)
def clave(seed=0, f0=2480.0, dur=0.12):
    r = rng(seed)
    f = np.array([f0, f0 * 2.72, f0 * 0.5]) * (1 + r.normal(0, 0.003, 3))
    y = strike(f, [0.022, 0.006, 0.01], [1.0, 0.25, 0.12], secs(dur), tc=0.00022, seed=seed + 1)
    return _norm(fade(y, 0, 0.02))


@lru_cache(maxsize=None)
def tom(seed=0, f0=140.0, dur=0.5, tau=0.16):
    r = rng(seed)
    n = secs(dur)
    t = np.arange(n) / SR
    glide = 1.0 + 0.35 * np.exp(-t / 0.03)
    y = np.sin(TWO_PI * np.cumsum(f0 * glide) / SR) * np.exp(-t / tau)
    y += 0.3 * np.sin(TWO_PI * np.cumsum(f0 * 1.6 * glide) / SR) * np.exp(-t / (tau * 0.5))
    nc = secs(0.01)
    y[:nc] += 0.4 * _norm(bp(white(nc, seed), 800.0, 5000.0) * env_exp(nc, 0.002))
    y = saturate(y, 4.0, "tanh", oversample=2)
    return _norm(fade(y, 0.0005, 0.04))


# ---------------------------------------------------------------------------
# rolls and fills (rendered as audio so they can be dropped anywhere)
# ---------------------------------------------------------------------------
def roll(voice_fn, n_hits, total_s, v0=0.3, v1=1.0, accel=0.0, seed=0, **kw):
    """Roll of n hits across total_s with a crescendo. accel>0 speeds up."""
    n = secs(total_s + 0.5)
    y = np.zeros(n)
    u = np.linspace(0.0, 1.0, n_hits, endpoint=False)
    if accel:
        u = u ** (1.0 / (1.0 + accel))
    r = rng(seed)
    for k, uu in enumerate(u):
        v = v0 + (v1 - v0) * (k / max(1, n_hits - 1)) ** 1.3
        x = voice_fn(seed=seed + k % 4, **kw)
        s = secs(uu * total_s + r.normal(0, 0.0012))
        e = min(n, s + len(x))
        if s >= 0:
            y[s:e] += v * x[: e - s]
    return y
