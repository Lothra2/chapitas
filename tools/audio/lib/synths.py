"""Synthesised melodic instruments and FX in the spirit of early-2000s
workstation keyboards / bedroom production. Everything is generated from
oscillators, modal/string models and noise: no samples.

Notes are functions (midi, dur_s, vel 0..1, **params) -> mono or stereo array
(with their own release tail).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import signal

from .dsp import (SR, TWO_PI, rng, secs, midi2hz, sine, saw, pulse, tri, supersaw, white, pink, bp, hp, lp, lp_res,
                  reson, peq, lowshelf, highshelf, eq, env_exp, adsr, env_points, hann_env, morph_lp, morph_bp,
                  saturate, comb_string, chorus, modal, strike, fade, db2lin, stereo, mono, pan, mix_into, phase_of)


def _norm(x, pk=1.0):
    p = np.max(np.abs(x)) + 1e-12
    return x * (pk / p)


def _q(v, step=0.125):
    """quantise velocity for caching"""
    return round(round(float(v) / step) * step, 4)


# ---------------------------------------------------------------------------
# bass
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def _bass(midi, dur_ms, kind, bright_q):
    f0 = float(midi2hz(midi))
    dur = dur_ms / 1000.0
    env = adsr(dur, a=0.004, d=0.18, s=0.78, r=0.035)
    n = len(env)
    t = np.arange(n) / SR
    bend = 1.0 + 0.045 * np.exp(-t / 0.012)  # small pitch punch at the attack
    f = f0 * bend
    sub = np.sin(TWO_PI * np.cumsum(f) / SR)
    if kind == "sub":
        mid = tri(f, n) * 0.35
        y = sub + lp(mid, 500.0, 2)
        y = saturate(y * env, 7.0, "asym", oversample=4)
        y = lp(y, 1800.0 + 2500.0 * bright_q, 2)
    elif kind == "saw":  # sub + filtered saw with a plucky filter envelope
        s = saw(f, n) * 0.55 + pulse(f * 1.003, n, 0.42) * 0.3
        fc = 180.0 + (900.0 + 1800.0 * bright_q) * np.exp(-t / 0.09) + 250.0
        mid = morph_lp(s, fc, q=1.3, fmin=120.0, fmax=5000.0)
        y = sub * 0.95 + mid * 0.6
        y = saturate(y * env, 8.0, "asym", oversample=4)
        y = lp(y, 3200.0, 2)
    else:  # "round": sine with 2nd/3rd harmonic, reggae-ish
        y = sub + 0.28 * np.sin(2 * TWO_PI * np.cumsum(f) / SR + 0.3) + 0.12 * np.sin(3 * TWO_PI * np.cumsum(f) / SR)
        y = saturate(y * env, 5.0, "tanh", oversample=4)
        y = lp(y, 1400.0, 2)
    # finger/key click so the rhythm reads on small speakers
    nc = secs(0.010)
    ck = bp(white(nc, int(midi) * 7 + 3), 700.0, 2800.0) * env_exp(nc, 0.002)
    y[:nc] += 0.05 * _norm(ck)
    y = hp(y, 30.0, 2)
    return y / (np.max(np.abs(y)) + 1e-12)


def bass(midi, dur, vel=1.0, kind="saw", bright=0.5):
    return _bass(int(midi), int(round(dur * 1000 / 5) * 5), kind, _q(bright, 0.25)) * vel


# ---------------------------------------------------------------------------
# plucked strings
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def _pizz(midi, vel_q, long_):
    """Pizzicato string section: three slightly detuned plucked strings with a
    wooden body, short ring."""
    f0 = float(midi2hz(midi))
    dur = 0.75 if long_ else 0.48
    n = secs(dur)
    out = np.zeros(n)
    r = rng(int(midi) * 31 + int(vel_q * 100))
    for v in range(3):
        cents = [-5.0, 0.0, 6.0][v] + r.normal(0, 1.0)
        f = f0 * 2 ** (cents / 1200.0)
        nb = max(8, int(SR / f * 1.2))
        ex = lp(white(nb, int(midi) * 13 + v), 1800.0 + 3800.0 * vel_q, 1) * np.hanning(nb)
        t60 = (0.55 if long_ else 0.34) * (220.0 / f0) ** 0.3
        s = comb_string(ex, f, n, t60=t60, bright=0.30 + 0.25 * vel_q, pick=0.21)
        d = secs(r.uniform(0.0, 0.007))
        out[d:] += s[: n - d] * [0.8, 1.0, 0.8][v]
    # body: a few broad wooden resonances
    y = out
    y = peq(y, 290.0, 4.0, 1.4)
    y = peq(y, 520.0, 3.0, 1.6)
    y = peq(y, 2600.0, 3.5, 1.2)
    y = hp(y, max(70.0, f0 * 0.5), 2)
    y = lp(y, 7500.0, 2)
    t = np.arange(n) / SR
    y *= np.minimum(1.0, t / 0.0015)
    return _norm(fade(y, 0, 0.03))


def pizz(midi, dur=0.3, vel=1.0, long_=False):
    return _pizz(int(midi), _q(vel, 0.25), bool(long_)) * (0.35 + 0.65 * vel)


@lru_cache(maxsize=4096)
def _nylon(midi, vel_q, dur_ms, bright_q):
    """Nylon / requinto-style guitar note (Karplus-Strong + body)."""
    f0 = float(midi2hz(midi))
    dur = dur_ms / 1000.0
    n = secs(dur + 0.25)
    nb = max(8, int(SR / f0 * 1.0))
    ex = lp(white(nb, int(midi) * 17 + 5), 2200.0 + 5000.0 * vel_q * (0.5 + bright_q), 1) * np.hanning(nb)
    t60 = 1.9 * (196.0 / f0) ** 0.45
    s = comb_string(ex, f0, n, t60=t60, bright=0.35 + 0.4 * bright_q, pick=0.16)
    # second, slightly detuned course gives the requinto shimmer
    s2 = comb_string(ex[::-1].copy(), f0 * 1.0025, n, t60=t60 * 0.9, bright=0.3 + 0.4 * bright_q, pick=0.22)
    y = s + 0.35 * s2
    y = peq(y, 105.0, 3.0, 2.0)
    y = peq(y, 205.0, 3.5, 1.8)
    y = peq(y, 410.0, 2.0, 1.5)
    y = peq(y, 3000.0, 2.5, 1.0)
    y = hp(y, 75.0, 2)
    # damp at note end (finger lifts)
    env = adsr(dur, a=0.001, d=3.0, s=0.6, r=0.05, total=n)
    y *= env
    # nail attack
    nc = secs(0.006)
    y[:nc] += 0.12 * np.max(np.abs(y)) * _norm(hp(white(nc, int(midi) + 99), 2500.0) * env_exp(nc, 0.001))
    return _norm(fade(y, 0, 0.02))


def nylon(midi, dur=0.3, vel=1.0, bright=0.6):
    return _nylon(int(midi), _q(vel, 0.25), int(round(dur * 1000 / 10) * 10), _q(bright, 0.25)) * (0.4 + 0.6 * vel)


# ---------------------------------------------------------------------------
# ensemble strings / brass / pads
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def _strings(midi, dur_ms, vel_q, attack_ms, seed):
    f0 = float(midi2hz(midi))
    dur = dur_ms / 1000.0
    a = attack_ms / 1000.0
    env = adsr(dur, a=a, d=0.25, s=0.72, r=0.07 + a * 0.6)
    n = len(env)
    r = rng(seed + int(midi) * 3)
    # slight vibrato only on long notes
    t = np.arange(n) / SR
    vib = 1.0 + (0.0035 if dur > 0.5 else 0.0) * np.sin(TWO_PI * 5.4 * t + r.uniform(0, 6.28)) * np.minimum(1.0, t / 0.35)
    st = supersaw(f0 * vib, n, voices=6, detune_cents=13.0, seed=seed + int(midi), stereo_spread=0.85)
    # section formants
    st = peq(st, 480.0, 2.5, 1.2)
    st = peq(st, 1150.0, 3.0, 1.4)
    st = peq(st, 2700.0, 3.5, 1.3)
    st = lp(st, 4200.0 + 3500.0 * vel_q, 2)
    st = hp(st, max(90.0, f0 * 0.6), 2)
    # bow noise at the attack
    nb = secs(0.04)
    bn = bp(white(nb, seed + int(midi) + 1), 1500.0, 6000.0) * env_exp(nb, 0.012)
    st[:nb] += 0.06 * bn[:, None]
    st *= env[:, None]
    return st / (np.max(np.abs(st)) + 1e-12)


def strings(midi, dur, vel=1.0, attack=0.012, seed=0):
    """Staccato (short attack) or sustained string ensemble. Returns stereo."""
    return _strings(int(midi), int(round(dur * 1000 / 10) * 10), _q(vel, 0.25), int(attack * 1000), int(seed)) * (0.35 + 0.65 * vel)


@lru_cache(maxsize=4096)
def _brass(midi, dur_ms, vel_q, seed):
    f0 = float(midi2hz(midi))
    dur = dur_ms / 1000.0
    env = adsr(dur, a=0.010, d=0.16, s=0.72, r=0.06)
    n = len(env)
    t = np.arange(n) / SR
    r = rng(seed + int(midi) * 5)
    scoop = 2.0 ** ((-45.0 * np.exp(-t / 0.018)) / 1200.0)
    out = np.zeros(n)
    for c in (-7.0, 0.0, 8.0):
        out += saw(f0 * scoop * 2 ** (c / 1200.0), n, phase0=r.random())
    out += 0.5 * pulse(f0 * scoop * 0.5, n, 0.5, phase0=r.random())
    # filter envelope: the classic "bwah"
    peak_fc = 2400.0 + 3800.0 * vel_q
    fc = 500.0 + (peak_fc - 500.0) * (np.minimum(1.0, t / 0.022)) * (0.35 + 0.65 * np.exp(-np.maximum(0.0, t - 0.022) / 0.16))
    y = morph_lp(out, fc, q=1.25, fmin=300.0, fmax=9000.0)
    y = peq(y, 1300.0, 3.0, 1.2)
    y = saturate(y * env * 0.5, 4.0, "tanh", oversample=2)
    y = hp(y, max(110.0, f0 * 0.6), 2)
    return y / (np.max(np.abs(y)) + 1e-12)


def brass(midi, dur, vel=1.0, seed=0):
    return _brass(int(midi), int(round(dur * 1000 / 10) * 10), _q(vel, 0.25), int(seed)) * (0.3 + 0.7 * vel)


@lru_cache(maxsize=2048)
def _trumpet(midi, dur_ms, vel_q, seed):
    """Solo-ish latin trumpet / section lead: brighter, with vibrato and a
    spectral 'blare' that grows with level."""
    f0 = float(midi2hz(midi))
    dur = dur_ms / 1000.0
    env = adsr(dur, a=0.014, d=0.10, s=0.82, r=0.05)
    n = len(env)
    t = np.arange(n) / SR
    r = rng(seed + int(midi) * 7)
    vib = 1.0 + 0.006 * np.sin(TWO_PI * 5.6 * t + r.uniform(0, 6.28)) * np.clip((t - 0.18) / 0.25, 0, 1)
    scoop = 2.0 ** ((-60.0 * np.exp(-t / 0.014)) / 1200.0)
    f = f0 * vib * scoop
    s = pulse(f, n, 0.28, phase0=r.random()) * 0.7 + saw(f * 1.002, n, phase0=r.random()) * 0.5
    fc = 900.0 + (2600.0 + 4200.0 * vel_q) * env ** 1.5
    y = morph_lp(s, fc, q=1.1, fmin=600.0, fmax=9000.0)
    y = peq(y, 1500.0, 4.0, 1.5)
    y = peq(y, 3000.0, 3.0, 1.5)
    # breath/lip noise
    y += 0.02 * bp(white(n, seed + int(midi)), 2000.0, 7000.0) * env
    y = saturate(y * env * 0.6, 3.0, "tanh", oversample=2)
    y = hp(y, max(140.0, f0 * 0.7), 2)
    return y / (np.max(np.abs(y)) + 1e-12)


def trumpet(midi, dur, vel=1.0, seed=0):
    return _trumpet(int(midi), int(round(dur * 1000 / 10) * 10), _q(vel, 0.25), int(seed)) * (0.3 + 0.7 * vel)


@lru_cache(maxsize=2048)
def _pad(midi, dur_ms, seed, bright_q):
    f0 = float(midi2hz(midi))
    dur = dur_ms / 1000.0
    env = adsr(dur, a=0.25, d=0.6, s=0.8, r=0.35)
    n = len(env)
    st = supersaw(f0, n, voices=7, detune_cents=16.0, seed=seed + int(midi), stereo_spread=1.0)
    st += 0.5 * supersaw(f0 * 2.0, n, voices=5, detune_cents=12.0, seed=seed + int(midi) + 50, stereo_spread=1.0)
    st = lp(st, 1400.0 + 3000.0 * bright_q, 2)
    st = hp(st, max(120.0, f0 * 0.7), 2)
    st *= env[:, None]
    return st / (np.max(np.abs(st)) + 1e-12)


def pad(midi, dur, vel=1.0, seed=0, bright=0.4):
    return _pad(int(midi), int(round(dur * 1000 / 20) * 20), int(seed), _q(bright, 0.25)) * vel


# ---------------------------------------------------------------------------
# keys / bells
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def _piano(midi, dur_ms, vel_q):
    """Bright percussive piano for montunos: stretched partials, hammer
    low-pass depending on velocity, two-stage decay, unison beating."""
    f0 = float(midi2hz(midi))
    dur = dur_ms / 1000.0
    n = secs(dur + 0.30)
    t = np.arange(n) / SR
    B = 0.00035 * (f0 / 261.6) ** 1.1 + 0.00008
    kmax = int(min(40, (SR * 0.45) / f0))
    k = np.arange(1, kmax + 1)
    fk = k * f0 * np.sqrt(1.0 + B * k * k)
    hard = 0.45 + 0.55 * vel_q
    amp = 1.0 / k ** (1.05 + 0.9 * (1.0 - hard)) * np.exp(-((fk / (2500.0 + 6500.0 * hard)) ** 2) * 0.5)
    # hammer position comb (~1/8 of the string)
    amp *= np.abs(np.sin(np.pi * k / 8.0)) + 0.12
    tau1 = 0.9 * (261.6 / f0) ** 0.55 / (1.0 + 0.16 * (k - 1))
    r = rng(int(midi) * 11)
    y = np.zeros(n)
    for u, det in enumerate((-0.6, 0.0, 0.7)):  # three strings, cents
        fu = fk * 2 ** (det / 1200.0)
        ph = r.uniform(0, TWO_PI, kmax)
        for i in range(0, kmax, 16):
            ff = fu[i:i + 16, None]
            aa = amp[i:i + 16, None]
            tt = tau1[i:i + 16, None]
            y += np.sum(aa * (0.7 * np.exp(-t[None] / (tt * 0.25)) + 0.3 * np.exp(-t[None] / tt)) * np.sin(TWO_PI * ff * t[None] + ph[i:i + 16, None]), axis=0)
    y = _norm(y)
    nh = secs(0.03)
    hn = bp(white(nh, int(midi) + 5), 250.0, 2600.0) * env_exp(nh, 0.006)
    y[:nh] += 0.10 * hard * _norm(hn)
    y *= np.minimum(1.0, t / 0.0012)
    env = adsr(dur, a=0.0005, d=5.0, s=0.5, r=0.07, total=n)
    y *= env
    y = peq(y, 2800.0, 3.0, 0.9)  # "bright piano" patch
    y = hp(y, max(60.0, f0 * 0.5), 2)
    return _norm(fade(y, 0, 0.02))


def piano(midi, dur, vel=1.0):
    return _piano(int(midi), int(round(dur * 1000 / 10) * 10), _q(vel, 0.25)) * (0.3 + 0.7 * vel)


@lru_cache(maxsize=4096)
def _bell(midi, dur_ms, vel_q, ratio, index, tau):
    """Two-operator FM bell / mallet, detuned pair."""
    f0 = float(midi2hz(midi))
    dur = dur_ms / 1000.0
    n = secs(dur + tau * 3.0)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for ch, det in enumerate((-3.0, 3.0)):
        fc = f0 * 2 ** (det / 1200.0)
        I = index * (0.5 + 0.5 * vel_q) * (0.25 + 0.75 * np.exp(-t / (tau * 0.35)))
        mod = np.sin(TWO_PI * fc * ratio * t)
        car = np.sin(TWO_PI * fc * t + I * mod)
        out[:, ch] = car * np.exp(-t / tau)
    out *= np.minimum(1.0, t / 0.001)[:, None]
    rel = np.where(t > dur, np.exp(-(t - dur) / 0.12), 1.0)
    out *= rel[:, None]
    out = hp(out, max(150.0, f0 * 0.6), 2)
    return out / (np.max(np.abs(out)) + 1e-12)


def bell(midi, dur=0.4, vel=1.0, ratio=3.5, index=2.6, tau=0.45):
    return _bell(int(midi), int(round(dur * 1000 / 10) * 10), _q(vel, 0.25), float(ratio), float(index), float(tau)) * (0.3 + 0.7 * vel)


@lru_cache(maxsize=4096)
def _pluck(midi, dur_ms, vel_q, bright_q):
    """Synth pluck (saw/pulse with a fast closing filter): the 'trance pluck'
    of cheap workstation presets."""
    f0 = float(midi2hz(midi))
    dur = dur_ms / 1000.0
    env = adsr(dur, a=0.002, d=0.16, s=0.25, r=0.08)
    n = len(env)
    t = np.arange(n) / SR
    r = rng(int(midi) * 3 + 1)
    s = saw(f0 * 1.003, n, phase0=r.random()) + saw(f0 * 0.997, n, phase0=r.random()) + 0.6 * pulse(f0 * 2.0, n, 0.35, phase0=r.random())
    fc = 400.0 + (2500.0 + 6000.0 * bright_q * vel_q) * np.exp(-t / 0.07)
    y = morph_lp(s, fc, q=1.6, fmin=300.0, fmax=11000.0)
    y *= env
    y = hp(y, max(120.0, f0 * 0.6), 2)
    return y / (np.max(np.abs(y)) + 1e-12)


def pluck(midi, dur=0.2, vel=1.0, bright=0.7):
    return _pluck(int(midi), int(round(dur * 1000 / 10) * 10), _q(vel, 0.25), _q(bright, 0.25)) * (0.3 + 0.7 * vel)


@lru_cache(maxsize=2048)
def _organ(midi, dur_ms, vel_q):
    f0 = float(midi2hz(midi))
    dur = dur_ms / 1000.0
    env = adsr(dur, a=0.004, d=0.05, s=0.9, r=0.03)
    n = len(env)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for ra, a in ((0.5, 0.5), (1.0, 1.0), (1.5, 0.35), (2.0, 0.6), (3.0, 0.25), (4.0, 0.2)):
        y += a * np.sin(TWO_PI * f0 * ra * t)
    nk = secs(0.008)
    y[:nk] += 0.3 * bp(white(nk, int(midi)), 1500.0, 5000.0) * env_exp(nk, 0.002)
    y = saturate(y * env * 0.4, 4.0, "tanh", oversample=2)
    return y / (np.max(np.abs(y)) + 1e-12)


def organ(midi, dur, vel=1.0):
    return _organ(int(midi), int(round(dur * 1000 / 10) * 10), _q(vel, 0.25)) * (0.3 + 0.7 * vel)


# ---------------------------------------------------------------------------
# rave leads (changa)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=2048)
def _hoover(midi, dur_ms, vel_q, seed, sweep):
    """Detuned PWM/saw 'hoover' with the characteristic pitch swoop."""
    f0 = float(midi2hz(midi))
    dur = dur_ms / 1000.0
    env = adsr(dur, a=0.006, d=0.3, s=0.85, r=0.06)
    n = len(env)
    t = np.arange(n) / SR
    r = rng(seed + int(midi))
    semis = sweep * np.exp(-t / 0.045)
    base = f0 * 2.0 ** (semis / 12.0)
    out = np.zeros((n, 2))
    for i, cents in enumerate((-28.0, -11.0, 0.0, 9.0, 24.0)):
        f = base * 2 ** (cents / 1200.0)
        pw = 0.5 + 0.38 * np.sin(TWO_PI * (2.2 + 0.7 * i) * t + r.uniform(0, 6.28))
        v = pulse(f, n, pw, phase0=r.random()) + 0.8 * saw(f * 0.5, n, phase0=r.random()) + 0.45 * saw(f * 2.0, n, phase0=r.random())
        p = (i / 4.0) * 0.9 + 0.05
        out[:, 0] += v * np.cos(p * np.pi / 2)
        out[:, 1] += v * np.sin(p * np.pi / 2)
    out = lp_res(out, 5200.0, 1.2)
    out = hp(out, max(110.0, f0 * 0.45), 2)
    out *= env[:, None]
    out = saturate(out * 0.35, 6.0, "tanh", oversample=2)
    return out / (np.max(np.abs(out)) + 1e-12)


def hoover(midi, dur, vel=1.0, seed=0, sweep=-5.0):
    return _hoover(int(midi), int(round(dur * 1000 / 10) * 10), _q(vel, 0.25), int(seed), float(sweep)) * (0.4 + 0.6 * vel)


@lru_cache(maxsize=2048)
def _rave_stab(midi, dur_ms, seed):
    """Minor-chord rave stab (sampled-chord style: one key = whole chord)."""
    dur = dur_ms / 1000.0
    env = adsr(dur, a=0.002, d=0.12, s=0.5, r=0.05)
    n = len(env)
    r = rng(seed)
    out = np.zeros((n, 2))
    for semi in (0, 3, 7, 12):
        f = float(midi2hz(midi + semi))
        out += supersaw(f, n, voices=3, detune_cents=14.0, seed=seed + semi, stereo_spread=0.9)
    out = lp_res(out, 3800.0, 1.4)
    out = hp(out, 180.0, 2)
    out *= env[:, None]
    return out / (np.max(np.abs(out)) + 1e-12)


def rave_stab(midi, dur=0.15, vel=1.0, seed=0):
    return _rave_stab(int(midi), int(round(dur * 1000 / 10) * 10), int(seed)) * vel


# ---------------------------------------------------------------------------
# FX
# ---------------------------------------------------------------------------
@lru_cache(maxsize=64)
def airhorn(seed=0, pattern="long", base_midi=70.0, total=None):
    """Dancehall air horn: cluster of nasal reed-like horns, pitch sags when
    the pressure is released. pattern: 'long' | 'triple' | 'short'."""
    r = rng(seed)
    if pattern == "triple":
        segs = [(0.00, 0.085), (0.125, 0.085), (0.25, 0.62)]
    elif pattern == "short":
        segs = [(0.0, 0.16)]
    elif pattern == "double":
        segs = [(0.0, 0.11), (0.17, 0.55)]
    else:
        segs = [(0.0, 0.85)]
    if total:
        segs[-1] = (segs[-1][0], total - segs[-1][0])
    n = secs(segs[-1][0] + segs[-1][1] + 0.25)
    out = np.zeros((n, 2))
    horns = [0.0, 0.42, 3.86]  # semitone offsets: two near-unison + a rough third
    for h, off in enumerate(horns):
        f0 = float(midi2hz(base_midi + off + r.normal(0, 0.05)))
        for (t0, d) in segs:
            m = secs(d + 0.14)
            t = np.arange(m) / SR
            # pressure envelope
            p = np.minimum(1.0, t / 0.012) * np.where(t > d, np.exp(-(t - d) / 0.028), 1.0)
            # pitch follows pressure: scoop up at the start, sag at the end
            cents = -70.0 * np.exp(-t / 0.02) - 120.0 * np.clip((t - d) / 0.1, 0, 1.5)
            f = f0 * 2 ** (cents / 1200.0) * (1 + 0.003 * np.sin(TWO_PI * 31.0 * t + h))
            s = pulse(f, m, 0.2 + 0.03 * h, phase0=r.random()) + 0.5 * saw(f, m, phase0=r.random())
            # horn bell formants
            y = 0.9 * reson(s, 1150.0, 3.0) + 0.8 * reson(s, 2300.0, 4.0) + 0.5 * reson(s, 3400.0, 5.0) + 0.25 * s
            y = saturate(y * p * 0.7, 9.0, "tanh", oversample=2)
            pp = [0.35, 0.65, 0.5][h]
            mix_into(out, np.stack([y * np.cos(pp * np.pi / 2), y * np.sin(pp * np.pi / 2)], axis=1), secs(t0))
    out = hp(out, 260.0, 2)
    out = lp(out, 7500.0, 2)
    return out / (np.max(np.abs(out)) + 1e-12)


def siren_rise(dur, f0=520.0, f1=1650.0, seed=0, wobble=7.0):
    """Rising dub-siren style sweep."""
    n = secs(dur)
    u = (np.arange(n) + 0.5) / n
    t = np.arange(n) / SR
    f = f0 * (f1 / f0) ** (u ** 1.3) * (1.0 + 0.05 * np.sin(TWO_PI * wobble * (1 + 1.5 * u) * t))
    y = 0.7 * tri(f, n) + 0.35 * pulse(f, n, 0.5)
    y = lp(y, 5000.0, 2) * (0.25 + 0.75 * u) * np.minimum(1.0, t / 0.02)
    return fade(y, 0.01, 0.012)


def zap(dur=0.22, f0=3600.0, f1=160.0, seed=0):
    """Laser 'pew': exponential pitch drop."""
    n = secs(dur)
    t = np.arange(n) / SR
    f = f1 + (f0 - f1) * np.exp(-t / (dur * 0.22))
    y = np.sin(TWO_PI * np.cumsum(f) / SR) + 0.3 * pulse(f, n, 0.5)
    y *= np.exp(-t / (dur * 0.45)) * np.minimum(1.0, t / 0.001)
    return _norm(fade(y, 0, 0.01))


def dub_siren(dur=0.6, f_lo=700.0, f_hi=1500.0, rate=9.0):
    n = secs(dur)
    t = np.arange(n) / SR
    f = f_lo + (f_hi - f_lo) * (0.5 + 0.5 * signal.sawtooth(TWO_PI * rate * t, 0.85))
    y = pulse(f, n, 0.5) * 0.6 + tri(f, n) * 0.5
    return fade(lp(y, 4500.0, 2), 0.004, 0.03)


def riser(dur, seed=0, f0=300.0, f1=9000.0):
    """Filtered-noise riser."""
    n = secs(dur)
    u = (np.arange(n) + 0.5) / n
    fc = f0 * (f1 / f0) ** (u ** 1.2)
    y = morph_bp(white(n, seed), fc, q=2.2)
    y *= u ** 1.8
    out = np.stack([y, morph_bp(white(n, seed + 1), fc * 1.07, q=2.2) * u ** 1.8], axis=1)
    return fade(out / (np.max(np.abs(out)) + 1e-12), 0.02, 0.008)


def reverse_crash(dur=1.2, seed=0):
    from .drums import crash
    c = crash(seed=seed, dur=dur + 0.3, tau=0.5)[: secs(dur)]
    y = c[::-1].copy()
    return fade(y, 0.05, 0.004)


def impact(seed=0, dur=1.6, f=48.0):
    """Low boom + noise burst for drops."""
    n = secs(dur)
    t = np.arange(n) / SR
    fb = f + 60.0 * np.exp(-t / 0.05)
    b = np.sin(TWO_PI * np.cumsum(fb) / SR) * np.exp(-t / 0.45)
    b = saturate(b, 6.0, "tanh", oversample=2)
    nz = lp(white(n, seed), 2500.0, 2) * np.exp(-t / 0.18)
    y = b + 0.35 * nz
    y *= np.minimum(1.0, t / 0.002)
    return _norm(fade(hp(y, 30.0), 0, 0.2))


def vinyl_stop(x, dur=0.5):
    """Slow a rendered buffer to a halt (tape/vinyl stop)."""
    n = secs(dur)
    rate = np.linspace(1.0, 0.0, n) ** 1.5
    pos = np.cumsum(rate)
    pos = pos[pos < len(x) - 1]
    xs = stereo(x)
    out = np.stack([np.interp(pos, np.arange(len(xs)), xs[:, c]) for c in range(2)], axis=1)
    return fade(out, 0, 0.05)
