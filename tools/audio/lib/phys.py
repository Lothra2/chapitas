"""Physically motivated building blocks for the Chapitas sound effects.

Objects are sets of resonant modes (frequency, decay time, amplitude).  A
collision is a short force pulse (contact time) convolved with those modes, so
soft contacts are dull and hard contacts are bright, as in reality.

Reference numbers used below
----------------------------
crown cap   : tinplate disc ~26 mm crown / 32 mm blank, 0.23 mm thick, ~2.2 g,
              stiffened by the 21-flute skirt and damped by the plastic liner.
              Flat free disc theory puts (2,0),(0,1),(3,0) at 1.7/3.0/4.0 kHz;
              the skirt pushes the audible family up to roughly 4.5-15 kHz.
broomstick  : pine rod 1.2 m x 23 mm, free-free bending modes at
              64,175,343,568,848,1184,1577,2025,2525,3080 Hz, strongly damped
              by the wood and the hands (Q ~ 25-40).
gavera      : HDPE crate ~40x30x27 cm, wall 2-3 mm with ribs: panel modes
              200-1000 Hz with Q ~ 12-18 and an open-box air resonance
              around 250-570 Hz.
asphalt     : effectively rigid and dead: only the contact click remains.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from .dsp import (SR, TWO_PI, rng, secs, modal, strike, contact_pulse, white, pink, bp, hp, lp, reson, env_exp,
                  hann_env, morph_bp, mix_into, db2lin, env_points, sine, peq, saturate, lp_res, fade)
from functools import partial

strike = partial(strike, taper=0.008)     # SFX: never end a still-ringing buffer on a step

# ---------------------------------------------------------------------------
# mode tables
# ---------------------------------------------------------------------------
CAP_F = np.array([4480.0, 5350.0, 6240.0, 7380.0, 8420.0, 9650.0, 10900.0, 12350.0, 13900.0, 15600.0])
CAP_A = np.array([0.55, 0.80, 1.00, 0.95, 0.85, 0.70, 0.55, 0.40, 0.28, 0.18])

STICK_F = np.array([343.0, 568.0, 848.0, 1184.0, 1577.0, 2025.0, 2525.0, 3080.0, 3690.0, 4350.0])

CRATE_F = np.array([118.0, 212.0, 287.0, 366.0, 452.0, 548.0, 671.0, 812.0, 968.0, 1210.0, 1540.0, 1930.0])
CRATE_AIR = np.array([255.0, 428.0, 566.0])


def cap_modes(seed=0, tau_scale=1.0, bright=0.0, split=True):
    """Modes of one particular cap. tau_scale < 1 = damped by a contact."""
    r = rng(seed)
    f = CAP_F * (1.0 + r.normal(0, 0.03, len(CAP_F)))
    a = CAP_A * np.exp(r.normal(0, 0.35, len(CAP_F)))
    # tilt
    a = a * (f / 7500.0) ** bright
    tau = 0.030 * (6000.0 / f) ** 0.9 * np.exp(r.normal(0, 0.2, len(f))) * tau_scale
    if split:  # degenerate pairs split by dents/asymmetry -> shimmer/beating
        d = 1.0 + np.abs(r.normal(0.007, 0.004, len(f)))
        f = np.concatenate([f, f * d])
        a = np.concatenate([a, a * r.uniform(0.3, 0.9, len(a))])
        tau = np.concatenate([tau, tau * r.uniform(0.7, 1.1, len(tau))])
    return f, tau, a


def cap_tick(n, seed=0, tc=0.00010, tau_scale=1.0, bright=0.0, level=1.0, click=0.5):
    """One collision of the cap with something hard."""
    f, tau, a = cap_modes(seed, tau_scale, bright)
    y = strike(f, tau, a, n, tc=tc, seed=seed + 11, noise=0.0)
    y /= np.max(np.abs(y)) + 1e-12
    if click > 0:
        nn = min(n, secs(0.004))
        c = hp(white(nn, seed + 5), 2500.0, 2) * env_exp(nn, 0.0006)
        c /= np.max(np.abs(c)) + 1e-12
        y[:nn] += click * c
    return level * y


def stick_modes(seed=0, pos=0.8, lo_cut=0, tau_scale=1.0):
    """Bending modes of the broomstick excited at relative position pos (0..1
    from the hands to the tip)."""
    r = rng(seed)
    f = STICK_F * (1.0 + r.normal(0, 0.02, len(STICK_F)))
    k = np.arange(len(f)) + 3  # mode numbers 3..12
    # mode-shape weight at the impact point (free-free beam ~ cos-like)
    shape = np.abs(np.cos(np.pi * (k + 0.5) * pos)) + 0.15
    # spectral emphasis 0.9-1.7 kHz gives the dry "tac"
    emph = np.exp(-0.5 * (np.log2(f / 1250.0) / 0.9) ** 2)
    a = shape * (0.25 + emph) * np.exp(r.normal(0, 0.2, len(f)))
    tau = 0.020 * (600.0 / f) ** 0.75 * np.exp(r.normal(0, 0.15, len(f))) * tau_scale
    if lo_cut:
        a[f < lo_cut] *= 0.2
    return f, tau, a


def crate_modes(seed=0, where="wall"):
    r = rng(seed)
    f = CRATE_F * (1.0 + r.normal(0, 0.04, len(CRATE_F)))
    q = r.uniform(11.0, 18.0, len(f))
    tau = q / (np.pi * f)
    if where == "wall":
        emph = np.exp(-0.5 * (np.log2(f / 520.0) / 1.1) ** 2)
    elif where == "bottom":
        emph = np.exp(-0.5 * (np.log2(f / 330.0) / 1.0) ** 2)
    else:  # rim: stiffer, higher
        emph = np.exp(-0.5 * (np.log2(f / 1150.0) / 0.9) ** 2)
    a = (0.15 + emph) * np.exp(r.normal(0, 0.3, len(f)))
    return f, tau, a


def crate_knock(n, seed=0, where="wall", tc=0.0007, level=1.0, boxy=0.6):
    f, tau, a = crate_modes(seed, where)
    y = strike(f, tau, a, n, tc=tc, seed=seed + 3)
    y /= np.max(np.abs(y)) + 1e-12
    if boxy > 0:  # air resonance of the open box
        r = rng(seed + 9)
        air = np.zeros(n)
        for fa in CRATE_AIR * (1 + r.normal(0, 0.03, 3)):
            air += reson(y, fa, 7.0) * r.uniform(0.6, 1.0)
        y = y + boxy * air
        y /= np.max(np.abs(y)) + 1e-12
    return level * y


# ---------------------------------------------------------------------------
# rattles and bounces
# ---------------------------------------------------------------------------
def bounce_times(first_gap, restitution, n_max=12, jitter=0.12, seed=0, min_gap=0.006):
    """Onset times and relative impact speeds of a bouncing object."""
    r = rng(seed)
    t, gap, v = 0.0, first_gap, 1.0
    times, vels = [0.0], [1.0]
    for _ in range(n_max):
        e = float(np.clip(restitution * (1 + r.normal(0, jitter)), 0.15, 0.9))
        t += gap
        v *= e
        times.append(t)
        vels.append(v)
        gap *= e
        if gap < min_gap:
            break
    return np.array(times), np.array(vels)


def wobble_times(dur, f_start=22.0, f_end=140.0, power=1.0 / 3.0):
    """Contact times of a disc ringing down (Euler-disk like): the rate
    accelerates towards the end."""
    t = np.arange(secs(dur)) / SR
    u = np.clip(1.0 - t / dur, 1e-4, 1.0)
    rate = f_end - (f_end - f_start) * u ** power  # rises quickly at the end
    ph = np.cumsum(rate) / SR
    idx = np.nonzero(np.diff(np.floor(ph)) > 0)[0]
    return idx / SR, u[idx]


def whoosh(n, seed, f_lo, f_hi, q=1.6, skew=0.55, tone=0.0, tone_f=(150.0, 320.0), rise=1.0):
    """Air noise of a fast moving object: band of noise whose centre frequency
    follows the speed (rise>0: accelerating)."""
    r = rng(seed)
    w = white(n, seed)
    u = (np.arange(n) + 0.5) / n
    speed = hann_env(n, skew) ** 0.8
    # centre frequency follows speed, with a slight net rise
    fc = f_lo * (f_hi / f_lo) ** (0.75 * speed + 0.25 * u * rise)
    y = morph_bp(w, fc, q=q)
    y += 0.35 * morph_bp(white(n, seed + 1), fc * 2.3, q=q * 0.8)
    y *= speed ** 1.6
    if tone > 0:  # aeolian tone of the rod (vortex shedding, St ~ 0.2)
        ft = tone_f[0] * (tone_f[1] / tone_f[0]) ** speed
        t = morph_bp(white(n, seed + 2), ft, q=9.0) * speed ** 2
        y += tone * t * (np.max(np.abs(y)) / (np.max(np.abs(t)) + 1e-12))
    return y


def place(buf, x, t, gain=1.0):
    mix_into(buf, x, secs(t), gain)
